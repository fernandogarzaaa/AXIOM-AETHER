//! Persistent "vibe memory": an EMA-merged master set of fast-weight (W̃)
//! matrices that accumulates structural codebase patterns across sessions.
//!
//! Each TTT session adapts a per-layer `[d_model, d_model]` fast-weight matrix.
//! Those matrices are normally dropped when the session ends. This module folds
//! them into a long-lived master tensor set using an exponential moving average
//! (EMA):
//!
//! ```text
//!   W_master = decay * W_master + (1 - decay) * W_session
//! ```
//!
//! and serialises the result to `axiom_master_vibe.bin` (safetensors format).
//!
//! Semantics (chosen for production safety):
//! * **Persist-only by default** — committing + saving never changes how new
//!   sessions start. New sessions only start from the master when the caller
//!   explicitly opts in (e.g. `AXIOM_VIBE_PRIME=1`) and uses [`MasterVibe::prime_states`].
//! * **First commit seeds** the master directly from the session (no averaging
//!   against an empty / identity master), so early structure isn't diluted.

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Result, Tensor};

/// Default decay used by the EMA merge (blueprint specifies 0.9).
pub const DEFAULT_VIBE_DECAY: f64 = 0.9;

/// Default on-disk location for the master vibe tensor set.
pub const DEFAULT_VIBE_PATH: &str = "axiom_master_vibe.bin";

/// Long-lived, EMA-merged master fast-weights.
///
/// Not internally synchronised — wrap in `Arc<Mutex<MasterVibe>>` when shared
/// across request handlers.
pub struct MasterVibe {
    /// One `[d_model, d_model]` master matrix per layer, or `None` until the
    /// first session is committed (or a compatible file is loaded).
    master: Option<Vec<Tensor>>,
    device: Device,
    n_layers: usize,
    d_model: usize,
    path: PathBuf,
    decay: f64,
}

impl MasterVibe {
    /// Per-layer tensor key used inside the safetensors map.
    fn layer_key(i: usize) -> String {
        format!("vibe.layer_{i}")
    }

    /// Load the master vibe from `path` if present, otherwise start empty.
    ///
    /// Shape validation: every loaded layer must be `[d_model, d_model]` and the
    /// layer count must match `n_layers`. An incompatible or corrupt file is
    /// logged and ignored (the engine falls back to an empty master rather than
    /// crashing the running proxy).
    pub fn load_or_init(
        path: impl AsRef<Path>,
        n_layers: usize,
        d_model: usize,
        device: &Device,
        decay: f64,
    ) -> Self {
        let path = path.as_ref().to_path_buf();
        let mut me = Self {
            master: None,
            device: device.clone(),
            n_layers,
            d_model,
            path,
            decay,
        };
        if me.path.exists() {
            match me.try_load() {
                Ok(states) => {
                    eprintln!(
                        "[vibe] loaded master vibe from {} ({} layers, d_model={})",
                        me.path.display(),
                        states.len(),
                        d_model
                    );
                    me.master = Some(states);
                }
                Err(err) => {
                    eprintln!(
                        "[vibe] WARNING: ignoring {} ({err}); starting from an empty master",
                        me.path.display()
                    );
                }
            }
        } else {
            eprintln!(
                "[vibe] no master vibe at {} yet; it will be created on first commit",
                me.path.display()
            );
        }
        me
    }

    /// Convenience constructor reading `decay` from `AXIOM_VIBE_DECAY` (falling
    /// back to [`DEFAULT_VIBE_DECAY`]) and the path from `AXIOM_VIBE_PATH`
    /// (falling back to [`DEFAULT_VIBE_PATH`]).
    pub fn from_env(n_layers: usize, d_model: usize, device: &Device) -> Self {
        let path =
            std::env::var("AXIOM_VIBE_PATH").unwrap_or_else(|_| DEFAULT_VIBE_PATH.to_string());
        Self::at_path_with_env_decay(path, n_layers, d_model, device)
    }

    /// Load (or lazily create) the master vibe at an already-resolved `path`
    /// (see [`crate::config::StatePaths`]), reading `decay` from
    /// `AXIOM_VIBE_DECAY` like [`Self::from_env`].
    pub fn at_path_with_env_decay(
        path: impl AsRef<Path>,
        n_layers: usize,
        d_model: usize,
        device: &Device,
    ) -> Self {
        let decay = std::env::var("AXIOM_VIBE_DECAY")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|d| (0.0..=1.0).contains(d))
            .unwrap_or(DEFAULT_VIBE_DECAY);
        Self::load_or_init(path, n_layers, d_model, device, decay)
    }

    fn try_load(&self) -> Result<Vec<Tensor>> {
        let map = candle_core::safetensors::load(&self.path, &self.device)?;
        if map.len() != self.n_layers {
            return Err(candle_core::Error::Msg(format!(
                "vibe file has {} layers, expected {}",
                map.len(),
                self.n_layers
            )));
        }
        let mut states = Vec::with_capacity(self.n_layers);
        for i in 0..self.n_layers {
            let key = Self::layer_key(i);
            let t = map.get(&key).ok_or_else(|| {
                candle_core::Error::Msg(format!("vibe file missing tensor '{key}'"))
            })?;
            let dims = t.dims();
            if dims != [self.d_model, self.d_model] {
                return Err(candle_core::Error::Msg(format!(
                    "vibe layer {i} shape {dims:?} != [{}, {}]",
                    self.d_model, self.d_model
                )));
            }
            let t = t.to_dtype(DType::F32)?;
            if !tensor_is_finite(&t)? {
                return Err(candle_core::Error::Msg(format!(
                    "vibe layer {i} contains non-finite values (corrupt master file)"
                )));
            }
            states.push(t);
        }
        Ok(states)
    }

    /// Whether a master has been established (a file loaded or a session
    /// committed at least once).
    pub fn is_initialized(&self) -> bool {
        self.master.is_some()
    }

    /// The configured EMA decay.
    pub fn decay(&self) -> f64 {
        self.decay
    }

    /// Clone the master states for priming a new session. Returns `None` until
    /// the first commit. The caller uses these in place of identity-initialised
    /// W̃ matrices when opt-in priming is enabled.
    pub fn prime_states(&self) -> Option<Vec<Tensor>> {
        self.master.as_ref().map(|m| m.to_vec())
    }

    /// EMA-merge one session's adapted W̃ states into the master.
    ///
    /// ```text
    ///   W_master = decay * W_master + (1 - decay) * W_session
    /// ```
    ///
    /// The very first commit seeds the master directly from the session (no
    /// averaging against an empty master). Per-layer shapes must match
    /// `[d_model, d_model]`; a mismatch is rejected before any mutation so a bad
    /// session can never corrupt an existing master.
    pub fn commit_session(&mut self, session_states: &[Tensor]) -> Result<()> {
        self.master = Some(self.merge(self.master.as_deref(), session_states)?);
        Ok(())
    }

    fn merge(&self, master: Option<&[Tensor]>, session_states: &[Tensor]) -> Result<Vec<Tensor>> {
        if session_states.len() != self.n_layers {
            return Err(candle_core::Error::Msg(format!(
                "session has {} layers, expected {}",
                session_states.len(),
                self.n_layers
            )));
        }
        for (i, s) in session_states.iter().enumerate() {
            if s.dims() != [self.d_model, self.d_model] {
                return Err(candle_core::Error::Msg(format!(
                    "session layer {i} shape {:?} != [{}, {}]",
                    s.dims(),
                    self.d_model,
                    self.d_model
                )));
            }
            if !tensor_is_finite(s)? {
                return Err(candle_core::Error::Msg(format!(
                    "session layer {i} contains non-finite values; refusing to commit"
                )));
            }
        }

        let merged = match master {
            // First commit: seed directly from the session.
            None => session_states
                .iter()
                .map(|s| s.to_dtype(DType::F32))
                .collect::<Result<Vec<_>>>()?,
            // Subsequent commits: exponential moving average per layer.
            Some(master) => {
                let keep = self.decay; // weight on the existing master
                let take = 1.0 - self.decay; // weight on the new session
                let mut out = Vec::with_capacity(self.n_layers);
                for (i, (m, s)) in master.iter().zip(session_states.iter()).enumerate() {
                    let m_part = m.affine(keep, 0.0)?; // decay * W_master
                    let s_part = s.to_dtype(DType::F32)?.affine(take, 0.0)?; // (1-decay) * W_session
                    let merged_layer = m_part.add(&s_part)?;
                    // Both inputs pass the finite check above individually, but the
                    // merge itself can still overflow to non-finite (e.g. two large
                    // finite values summing past f32::MAX). Reject the whole commit
                    // rather than let an Inf/NaN layer become permanently baked into
                    // the master — every later EMA update of a poisoned layer stays
                    // poisoned (`decay * Inf + take * anything == Inf`), silently
                    // wrecking every future `prime_states()` caller.
                    if !tensor_is_finite(&merged_layer)? {
                        return Err(candle_core::Error::Msg(format!(
                            "EMA merge of vibe layer {i} produced non-finite values; refusing to commit"
                        )));
                    }
                    out.push(merged_layer);
                }
                out
            }
        };
        Ok(merged)
    }

    /// Replace the file with this snapshot. Use [`Self::commit_and_save`] to
    /// merge a session with updates from other processes.
    /// No-op (returns `Ok`) when nothing has been committed yet.
    pub fn save(&self) -> Result<()> {
        let Some(master) = &self.master else {
            return Ok(());
        };
        let _lock = crate::atomic_write::lock_for_update(&self.path)?;
        self.write_snapshot(master)
    }

    fn write_snapshot(&self, master: &[Tensor]) -> Result<()> {
        let layers = master
            .iter()
            .enumerate()
            .map(|(i, t)| (Self::layer_key(i), t));
        let bytes = safetensors::serialize(layers, None)?;
        crate::atomic_write::write_replacing_or_fail(&self.path, &bytes)?;
        eprintln!("[vibe] saved master vibe -> {}", self.path.display());
        Ok(())
    }

    /// Merge into the latest persisted master under a cross-process lock.
    /// An incompatible file remains untouched.
    pub fn commit_and_save(&mut self, session_states: &[Tensor]) -> Result<()> {
        let _lock = crate::atomic_write::lock_for_update(&self.path)?;
        let current = self
            .path
            .try_exists()?
            .then(|| self.try_load())
            .transpose()?;
        let merged = self.merge(current.as_deref(), session_states)?;
        self.write_snapshot(&merged)?;
        self.master = Some(merged);
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn tensor_is_finite(tensor: &Tensor) -> Result<bool> {
    let values = tensor
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(values.into_iter().all(f32::is_finite))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    fn eye_states(n: usize, d: usize, dev: &Device) -> Vec<Tensor> {
        (0..n)
            .map(|_| Tensor::eye(d, DType::F32, dev).unwrap())
            .collect()
    }

    #[test]
    fn first_commit_seeds_master() {
        let dev = Device::Cpu;
        let mut vibe = MasterVibe::load_or_init(
            std::env::temp_dir().join("axiom_vibe_test_seed.bin"),
            2,
            4,
            &dev,
            0.9,
        );
        assert!(!vibe.is_initialized());
        let s = eye_states(2, 4, &dev);
        vibe.commit_session(&s).unwrap();
        assert!(vibe.is_initialized());
        // Master should equal the session after the first (seeding) commit.
        let primed = vibe.prime_states().unwrap();
        for (a, b) in primed.iter().zip(s.iter()) {
            let da = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let db = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(da, db);
        }
    }

    #[test]
    fn ema_blends_toward_session() {
        let dev = Device::Cpu;
        let mut vibe = MasterVibe::load_or_init(
            std::env::temp_dir().join("axiom_vibe_test_ema.bin"),
            1,
            2,
            &dev,
            0.9,
        );
        // Seed master = identity.
        vibe.commit_session(&eye_states(1, 2, &dev)).unwrap();
        // New session = 2*identity. Expect 0.9*I + 0.1*(2I) = 1.1*I on the diagonal.
        let twice = vec![Tensor::eye(2, DType::F32, &dev)
            .unwrap()
            .affine(2.0, 0.0)
            .unwrap()];
        vibe.commit_session(&twice).unwrap();
        let m = vibe.prime_states().unwrap();
        let diag = m[0].flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // [0,0] entry: 0.9*1 + 0.1*2 = 1.1
        assert!((diag[0] - 1.1).abs() < 1e-5, "got {}", diag[0]);
    }

    #[test]
    fn rejects_layer_count_mismatch() {
        let dev = Device::Cpu;
        let mut vibe = MasterVibe::load_or_init(
            std::env::temp_dir().join("axiom_vibe_test_mismatch.bin"),
            2,
            4,
            &dev,
            0.9,
        );
        let wrong = eye_states(1, 4, &dev); // only 1 layer, expected 2
        assert!(vibe.commit_session(&wrong).is_err());
    }

    #[test]
    fn stale_writer_merges_with_the_latest_saved_layers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vibe.bin");
        let dev = Device::Cpu;
        let open = || MasterVibe::load_or_init(&path, 1, 2, &dev, 0.5);
        let mut first = open();
        let mut second = open();
        let zeros = [Tensor::zeros((2, 2), DType::F32, &dev).unwrap()];
        first.commit_and_save(&eye_states(1, 2, &dev)).unwrap();
        second.commit_and_save(&zeros).unwrap();
        first.commit_and_save(&zeros).unwrap();
        let saved = open().prime_states().unwrap();
        assert_eq!(
            saved[0].flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [0.25, 0.0, 0.0, 0.25]
        );
    }

    #[test]
    fn stale_writer_cannot_truncate_a_larger_master() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vibe.bin");
        let dev = Device::Cpu;
        let mut small = MasterVibe::load_or_init(&path, 1, 2, &dev, 0.5);
        let mut large = MasterVibe::load_or_init(&path, 2, 2, &dev, 0.5);
        large.commit_and_save(&eye_states(2, 2, &dev)).unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(small.commit_and_save(&eye_states(1, 2, &dev)).is_err());
        assert_eq!(std::fs::read(path).unwrap(), before);
    }

    #[test]
    fn save_then_load_roundtrip() {
        let dev = Device::Cpu;
        let path = std::env::temp_dir().join("axiom_vibe_test_roundtrip.bin");
        let _ = std::fs::remove_file(&path);
        let mut vibe = MasterVibe::load_or_init(&path, 2, 3, &dev, 0.9);
        vibe.commit_and_save(&eye_states(2, 3, &dev)).unwrap();

        let reloaded = MasterVibe::load_or_init(&path, 2, 3, &dev, 0.9);
        assert!(reloaded.is_initialized());
        let _ = std::fs::remove_file(&path);
    }

    /// Reproduces the real-world corruption found in `axiom_master_vibe.bin`:
    /// a poisoned (non-finite) master must not be allowed to merge with a
    /// perfectly healthy new session, because `decay * Inf + take * finite`
    /// is still `Inf` — the corruption would otherwise stay baked in forever.
    #[test]
    fn commit_session_rejects_non_finite_merge_result() {
        let dev = Device::Cpu;
        let mut vibe = MasterVibe::load_or_init(
            std::env::temp_dir().join("axiom_vibe_test_poisoned_merge.bin"),
            1,
            2,
            &dev,
            0.9,
        );
        // Directly poison the master (same module → private field access),
        // simulating a file that was corrupted before this guard existed.
        vibe.master = Some(vec![Tensor::new(
            &[[f32::INFINITY, 0.0f32], [0.0, 1.0]],
            &dev,
        )
        .unwrap()]);

        let healthy_session = eye_states(1, 2, &dev);
        let err = vibe.commit_session(&healthy_session);
        assert!(
            err.is_err(),
            "merging a healthy session into a poisoned master must be rejected"
        );
        // The master must remain untouched by the rejected commit.
        let still_poisoned = vibe.prime_states().unwrap();
        let flat = still_poisoned[0]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(flat[0].is_infinite());
    }

    /// A master vibe file that is already corrupt on disk (non-finite values,
    /// e.g. from before the merge-result guard existed) must not silently
    /// load and poison every future `prime_states()` caller.
    #[test]
    fn load_or_init_rejects_non_finite_file() {
        let dev = Device::Cpu;
        let path = std::env::temp_dir().join("axiom_vibe_test_corrupt_file.bin");
        let _ = std::fs::remove_file(&path);

        let mut map: HashMap<String, Tensor> = HashMap::new();
        map.insert(
            "vibe.layer_0".to_string(),
            Tensor::new(&[[f32::INFINITY, 0.0f32], [0.0, 1.0]], &dev).unwrap(),
        );
        candle_core::safetensors::save(&map, &path).unwrap();

        let vibe = MasterVibe::load_or_init(&path, 1, 2, &dev, 0.9);
        assert!(
            !vibe.is_initialized(),
            "a corrupt on-disk master must fall back to an empty (uninitialized) master, not load"
        );
        let _ = std::fs::remove_file(&path);
    }
}

//! Mesh-backed local-SLM model selection for [`crate::swarm_router`].
//!
//! `swarm_router::select_model` picks the first candidate that happens to
//! be present in Ollama's `/api/tags` — a static priority order with no
//! notion of whether a technically-present model is actually healthy or
//! slow in practice. `MeshModelSelector` replaces that decision with
//! `axiom_core::mesh::KineticNeuralMesh`: each candidate model is a worker
//! node (bias-ordered to match the original priority list, so behavior is
//! identical until real outcomes are recorded), and
//! [`MeshModelSelector::record_outcome`] feeds actual success/latency back
//! in, so the mesh learns to route around a model that's present but
//! degraded without needing an operator to edit the candidate list.
//!
//! Opt-in via `AXIOM_MESH_ROUTING=1` (see `SwarmRouterConfig::from_env`) —
//! the original static selector stays the default, since this path has
//! only been verified against a mocked Ollama server in tests, not a live
//! one (see `tests/mesh_router_proxy.rs`).
//!
//! There's no meaningful embedding of "what a chat payload needs" today
//! (that would require a real feature extractor, not a guess), so the
//! payload the mesh routes on is a constant — the routing signal is
//! entirely the static priority bias plus learned quality, which is an
//! honest scope for what this integration can actually justify.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::mesh_core::mesh::{KineticNeuralMesh, MeshConfig};
use crate::mesh_core::node::{NodeId, NodeKind, WorkerNode};
use ndarray::Array1;
use rand::rngs::StdRng;

/// Constant payload/dim: see the module docs on why there's no real
/// per-request embedding here.
const DIM: usize = 1;

pub struct MeshModelSelector {
    nodes: Vec<(String, NodeId)>,
    state: Mutex<RoutingState>,
}

struct RoutingState {
    mesh: KineticNeuralMesh,
    rng: StdRng,
    last_latencies: HashMap<String, u64>,
}

impl MeshModelSelector {
    /// Use configured priority until the first outcome for a known model.
    /// After that, the mesh combines priority with learned quality.
    pub fn new(candidates: &[String]) -> Self {
        let mut mesh = KineticNeuralMesh::new(MeshConfig {
            dim: DIM,
            tau: 0.05,
            bandit_gain: 1.0,
            bandit_exploration: 0.3,
            ..Default::default()
        });
        let mut nodes = Vec::with_capacity(candidates.len());
        for (i, name) in candidates.iter().enumerate() {
            let bias = (candidates.len() - i) as f32 * 0.3;
            let node =
                WorkerNode::new(i, name.clone(), NodeKind::Llm(name.clone()), vec![1.0; DIM])
                    .with_bias(bias);
            let id = mesh.add_node(node).expect("constant dim always matches");
            nodes.push((name.clone(), id));
        }
        Self {
            nodes,
            state: Mutex::new(RoutingState {
                mesh,
                rng: rand::make_rng::<StdRng>(),
                last_latencies: HashMap::new(),
            }),
        }
    }

    /// Pick a model from `available`, restricted to the subset the mesh
    /// actually knows about and that's currently reachable. `None` means
    /// no configured candidate is available right now — same fallback
    /// signal `select_model` gives, so callers don't need to branch on
    /// which selector produced it.
    pub fn select(&self, available: &[String]) -> Option<String> {
        let mut candidates = self
            .nodes
            .iter()
            .filter(|(name, _)| available.contains(name));
        let mut state = self.state.lock().unwrap();
        if state.last_latencies.is_empty() {
            return candidates.next().map(|(name, _)| name.clone());
        }
        let eligible: Vec<NodeId> = candidates.map(|(_, id)| *id).collect();
        if eligible.is_empty() {
            return None;
        }
        let payload = Array1::<f32>::ones(DIM);
        let RoutingState { mesh, rng, .. } = &mut *state;
        let adhesion = mesh
            .forward_restricted(&payload, None, &eligible, rng)
            .ok()?;
        let winner = adhesion.active.first()?;
        self.nodes
            .iter()
            .find(|(_, id)| id == winner)
            .map(|(name, _)| name.clone())
    }

    /// Feed back whether `model`'s call succeeded and how long it took.
    ///
    /// Bounded to `(0, 1]` on success and a flat `-1.0` on failure — an
    /// earlier version used an unbounded `1000.0 / latency_ms`, which
    /// looked reasonable for real LLM inference latency (hundreds to
    /// thousands of ms) but, tested end-to-end against a fast mock
    /// server, produced rewards in the hundreds from a sub-millisecond
    /// response. That swamped everything else in the field computation
    /// and, combined with a `bias` gap sized for a *static* priority
    /// order (unbounded reward vs. a fixed -1.0 failure penalty), meant a
    /// repeatedly-failing top-priority candidate could still win a
    /// two-digit number of consecutive routing draws before an
    /// alternative got a fair look — the opposite of "learn to route
    /// around a degraded model quickly." Bounding both sides to a
    /// comparable, fixed range fixes both problems at once: latency still
    /// discriminates fast-vs-slow successes, but no longer at a scale that
    /// depends on absolute wall-clock units or can dwarf a real failure
    /// signal.
    pub fn record_outcome(&self, model: &str, success: bool, latency_ms: u64) {
        let Some((_, id)) = self.nodes.iter().find(|(name, _)| name == model) else {
            return;
        };
        let reward = if success {
            200.0 / (latency_ms.max(1) as f32 + 200.0)
        } else {
            -1.0
        };
        let mut state = self.state.lock().unwrap();
        state.mesh.record_outcome(*id, reward);
        state.last_latencies.insert(model.to_string(), latency_ms);
    }

    /// Last latency (ms) recorded for `model`, if any. `None` means no
    /// outcome has been recorded for it yet.
    pub fn last_recorded_latency_ms(&self, model: &str) -> Option<u64> {
        self.state
            .lock()
            .unwrap()
            .last_latencies
            .get(model)
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn selects_first_available_in_configured_order_until_a_known_outcome() {
        let selector =
            MeshModelSelector::new(&names(&["phi4:3.8b", "deepseek-r1:8b", "llama3.3:8b"]));
        let reversed = names(&["llama3.3:8b", "deepseek-r1:8b", "phi4:3.8b"]);
        let subset = &reversed[..2];
        for _ in 0..4096 {
            assert_eq!(selector.select(&reversed).as_deref(), Some("phi4:3.8b"));
        }
        selector.record_outcome("unconfigured", true, 10);
        assert_eq!(selector.last_recorded_latency_ms("unconfigured"), None);
        for _ in 0..4096 {
            assert_eq!(selector.select(subset).as_deref(), Some("deepseek-r1:8b"));
        }
    }

    #[test]
    fn only_selects_among_available_candidates() {
        let selector = MeshModelSelector::new(&names(&["phi4:3.8b", "deepseek-r1:8b"]));
        for _ in 0..20 {
            let picked = selector.select(&names(&["deepseek-r1:8b"]));
            assert_eq!(picked, Some("deepseek-r1:8b".to_string()));
        }
    }

    #[test]
    fn no_overlap_returns_none() {
        let selector = MeshModelSelector::new(&names(&["phi4:3.8b"]));
        assert_eq!(selector.select(&names(&["llama3.1:8b"])), None);
    }

    #[test]
    fn learns_to_route_around_a_failing_top_priority_model() {
        let selector = MeshModelSelector::new(&names(&["phi4:3.8b", "deepseek-r1:8b"]));
        // phi4 is top priority but keeps failing; deepseek keeps succeeding fast.
        for _ in 0..15 {
            selector.record_outcome("phi4:3.8b", false, 5000);
            selector.record_outcome("deepseek-r1:8b", true, 50);
        }
        let mut deepseek_wins = 0;
        for _ in 0..50 {
            if selector.select(&names(&["phi4:3.8b", "deepseek-r1:8b"]))
                == Some("deepseek-r1:8b".to_string())
            {
                deepseek_wins += 1;
            }
        }
        assert!(
            deepseek_wins >= 40,
            "expected routing to have learned away from the failing top-priority model, got {deepseek_wins}/50"
        );
    }

    #[test]
    fn learns_to_prefer_a_faster_healthy_alternative() {
        use rand::SeedableRng;

        let available = names(&["slow", "fast"]);
        let selector = MeshModelSelector::new(&available);
        selector.state.lock().unwrap().rng = StdRng::seed_from_u64(42);
        assert_eq!(selector.select(&available).as_deref(), Some("slow"));
        selector.record_outcome("slow", true, 5000);
        selector.record_outcome("fast", true, 50);
        let fast_wins = (0..50)
            .filter(|_| selector.select(&available).as_deref() == Some("fast"))
            .count();
        assert!(fast_wins >= 40, "fast model won only {fast_wins}/50 draws");
    }

    #[test]
    fn records_the_latest_latency_for_each_known_model() {
        let selector = MeshModelSelector::new(&names(&["phi4:3.8b", "deepseek-r1:8b"]));
        selector.record_outcome("phi4:3.8b", true, 12);
        selector.record_outcome("deepseek-r1:8b", true, 42);
        selector.record_outcome("phi4:3.8b", false, 1000);
        assert_eq!(selector.last_recorded_latency_ms("phi4:3.8b"), Some(1000));
        assert_eq!(
            selector.last_recorded_latency_ms("deepseek-r1:8b"),
            Some(42)
        );
    }
}

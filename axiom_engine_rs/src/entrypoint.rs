use crate::{
    agentic, agentic_eval, bench, bootstrap, cli, config, daemon, fault_locate, hardware,
    heal_memory, inference, lsp, mcp_stdio, meta_train, patch_memory, prime, provenance, self_heal,
    server, skeleton, solve, train, tui, verify_suggest, vibe_memory,
};
// Experimental: compiled only with `--features experimental` (docs/EXPERIMENTAL.md).
#[cfg(feature = "experimental")]
use crate::chimera;

use std::env;
use std::path::{Path, PathBuf};

use crate::model_meta::ModelMeta;
use candle_core::{bail, Device, Result};
#[cfg(feature = "experimental")]
use cli::ChimeraCommand;
use cli::{AxiomCommand, DaemonCommand, ParsedCli, SwarmCommand};
use config::{AxiomConfig, StatePaths, StateScope, DEFAULT_CHECKPOINT_PATH};
use inference::{InferencePipeline, InferenceRuntimeOptions};
use train::AxiomTrainer;

#[derive(Debug)]
struct CliArgs {
    mode: String,
    prompt: Option<String>,
    checkpoint_path: Option<String>,
    epochs: usize,
    steps_per_epoch: usize,
    batch_size: usize,
    seq_len: usize,
    max_new_tokens: usize,
    tokenizer_path: Option<String>,
    context_api_url: Option<String>,
    context_api_key: Option<String>,
    max_context_tokens: usize,
    host: String,
    port: u16,
    /// Compute device: "cpu", "cuda", or "metal".
    device: String,
}

fn usage() -> &'static str {
    "Usage:\n  cargo run --release -- --mode train [--epochs N] [--steps-per-epoch N] [--batch-size N] [--seq-len N] [--checkpoint PATH] [--device cpu|cuda|metal]\n  cargo run --release -- --mode generate \"your prompt\" [--max-new-tokens N] [--checkpoint PATH] [--tokenizer PATH] [--context-api-url URL] [--context-api-key KEY] [--max-context-tokens N] [--device cpu|cuda|metal]\n  cargo run --release -- --mode server [--host HOST] [--port PORT] [--checkpoint PATH] [--device cpu|cuda|metal]\n  cargo run --release -- --lsp [--checkpoint PATH] [--tokenizer PATH] [--device cpu|cuda|metal]"
}

fn same_checkpoint(path: &Path, installed: &Path) -> bool {
    match (path.canonicalize(), installed.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => path == installed,
    }
}

/// Objective 1.3: production model selection, SAFETY-GATED.
///
/// The proxy switches from the legacy 256-hash model to the scaled BPE model
/// only when the tokenizer artifact exists, so it can never serve an unbaked
/// model. Which model is considered is decided by
/// [`config::select_production_model`]: `AXIOM_PRODUCTION_BPE=1` with
/// `AXIOM_BPE_CKPT`/`AXIOM_TOKENIZER` (the historical explicit form),
/// `AXIOM_PRODUCTION_BPE=0` to force legacy, or — with the flag unset — the
/// model `axiom init` installed under `~/.axiom/models/`, so a fresh install
/// runs the real checkpoint without exporting anything. On activation it sets
/// `AXIOM_TOKENIZER` / `AXIOM_BPE_CKPT` (consumed by run_server / mcp_stdio)
/// and returns the scaled config (vocab read from the tokenizer) plus the BPE
/// checkpoint path.
fn resolve_production_model(
    cli_checkpoint: Option<&str>,
    scope: StateScope,
) -> Result<(AxiomConfig, String)> {
    let legacy = || {
        Ok((
            AxiomConfig::runtime_small(),
            config::resolve_kernel_checkpoint(cli_checkpoint, scope)?,
        ))
    };
    let flag = std::env::var("AXIOM_PRODUCTION_BPE").ok();
    if flag.as_deref() == Some("0") {
        return legacy();
    }
    let env_ckpt = std::env::var("AXIOM_BPE_CKPT").ok();
    let env_tok = std::env::var("AXIOM_TOKENIZER").ok();
    // Only look at ~/.axiom when the decision can depend on it.
    let installed = if env_ckpt.is_none() && env_tok.is_none() {
        config::installed_production_model()
    } else {
        None
    };
    if let Some(path) = cli_checkpoint {
        if let Some(meta) = ModelMeta::load_checked(path).map_err(candle_core::Error::Msg)? {
            if let Some(name) = Path::new(&meta.tokenizer).file_name() {
                let sibling = Path::new(path).with_file_name(name);
                let tokenizer = match env_tok {
                    Some(t) => PathBuf::from(t),
                    None if sibling.try_exists()? => sibling,
                    None => installed.map(|m| m.tokenizer).unwrap_or(sibling),
                };
                if !tokenizer.is_file() {
                    bail!("checkpoint {path} needs tokenizer {name:?}; set AXIOM_TOKENIZER to its path");
                }
                config::validate_checkpoint_install(
                    Path::new(path),
                    &tokenizer,
                    Path::new(&ModelMeta::sidecar_path(path)),
                )?;
                env::set_var("AXIOM_TOKENIZER", tokenizer);
                env::set_var("AXIOM_BPE_CKPT", path);
                eprintln!(
                    "[axiom] PRODUCTION MODEL = BPE (vocab {}, d_model {}, n_layers {}); checkpoint {path}",
                    meta.vocab_size, meta.d_model, meta.n_layers
                );
            }
            let cfg = AxiomConfig {
                d_model: meta.d_model,
                n_layers: meta.n_layers,
                vocab_size: meta.vocab_size,
                lr_inner: meta.lr_inner,
                norm_eps: meta.norm_eps,
            };
            return Ok((cfg, path.to_owned()));
        }
    }
    let (ckpt, bpe, auto) = match config::select_production_model(
        flag.as_deref(),
        (env_ckpt.as_deref(), env_tok.as_deref()),
        installed.as_ref(),
    ) {
        config::ProductionSelection::Legacy => return legacy(),
        config::ProductionSelection::Production(c, t, auto) => {
            let ckpt = match cli_checkpoint {
                Some(path) if auto && !same_checkpoint(Path::new(path), &c) => return legacy(),
                Some(path) => path.to_owned(),
                None => c.to_string_lossy().into_owned(),
            };
            (ckpt, t.to_string_lossy().into_owned(), auto)
        }
    };
    if !Path::new(&bpe).exists() {
        eprintln!(
            "[axiom] AXIOM_PRODUCTION_BPE=1 but tokenizer '{bpe}' missing — staying on legacy model"
        );
        return legacy();
    }
    if auto {
        eprintln!(
            "[axiom] using the production model installed by `axiom init` ({ckpt}); set \
             AXIOM_PRODUCTION_BPE=0 to force the legacy model"
        );
    }
    match tokenizers::Tokenizer::from_file(&bpe) {
        Ok(tok) => {
            let vocab = tok.get_vocab_size(true);
            std::env::set_var("AXIOM_TOKENIZER", &bpe);
            std::env::set_var("AXIOM_BPE_CKPT", &ckpt);
            // Prefer dims from the checkpoint sidecar so any baked size loads;
            // fall back to the original 256/4 when no sidecar is present.
            let (d_model, n_layers, lr_inner, norm_eps) = match ModelMeta::load_checked(&ckpt) {
                Ok(Some(m)) => (m.d_model, m.n_layers, m.lr_inner, m.norm_eps),
                Ok(None) => (256, 4, 1e-3, 1e-6),
                Err(e) => {
                    eprintln!("[axiom] {e} — staying on legacy model");
                    return legacy();
                }
            };
            eprintln!(
                "[axiom] PRODUCTION MODEL = BPE (vocab {vocab}, d_model {d_model}, n_layers {n_layers}); checkpoint {ckpt}"
            );
            let cfg = AxiomConfig {
                d_model,
                n_layers,
                vocab_size: vocab,
                lr_inner,
                norm_eps,
            };
            Ok((cfg, ckpt))
        }
        Err(e) => {
            eprintln!("[axiom] failed to load tokenizer '{bpe}' ({e}) — staying on legacy model");
            legacy()
        }
    }
}

/// Resolve `--device auto` using the hardware co-tenancy guard rather than a
/// blind `cuda_if_available`. This is the crash fix: when a training job already
/// holds the GPU, the proxy is steered to CPU so the two cannot OOM each other.
/// Falls back to CPU when the `cuda` feature is absent or CUDA init fails.
fn resolve_auto_device() -> Device {
    let profile = hardware::detect();
    let rec = hardware::recommend(&profile);
    eprintln!("[axiom] auto-device: {} ({})", rec.proxy_device, rec.reason);
    match rec.proxy_device {
        hardware::DeviceChoice::Cuda => match try_new_cuda() {
            Some(dev) => dev,
            None => {
                eprintln!("[axiom] auto-device: CUDA unavailable at init — using CPU");
                Device::Cpu
            }
        },
        hardware::DeviceChoice::Cpu => Device::Cpu,
    }
}

#[cfg(feature = "cuda")]
fn try_new_cuda() -> Option<Device> {
    Device::new_cuda(0).ok()
}
#[cfg(not(feature = "cuda"))]
fn try_new_cuda() -> Option<Device> {
    None
}

fn device_from_str(s: &str) -> Result<Device> {
    match s {
        // Hardware-aware auto: honours the co-tenancy guard (see resolve_auto_device).
        "auto" => Ok(resolve_auto_device()),
        "cpu" => Ok(Device::Cpu),
        #[cfg(feature = "cuda")]
        "cuda" => Device::new_cuda(0),
        #[cfg(not(feature = "cuda"))]
        "cuda" => bail!(
            "CUDA device requested but the 'cuda' feature is not compiled in.\n\
             Rebuild with: cargo build --release --features cuda"
        ),
        #[cfg(feature = "metal")]
        "metal" => Device::new_metal(0),
        #[cfg(not(feature = "metal"))]
        "metal" => bail!(
            "Metal device requested but the 'metal' feature is not compiled in.\n\
             Rebuild with: cargo build --release --features metal"
        ),
        other => bail!("unsupported device '{other}'. Valid options: cpu, cuda, metal"),
    }
}

fn parse_cli() -> Result<CliArgs> {
    let argv: Vec<String> = env::args().collect();
    if argv.len() == 1 || argv.iter().any(|arg| arg == "--help" || arg == "-h") {
        bail!("{}", usage());
    }

    let mut mode = String::from("generate");
    let mut checkpoint_path = None;
    let mut epochs: usize = 1;
    let mut steps_per_epoch: usize = 100;
    let mut batch_size: usize = 8;
    let mut seq_len: usize = 32;
    let mut max_new_tokens: usize = 32;
    let mut tokenizer_path: Option<String> = None;
    let mut context_api_url: Option<String> = env::var("AXIOM_CONTEXT_API_URL").ok();
    let mut context_api_key: Option<String> = env::var("AXIOM_CONTEXT_API_KEY").ok();
    let mut max_context_tokens: usize = env::var("AXIOM_MAX_CONTEXT_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256);
    // Loopback by default: the data plane forwards with the operator's upstream
    // key, so a non-loopback bind requires AXIOM_API_KEY (or the explicit
    // AXIOM_ALLOW_OPEN=1 escape hatch); see server::check_bind_policy.
    let mut host = env::var("AXIOM_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut port = env::var("AXIOM_PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(8080);
    let mut device = env::var("AXIOM_DEVICE").unwrap_or_else(|_| "cpu".to_string());
    let mut prompt_parts: Vec<String> = Vec::new();

    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--lsp" => {
                mode = "lsp".to_string();
            }
            "--mode" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --mode");
                }
                mode = argv[i].clone();
            }
            "--epochs" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --epochs");
                }
                epochs = argv[i]
                    .parse::<usize>()
                    .map_err(|_| candle_core::Error::Msg("invalid --epochs value".into()))?;
            }
            "--steps-per-epoch" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --steps-per-epoch");
                }
                steps_per_epoch = argv[i].parse::<usize>().map_err(|_| {
                    candle_core::Error::Msg("invalid --steps-per-epoch value".into())
                })?;
            }
            "--batch-size" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --batch-size");
                }
                batch_size = argv[i]
                    .parse::<usize>()
                    .map_err(|_| candle_core::Error::Msg("invalid --batch-size value".into()))?;
            }
            "--seq-len" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --seq-len");
                }
                seq_len = argv[i]
                    .parse::<usize>()
                    .map_err(|_| candle_core::Error::Msg("invalid --seq-len value".into()))?;
            }
            "--max-new-tokens" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --max-new-tokens");
                }
                max_new_tokens = argv[i].parse::<usize>().map_err(|_| {
                    candle_core::Error::Msg("invalid --max-new-tokens value".into())
                })?;
            }
            "--checkpoint" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --checkpoint");
                }
                checkpoint_path = Some(argv[i].clone());
            }
            "--tokenizer" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --tokenizer");
                }
                tokenizer_path = Some(argv[i].clone());
            }
            "--context-api-url" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --context-api-url");
                }
                context_api_url = Some(argv[i].clone());
            }
            "--context-api-key" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --context-api-key");
                }
                context_api_key = Some(argv[i].clone());
            }
            "--max-context-tokens" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --max-context-tokens");
                }
                max_context_tokens = argv[i].parse::<usize>().map_err(|_| {
                    candle_core::Error::Msg("invalid --max-context-tokens value".into())
                })?;
            }
            "--host" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --host");
                }
                host = argv[i].clone();
            }
            "--port" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --port");
                }
                port = argv[i]
                    .parse::<u16>()
                    .map_err(|_| candle_core::Error::Msg("invalid --port value".into()))?;
            }
            "--device" => {
                i += 1;
                if i >= argv.len() {
                    bail!("missing value for --device");
                }
                device = argv[i].clone();
            }
            value => prompt_parts.push(value.to_string()),
        }
        i += 1;
    }

    let prompt = if prompt_parts.is_empty() {
        None
    } else {
        Some(prompt_parts.join(" "))
    };

    Ok(CliArgs {
        mode,
        prompt,
        checkpoint_path,
        epochs,
        steps_per_epoch,
        batch_size,
        seq_len,
        max_new_tokens,
        tokenizer_path,
        context_api_url,
        context_api_key,
        max_context_tokens,
        host,
        port,
        device,
    })
}

pub fn run() -> Result<()> {
    // candle's autograd backward pass recurses deeply. The default ~2 MB tokio
    // worker stack overflows the moment the /v1/messages compression path runs
    // the TTT model over heavy context — which silently killed every real
    // compression (the train_semantic binary already uses a 1 GiB stack for the
    // same model for exactly this reason). Build the runtime with a large worker
    // stack so compression is safe on real inputs.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(256 * 1024 * 1024) // 256 MB per worker
        .build()
        .map_err(|e| candle_core::Error::Msg(format!("tokio runtime build failed: {e}")))?;
    runtime.block_on(run_main())
}

async fn run_main() -> Result<()> {
    match cli::parse_entry().map_err(|e| candle_core::Error::Msg(e.to_string()))? {
        ParsedCli::Command(command) => return handle_axiom_command(command).await,
        ParsedCli::HelpPrinted => return Ok(()),
        ParsedCli::Legacy => {}
    }

    let args = parse_cli()?;

    // `doctor` reports the hardware profile + recommended config and exits. It
    // needs no model or device, so handle it before device resolution. This is
    // the open-source self-diagnosis entry point: a user runs it once to see
    // exactly what Axiom will do on their machine and why.
    if args.mode == "doctor" {
        let profile = hardware::detect();
        let rec = hardware::recommend(&profile);
        print!("{}", hardware::report(&profile, &rec));
        return Ok(());
    }

    let device = device_from_str(&args.device)?;

    // Keep local defaults small enough for CPU experimentation.
    let config = AxiomConfig::runtime_small();
    let checkpoint = args.checkpoint_path.as_deref();

    match args.mode.as_str() {
        "train" => {
            let mut trainer = if checkpoint.is_none() && args.batch_size == 8 && args.seq_len == 32
            {
                AxiomTrainer::new(config, device)?
            } else {
                AxiomTrainer::with_settings(
                    config,
                    device,
                    checkpoint.unwrap_or(DEFAULT_CHECKPOINT_PATH),
                    args.batch_size,
                    args.seq_len,
                )?
            };
            trainer.run_training_epochs(args.epochs, args.steps_per_epoch)?;
        }
        "generate" => {
            let prompt = args.prompt.ok_or_else(|| {
                candle_core::Error::Msg("missing prompt for --mode generate".into())
            })?;
            let runtime = InferenceRuntimeOptions {
                tokenizer_path: args.tokenizer_path,
                context_api_url: args.context_api_url,
                context_api_key: args.context_api_key,
                max_context_tokens: args.max_context_tokens,
            };
            let pipeline = InferencePipeline::with_checkpoint_and_options(
                config,
                device,
                config::resolve_kernel_checkpoint(checkpoint, StateScope::WorkingDir)?,
                runtime,
            )?;
            let output = pipeline.generate(&prompt, args.max_new_tokens)?;
            println!("{output}");
        }
        "server" => {
            let (cfg, ckpt) = resolve_production_model(checkpoint, StateScope::WorkingDir)?;
            server::run_server(&args.host, args.port, cfg, &ckpt, device)
                .await
                .map_err(|e| candle_core::Error::Msg(format!("server startup failed: {e}")))?;
        }
        "mcp" => {
            // Native MCP server over JSON-RPC 2.0 stdio. Runs as a dedicated
            // process (separate from the HTTP proxy) so stdout stays a pure
            // protocol channel; all diagnostics go to stderr.
            let (cfg, ckpt) = resolve_production_model(checkpoint, StateScope::User)?;
            mcp_stdio::run_stdio_server(cfg, device, ckpt)
                .await
                .map_err(|e| candle_core::Error::Msg(format!("mcp server failed: {e}")))?;
        }
        "lsp" => {
            let (cfg, ckpt) = resolve_production_model(checkpoint, StateScope::WorkingDir)?;
            let runtime = InferenceRuntimeOptions {
                tokenizer_path: args.tokenizer_path,
                context_api_url: None,
                context_api_key: None,
                max_context_tokens: args.max_context_tokens,
            };
            let pipeline =
                InferencePipeline::with_checkpoint_and_options(cfg, device, ckpt, runtime)?;
            lsp::run_lsp_server(pipeline)
                .await
                .map_err(|e| candle_core::Error::Msg(format!("lsp server failed: {e}")))?;
        }
        "meta-train" => {
            // Phase 4: train projection matrices on raw repo files so
            // the online TTT updates produce well-conditioned, non-degenerate
            // hidden states that the context compressor can read out.
            let repo_root = std::env::current_dir().map_err(|e| {
                candle_core::Error::Msg(format!("could not resolve repo root: {e}"))
            })?;
            let max_files: usize = std::env::var("AXIOM_META_TRAIN_MAX_FILES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(512);
            let max_sequences: usize = std::env::var("AXIOM_META_TRAIN_MAX_SEQS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096);
            let seed: u64 = std::env::var("AXIOM_META_TRAIN_SEED")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(42);
            let lr: f64 = std::env::var("AXIOM_META_TRAIN_LR")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1e-4);
            let mut trainer = meta_train::MetaTrainer::build(
                config,
                device,
                repo_root,
                checkpoint.unwrap_or(DEFAULT_CHECKPOINT_PATH),
                args.batch_size,
                args.seq_len,
                max_files,
                max_sequences,
                seed,
            )?;
            println!(
                "[+] Meta-training dataset: {} windows from local repo files (seq_len={})",
                trainer.dataset_len(),
                args.seq_len
            );
            trainer.run(args.epochs, args.steps_per_epoch, lr)?;
        }
        other => {
            bail!(
                "unsupported mode '{other}'. Use --mode train | generate | server | mcp | lsp | meta-train | doctor"
            )
        }
    }

    Ok(())
}

/// The production [`agentic::Proposer`]: asks the LLM backend for corrected full
/// file contents toward an objective, restricted to a fixed set of editable
/// target files. Returns a multi-file [`agentic::EditSet`] which the agentic loop
/// applies atomically and keeps only if the verifier passes — the model never
/// gets to write anything that isn't independently verified.
struct LlmTaskProposer<'a> {
    backend: &'a dyn crate::backend_router::ChatBackend,
    program: &'a str,
    args: &'a [String],
    targets: Vec<PathBuf>,
}

impl agentic::Proposer for LlmTaskProposer<'_> {
    fn propose(&mut self, ctx: &agentic::ProposeContext) -> Option<agentic::EditSet> {
        let mut files_blob = String::new();
        for t in &self.targets {
            let content = std::fs::read_to_string(t).unwrap_or_default();
            files_blob.push_str(&format!("\n=== FILE: {} ===\n{}\n", t.display(), content));
        }
        let prior = if ctx.rejected_so_far > 0 {
            format!(
                "\n{} earlier attempt(s) were rejected by the verifier; do something different.\n",
                ctx.rejected_so_far
            )
        } else {
            String::new()
        };
        let prompt = format!(
            "You are an autonomous coding agent (attempt {attempt}). Objective: {objective}\n\n\
             Verify command (must pass after your edit): {prog} {args}\n\n\
             Latest verifier output:\n{fail}\n{prior}\n\
             Current contents of the files you may edit:{files}\n\n\
             Reply with the corrected FULL contents of EACH file you change, every file \
             prefaced by a line `=== FILE: <path> ===` whose path exactly matches one above, \
             followed by that file's complete new body. Include only files you actually change. \
             No explanation, no commentary, no markdown code fences.",
            attempt = ctx.attempt,
            objective = ctx.objective,
            prog = self.program,
            args = self.args.join(" "),
            fail = ctx.last_failure,
            files = files_blob,
        );
        let text = self.backend.complete(&prompt, 8192).ok()?;
        let edits = parse_multifile_response(&text, &self.targets);
        if edits.is_empty() {
            None
        } else {
            Some(edits)
        }
    }
}

/// Parse a model response into an [`agentic::EditSet`], restricted to `targets`
/// (the agent may only write files it was explicitly allowed to edit — a safety
/// boundary). Recognizes `=== FILE: <path> ===` section markers; if none are
/// present and there is exactly one target, the whole (fence-stripped) response
/// is treated as that file's new contents.
fn parse_multifile_response(text: &str, targets: &[PathBuf]) -> agentic::EditSet {
    const MARKER: &str = "=== FILE:";
    let mut set = agentic::EditSet::new();

    if !text.contains(MARKER) {
        if targets.len() == 1 {
            let body = strip_fences(text);
            if !body.trim().is_empty() {
                set = set.with(targets[0].clone(), body);
            }
        }
        return set;
    }

    let matches_target = |path_str: &str| -> Option<PathBuf> {
        // Exact full-path match wins outright.
        if let Some(t) = targets.iter().find(|t| t.display().to_string() == path_str) {
            return Some(t.clone());
        }
        // Basename fallback only when it is unambiguous (exactly one target has
        // it) — otherwise `src/config.rs` vs `tests/config.rs` could cross-apply.
        let by_name: Vec<&PathBuf> = targets
            .iter()
            .filter(|t| {
                t.file_name().map(|n| n.to_string_lossy().into_owned())
                    == Some(path_str.to_string())
            })
            .collect();
        if by_name.len() == 1 {
            Some(by_name[0].clone())
        } else {
            None
        }
    };

    let mut current: Option<(PathBuf, String)> = None;
    for line in text.lines() {
        if let Some(rest) = line.trim_start().strip_prefix(MARKER) {
            if let Some((p, body)) = current.take() {
                set = set.with(p, body.trim_end_matches('\n').to_string());
            }
            let path_str = rest.trim().trim_end_matches('=').trim();
            current = matches_target(path_str).map(|p| (p, String::new()));
        } else if let Some((_, ref mut body)) = current {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some((p, body)) = current.take() {
        set = set.with(p, body.trim_end_matches('\n').to_string());
    }
    set
}

/// Strip a single pair of surrounding ``` fences (with optional language tag)
/// from a model response; leaves unfenced text untouched.
/// `axiom skeleton <path> [--format readable|json] [--diagnostic]` — print
/// structural skeletons for source files: signatures kept, bodies elided.
/// With `--diagnostic`, function bodies keep diagnostic signal (error paths,
/// boundary conditions, suspicious patterns, complex conditionals, return
/// values) instead of being dropped entirely. Readable format delimits each
/// file with `=== path ===` headers for agent navigation; JSON emits an
/// array of {path, skeleton} objects for tooling.
fn run_skeleton(
    path: &std::path::Path,
    format: &str,
    max_doc_lines: usize,
    diagnostic: bool,
) -> Result<()> {
    let files: Vec<PathBuf> = if path.is_file() {
        vec![path.to_path_buf()]
    } else if path.is_dir() {
        prime::collect_source_files(path, usize::MAX)
    } else {
        bail!("axiom skeleton: path does not exist: {}", path.display());
    };
    if files.is_empty() {
        bail!(
            "axiom skeleton: no source files found under {}",
            path.display()
        );
    }

    let mut entries: Vec<(String, String)> = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).map_err(|e| {
            candle_core::Error::Msg(format!("axiom skeleton: {}: {e}", file.display()))
        })?;
        let body = if diagnostic {
            skeleton::skeleton_body_diagnostic(&text, max_doc_lines)
        } else {
            skeleton::skeleton_body(&text, max_doc_lines)
        };
        entries.push((file.display().to_string(), body));
    }

    match format {
        "json" => {
            // Build JSON manually via serde_json::Value to avoid derive-macro
            // scope issues; escapes all control characters correctly.
            let arr: Vec<serde_json::Value> = entries
                .iter()
                .map(|(p, s)| serde_json::json!({"path": p, "skeleton": s}))
                .collect();
            let json = serde_json::to_string_pretty(&arr)
                .map_err(|e| candle_core::Error::Msg(format!("axiom skeleton: json: {e}")))?;
            println!("{json}");
        }
        "readable" => {
            for (p, s) in &entries {
                println!("=== {p} ===");
                println!("{s}");
                println!();
            }
        }
        other => {
            bail!("axiom skeleton: unknown --format '{other}' (expected 'readable' or 'json')");
        }
    }
    Ok(())
}

fn strip_fences(text: &str) -> String {
    let trimmed = text.trim();
    if let Some(after) = trimmed.strip_prefix("```") {
        // Drop the rest of the opening fence line (possible language tag).
        let body = after.split_once('\n').map(|(_, body)| body).unwrap_or("");
        if let Some(end) = body.rfind("```") {
            return body[..end].trim_end().to_string();
        }
    }
    trimmed.to_string()
}

async fn handle_axiom_command(command: AxiomCommand) -> Result<()> {
    match command {
        AxiomCommand::ImportState => {
            let source = StatePaths::resolve_with(StateScope::WorkingDir, |_| None, None);
            crate::state_import::import(&source, &StatePaths::resolve(StateScope::User))?;
        }
        AxiomCommand::Init(args) => {
            let (paths, mut cfg, created) = config::load_or_init_user_config()
                .map_err(|e| candle_core::Error::Msg(format!("init failed: {e}")))?;
            if args.no_fetch {
                cfg.models.auto_fetch = false;
                config::write_user_config(&paths, &cfg)
                    .map_err(|e| candle_core::Error::Msg(format!("config write failed: {e}")))?;
            } else {
                match config::ensure_base_model(&paths, &cfg) {
                    Err(err) => eprintln!(
                        "[axiom] model auto-fetch skipped: {err}. You can place {} manually in {}.",
                        cfg.models.base_model_file,
                        paths.models_dir.display()
                    ),
                    Ok(_) => match paths.user_production_model(&cfg) {
                        Some(m) => println!(
                            "[axiom] production model ready: {} + {} — the proxy, MCP server, bench \
                             and run use it automatically (AXIOM_PRODUCTION_BPE=0 forces the legacy model)",
                            m.checkpoint.display(),
                            m.tokenizer.display()
                        ),
                        None => println!(
                            "[axiom] production model NOT wired: {} needs both {} and {} in {}",
                            cfg.models.base_model_file,
                            cfg.models.base_model_file,
                            cfg.models.tokenizer_file,
                            paths.models_dir.display()
                        ),
                    },
                }
            }
            println!(
                "[axiom] initialized {} at {}",
                if created {
                    "new environment"
                } else {
                    "environment"
                },
                paths.home.display()
            );
            println!("[axiom] config: {}", paths.config.display());
            println!("[axiom] logs:   {}", paths.logs_dir.display());
            // What the stdio MCP server (and `axiom run`) will use, after
            // AXIOM_MEMORY_DIR / AXIOM_TASK_DIR / AXIOM_VIBE_PATH.
            let state = StatePaths::resolve(StateScope::User);
            println!("[axiom] memory: {}", state.memory_dir.display());
            println!("[axiom] tasks:  {}", state.task_dir.display());
            println!("[axiom] vibe:   {}", state.vibe_path.display());

            // Prefer a real trained production checkpoint when AXIOM_CHECKPOINT_URL
            // is configured (same convention scripts/docker_entrypoint.sh uses) --
            // best-effort, does not affect the legacy bootstrap below either way.
            match config::ensure_production_checkpoint() {
                Ok(true) => {
                    println!("[axiom] fetched production checkpoint from AXIOM_CHECKPOINT_URL")
                }
                Ok(false) => {}
                Err(err) => eprintln!(
                    "[axiom] production checkpoint fetch skipped: {err}. Falling back to the \
                     offline bootstrap below."
                ),
            }

            // Bootstrap a real local checkpoint so the proxy never boots on
            // random weights. Offline (procedural dataset), bounded, best-effort
            // — a training error here must not fail `init`.
            if !args.no_train {
                let device = device_from_str(
                    &std::env::var("AXIOM_DEVICE").unwrap_or_else(|_| "cpu".to_string()),
                )
                .unwrap_or(Device::Cpu);
                // Next to the models, not in the working directory: init runs
                // from anywhere, and every command finds the kernel here (see
                // config::resolve_kernel_checkpoint).
                let kernel = paths.kernel_path.to_string_lossy().into_owned();
                match bootstrap::ensure_checkpoint(&kernel, device) {
                    Ok(true) => println!(
                        "[axiom] bootstrapped a local checkpoint at {kernel} \
                         (small offline model — run train_tokenizer + train_semantic for the \
                         full scaled model)"
                    ),
                    Ok(false) => println!(
                        "[axiom] checkpoint already present at {kernel} — skipping bootstrap"
                    ),
                    Err(err) => eprintln!(
                        "[axiom] checkpoint bootstrap skipped: {err}. The proxy will boot on \
                         random weights until you train one (or re-run `axiom init`)."
                    ),
                }
            }
        }
        AxiomCommand::Daemon { command } => match command {
            DaemonCommand::Start => {
                let (paths, cfg, _) = config::load_or_init_user_config()
                    .map_err(|e| candle_core::Error::Msg(format!("daemon init failed: {e}")))?;
                if let Err(err) = config::ensure_base_model(&paths, &cfg) {
                    eprintln!(
                        "[axiom] model auto-fetch skipped: {err}. Continuing with local/runtime defaults."
                    );
                }
                let status = daemon::start()
                    .map_err(|e| candle_core::Error::Msg(format!("daemon start failed: {e}")))?;
                print_daemon_status("started", &status);
            }
            DaemonCommand::Stop => {
                let status = daemon::stop()
                    .map_err(|e| candle_core::Error::Msg(format!("daemon stop failed: {e}")))?;
                print_daemon_status("stopped", &status);
            }
            DaemonCommand::Status => {
                let status = daemon::status()
                    .map_err(|e| candle_core::Error::Msg(format!("daemon status failed: {e}")))?;
                print_daemon_status("status", &status);
            }
        },
        AxiomCommand::Mount { path } => match daemon::mount(path.clone()) {
            Ok(response) => {
                println!("[axiom] mounted {}", path.display());
                println!("{response}");
            }
            Err(err) => {
                eprintln!("[axiom] {err}");
            }
        },
        AxiomCommand::Prime { path } => {
            // Build the production model exactly as the server/LSP do (BPE +
            // checkpoint when present, legacy fresh-init otherwise), then absorb
            // the target codebase into the persistent vibe memory.
            let device = device_from_str(
                &std::env::var("AXIOM_DEVICE").unwrap_or_else(|_| "cpu".to_string()),
            )?;
            // Small CPU-friendly base; resolve_production_model upgrades it to
            // the scaled BPE model when the checkpoint artifacts are present.
            let (cfg, ckpt) = resolve_production_model(None, StateScope::WorkingDir)?;
            let runtime = InferenceRuntimeOptions {
                tokenizer_path: std::env::var("AXIOM_TOKENIZER").ok(),
                context_api_url: None,
                context_api_key: None,
                max_context_tokens: 0,
            };
            let pipeline =
                InferencePipeline::with_checkpoint_and_options(cfg, device, ckpt, runtime)?;
            // Persist the vibe next to the repo by default (matches the proxy's
            // default), overridable with AXIOM_VIBE_PATH.
            let vibe_path = std::env::var("AXIOM_VIBE_PATH")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|_| std::path::PathBuf::from(vibe_memory::DEFAULT_VIBE_PATH));
            prime::run_prime(&path, &pipeline, &vibe_path)?;
        }
        AxiomCommand::Bench {
            path,
            verbose,
            strict,
            ranked,
            budget,
        } => {
            // Same model resolution as prime/server; bench only reads the
            // tokenizer for token counts, so a missing checkpoint is harmless.
            let device = device_from_str(
                &std::env::var("AXIOM_DEVICE").unwrap_or_else(|_| "cpu".to_string()),
            )?;
            let (cfg, ckpt) = resolve_production_model(None, StateScope::WorkingDir)?;
            let runtime = InferenceRuntimeOptions {
                tokenizer_path: std::env::var("AXIOM_TOKENIZER").ok(),
                context_api_url: None,
                context_api_key: None,
                max_context_tokens: 0,
            };
            let pipeline =
                InferencePipeline::with_checkpoint_and_options(cfg, device, ckpt, runtime)?;
            bench::run_bench(
                &path,
                &pipeline,
                bench::BenchOptions {
                    verbose,
                    strict,
                    ranked,
                    budget,
                },
            )?;
        }
        AxiomCommand::Skeleton {
            path,
            format,
            max_doc_lines,
            diagnostic,
        } => {
            run_skeleton(&path, &format, max_doc_lines, diagnostic)?;
        }
        AxiomCommand::Solve {
            max_rounds,
            max_restarts,
            source,
            command,
        } => {
            let (program, args) = match command.split_first() {
                Some((p, rest)) => (p.clone(), rest.to_vec()),
                None => {
                    // No command given: detect the project language and
                    // self-select a default check, so `axiom solve` can run
                    // fully hands-off — point it at a broken repo and it figures
                    // out how to verify itself, then localizes and repairs.
                    let root = std::env::current_dir()
                        .map_err(|e| candle_core::Error::Msg(format!("axiom solve: cwd: {e}")))?;
                    let lang = fault_locate::detect_language(&root).ok_or_else(|| {
                        candle_core::Error::Msg(
                            "axiom solve: no command given and no recognizable project \
                             (Cargo.toml / go.mod / pyproject.toml / package.json / …) \
                             found — pass a verify command after `--`"
                                .into(),
                        )
                    })?;
                    let (p, a) = fault_locate::default_verify(lang);
                    println!(
                        "[axiom-solve] no command given; detected {lang:?} → `{p} {}`",
                        a.join(" ")
                    );
                    (p, a)
                }
            };
            let opts = solve::SolveOptions {
                max_rounds,
                max_restarts,
                heal_memory_path: heal_memory::HealMemory::default_path(),
                anchor: None,
                source_path: source,
                patch_memory_path: patch_memory::PatchMemory::default_path(),
            };
            let device = device_from_str(
                &std::env::var("AXIOM_DEVICE").unwrap_or_else(|_| "cpu".to_string()),
            )?;
            let (cfg, ckpt) = resolve_production_model(None, StateScope::WorkingDir)?;
            let runtime = InferenceRuntimeOptions {
                tokenizer_path: std::env::var("AXIOM_TOKENIZER").ok(),
                context_api_url: None,
                context_api_key: None,
                max_context_tokens: 0,
            };
            let pipeline =
                InferencePipeline::with_checkpoint_and_options(cfg, device, ckpt, runtime)?;
            // Ctrl-C or `kill` while a candidate fix is on disk must not leave
            // the user's file holding it: restore from the journal, then exit.
            crate::source_journal::restore_on_interrupt();
            let report = std::thread::Builder::new()
                .stack_size(256 * 1024 * 1024)
                .spawn(move || solve::solve(&pipeline, &program, &args, &opts))
                .map_err(|e| candle_core::Error::Msg(format!("solve thread failed: {e}")))?
                .join()
                .map_err(|_| candle_core::Error::Msg("solve thread panicked".into()))??;
            println!(
                "[axiom-solve] result: {} after {} round(s); {} env-heal(s); source_patched={}; {} diagnostic(s); {} token(s) absorbed",
                if report.solved { "SOLVED" } else { "UNSOLVED" },
                report.rounds,
                report.env_heals.len(),
                report.source_patched,
                report.diagnostics.len(),
                report.tokens_absorbed
            );
            for d in &report.diagnostics {
                println!("[axiom-solve]   diagnostic: {d}");
            }
            if !report.solved {
                std::process::exit(report.final_exit.unwrap_or(1));
            }
        }
        AxiomCommand::Task {
            goal,
            files,
            max_attempts,
            command,
        } => {
            let (program, args) = command.split_first().ok_or_else(|| {
                candle_core::Error::Msg("axiom task needs a verify command".into())
            })?;
            let program = program.clone();
            let args = args.to_vec();

            // Already satisfied? For pure repair (no goal) a green verifier means
            // there is nothing to do; for an explicit goal we always let the
            // agent attempt it (the goal may be unobservable to the verifier yet).
            if goal.trim().is_empty() && solve::run_verify(&program, &args, None) {
                println!("[axiom-task] verify already passes — nothing to do");
                return Ok(());
            }

            let backend = match crate::backend_live::repair_backend_from_env() {
                Ok(Some(backend)) => backend,
                Ok(None) => {
                    return Err(candle_core::Error::Msg(
                        "axiom task needs an LLM backend — set AXIOM_BACKEND=claude with \
                         ANTHROPIC_API_KEY, or (experimental build) AXIOM_BACKEND=cli to drive \
                         a logged-in `claude` CLI; see docs/BACKENDS.md. For deterministic \
                         repair without a model, use `axiom solve`."
                            .into(),
                    ))
                }
                Err(e) => {
                    return Err(candle_core::Error::Msg(format!(
                        "axiom task: LLM backend configuration rejected: {e}"
                    )))
                }
            };

            // Decide which files the agent may edit: caller-named, else localized
            // from the verifier's own failure output. EITHER way every target
            // must canonically resolve under the project root — a --file outside
            // the tree (absolute or `..`) is rejected, matching the safety bound
            // already enforced on auto-localized candidates.
            let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let targets: Vec<PathBuf> = if !files.is_empty() {
                let mut validated = Vec::with_capacity(files.len());
                for f in &files {
                    match fault_locate::contained_path(f, &root) {
                        Some(p) => validated.push(p),
                        None => {
                            return Err(candle_core::Error::Msg(format!(
                                "axiom task: --file {} is outside the project root — refusing \
                                 to edit files outside the tree",
                                f.display()
                            )));
                        }
                    }
                }
                validated
            } else {
                let (_ok, trace) = solve::run_verify_capture(&program, &args, None);
                let cands = fault_locate::candidate_sources(&trace, &root);
                if cands.is_empty() {
                    return Err(candle_core::Error::Msg(
                        "axiom task: could not localize any file to edit from the verifier \
                         output — pass one or more --file <path>"
                            .into(),
                    ));
                }
                cands
            };
            println!(
                "[axiom-task] goal={:?}; editable files: {}",
                if goal.is_empty() { "(repair)" } else { &goal },
                targets
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );

            let objective = if goal.trim().is_empty() {
                format!("make `{program} {}` pass", args.join(" "))
            } else {
                goal.clone()
            };
            let mut proposer = LlmTaskProposer {
                backend: backend.as_ref(),
                program: &program,
                args: &args,
                targets: targets.clone(),
            };
            let mut memory = agentic::AttemptMemory::new();
            let p = program.clone();
            let a = args.clone();
            let verify = move || solve::run_verify(&p, &a, None);
            let p2 = program.clone();
            let a2 = args.clone();
            let capture = move || solve::run_verify_capture(&p2, &a2, None).1;
            let outcome = agentic::agentic_loop(
                &objective,
                max_attempts,
                &mut memory,
                &mut proposer,
                verify,
                capture,
            );
            println!(
                "[axiom-task] result: {} after {} attempt(s); {} rejected candidate(s)",
                if outcome.solved { "SOLVED" } else { "UNSOLVED" },
                outcome.attempts,
                outcome.rejected
            );
            if !outcome.solved {
                std::process::exit(1);
            }
        }
        AxiomCommand::EvalAgentic { require_all } => {
            let device = device_from_str(
                &std::env::var("AXIOM_DEVICE").unwrap_or_else(|_| "cpu".to_string()),
            )?;
            let (cfg, ckpt) = resolve_production_model(None, StateScope::WorkingDir)?;
            let runtime = InferenceRuntimeOptions {
                tokenizer_path: std::env::var("AXIOM_TOKENIZER").ok(),
                context_api_url: None,
                context_api_key: None,
                max_context_tokens: 0,
            };
            let pipeline =
                InferencePipeline::with_checkpoint_and_options(cfg, device, ckpt, runtime)?;
            let report = std::thread::Builder::new()
                .stack_size(256 * 1024 * 1024)
                .spawn(move || agentic_eval::run_eval(&pipeline, &agentic_eval::builtin_cases()))
                .map_err(|e| candle_core::Error::Msg(format!("eval thread failed: {e}")))?
                .join()
                .map_err(|_| candle_core::Error::Msg("eval thread panicked".into()))?;
            println!(
                "[axiom-eval-agentic] autonomous repair capability:\n{}",
                report.summary()
            );
            let require_all = require_all
                || std::env::var("AXIOM_EVAL_REQUIRE_ALL")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
            if require_all && report.skipped() > 0 {
                eprintln!(
                    "[axiom-eval-agentic] {} fixture(s) skipped for a missing toolchain and --require-all is set",
                    report.skipped()
                );
                std::process::exit(1);
            }
            if report.solved() != report.total() {
                std::process::exit(1);
            }
        }
        AxiomCommand::VerifySuggest {
            files,
            diff,
            explain,
            root,
        } => {
            // Lightweight: pure heuristics, no model needed.
            let root = match root {
                Some(r) => r,
                None => std::env::current_dir()
                    .map_err(|e| candle_core::Error::Msg(format!("verify-suggest: cwd: {e}")))?,
            };
            let diff_text = match diff.as_deref() {
                None => None,
                Some(p) if p.as_os_str() == "-" => {
                    use std::io::Read;
                    let mut buf = String::new();
                    std::io::stdin().read_to_string(&mut buf).map_err(|e| {
                        candle_core::Error::Msg(format!("verify-suggest: stdin: {e}"))
                    })?;
                    Some(buf)
                }
                Some(p) => Some(std::fs::read_to_string(p).map_err(|e| {
                    candle_core::Error::Msg(format!("verify-suggest: read {}: {e}", p.display()))
                })?),
            };
            let suggestions = verify_suggest::suggest_verifiers(&verify_suggest::SuggestInput {
                files: files.clone(),
                diff_text,
                root,
            });
            if explain {
                print!("{}", verify_suggest::explain(&suggestions));
            } else {
                let json = serde_json::to_string_pretty(&suggestions).map_err(|e| {
                    candle_core::Error::Msg(format!("verify-suggest: serialize: {e}"))
                })?;
                println!("{json}");
            }
            if suggestions.suggested_verifiers.is_empty() {
                std::process::exit(2);
            }
        }
        AxiomCommand::Run {
            max_restarts,
            dry_run,
            command,
        } => {
            let (program, args) = command
                .split_first()
                .ok_or_else(|| candle_core::Error::Msg("axiom run needs a command".into()))?;
            let program = program.clone();
            let args = args.to_vec();
            // `axiom run` is started from any project, like the stdio MCP
            // server, and what it remembers is read back through that server's
            // axiom_recall — so it uses the same per-user state (~/.axiom).
            let state = StatePaths::resolve(StateScope::User);
            // Opt-in persistence: AXIOM_RUN_VIBE=1 folds the run's failure
            // history into the master vibe (AXIOM_VIBE_PATH or ~/.axiom).
            let vibe_path = (std::env::var("AXIOM_RUN_VIBE").as_deref() == Ok("1"))
                .then(|| state.vibe_path.clone());
            // Learned immunity is on by default (~/.axiom/heal_memory.json);
            // AXIOM_HEAL_MEMORY overrides the path, "0"/"off" disables it.
            let heal_memory_path = heal_memory::HealMemory::default_path();
            // Opt-in: AXIOM_RUN_REMEMBER=1 writes novel healed failures into the
            // recall memory store (AXIOM_MEMORY_DIR or ~/.axiom/memory), so
            // axiom_recall can surface them into Claude's context later.
            let remember_into = (std::env::var("AXIOM_RUN_REMEMBER").as_deref() == Ok("1"))
                .then(|| state.memory_dir.clone());
            let opts = self_heal::SupervisorOptions {
                max_restarts,
                vibe_path,
                heal_memory_path,
                remember_into,
                anchor: None,  // default: the current working directory
                timeout: None, // a supervised program may be a server
            };

            // Anticipatory pre-flight: predict from learned immunity, no model
            // or execution needed. `--dry-run` reports the prediction and stops.
            if dry_run {
                let p = self_heal::predict_failure(&program, &args, &opts);
                println!(
                    "[axiom-run] dry-run prediction: {} — {}",
                    if p.likely {
                        "LIKELY TO FAIL"
                    } else {
                        "no failure predicted"
                    },
                    p.rationale
                );
                for d in &p.missing_prerequisites {
                    println!("[axiom-run]   missing prerequisite: {}", d.display());
                }
                return Ok(());
            }

            let device = device_from_str(
                &std::env::var("AXIOM_DEVICE").unwrap_or_else(|_| "cpu".to_string()),
            )?;
            let (cfg, ckpt) = resolve_production_model(None, StateScope::User)?;
            let runtime = InferenceRuntimeOptions {
                tokenizer_path: std::env::var("AXIOM_TOKENIZER").ok(),
                context_api_url: None,
                context_api_key: None,
                max_context_tokens: 0,
            };
            // TTT adaptation recurses through candle's backward graph; give it a
            // large stack like every other adapt path in the engine.
            let pipeline =
                InferencePipeline::with_checkpoint_and_options(cfg, device, ckpt, runtime)?;
            let report = std::thread::Builder::new()
                .stack_size(256 * 1024 * 1024)
                .spawn(move || self_heal::run_supervised(&pipeline, &program, &args, &opts))
                .map_err(|e| candle_core::Error::Msg(format!("supervisor thread failed: {e}")))?
                .join()
                .map_err(|_| candle_core::Error::Msg("supervisor thread panicked".into()))??;
            println!(
                "[axiom-run] result: {} after {} attempt(s); {} heal(s); {} failure token(s) absorbed",
                if report.success { "SUCCESS" } else { "FAILED" },
                report.attempts,
                report.heals.len(),
                report.tokens_absorbed
            );
            if !report.success {
                std::process::exit(report.exit_code.unwrap_or(1));
            }
        }
        AxiomCommand::Immunity { query, prune } => match heal_memory::HealMemory::default_path() {
            Some(path) => {
                let mut memory = heal_memory::HealMemory::load(&path);
                if prune {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let forgotten = memory.prune_stale(now);
                    memory
                        .save()
                        .map_err(|e| candle_core::Error::Msg(format!("save failed: {e}")))?;
                    println!("[axiom] pruned {forgotten} faded heal record(s).\n");
                }
                println!("{}", memory.report_text(query.as_deref()));
                println!("\n[axiom] heal memory: {}", path.display());
            }
            None => println!("[axiom] heal memory disabled (AXIOM_HEAL_MEMORY=0)."),
        },
        #[cfg(feature = "experimental")]
        AxiomCommand::Chimera { command } => {
            let read = |p: &std::path::Path| -> candle_core::Result<String> {
                std::fs::read_to_string(p)
                    .map_err(|e| candle_core::Error::Msg(format!("read {}: {e}", p.display())))
            };
            let fleet_key = std::env::var("AXIOM_FLEET_KEY").ok();
            let key = fleet_key.as_deref().map(|s| s.as_bytes());
            match command {
                ChimeraCommand::Check { file } => {
                    let src = read(&file)?;
                    match chimera::check(&src) {
                        Ok(()) => println!("[chimera] {} OK", file.display()),
                        Err(e) => {
                            return Err(candle_core::Error::Msg(format!(
                                "[chimera] check failed: {e}"
                            )));
                        }
                    }
                }
                ChimeraCommand::Run { file } => {
                    let src = read(&file)?;
                    let res = chimera::run_source(&src, None).map_err(|e| {
                        candle_core::Error::Msg(format!("[chimera] run failed: {e}"))
                    })?;
                    for line in &res.emitted {
                        println!("{line}");
                    }
                    for v in &res.guard_violations {
                        eprintln!("[chimera] guard violation: {v}");
                    }
                }
                ChimeraCommand::Prove { file, out } => {
                    let src = read(&file)?;
                    let res = chimera::run_source(&src, None).map_err(|e| {
                        candle_core::Error::Msg(format!("[chimera] run failed: {e}"))
                    })?;
                    let cert = chimera::certify(&res, key);
                    let json = serde_json::to_string_pretty(&cert)
                        .map_err(|e| candle_core::Error::Msg(format!("serialize cert: {e}")))?;
                    match out {
                        Some(p) => {
                            std::fs::write(&p, &json)
                                .map_err(|e| candle_core::Error::Msg(format!("write cert: {e}")))?;
                            println!("[chimera] certificate written to {}", p.display());
                        }
                        None => println!("{json}"),
                    }
                }
                ChimeraCommand::Verify { cert } => {
                    let json = read(&cert)?;
                    let export: provenance::SignedExport = serde_json::from_str(&json)
                        .map_err(|e| candle_core::Error::Msg(format!("parse cert: {e}")))?;
                    match chimera::verify_certificate(&export, key) {
                        Ok(_) => println!("[chimera] certificate VALID: {}", cert.display()),
                        Err(e) => {
                            return Err(candle_core::Error::Msg(format!(
                                "[chimera] certificate INVALID: {e}"
                            )));
                        }
                    }
                }
            }
        }
        AxiomCommand::Tui => {
            tui::run().map_err(|e| candle_core::Error::Msg(format!("tui failed: {e}")))?;
        }
        AxiomCommand::Swarm { command } => match command {
            SwarmCommand::Connect { ip } => {
                let peer = cli::normalize_peer(&ip);
                let (paths, _cfg, inserted) = config::add_swarm_peer(&peer)
                    .map_err(|e| candle_core::Error::Msg(format!("swarm connect failed: {e}")))?;
                println!(
                    "[axiom] DWE peer {} {peer}",
                    if inserted {
                        "added"
                    } else {
                        "already configured"
                    }
                );
                println!("[axiom] config: {}", paths.config.display());
                println!("[axiom] restart the daemon to apply updated peer routing.");
            }
            SwarmCommand::Immunity { peer } => {
                // Resolve the same local memory the supervisor learns into.
                let local = heal_memory::HealMemory::default_path();
                let Some(local) = local else {
                    return Err(candle_core::Error::Msg(
                        "heal memory disabled (AXIOM_HEAL_MEMORY=0) — nothing to merge into".into(),
                    ));
                };
                let base = if peer.starts_with("http://") || peer.starts_with("https://") {
                    peer.clone()
                } else {
                    format!("http://{peer}")
                };
                let url = format!("{}/v1/immunity", base.trim_end_matches('/'));
                let fetched = reqwest::blocking::get(&url)
                    .and_then(|r| r.error_for_status())
                    .and_then(|r| r.text())
                    .map_err(|e| candle_core::Error::Msg(format!("peer fetch failed: {e}")))?;
                // Verify the peer's tamper-evident provenance before trusting it
                // (full SHA-256 always; HMAC when AXIOM_FLEET_KEY is set).
                let fleet_key = std::env::var("AXIOM_FLEET_KEY")
                    .ok()
                    .filter(|k| !k.is_empty())
                    .map(|k| k.into_bytes());
                let peer_json = match serde_json::from_str::<provenance::SignedExport>(&fetched) {
                    Ok(export) => provenance::verify_export(&export, fleet_key.as_deref())
                        .map(str::to_string)
                        .map_err(|e| {
                            candle_core::Error::Msg(format!("peer provenance rejected: {e}"))
                        })?,
                    Err(_) if fleet_key.is_some() => {
                        return Err(candle_core::Error::Msg(
                            "AXIOM_FLEET_KEY set but peer returned an unsigned payload".into(),
                        ));
                    }
                    Err(_) => fetched, // back-compat: unsigned peer
                };
                // An export counts once: pulling a peer that has not changed
                // since the last pull must not compound its evidence.
                let report = crate::export_ledger::ExportLedger::with(&local, |handed_out| {
                    let mut memory = heal_memory::HealMemory::load(&local);
                    let report = memory
                        .merge_json_once(&peer_json, handed_out)
                        .map_err(candle_core::Error::Msg)?;
                    if !report.already_merged {
                        // One write: the memory carries the record that it
                        // merged this export.
                        memory.save().map_err(|e| {
                            candle_core::Error::Msg(format!("memory save failed: {e}"))
                        })?;
                    }
                    Ok::<_, candle_core::Error>(report)
                })?;
                if report.already_merged {
                    println!(
                        "[axiom] swarm immunity from {url}: this export was merged before; nothing changed"
                    );
                } else {
                    println!(
                        "[axiom] swarm immunity merged from {url}: +{} new program(s), {} merged, +{} dir(s), {} conflict(s), {} byzantine-rejected",
                        report.programs_added,
                        report.programs_merged,
                        report.dirs_added,
                        report.belief_conflicts,
                        report.byzantine_rejected
                    );
                }
                println!("[axiom] local memory: {}", local.display());
            }
        },
        AxiomCommand::Fleet { command } => match command {
            cli::FleetCommand::Status { offline, base_url } => {
                if offline {
                    print_offline_fleet_status();
                } else {
                    let base_url = base_url
                        .or_else(|| std::env::var("AXIOM_BASE_URL").ok())
                        .unwrap_or_else(|| "http://127.0.0.1:3000".to_string());
                    print_live_fleet_status(&base_url)?;
                }
            }
            cli::FleetCommand::Join { peer } => {
                println!(
                    "# Add this node to the fleet by exporting (fleet key MUST match all peers):"
                );
                println!("export AXIOM_FLEET_KEY=<shared-secret>");
                println!("export AXIOM_DWE_PEERS={peer}");
                println!("export AXIOM_DWE_LISTEN=0.0.0.0:<this-node-port>");
            }
        },
    }
    Ok(())
}

fn print_offline_fleet_status() {
    let key_set = std::env::var("AXIOM_FLEET_KEY")
        .map(|k| !k.trim().is_empty())
        .unwrap_or(false);
    let prev_key_set = std::env::var("AXIOM_FLEET_KEY_PREV")
        .map(|k| !k.trim().is_empty())
        .unwrap_or(false);
    let peers = std::env::var("AXIOM_DWE_PEERS").unwrap_or_default();
    let listen = std::env::var("AXIOM_DWE_LISTEN").unwrap_or_default();
    println!(
        "fleet key configured : {}",
        if key_set {
            "yes"
        } else {
            "NO (required to listen)"
        }
    );
    println!(
        "previous key window  : {}",
        if prev_key_set { "yes" } else { "no" }
    );
    println!(
        "dwe listen address   : {}",
        if listen.trim().is_empty() {
            "(off)"
        } else {
            listen.trim()
        }
    );
    println!(
        "dwe peers            : {}",
        if peers.trim().is_empty() {
            "(none)"
        } else {
            peers.trim()
        }
    );
}

fn print_live_fleet_status(base_url: &str) -> Result<()> {
    let base = base_url.trim_end_matches('/');
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .map_err(|e| candle_core::Error::Msg(format!("fleet status client failed: {e}")))?;
    client
        .get(format!("{base}/metrics"))
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| {
            candle_core::Error::Msg(format!(
                "live fleet status requires reachable {base}/metrics ({e}); use --offline for env-only status"
            ))
        })?;
    let status: serde_json::Value = client
        .get(format!("{base}/v1/fleet/status"))
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| {
            candle_core::Error::Msg(format!(
                "live fleet status failed at {base}/v1/fleet/status ({e}); use --offline for env-only status"
            ))
        })?
        .json()
        .map_err(|e| candle_core::Error::Msg(format!("fleet status JSON decode failed: {e}")))?;

    println!("fleet server         : {base}");
    println!(
        "fleet key configured : {}",
        if status["key_configured"].as_bool().unwrap_or(false) {
            "yes"
        } else {
            "NO (required to listen)"
        }
    );
    println!(
        "previous key window  : {}",
        if status["previous_key_configured"].as_bool().unwrap_or(false) {
            "yes"
        } else {
            "no"
        }
    );
    println!(
        "dwe listen address   : {}",
        status["listen"].as_str().unwrap_or("(off)")
    );
    let peers = status["peers"]
        .as_array()
        .map(|values| {
            values
                .iter()
                .filter_map(|value| value.as_str())
                .collect::<Vec<_>>()
                .join(",")
        })
        .filter(|peers| !peers.is_empty())
        .unwrap_or_else(|| "(none)".to_string());
    println!("dwe peers            : {peers}");
    let dwe = &status["dwe"];
    println!(
        "dwe sent/recv/apply/reject : {}/{}/{}/{}",
        dwe["sent_fragments"].as_u64().unwrap_or(0),
        dwe["received_fragments"].as_u64().unwrap_or(0),
        dwe["applied_fragments"].as_u64().unwrap_or(0),
        dwe["rejected_fragments"].as_u64().unwrap_or(0)
    );
    if let Some(error) = dwe["last_error"].as_str() {
        println!("dwe last error       : {error}");
    }
    Ok(())
}

fn print_daemon_status(label: &str, status: &daemon::DaemonStatus) {
    println!(
        "[axiom] daemon {label}: {}",
        if status.running { "running" } else { "stopped" }
    );
    if let Some(pid) = status.pid {
        println!("[axiom] pid: {}", pid);
    }
    println!("[axiom] endpoint: {}", status.endpoint);
    println!("[axiom] pid file: {}", status.pid_file.display());
    println!("[axiom] log: {}", status.log_path.display());
}

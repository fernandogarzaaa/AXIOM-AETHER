# AXIOM-AETHER

[![CI](https://github.com/fernandogarzaaa/AXIOM-AETHER/actions/workflows/ci.yml/badge.svg)](https://github.com/fernandogarzaaa/AXIOM-AETHER/actions/workflows/ci.yml)
[![Release Binaries](https://github.com/fernandogarzaaa/AXIOM-AETHER/actions/workflows/release.yml/badge.svg)](https://github.com/fernandogarzaaa/AXIOM-AETHER/actions/workflows/release.yml)
[![Docker](https://github.com/fernandogarzaaa/AXIOM-AETHER/actions/workflows/docker.yml/badge.svg)](https://github.com/fernandogarzaaa/AXIOM-AETHER/actions/workflows/docker.yml)

Axiom is a local-first Rust research runtime for online Test-Time Training (TTT),
context compression, grounding checks, and self-healing execution loops.

The core idea is simple: Axiom keeps per-session fast weights, called
`W_tilde`, and updates them while processing context. Those updates are used by
the local runtime to compress large inputs, measure drift, preserve session
state, and feed bounded automation loops.

This README has been rewritten from a line-by-line audit of the previous page,
the Rust source, the workflow files, the release assets, and the current docs.
It separates shipped surfaces from experimental research and avoids AGI, SGI, or
general answer-quality claims that are not proven by the repository.

## What Is Implemented

| Surface | What it does | Main code |
|---|---|---|
| Online TTT engine | Updates per-session fast weights during inference and adaptation. | `axiom_engine_rs/src/ttt_block.rs`, `model.rs`, `inference.rs` |
| Context compression proxy | Accepts Anthropic Messages and OpenAI Chat Completions style traffic, absorbs heavy context locally, and forwards a smaller readable payload. | `server/routes_messages.rs`, `server/routes_chat.rs`, `context_compressor.rs`, `skeleton.rs`, `anthropic_forwarder.rs`, `openai_forwarder.rs` |
| Responses input compression | **On by default.** Replaces old, text-only assistant turns in the safe prefix of `/v1/responses` transcripts with a dense recall fingerprint — each contiguous run collapses in place, so every user/tool/structural item keeps its position. Disable with `AXIOM_RESPONSES_COMPRESS=0`. | `responses_compressor.rs`, `server/routes_responses.rs` |
| Session recording & receipts | Opt-in scrubbed per-session request/response JSONL (`AXIOM_SESSION_RECORD=1`, `~/.axiom/sessions/`), plus always-on token-savings receipts: `axiom_savings_*` counters on `/metrics` and a one-line receipt when a session drops. | `session_recorder.rs`, `server/routes_responses.rs`, `server/routes_hypervisor.rs` |
| MCP server | Exposes Axiom as 17 stdio/HTTP JSON-RPC tools (20 with `--features experimental`, which adds the untrained predictive-reasoning tools): compression, drift, expansion, memory, grounding, epistemic validation, immunity, status, a multi-agent task board, ChatGPT connector `search`/`fetch`. | `mcp_stdio.rs`, `predictive_tools.rs` |
| Self-healing runner | Runs a command, detects supported environment failures, applies bounded heals, and records learned immunity. | `self_heal.rs`, `heal_memory.rs`, `entrypoint.rs` |
| Autonomous solve loop | Uses the runner plus source repair attempts to drive a verifier command toward green: localize the blamed file (demoting test files and hopping through their imports to the module under test), enumerate a bounded, ranked set of single-edit mutations (comparison, off-by-one, boolean, logic, arithmetic, swapped args, missing `return`, shell `test` operators, misspelled import paths) focused on the blamed lines, and keep only what the real verifier accepts — never editing an assertion line. The original of every file it writes to is journaled to disk first and restored on failure, on Ctrl-C, and after a kill. | `solve.rs`, `mutation_repair.rs`, `fault_locate.rs`, `source_journal.rs`, `compile_verify.rs` |
| Grounding verification | Checks whether response claims are supported by supplied evidence and can expand dropped symbols when a session digest is available. | `hallucination.rs`, `/v1/verify` in `server/routes_verify.rs` |
| Provenance & belief | Signed immunity export/merge verification and `BetaBelief` conflict-aware peer confidence; DARE/TIES checkpoint + peer weight merge. | `belief.rs`, `provenance.rs`, `weight_merge.rs`, `patch_memory.rs` |
| Calibrated trust gate | `/v1/verify` ships a data-calibrated conformal threshold (calibrated on `bench/trust/claims.jsonl` at δ=0.10 for ≥90% coverage of genuinely supported claims), plus a neural contradiction-catch-rate benchmark. A `calibrate` request mode retunes it for your own labeled data. | `hallucination.rs`, `bench/trust/`, `server/routes_verify.rs` |
| Search ingestion node | Scrapes web pages, ingests text through local TTT, and emits an Axiom fingerprint for downstream use. | `src/bin/search_node.rs`, `search_scrape.rs`, `search_ingest.rs` |
| CVM cost stack | Reduces real dollar cost of proxied `/v1/messages` traffic: cache-safety hardening (never rewrites bytes at/before a client `cache_control` breakpoint), a content-addressed L2 store with recoverable stubs, and digest admission control for heavy tool results. **On by default** (`AXIOM_CVM_DIGEST=skeleton`); dollar-true cost telemetry via `/metrics` and `GET /v1/awareness/:id`. See [CVM Cost Stack](#cvm-cost-stack) below. | `cache_safety.rs`, `cvm_store.rs`, `digest.rs`, `cost_ledger.rs`, `server/routes_messages.rs` |

For a compact index of surfaces, see [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md).
The three numbers the project stands behind are in [Proof Loop](#proof-loop);
surfaces that are wired but unproven are in [Experimental](#experimental).
For research upgrades and what is still planned, see [`docs/UPGRADES.md`](docs/UPGRADES.md).

### AxiomBench

`cargo run --release --features tools --bin axiombench` measures Axiom on four
axes — **cognition** (skeleton symbol round-trip fidelity), **trust** (calibrated
grounding-gate coverage), **fleet** (cross-node immunity transfer + fragment
auth), and **cost** (corpus token reduction, `--live`). The three deterministic
pillars run in CI on every push; the current headline numbers live in
[`RESULTS.md`](RESULTS.md).

## Verification Status

The default CI workflow builds and tests the Rust workspace on Ubuntu:

```text
cargo build --release --locked
cargo test --release --locked
./scripts/demo_end_to_end.sh
```

The demo script runs the major local surfaces together on CPU: hardware doctor,
compression benchmark, self-healing runtime, learned immunity, solve loop, and
grounding verification.

Release CI also builds archives for Linux x86-64, Windows x86-64, and macOS
arm64, then publishes checkpoint assets. The Docker workflow publishes a
multi-architecture GHCR image for `linux/amd64` and `linux/arm64`.

Local verification requires a working Rust toolchain. If `RUSTUP_HOME` or
`CARGO_HOME` points to a missing drive, fix that before running local `cargo`
commands.

## Proof Loop

Every release republishes three headline numbers, each with the command that
reproduces it. Definitions, caveats, and the release ritual:
[`docs/PROOF-LOOP.md`](docs/PROOF-LOOP.md). Between releases,
[`.github/workflows/proof-loop.yml`](.github/workflows/proof-loop.yml)
regenerates them on every push and fails if the repair gate regresses.

| Metric | Value | Config | Measured |
|---|---|---|---|
| **Autonomous repair** — `axiom eval-agentic` | 32/32 = 100% | 12 localization + 2 multi-file + 18 real-interpreter fixtures (python3, node, sh, go, rustc, gcc, ruby), CPU, no LLM, ~15 s | 2026-11-13 |
| **Autonomous repair, held-out, harder seeder** — `scripts/bench_repair.sh` | 26/40 = 65% on seed 7 regenerated with the current seeder, which since #294 also plants `deref`, `cast` and `ret` faults; 0.7.0 scores 28/40 on the same corpus, and the two it loses are faults inside a multi-line assertion, which 0.8.0 no longer edits (#286); 0 rollback violations | `scripts/seed_faults.py --seed 7 --balance` on `axiom_mesh_core`, no LLM ([0.8.0](bench/results/repair-heldout-seed7-v0.8.0-2026-11-13.md), [0.7.0 baseline](bench/results/repair-heldout-seed7-v0.7.0-baseline-2026-11-13.md)) | 2026-11-13 |
| **Autonomous repair, held-out** — `scripts/bench_repair.sh` | 38/40 = 95% on a fresh seed (15/17 on faults outside the tuning set; 0.6.0: 20/40, 6/17); 39/40 on the tuning seed; 32/40 and 33/40 verified correct against a strengthened suite (0.6.0: 16/40); 0 rollback violations | random single-token faults seeded into `axiom_mesh_core`, which the engine was never shown; no LLM ([write-up](bench/results/SEEDED-HELDOUT-v2-2026-11-06.md)) | 2026-11-06 |
| **Autonomous repair, developer bugs** — QuixBugs via `scripts/bench_repair.sh` | 9/40 = 22.5% held out, all 9 verified correct against the reference fixes (14/40 in-sample after three operator families chosen from its failures); 0 rollback violations, 0 test edits | 40 Python programs with one human-written bug each (QuixBugs @ 4257f44); no operator tuned on them; no LLM ([write-up](bench/results/QUIXBUGS-2026-11-07.md)) | 2026-11-07 |
| **Compression** — `axiom bench axiom_engine_rs/src` | 87.6% savings, 3608/3608 = 100% round-trip | `AXIOM_PRODUCTION_BPE=1` | 2026-11-13 |
| **Compression** — same, legacy tokenizer | 85.7% savings, 3608/3608 = 100% round-trip | `AXIOM_PRODUCTION_BPE=0` | 2026-11-13 |
| **Cost, real traffic** — `/metrics` delta | 65.1% / 41.4% quota savings | two live Claude Code sessions | 2026-07-17 |
| **Trust gate** — `axiombench` | 100% supported coverage; contradiction catch-rate 10% → 100% (τ=0.75) | 240 calibration claims | 2026-11-13 |

Each figure's caveat travels with it in [What is measured vs
simulated](#cvm-cost-stack) below and in [`RESULTS.md`](RESULTS.md) — don't
quote one without its caveat. The autonomous-repair line is a capability gate,
not yet a rate; the plan to make it one is in
[`docs/BENCH-REPAIR.md`](docs/BENCH-REPAIR.md). Since 2026-11-05 the gate
includes eighteen fixtures where the verifier is the real toolchain running a
real test against a genuinely buggy module and the test file is pinned (a fix
that edits the test scores as a failure) — still a gate on authored bugs, not
a rate on bugs nobody designed for.

## Honest Scope

Axiom is not presented here as AGI, SGI, or a universal factuality engine.

Current grounding checks are evidence-relative: they test whether claims are
supported by the context you provide. They do not prove external truth. The
search node ingests live web text, but it is a local ingestion primitive, not a
replacement for source review. Compression benchmarks report token savings and
round-trip behavior; answer-quality gains require separate upstream evaluation.

## CVM Cost Stack

Context Virtual Memory (CVM) is the proxy's cost-reduction design: treat the
provider's own prompt cache as L1 and Axiom's local content-addressed store as
L2, and never pay to rewrite bytes the client has already cached. Full design
notes and the construction blueprint live at
[`docs/superpowers/plans/2026-07-10-cvm-cost-stack.md`](docs/superpowers/plans/2026-07-10-cvm-cost-stack.md).

| Flag | Default | What it does |
|---|---|---|
| `AXIOM_CACHE_SAFE` | **1** | Never mutates message content at or before a client `cache_control` breakpoint. |
| `AXIOM_CVM_DIGEST` | **`skeleton`** | Replaces heavy `tool_result` blocks in the newest turn with a code-aware digest + a recoverable stub (`axiom_expand`/`POST /v1/expand` returns the original verbatim). Set `off` to disable, `haiku` to summarize with a real Claude Haiku call (bills your account). |
| `AXIOM_CVM_DIGEST_THRESHOLD_TOKENS` | **4000** | Minimum token estimate before a `tool_result` block is digested. Code and prose are counted in whitespace tokens; text that parses as JSON (MCP tool output, API responses) is counted as `max(whitespace, chars/4)`, because minified JSON has 5–10× fewer whitespace tokens than model tokens and used to pass under the threshold verbatim. JSON gets a structure-preserving digest (count, keys, value histogram, sample) rather than a prose excerpt. |
| `AXIOM_CVM_MAX_INDEX_BYTES` / `AXIOM_CVM_MAX_TOTAL_BYTES` | **256 MiB** / **2 GiB** | Cross-session bounds on the L2 page store: in-memory index budget (least-recently-used sessions drop from memory, reload from disk) and total on-disk size (least-recently-used session files are deleted, logged). Each session is additionally capped at 64 MiB. |
| `AXIOM_PREFIX_DEDUP` | **0** | Lossless dedup of byte-identical repeated blocks in the system prefix. Off by default: measured 0% real gain on this machine's actual rule files (see below) — shipped but not proven valuable yet. |
| `AXIOM_KEEPALIVE` | **0** | Actuarial cache-refresh pings to survive the 5-minute cache TTL between turns. Off by default forever unless you opt in — it replays your own API credentials on a timer; read `axiom_engine_rs/src/keepalive.rs` before enabling. |

**What is measured vs simulated.** The construction blueprint was derived from a
4,000-session Monte-Carlo simulation projecting ≥70% cost reduction vs an
uncached baseline. That number is a *simulation*, not a measurement. The only
*real* measurements so far:

- **S5 behavior eval** (`bench/cvm/RESULTS-2026-07-11.md`, 12 tasks, live
  `claude -p --model claude-haiku-4-5` traffic): 12/12 → 11/12 correctness,
  0% fault rate, cost \$0.931330 → \$0.874596 (~6% reduction). This is a small
  correctness/safety gate, not a measurement of the full cost model — it ran
  short single-fact lookups, not real Claude Code session traffic.
- **S4 prefix-diet**, measured against this machine's actual `~/.claude` rule
  files (30 distinct files, no natural duplication): 0% gain. The mechanism
  itself is verified correct (32% reduction in a constructed
  duplicate-injection scenario), but real yield depends on whether a given
  setup actually duplicates content, which this machine's did not.

The real, whole-system number (`1 − axiom_cost_usd_total / axiom_cost_uncached_usd_total`
from `/metrics`, over a full week of real traffic) has not been published yet.
Until it is, treat the 70%+ figure as the design target the simulation
motivated, not a result.

## Prolonged-Session Stack (PSS v2)

Five levers on top of the CVM stack, aimed specifically at multi-hour, 100+
turn sessions where the cached-prefix re-read dominates cost. Design and plan:
[`docs/superpowers/specs/2026-07-11-prolonged-session-stack-design.md`](docs/superpowers/specs/2026-07-11-prolonged-session-stack-design.md).
Costs are measured in **quota units** (1 unit = 1 Sonnet-5 intro-rate uncached
input token), the subscription-side analogue of dollars.

| Flag | Default | Lever |
|---|---|---|
| `AXIOM_TOOL_DEFER` | **on** | L-A: marks tools outside the recent working set `defer_loading: true` so they leave the cached prefix; Anthropic loads them on demand without a cache break. Set `off` to disable. |
| `AXIOM_LOCAL_TRIVIAL` | **off** | L-B: answers provably trivial turns (small, clean, tool_result-only, low-surprisal) locally with zero upstream calls, replacing the model's turn with a labeled acknowledgement and `stop_reason: end_turn`. Opt in with `on`. It only runs behind a verified checkpoint (`AXIOM_CHECKPOINT_SHA256` pinned and matching): the surprisal gate is meaningless on an untrained model, so the server refuses to start with the flag on and no verified checkpoint. It also refuses when the checkpoint's sidecar names the tokenizer it was trained with and `AXIOM_TOKENIZER` is not that file, when `AXIOM_TOKENIZER` is set but does not load, or when it is set without `AXIOM_TOKENIZER_SHA256` (a tokenizer file in use must be pinned by hash, like the checkpoint). The *classifier* is fail-closed (anything ambiguous is forwarded upstream). |
| `AXIOM_REBASE_ON_BREAK` | **on** | R2: when the client's cache is *already* broken (a non-append prefix change: compaction/restructure), restructures old heavy tool_results into recoverable L2 stubs at zero marginal cache cost. Never proxy-initiated. |
| `AXIOM_ADAPTIVE_TTL` | **on** | R3: after repeated >4-minute inter-turn gaps, annotates the newest cache breakpoint `ttl: 1h` (one 2× write beats repeated re-writes). |
| `AXIOM_MODEL_ROUTE` | **auto** | R1: downgrades mechanical follow-up turns on scarce high tiers (Opus/Fable) to Haiku; error signatures arm a 3-turn cooldown; upstream 4xx falls back to the original tier once. `off` disables; `on` extends to all Claude tiers. |

**What is measured vs simulated.** The design simulation
(`bench/cvm/pss_sim.py`, 4,000×187-turn sessions) projects +56.8% (Sonnet) /
+66.4% (Opus) / +69.1% (Fable) quota savings — *simulations*. The real
measurements (`bench/cvm/PSS-RESULTS-*.md`):

- **2026-07-12 (FAIL, pre-fix):** the original R2 break detector treated the
  provider's moving cache breakpoint as a break every turn, destroying working
  history (80.9% savings, correctness 10/13 → 2/13). Fixed in
  `rebase::is_genuine_break`; regression-tested.
- **2026-07-16 (first valid run):** correctness parity 12/13 = 12/13, 0%
  faults, **11.0% quota savings** on a 16-turn headless chain. Only L-A could
  activate in that harness shape (L-B needs tool_result-only turns, R1 needs
  Opus/Fable traffic, R2 correctly saw zero genuine breaks). The 50%+ target
  remains unproven on real long-session traffic; defaults were flipped on the
  strength of correctness parity + zero faults, not the target.
- **2026-07-17 (real Claude Code sessions, post-flip):** two live sessions on
  the operator's own machine, measured via `/metrics`
  (`1 − quota_units_total / quota_units_uncached_total` over the session's
  delta): a multi-file exploratory walkthrough (8 file reads + a repo-wide
  grep) measured **65.1% quota savings**; a smaller 3-file isolated task
  measured **41.4%**. The larger session exceeded the 50% design target; the
  smaller one fell short of it. Both were driven by native Anthropic prompt
  caching (kept intact by S1) plus L-A tool deferral plus S3
  digest — L-B and R1 fired zero times in either session (their trigger
  shapes, trivial tool-only turns and Opus/Fable traffic, don't occur in
  ordinary coding-agent use). Caveat: `/metrics` counters are process-global,
  not session-scoped, so these numbers include any concurrent traffic on the
  same machine during the measurement window and are not a clean isolation of
  PSS's marginal contribution from the underlying CVM cache stack's — they
  confirm the system is real, stable, and beneficial in practice, not a
  precise attribution of which lever contributed how much.

## Quick Start

### Install

All three install the `axiom` command:

```bash
pip install axiom-aether            # prebuilt binary, no Rust toolchain (recommended)
cargo install axiom_engine          # build from source (needs a Rust toolchain)
```

Or the release helper (no package manager needed):

Linux/macOS:

```bash
curl -fsSL https://raw.githubusercontent.com/fernandogarzaaa/AXIOM-AETHER/main/scripts/install.sh | bash
```

Windows PowerShell:

```powershell
iwr https://raw.githubusercontent.com/fernandogarzaaa/AXIOM-AETHER/main/scripts/install.ps1 -UseB | iex
```

> **Platforms.** Prebuilt binaries (pip wheel and `install.sh`) exist for Linux
> x86-64, macOS arm64, and Windows x86-64 only. On anything else — e.g. Linux
> arm64 (Graviton, Raspberry Pi, Ampere) or Intel Macs — `pip install
> axiom-aether` reports "no wheels with a matching platform tag"; build from
> source as below.
>
> `pip install axiom-aether` ships the precompiled `axiom` engine binary — it is
> **not** the same as the pure-Python `axiom-engine` reference package. Publishing
> is automated on version tags; see [`docs/PUBLISHING.md`](docs/PUBLISHING.md).

### Build from source

Needs Rust ≥ 1.94 (`axiom_mesh_core` alone: ≥ 1.90) and a C toolchain (`cc` is required to link; on
Debian/Ubuntu: `sudo apt-get install -y build-essential pkg-config libssl-dev`).
The release build compiles ~400 crates (candle, tokenizers, axum, tree-sitter);
expect several minutes on a fast machine. On small boxes (≤ 8 GB RAM) build with
`-j1` or `-j2` to avoid the OOM killer.

```bash
git clone https://github.com/fernandogarzaaa/AXIOM-AETHER
cd AXIOM-AETHER/axiom_engine_rs
cargo build --release --locked
cargo test --release --locked
```

### Generation backends & models

Axiom's own model handles compression/recall; **text generation is pluggable and
optional** — a tiny model is bootstrapped offline by `axiom init`, and you can
point axiom at a bigger brain when you want one:

- **Local, zero-cost** — serve an open model (default **Qwen2.5-Coder-32B**) via
  [OpenDrop](https://github.com/fernandogarzaaa/OpenDrop): `AXIOM_BACKEND=opendrop`
  auto-targets the local server, or use `AXIOM_BACKEND=openai` + `OPENAI_BASE_URL`
  for any other host/port (Ollama, vLLM).
- **Cloud** — `AXIOM_BACKEND=openai` or `AXIOM_BACKEND=anthropic` with an API key.
- **GPT + Claude together** — `AXIOM_BACKEND=router` routes by task
  (code→Claude, else→GPT) with failover and opt-in consensus.
- **Your ChatGPT/Claude subscription** — drive axiom's tools from the app via MCP
  (zero API cost); works from Claude over stdio and from the ChatGPT connector
  over remote HTTP (`AXIOM_MCP_HTTP=1`).
- **Your vendor CLI through the proxy** — Claude Code, Codex CLI, Aider, Cline,
  Continue or OpenCode keep their own login and point their base URL at
  `./scripts/start_axiom_for_cli.sh`'s loopback proxy; Axiom relays their
  credentials untouched and holds no key. Exact variables, routes, a measured
  run, and each vendor's current terms on subscription use (read them first):
  [`docs/CLI-INTEGRATION.md`](docs/CLI-INTEGRATION.md). The experimental
  `AXIOM_BACKEND=cli` (`--features experimental`) drives a logged-in `claude -p`
  as a no-keys fallback for the repair paths.

See [`docs/AGENT-SETUP.md`](docs/AGENT-SETUP.md) (**set up Axiom with your
Codex/Claude agent** — copy-paste prompts + troubleshooting),
[`docs/BACKENDS.md`](docs/BACKENDS.md) (backends + model recommendations) and
[`docs/MCP-CLIENTS.md`](docs/MCP-CLIENTS.md) (MCP transport details). The trained
model is an enhancement, not a requirement.

Run the local hardware check:

```bash
./target/release/axiom_engine --mode doctor
```

Start the HTTP server:

```bash
./target/release/axiom_engine --mode server --host 127.0.0.1 --port 3000
```

The repo also includes `start_axiom.sh`, which configures the local proxy path
used by the project scripts.

### Run the full local smoke demo

```bash
./scripts/demo_end_to_end.sh
```

The script builds the release binary if needed and uses a temporary state
directory, so it does not mutate your normal Axiom memory.

### Simulate a brand-new user (blank slate)

```bash
./scripts/new_user_simulation.sh
```

Stands up a pristine `HOME` with no `~/.axiom`, runs `axiom init` from scratch
(offline checkpoint bootstrap included), then walks the real first-run journey —
doctor → compression → self-healing runtime → learned immunity → the ChimeraLang
DSL (run + offline certificate) → the reproducible capability score — printing
PASS/FAIL per step. Useful as a first-run regression check.

## Release Assets

The latest GitHub release publishes:

| Asset | Purpose |
|---|---|
| `axiom-ttt-{version}-linux-x86_64.tar.gz` | Linux binary archive |
| `axiom-ttt-{version}-windows-x86_64.zip` | Windows binary archive |
| `axiom-ttt-{version}-macos-arm64.tar.gz` | macOS Apple Silicon binary archive |
| `axiom_production_bpe.bin` | Release checkpoint |
| `axiom_production_bpe.meta.json` | Checkpoint metadata |
| `axiom_bpe.json` | Tokenizer |
| `axiom_drift_gate.txt` | Drift threshold produced by the checkpoint job |
| `SHA256SUMS.txt` | Release asset checksums |

Release page: [latest AXIOM-AETHER release](https://github.com/fernandogarzaaa/AXIOM-AETHER/releases/latest)

## HTTP API

Start the server with `--mode server`. Main endpoints:

```text
GET    /healthz
GET    /readyz
GET    /metrics
GET    /v1/models
POST   /v1/completions
POST   /v1/chat/completions
POST   /v1/messages
POST   /v1/responses                        # Responses-input compression — on by default
GET    /v1/responses                        # WebSocket relay to the Responses upstream (Codex transport)
GET/POST /mcp                               # MCP server over HTTP — needs AXIOM_MCP_HTTP=1
POST   /v1/adapt
POST   /v1/expand
POST   /v1/verify
POST   /v1/epistemic/validate
POST   /v1/sessions
GET    /v1/sessions/{id}/checkpoint
PUT    /v1/sessions/{id}/checkpoint
DELETE /v1/sessions/{id}
GET    /v1/awareness/{id}                   # per-session dollar-true cost telemetry (CVM cost stack)
GET    /v1/prefix-diet/report/{session_id}  # last request's dedup stats (CVM S4; AXIOM_PREFIX_DEDUP=1 only)
POST   /v1/budget
GET    /v1/ttt/sessions
DELETE /v1/ttt/sessions                     # drop every TTT session
DELETE /v1/ttt/sessions/{id}                # drop one TTT session
POST   /v1/ttt/feedback
GET    /v1/immunity
GET    /v1/patches
POST   /v1/patches/merge                    # verified-patch gossip (32 MB body limit)
GET    /v1/config
POST   /v1/config

# Experimental (see § Experimental). Registered in every build unless noted:
POST   /v1/immunity/merge                   # DWE swarm — fleet immunity gossip
POST   /v1/cluster/sync                     # DWE swarm
POST   /v1/cluster/merge                    # DWE swarm — paths confined to AXIOM_MERGE_ROOT (default: cwd + ~/.axiom)
GET    /v1/fleet/status                     # DWE swarm
GET    /v1/swarm/matrix_state               # DWE swarm
POST   /v1/chimera/run                      # ChimeraLang DSL — only with `--features experimental`
POST   /v1/hypervisor/mount                 # VFS hypervisor — root restricted by AXIOM_VFS_ALLOWED_ROOTS when set
POST   /v1/hypervisor/read                  # VFS hypervisor — regular files up to AXIOM_VFS_MAX_READ_BYTES (16 MiB)
POST   /v1/hypervisor/jit_run               # VFS hypervisor — also needs AXIOM_ENABLE_JIT_EXEC=1
GET    /v1/hypervisor/jit_status            # VFS hypervisor
POST   /v1/hypervisor/list                  # VFS hypervisor
POST   /v1/hypervisor/stat                  # VFS hypervisor
GET    /v1/hypervisor/patch_ranker_state   # patch-ranker telemetry (the old /v1/hypervisor/quantum_coherent_state alias was removed in 0.7.0)
```

This list is maintained by hand against the `.route(...)` registrations in
`axiom_engine_rs/src/server/routes_verify.rs` — if you add or remove a route,
update it here too; it had drifted out of sync with the code before (missing
routes, wrong HTTP methods on `/v1/hypervisor/list` and `/stat`).

`max_tokens` on `/v1/completions`, `/v1/chat/completions` and the local
`/v1/messages` path is clamped to `AXIOM_MAX_GENERATION_TOKENS` (default
16384). `POST /v1/sessions` returns `409` once `AXIOM_MAX_SESSIONS` (default
1024) sessions are live; proxy TTT sessions keyed by `X-Axiom-Session-Id` are
capped at `AXIOM_MAX_TTT_SESSIONS` (default 512) with least-recently-used
eviction.

### Authentication

Axiom is local-first: with no auth configured the server is open, which is the
right default for a `127.0.0.1` bind. **Before exposing it beyond a trusted
local network** (Docker `-p`, Helm Service, a tunnel), set `AXIOM_API_KEY` —
every route except `/healthz`, `/readyz`, and `/metrics` then requires
`X-Axiom-Key: <key>`. The remote `/mcp` transport can be guarded separately
with `AXIOM_MCP_TOKEN` (`Authorization: Bearer <token>`); when no MCP token is
configured, `/mcp` accepts the `AXIOM_API_KEY` instead (as `X-Axiom-Key` or
`Authorization: Bearer`), so it is never more open than the data plane it
reaches.

The native binary binds `127.0.0.1` by default (`AXIOM_HOST` / `--host`). It
**refuses to start** on a non-loopback address (`0.0.0.0`, `::`, a LAN IP, a
hostname) unless `AXIOM_API_KEY` is set, because the proxy forwards with your
upstream key (e.g. `ANTHROPIC_API_KEY`) and anyone who could reach the port
could spend it. To bind openly anyway (for example inside a container where
port publishing is the real boundary), set `AXIOM_ALLOW_OPEN=1`; the server
then starts with a loud warning. The Docker image, `docker-compose.yml`, and
the Helm chart set `AXIOM_ALLOW_OPEN=1` because they must bind `0.0.0.0`
inside the container; `docker-compose.yml` publishes the port on loopback
only. Set `AXIOM_API_KEY` before publishing the port beyond localhost.

`X-Axiom-Key` and `Authorization: Bearer` are **bearer secrets** — the server
only checks their value. Any deployment that carries them over the network must
terminate **HTTPS/TLS** (a reverse proxy) or run inside an encrypted tunnel;
over plaintext `http://` they can be captured and replayed. Keep the local
loopback bind on `http://` — the key is optional there.

```bash
curl -H "X-Axiom-Key: $AXIOM_API_KEY" https://host/v1/immunity
```

### Process execution capability

`POST /v1/hypervisor/jit_run` is not an ordinary data-plane route: it executes
a caller-supplied `command`/`args` as a child process and can overwrite
`source_path` on disk with a synthesized patch. `AXIOM_API_KEY` controls *who*
may call the data plane; it does not itself decide whether this specific
`process.execute` capability should exist on this server at all. It is
**disabled by default** and returns `403` until you set:

```bash
AXIOM_ENABLE_JIT_EXEC=1
```

Treat this the same way you'd treat exposing a build shell: fine for a local
loopback dev workflow, dangerous on a network-reachable host without
`AXIOM_API_KEY` set alongside it. See
[`docs/SECURITY-AUDIT.md`](docs/SECURITY-AUDIT.md) for the full threat model.

Example adaptation call:

```bash
SESSION=$(curl -s -X POST http://127.0.0.1:3000/v1/sessions -d '{}' | jq -r .session_id)
curl -X POST http://127.0.0.1:3000/v1/adapt \
  -H "Content-Type: application/json" \
  -d "{\"session_id\":\"$SESSION\",\"corpus\":[\"candle is a Rust ML framework.\"]}"
```

## MCP Tools

Run Axiom as an MCP server:

```bash
axiom --mode mcp
```

It loads the model `axiom init` installed and keeps memory, the task board and
the master vibe under `~/.axiom/` across projects. Only share these stores
with trusted clients. All of them can read the same notes and update tasks
(see [docs/MCP-CLIENTS.md](docs/MCP-CLIENTS.md#where-the-stdio-server-keeps-its-state)).

Tool catalog (17 tools; 20 with `--features experimental`, which adds the
untrained predictive-reasoning tools `axiom_predict_states`,
`axiom_sample_trajectories`, `axiom_align_generation`):

**Compression & drift**

| Tool | Purpose |
|---|---|
| `axiom_compress_path` | Absorb a file or directory and return an Axiom context digest. |
| `axiom_evaluate_drift` | Score code against the current fast weights and flag drift above threshold. |
| `axiom_expand` | Retrieve a symbol body that compression dropped from a session digest. |

**Memory**

| Tool | Purpose |
|---|---|
| `axiom_remember` | Store a long-term memory item. |
| `axiom_recall` | Search long-term memory. |
| `axiom_forget` | Tombstone a remembered item. |

**Grounding, immunity & status**

| Tool | Purpose |
|---|---|
| `axiom_verify` | Check response claims against supplied evidence. |
| `axiom_validate_epistemic` | Flag epistemic drift in a claim against the session's grounded state. |
| `axiom_immunity` | Report learned self-healing experience for a command. |
| `axiom_status` | Report the live session's token-savings / awareness counters. |

**Task board** (multi-agent coordination)

| Tool | Purpose |
|---|---|
| `axiom_post_task` | Post a task to a channel for another agent to claim. |
| `axiom_claim_task` | Claim the next pending task from a channel. |
| `axiom_task_result` | Mark a claimed task done or failed with a result. |
| `axiom_list_tasks` | List tasks on a channel, optionally filtered by status. |
| `axiom_channels` | List task-board channels that have at least one task. |

**ChatGPT deep-research connector aliases**

| Tool | Purpose |
|---|---|
| `search` | Search entrypoint for the ChatGPT connector contract. |
| `fetch` | Retrieve a document body by id for the ChatGPT connector contract. |

**Predictive reasoning engine** — ⚠️ experimental, **untrained**, requires
`--features experimental` (absent from default builds)

Wired and reachable, but the state-prediction head has **no trained checkpoint
yet**, so output is not a calibrated forecast: responses carry `trained: false`
and an explicit `state_source`. Treat as scaffolding, not inference. Gated
behind the `experimental` feature — see
[`docs/EXPERIMENTAL.md`](docs/EXPERIMENTAL.md) and
[`docs/UPGRADES.md`](docs/UPGRADES.md).

| Tool | Purpose |
|---|---|
| `axiom_predict_states` | Project a context summary into a sequence of predicted cognitive milestones. |
| `axiom_sample_trajectories` | Deterministically sample and score candidate reasoning trajectories over a predicted state map. |
| `axiom_align_generation` | Score generation drift against a predicted state map and return a suggested correction vector (not auto-applied to `W_tilde`). |

Claude-style MCP config example:

```jsonc
{
  "mcpServers": {
    "axiom": {
      "command": "C:\\path\\to\\axiom_engine.exe",
      "args": ["--mode", "mcp"]
    }
  }
}
```

## CLI Commands

Release installers expose the command as `axiom`. When building from source in
this repository, use `./target/release/axiom_engine` or
`target\release\axiom_engine.exe`.

The runtime supports both legacy `--mode` operation and newer subcommands:

```text
axiom --mode generate|train|server|mcp|lsp|meta-train|doctor
axiom init [--no-fetch] [--no-train]
axiom prime {dir}
axiom bench [--verbose] [--strict] [--ranked [--budget N]] {dir}
axiom skeleton [--format readable|json] [--max-doc-lines N] [--diagnostic] {path}
axiom run [--dry-run] [--max-restarts N] -- {cmd}
axiom solve [--source PATH] [--max-rounds N] [--max-restarts N] [-- {cmd}]
axiom task --goal "<desc>" [--file PATH]... [--max-attempts N] -- {cmd}
axiom eval-agentic [--require-all]
axiom verify-suggest [FILES]... [--diff PATH] [--explain] [--root DIR]
axiom immunity [query] [--prune]
axiom swarm connect {peer}
axiom swarm immunity {host:port}
axiom fleet status [--offline] [--base-url URL]
axiom fleet join {peer}
axiom chimera check|run {file}            # --features experimental only
axiom chimera prove {file} [--out PATH]    # --features experimental only
axiom chimera verify {cert}                # --features experimental only
axiom daemon start|stop|status
axiom mount {dir}
axiom tui
```

- Running `axiom` with no arguments in an interactive terminal opens the same
  menu as `axiom tui` — a `ratatui`-based settings/status/actions UI over
  `~/.axiom/config.toml` (device, context/compression settings, local-model
  routing, daemon control). Piped or redirected invocations (scripts, CI) keep
  today's behavior — bare `axiom` there still prints help, exactly as before.
- `axiom task` is goal-directed autonomous coding (an LLM backend is required —
  set `ANTHROPIC_API_KEY` or another supported provider key; see
  [`docs/AGENTIC_CORE.md`](docs/AGENTIC_CORE.md)). `axiom run`/`axiom solve`
  above need no API key at all — deterministic, local-only self-healing and
  repair.
- `axiom eval-agentic` measures the autonomous loop against built-in seeded
  fixtures — deterministic, no LLM required. Fixtures whose toolchain
  (`python3`, `node`, `go`, `rustc`, `gcc`, `ruby`) is not on `PATH` are
  reported as skipped and excluded from the score; `--require-all` (or
  `AXIOM_EVAL_REQUIRE_ALL=1`) turns a skip into a failure, which is what CI
  uses to prove the whole suite ran.
- `axiom skeleton` prints the readable structural digest (what the proxy
  forwards instead of the full file) for one path; `--diagnostic` adds the
  weak-spot heuristics. `axiom verify-suggest` proposes verifier commands for
  the task loop from the files or diff you point it at.
- `axiom chimera` runs the in-tree ChimeraLang DSL (`belief`/`inquire`/
  `resolve`/`guard`/`evolve` programs) on the same belief/provenance substrate
  as the engine itself. It is compiled only with `--features experimental`
  (see [Experimental](#experimental)).

Useful environment variables:

| Variable | Effect |
|---|---|
| `AXIOM_DEVICE` | `cpu`, `cuda`, `metal`, or `auto`. |
| `AXIOM_API_KEY` | Optional data-plane auth. When set, every route except `/healthz`, `/readyz`, `/metrics`, and `/mcp` requires the header `X-Axiom-Key: <key>`. A dedicated header is used so it never collides with the client `Authorization`/`x-api-key` the `/v1/messages` proxy relays upstream. Unset ⇒ open (local-first default). Set this before binding off `127.0.0.1`, and serve it over HTTPS/TLS — it is a bearer secret. |
| `AXIOM_HOST` | Bind address for `--mode server` (default `127.0.0.1`). A non-loopback bind requires `AXIOM_API_KEY` or `AXIOM_ALLOW_OPEN=1`. |
| `AXIOM_ALLOW_OPEN` | Set to `1`/`true`/`yes`/`on` to allow a non-loopback bind **without** `AXIOM_API_KEY` (startup warning). Set by the Docker image and Helm chart for the in-container bind. |
| `AXIOM_MCP_TOKEN` | Optional bearer token guarding `/mcp` (`Authorization: Bearer <token>`). When unset and `AXIOM_API_KEY` is set, `/mcp` requires the API key instead. |
| `AXIOM_MAX_GENERATION_TOKENS` | Ceiling applied to request `max_tokens` for local generation (default 16384). |
| `AXIOM_MAX_SESSIONS` / `AXIOM_MAX_TTT_SESSIONS` | Caps on `/v1/sessions` W̃ sessions (default 1024, `409` past it) and on proxy TTT sessions (default 512, LRU-evicted). |
| `AXIOM_MERGE_ROOT` | `;`-separated directories `POST /v1/cluster/merge` may read from and write to (default: current directory and `~/.axiom`). |
| `AXIOM_VFS_ALLOWED_ROOTS` / `AXIOM_VFS_MAX_READ_BYTES` | Restrict `/v1/hypervisor/mount` to these `;`-separated directories (unset ⇒ any), and cap a single `/v1/hypervisor/read` (default 16 MiB). |
| `AXIOM_ENABLE_JIT_EXEC` | Off by default. Set to `1`/`true`/`on` to enable `POST /v1/hypervisor/jit_run`, which executes a caller-supplied command and can overwrite `source_path` on disk. A `process.execute` capability, distinct from `AXIOM_API_KEY` (which only decides *who* may call it). See [Process execution capability](#process-execution-capability). |
| `AXIOM_PRODUCTION_BPE` | Unset = auto: the model `axiom init` installed under `~/.axiom/models/` is used when present. `1` forces the production path (`AXIOM_BPE_CKPT` / `AXIOM_TOKENIZER`), `0` forces the legacy model. |
| `AXIOM_TOKENIZER` | Path to `axiom_bpe.json`. |
| `AXIOM_BPE_CKPT` | Path to `axiom_production_bpe.bin`. |
| `AXIOM_CHECKPOINT_SHA256` / `AXIOM_TOKENIZER_SHA256` / `AXIOM_META_SHA256` | Optional pinned SHA-256 for the artifact fetched via `AXIOM_CHECKPOINT_URL` / `AXIOM_TOKENIZER_URL` (and the meta sidecar). When set, a mismatch deletes the partial download and fails `axiom init` instead of installing an unverified checkpoint. When unset, the fetch still succeeds but the computed hash is printed so you can capture and pin it. The same pins can live in `~/.axiom/config.toml` as `base_model_sha256` / `tokenizer_sha256` / `meta_sha256` under `[models]` (config wins over env). A freshly installed checkpoint is also validated before use: the meta sidecar must parse with a supported schema version and sane dims, its `tokenizer` name must match the installed tokenizer, and the tokenizer must load with a vocab size equal to the sidecar's `vocab_size`; a failed validation deletes the fresh install and fails `axiom init`. |
| `AXIOM_DRIFT_THRESHOLD` | Override drift threshold. |
| `AXIOM_TTT_COMPRESS` | Enable proxy compression. |
| `AXIOM_TTT_COMPRESS_THRESHOLD_TOKENS` | Compression threshold. |
| `AXIOM_VIBE` / `AXIOM_VIBE_PRIME` | Persistent fast-weight memory controls. |
| `AXIOM_HEAL_MEMORY` | Path for learned heal memory, or `0`/`off` to disable. |
| `AXIOM_FLEET_KEY` | Current HMAC key for swarm immunity/patch exchange and DWE fragments. Required when `AXIOM_DWE_LISTEN` is set, and required to merge: without it `POST /v1/immunity/merge` and `POST /v1/patches/merge` return 401, and with it only exports carrying a valid HMAC are merged. |
| `AXIOM_MERGE_ALLOWED_HOSTS` | Extra `Host` names (comma-separated) accepted on the merge routes; `localhost` and IP literals are always accepted, other names are refused unless listed. |
| `AXIOM_FLEET_KEY_PREV` | Optional previous fleet key, accepted for DWE fragments during graceful key rotation; remove after all peers use `AXIOM_FLEET_KEY`. The merge routes verify with `AXIOM_FLEET_KEY` only, so immunity/patch merges between nodes on different current keys are refused until the rotation completes. |
| `AXIOM_VERIFY_RESPONSES` | Opt in to response grounding advisories. |
| `AXIOM_ROUTER_CONSENSUS` | Set to `1` to enable consensus mode: the router asks two providers and fuses answers via `BetaBelief`. |
| `AXIOM_CONFORMAL_THRESHOLD` | Pre-calibrated support threshold τ for the conformal factuality gate; replaces the shipped default of 0.75 (`SHIPPED_CONFORMAL_THRESHOLD` in `hallucination.rs`; 0.60 is a separate internal tier constant, `SUPPORT_HIGH`, not the default cutoff). |
| `AXIOM_CONFORMAL_DELTA` | Coverage tolerance δ (default 0.10 → 90% coverage); pair with `AXIOM_CONFORMAL_THRESHOLD` or calibrate via `calibrate_conformal_threshold`. |

The complete list of every `AXIOM_*` variable the binary reads, including the
tuning knobs omitted here, is in [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).

## Agent Task Loop (axiom-agent-task)

Transactional safety for agent edits. `axiom-agent-task` is a JSON-RPC 2.0
server over stdio that lets an external agent propose file edits without an
LLM API key: the agent does its own reasoning, proposes edits, and AXIOM
applies them transactionally — running a verifier command after each proposal
and rolling back automatically on failure.

Build it with `cargo build --release --bin axiom-agent-task`, then speak
line-delimited JSON-RPC on stdin/stdout.

### Methods

| Method | Purpose |
|---|---|
| `task_start {goal, verify_cmd, files[], max_attempts}` | Open a task. `files` is the allowlist: only these paths can be edited. `verify_cmd` is a shell command run in the working directory after each proposal. Returns `{task_id}`. |
| `task_propose {task_id, edits[{path, content}]}` | Propose a set of file edits (full replacement content per path). AXIOM applies them, runs the verifier, and keeps or rolls back the result. Returns `{passed, output, attempt}`. |
| `task_history {task_id}` | List every attempt so far in order. Returns `{attempts[{attempt, fingerprint, passed, output}]}`. |
| `task_finish {task_id, commit: bool}` | Close the task. `commit: true` keeps applied edits; `commit: false` restores the pre-task file state. |

Standard MCP protocol support (`initialize`, `tools/list`, `tools/call`) is
in [PR #199](https://github.com/fernandogarzaaa/AXIOM-AETHER/pull/199)
(open, under review). The binary currently speaks plain JSON-RPC over stdio.

### What it guarantees

- **Verifier-gated commits.** A proposal is kept only if `verify_cmd` exits 0
  after the edits are applied. A non-zero exit rolls the files back
  byte-for-byte.
- **Automatic rollback on failure.** Failed proposals never leave partial
  edits behind; the file allowlist is snapshotted at `task_start`.
- **Deduplication.** A proposal with an edit-set identical to an already
  rejected one is refused without re-running the verifier (matched by
  fingerprint).
- **Complete attempt history.** Every proposal, its fingerprint, pass/fail
  status, and verifier output is recorded in order and retrievable via
  `task_history`.

### What it does not do

- It does not make agents smarter. The agent does all the reasoning; AXIOM is
  a transactional harness around the agent's judgment, not a source of
  insight.
- It does not write verifiers for you. The safety guarantee is only as strong
  as the `verify_cmd` you provide — a weak verifier means AXIOM will
  confidently commit weak edits. `axiom verify-suggest`
  ([PR #198](https://github.com/fernandogarzaaa/AXIOM-AETHER/pull/198), open,
  under review) is a helper that suggests verifier commands for a given
  change.
- It does not guarantee correctness beyond what your verifier checks. A green
  verifier means "the checks you chose passed," nothing more.

This loop is exercised end-to-end by
[axiom-rag](https://github.com/fernandogarzaaa/axiom-rag),
[axiom-task-deep-test](https://github.com/fernandogarzaaa/axiom-task-deep-test),
and
[axiom-prompt-shield](https://github.com/fernandogarzaaa/axiom-prompt-shield).

## Docker

```bash
docker run -p 3000:8080 ghcr.io/fernandogarzaaa/axiom-aether:latest
```

The image is intentionally lean. For a trained checkpoint at boot, mount or
download the release assets and set:

```bash
docker run -p 3000:8080 \
  -e AXIOM_CHECKPOINT_URL=https://github.com/fernandogarzaaa/AXIOM-AETHER/releases/latest/download/axiom_production_bpe.bin \
  -e AXIOM_TOKENIZER_URL=https://github.com/fernandogarzaaa/AXIOM-AETHER/releases/latest/download/axiom_bpe.json \
  ghcr.io/fernandogarzaaa/axiom-aether:latest
```

Pin the expected hash so a corrupted or substituted release asset fails closed
instead of silently becoming the model (add `AXIOM_CHECKPOINT_SHA256` /
`AXIOM_TOKENIZER_SHA256`, computed from a release you've already verified once
— e.g. `sha256sum axiom_production_bpe.bin`).

## Kubernetes

The Helm chart lives in [`deploy/helm/axiom`](deploy/helm/axiom).

```bash
helm install axiom deploy/helm/axiom \
  --namespace axiom \
  --create-namespace \
  --set checkpoint.url=https://github.com/fernandogarzaaa/AXIOM-AETHER/releases/latest/download/axiom_production_bpe.bin \
  --set checkpoint.tokenizerUrl=https://github.com/fernandogarzaaa/AXIOM-AETHER/releases/latest/download/axiom_bpe.json \
  --set secrets.fleetKey=$(openssl rand -hex 32)
```

The chart includes probes, optional Prometheus `ServiceMonitor`, a conditional
PodDisruptionBudget, checkpoint download support, and a GPU values overlay:

```bash
helm install axiom deploy/helm/axiom -f deploy/helm/axiom/values-gpu.yaml
```

Full guide: [`docs/DEPLOY_K8S.md`](docs/DEPLOY_K8S.md).

## Experimental

Wired and reachable, but **not covered by the [Proof Loop](#proof-loop), not
benchmarked, and not part of the supported surface.** ChimeraLang and the
predictive-reasoning MCP tools are already compiled only with the `cargo`
feature `experimental` (default off), so stock builds — `cargo install`, the
pip wheel, Docker, releases — omit them; the VFS hypervisor and DWE swarm
routes are still registered in every build and are gated by configuration
(`AXIOM_ENABLE_JIT_EXEC`, `AXIOM_FLEET_KEY`, `AXIOM_VFS_ALLOWED_ROOTS`)
instead. File-by-file status: [`docs/EXPERIMENTAL.md`](docs/EXPERIMENTAL.md).

| Subsystem | Surface | Status |
|---|---|---|
| **ChimeraLang DSL** | `axiom chimera check\|run\|prove\|verify`, `POST /v1/chimera/run` (`chimera.rs`) | In-tree interpreter for the [ChimeraLang](https://github.com/fernandogarzaaa/ChimeraLang) cognition language on the `BetaBelief` + provenance substrate, with tamper-evident certificates. Runs; no evaluation harness. |
| **VFS hypervisor** | `axiom daemon\|mount`, `GET/POST /v1/hypervisor/*` (`daemon.rs`, `vfs.rs`) | User-mode "neural VFS" prototype. `jit_run` executes a caller-supplied command and can overwrite files — separately gated by `AXIOM_ENABLE_JIT_EXEC`; see [`docs/SECURITY-AUDIT.md`](docs/SECURITY-AUDIT.md). |
| **DWE swarm / fleet** | `axiom swarm\|fleet`, `/v1/fleet/status`, `/v1/cluster/{sync,merge}`, `/v1/swarm/matrix_state`, `POST /v1/immunity/merge` (`dwe.rs`, `cluster.rs`, `swarm_*.rs`, `mesh_router.rs`, `server/routes_fleet.rs`) | Distributed Weight Exchange: signed fast-weight fragments + verified-patch gossip. Safety model is sound (Byzantine-robust, provenance-gated, fleet-key HMAC); cross-node behaviour is smoke-tested only (n=2, [`RESULTS.md`](RESULTS.md)). |
| **Predictive reasoning** (MCP) | `axiom_predict_states`, `axiom_sample_trajectories`, `axiom_align_generation` (`predictive_tools.rs`, `state_predictor.rs`) | Scaffolding — the state-prediction head has **no trained checkpoint**; responses carry `trained: false`. Gated behind `--features experimental` (absent from default builds). |

## Research And Upgrade Notes

[`docs/UPGRADES.md`](docs/UPGRADES.md) tracks methods that were audited against
current research and then classified as implemented, scaffolded, or planned.
Examples include guarded self-correction, DARE/TIES merge logic, Dempster-Shafer
conflict handling, opt-in learned gating, and planned factuality/compression
upgrades.

Experimental pieces remain opt-in or documented as research until they have
repeatable evaluation and clear operational value.

## Terminology

Several subsystems carry names that predate the current code. This table is
the map a new contributor needs; the longer version with evidence is in
[`docs/ARCHITECTURE-AUDIT.md`](docs/ARCHITECTURE-AUDIT.md) §6.

| Term | What it actually is | Where it lives |
|---|---|---|
| Vibe memory | Persistent EMA-merged adaptation state (the master `W̃` that sessions fold into) | `vibe_memory.rs` |
| Heal memory / immunity | Learned environment-repair experience, shareable across a fleet | `heal_memory.rs` |
| Patch memory | Verified source-fix substrate (local + fleet gossip) | `patch_memory.rs` |
| CVM | Context Virtual Memory: the proxy's cost stack (provider cache as L1, local content-addressed page store as L2) | `cvm_store.rs`, `cost_ledger.rs`, `digest.rs`, `cache_safety.rs` |
| DWE | Distributed Weight Exchange: signed fast-weight fragments between fleet nodes | `dwe.rs` |
| PSS | Prolonged-Session Stack: the five levers for 100+ turn sessions | `prefix_diet.rs`, `tool_defer.rs`, `cache_stack.rs`, `keepalive.rs`, `local_trivial.rs` |
| Graph memory | Directed, weighted edges between memory records; recall seeds a bounded spreading activation from its direct hits and appends graph-only neighbours after them | `graph_memory.rs`, `memory_recall.rs` |
| Hypervisor | The Poly JIT + Neural VFS surface (`/v1/hypervisor/*`). **Not** a real hypervisor: no VM or OS isolation. The name is kept for API stability. | `server/routes_hypervisor.rs`, `vfs.rs`, `poly_jit.rs` |
| Compile verifier (formerly "sandbox") | A `cargo check`-only verifier run in an isolated temp directory. **Not** a process or OS security boundary: no seccomp, no container, only a wall-clock timeout. | `compile_verify.rs` (`AXIOM_COMPILE_VERIFY*`; the old `AXIOM_SANDBOX_*` names were removed in 0.7.0) |
| Patch ranker / branch weights (formerly "Q-TTT", `hamiltonian.rs`, `q_manifold.rs`) | Scores Poly-JIT repair candidates with cheap deterministic signals and picks one via an exponential reweighting over candidates. Classical, CPU-only; the old physics vocabulary described exactly this arithmetic. The old module paths were removed in 0.7.0; the `quantum` JSON key in `/v1/hypervisor/jit_status` is unchanged. | `patch_ranker.rs`, `branch_weights.rs` |
| Axiom Mesh (`axiom_mesh_rs`) | A standalone multi-agent orchestration research workspace; only `axiom_mesh_core` is a dependency of the engine | `axiom_mesh_rs/`, `axiom_mesh_core/` |
| ChimeraLang | A cognition-language DSL, compiled only with `--features experimental` | `chimera.rs` |

## Audits, Architecture, and Roadmap

This repository is audited repeatedly against its own code and tests, not
against its own claims. The current set:

| Document | Covers |
|---|---|
| [`docs/ARCHITECTURE-AUDIT.md`](docs/ARCHITECTURE-AUDIT.md) | What's CORE vs. EXPERIMENTAL vs. dead, subsystem-by-subsystem evidence (TTT, checkpoints, memory, self-healing, concurrency), a terminology map, and every open branch/PR's disposition |
| [`docs/SECURITY-AUDIT.md`](docs/SECURITY-AUDIT.md) | Execution surfaces, the `AXIOM_ENABLE_JIT_EXEC` capability gate, checkpoint integrity, and what's *not* an isolation boundary despite the name |
| [`docs/COMPETITIVE-ANALYSIS.md`](docs/COMPETITIVE-ANALYSIS.md) | How AXIOM compares to Letta/Mem0/Zep, LLMLingua, and LiteLLM/Portkey — what's genuinely differentiated vs. unmeasured |
| [`docs/AXIOMBENCH.md`](docs/AXIOMBENCH.md) | What's actually measured today vs. simulated vs. not built yet, and the spec for the task-success benchmark this project doesn't have |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Every finding, ranked P0–P4, with what's already fixed |
| [`docs/MODEL-OPERATIONS.md`](docs/MODEL-OPERATIONS.md) | Runbook: whether and how to train the main model further, training and publishing the recall embedder, and fixing the published sidecars |
| [`docs/LIVE-TEST-2026-10-29.md`](docs/LIVE-TEST-2026-10-29.md) | Deep live test of the release binary against the published Hugging Face checkpoints: loading, compression, proxy + CVM, hardening probes, MCP, first-run journey, with five findings |
| [`docs/AUDIT_2026-07.md`](docs/AUDIT_2026-07.md), [`docs/ARCHITECTURE-UNIFIED.md`](docs/ARCHITECTURE-UNIFIED.md) | Prior audit passes — Docker/CI, and the AXIOM/EVE/ADAM cross-repository ownership map — still accurate for what they cover |

## Repository Map

```text
axiom_engine_rs/src/
  main.rs                  3-line shim → entrypoint::run()
  entrypoint.rs            --mode dispatch and every subcommand's driver
  cli.rs                   clap subcommands
  bin/axiom.rs             the `axiom` command (same entrypoint)
  bin/agent_task_mcp.rs    the `axiom-agent-task` MCP server (agent task loop)
  bin/axiombench/          proof-layer benchmark (--features tools)
  server.rs                include!() shim over server/
  server/                  axum HTTP API: prelude_state (AppState), routes_*.rs, run.rs
  adaptive.rs              adaptive compression thresholding
  agentic.rs, agent_task.rs  goal-directed task loop and verifier gate
  anthropic_forwarder.rs   Anthropic Messages passthrough/forwarding
  belief.rs                Beta belief and conflict-aware peer confidence
  cache_safety.rs, cvm_store.rs, digest.rs, cost_ledger.rs  CVM cost stack
  prefix_diet.rs, tool_defer.rs, cache_stack.rs, keepalive.rs  prolonged-session stack
  context_compressor.rs    context partitioning, TTT session store, digest construction
  responses_compressor.rs  /v1/responses transcript compression
  epistemic_drift.rs       epistemic validation of claims
  graph_memory.rs          directed edge graph over memory records + bounded spreading activation
  hallucination.rs         evidence-relative grounding checks
  heal_memory.rs           learned self-healing memory
  inference.rs             tokenizer plus inference pipeline
  mcp_stdio.rs             native MCP server (stdio + /mcp dispatch)
  predictive_tools.rs      experimental predictive-reasoning MCP tools
  memory_store.rs          long-term memory store
  model.rs                 model layers
  model_meta.rs            checkpoint sidecar metadata (schema-versioned)
  openai_forwarder.rs      OpenAI-compatible forwarding
  poly_jit.rs              fixture patch runner behind /v1/hypervisor/jit_run (not used by solve)
  source_journal.rs        on-disk originals for files the repair loop writes to
  provenance.rs            signed export verification
  search_ingest.rs         live search ingestion into TTT
  search_scrape.rs         Rust web scraping helper
  self_heal.rs             supervised command runner
  skeleton.rs              readable structural compression digest
  solve.rs                 verifier-driven solve loop
  verify_suggest.rs        verifier suggestions + weak-spot heuristics
  daemon.rs, vfs.rs        background daemon and user-mode neural VFS
  tui.rs                   ratatui settings/status UI
  chimera.rs               ChimeraLang DSL (--features experimental)
  ttt_block.rs             fast-weight update rule
  weight_merge.rs          checkpoint and peer merge logic
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for architecture notes and development
guidance. Keep public claims evidence-backed: if a feature is experimental,
label it that way; if a metric depends on a local run, include the command that
reproduces it.

# AXIOM-AETHER — Environment variable reference

Every `AXIOM_*` variable the engine reads, grouped by surface. The README's
*Useful environment variables* table is the curated subset; this page is the
complete one, generated from `grep -rhoE 'env::var(_os)?\("AXIOM_[A-Z0-9_]+"' axiom_engine_rs/src`
on 2026-10-29. Defaults are what the code falls back to when the variable is
unset. When you add a variable, add it here.

## Server, auth and limits

| Variable | Default | Effect |
|---|---|---|
| `AXIOM_HOST` / `AXIOM_PORT` | `127.0.0.1` / `3000` | Bind address for `--mode server`. A non-loopback bind requires `AXIOM_API_KEY` or `AXIOM_ALLOW_OPEN=1`. |
| `AXIOM_ALLOW_OPEN` | unset | Allow a non-loopback bind without `AXIOM_API_KEY` (loud startup warning). |
| `AXIOM_API_KEY` | unset (open) | Data-plane key; every route but `/healthz`, `/readyz` and `/mcp` needs `X-Axiom-Key`, `/metrics` included (since 0.8.0). Only that header is accepted, so a Prometheus scrape must be able to send it. `/mcp` takes `Authorization: Bearer <AXIOM_MCP_TOKEN>` when that is set, and otherwise this key (as `X-Axiom-Key` or a bearer token). |
| `AXIOM_CORS_ORIGINS` | unset (no cross-origin access) | Comma-separated exact origins allowed to call the API from a browser (e.g. `https://app.example.com,http://localhost:3000`). Unlisted origins get no `Access-Control-Allow-Origin`; `*` is ignored with a warning. Requests without an `Origin` header are unaffected. Also the `Origin` allowlist of the merge routes. |
| `AXIOM_MCP_HTTP` | unset (`/mcp` returns 503) | `1` enables the HTTP MCP transport. |
| `AXIOM_MCP_TOKEN` | unset | Bearer token for `/mcp`. Unset + `AXIOM_API_KEY` set ⇒ `/mcp` requires the API key instead. |
| `AXIOM_ENABLE_JIT_EXEC` | unset (403) | Enables `POST /v1/hypervisor/jit_run` (process execution). |
| `AXIOM_MAX_GENERATION_TOKENS` | `16384` | Ceiling on request `max_tokens` for local generation. |
| `AXIOM_MAX_SESSIONS` | `1024` | Cap on `/v1/sessions` W̃ sessions; `POST` returns 409 past it. |
| `AXIOM_MAX_TTT_SESSIONS` | `512` | Cap on proxy TTT sessions (`X-Axiom-Session-Id`, `/v1/ttt/feedback`); least-recently-used eviction. |
| `AXIOM_MERGE_ROOT` | cwd + `~/.axiom` | `;`-separated directories `POST /v1/cluster/merge` may read inputs from and write its output to. |
| `AXIOM_VFS_ALLOWED_ROOTS` | unset (any) | `;`-separated directories `/v1/hypervisor/mount` may mount. |
| `AXIOM_VFS_MAX_READ_BYTES` | `16777216` | Cap on one `/v1/hypervisor/read`; only regular files are read. |
| `AXIOM_COMPRESSION_CACHE` | `checkpoints/memory/axiom_compression_cache.bin` | Persisted W̃ cache written by `/v1/ttt/feedback` and read at boot. |

## Proxy / compression

| Variable | Default | Effect |
|---|---|---|
| `AXIOM_TTT_COMPRESS` | off | Enable proxy context compression on `/v1/messages` and `/v1/chat/completions`. |
| `AXIOM_TTT_COMPRESS_THRESHOLD_TOKENS` / `AXIOM_TTT_COMPRESS_TOP_K` | see README | Compression threshold and recall depth. |
| `AXIOM_RESPONSES_COMPRESS` | on | `0` disables `/v1/responses` input compression. |
| `AXIOM_LOCAL_TRIVIAL` | off | `1`, `true`, `yes` or `on` lets `/v1/messages` answer provably trivial tool-result turns locally (see README). Needs a verified checkpoint (`AXIOM_CHECKPOINT_SHA256`) and, when `AXIOM_TOKENIZER` is set, `AXIOM_TOKENIZER_SHA256`; otherwise the server refuses to start. |
| `AXIOM_RESPONSES_RELAY_EXTRA` | empty | Extra lowercase client header names relayed to the Responses upstream (allowlist extension). |
| `AXIOM_OPENAI_RESPONSES_WS_UPSTREAM` | derived from headers | Explicit WebSocket upstream for `GET /v1/responses`. |
| `AXIOM_CACHE_SAFE`, `AXIOM_CVM_DIGEST`, `AXIOM_CVM_DIGEST_THRESHOLD_TOKENS`, `AXIOM_PREFIX_DEDUP`, `AXIOM_KEEPALIVE` | see README § CVM Cost Stack | Cost-stack levers. |
| `AXIOM_CVM_DIR` | `checkpoints/cvm` | Root of the CVM L2 page store (one JSONL file per session). |
| `AXIOM_CVM_MAX_INDEX_BYTES` | `268435456` (256 MiB) | Page text the in-memory CVM index may hold across all sessions; least-recently-used sessions are dropped from memory past it (lossless, reloaded from disk on next touch). |
| `AXIOM_CVM_MAX_TOTAL_BYTES` | `2147483648` (2 GiB) | On-disk size of the CVM store across all session files; least-recently-used session files are deleted past it (lossy, logged). |
| `AXIOM_CVM_RETAIN` | unset | `1` keeps a session's CVM file when the session is deleted. |
| `AXIOM_KEEPALIVE_HORIZON_S` | `1800` | Keep-alive ping horizon in seconds (only with `AXIOM_KEEPALIVE=1`; replays your own credentials, read `keepalive.rs` first). |
| `AXIOM_SESSION_RECORD` | off | `1` records scrubbed per-session request/response JSONL under `~/.axiom/sessions/`. |
| `AXIOM_PROXY_URL` | `http://127.0.0.1:3000` | Where the MCP server's `axiom_status` / `axiom_expand` reach the running proxy. |
| `AXIOM_BASE_URL` | `http://127.0.0.1:3000` | Proxy URL for `axiom fleet status` and `axiombench --live`. |

## Model and checkpoints

| Variable | Default | Effect |
|---|---|---|
| `AXIOM_DEVICE` | `auto` | `cpu`, `cuda`, `metal`, `auto`. |
| `AXIOM_PRODUCTION_BPE` | auto | Unset: use the production model `axiom init` installed under `~/.axiom/models/` when both checkpoint and tokenizer are there, else the legacy model. `1`: force the production path (`AXIOM_BPE_CKPT`/`AXIOM_TOKENIZER`, else the installed model, else `checkpoints/`). `0`: force the legacy model. |
| `AXIOM_TOKENIZER` / `AXIOM_BPE_CKPT` | `checkpoints/axiom_bpe.json` / `checkpoints/axiom_production_bpe.bin` | Tokenizer and checkpoint paths. |
| `AXIOM_CHECKPOINT_URL` / `AXIOM_TOKENIZER_URL` | unset | Fetch at boot; pair with `AXIOM_CHECKPOINT_SHA256` / `AXIOM_TOKENIZER_SHA256` to fail closed on a mismatch. |
| `AXIOM_META_SHA256` | unset | Pinned SHA-256 for the checkpoint's `.meta.json` sidecar fetched by `axiom init`; `meta_sha256` under `[models]` in `~/.axiom/config.toml` wins over it. |
| `AXIOM_REQUIRE_VERIFIED_CHECKPOINT` | unset (off) | `1` makes `GET /readyz` return 503 unless the production checkpoint exists, its tokenizer is present, and its SHA-256 matches `AXIOM_CHECKPOINT_SHA256`. Off by default: the legacy bootstrap model still reports ready. Set to `1` in production alongside a pinned `AXIOM_CHECKPOINT_SHA256`; pinning the hash alone does not enable the gate. |
| `AXIOM_EMB_CKPT` | `checkpoints/axiom_embedder.bin` | Embedding model used by MCP memory recall and `eval_recall`. |
| `AXIOM_FORGET_GATE` | `1.0` | Parameter-free forget gate α on the delta rule (α < 1 decays fast-weight memory). |
| `AXIOM_VIBE` / `AXIOM_VIBE_PRIME` | see README | Persistent fast-weight memory controls. |
| `AXIOM_VIBE_PATH` | `~/.axiom/axiom_master_vibe.bin` for `--mode mcp` and `axiom run`; `axiom_master_vibe.bin` (cwd) for `--mode server` and `axiom prime` | Master vibe file. |
| `AXIOM_VIBE_DECAY` | `0.9` | EMA decay when sessions are merged into the master vibe. |
| `AXIOM_DRIFT_THRESHOLD` | per build | Drift score threshold for `axiom_evaluate_drift`. |

## MCP server

| Variable | Default | Effect |
|---|---|---|
| `AXIOM_MCP_MAX_FILES` | `512` | Files `axiom_compress_path` will absorb per call. |
| `AXIOM_MCP_MAX_BYTES` | `1048576` | Bytes `axiom_compress_path` will absorb per call (cut at a char boundary). |
| `AXIOM_MEMORY_DIR` | `~/.axiom/memory/` for `--mode mcp` and `axiom run`; `checkpoints/memory/` (cwd) for the HTTP server's `/mcp` | Recall memory store (`axiom_remember` / `axiom_recall`). Per user so `personal` memory follows you across repos; see [MCP-CLIENTS.md](MCP-CLIENTS.md#moving-existing-memory) to move memory an older release wrote into a project. When it is set and `AXIOM_EPISTEMIC_TELEMETRY_PATH` is not, epistemic telemetry is written here too. |
| `AXIOM_TASK_DIR` | `~/.axiom/tasks/` for `--mode mcp`; `checkpoints/tasks/` (cwd) for the HTTP server's `/mcp` | Task-board storage. |

## Backends and routing

| Variable | Default | Effect |
|---|---|---|
| `AXIOM_BACKEND` | local | `claude`, `openai`, `opendrop`, `router`, `cli` (experimental build only), … (see `docs/BACKENDS.md`). |
| `AXIOM_CLI_COMMAND` | `claude` | Program the experimental `cli` backend spawns (`-p --output-format json`, prompt on stdin). Bare name resolved on `PATH` or an absolute path; its `--version` must parse as `2.x (Claude Code)` or the backend refuses to run. |
| `AXIOM_CLI_TIMEOUT_SECS` | `120` | Wall-clock bound per `cli`-backend completion; the subprocess is killed past it. Must be a positive integer. |
| `AXIOM_CLI_MODEL` | unset | Optional `--model` passed to the CLI by the `cli` backend. |
| `AXIOM_CLAUDE_MODEL` / `AXIOM_CLAUDE_SYSTEM` | `DEFAULT_CLAUDE_MODEL` in `claude_backend.rs` / unset | Model id and default system prompt for the Claude backend. |
| `AXIOM_ROUTER_CONSENSUS` | off | Router asks two providers and fuses answers via `BetaBelief`. |
| `AXIOM_OLLAMA_URL` / `AXIOM_OLLAMA_MODELS` | `DEFAULT_OLLAMA_URL` / built-in candidate list (`swarm_router.rs`) | Local Ollama endpoint and model candidates. |
| `AXIOM_OLLAMA_NUM_CTX` / `AXIOM_OLLAMA_TIMEOUT_MS` | `DEFAULT_NUM_CTX` / `2000` | Context window and request timeout for Ollama calls. |

## Self-healing, solve and sandbox

| Variable | Default | Effect |
|---|---|---|
| `AXIOM_HEAL_MEMORY` | `~/.axiom/...` | Learned immunity JSON path, or `0`/`off`. |
| `AXIOM_JOURNAL_DIR` | `journal/` beside the heal memory (`~/.axiom/journal`) | Where `axiom solve` saves the original of each source file before writing to it, so the file can be restored on failure, interrupt, or after a kill. Created owner-only; the files in it are owner-only. |
| `AXIOM_PEER_RELIABILITY` | `0.8` | Weight given to a peer's immunity claims (clamped to [0, 1]). |
| `AXIOM_SOLVE_LLM_ATTEMPTS` | `3` | LLM repair attempts per `axiom solve` round. |
| `AXIOM_SOLVE_VERIFY_TIMEOUT_SECS` | `120` | Verifier timeout; a hung verifier is killed and the candidate rolled back. |
| `AXIOM_JSON_DIGEST_FIXTURES` | unset | Test-only: directory of `*.json` tool results for the `json_digest` measurement helper (`cargo test --lib -- --ignored --nocapture print_measurement_table`). |
| `AXIOM_REPAIR_MAX_CANDIDATES` | `64` | Cap on deterministic mutation-repair candidates per blamed file in `axiom solve` (one verifier run each; `mutation_repair.rs`). |
| `AXIOM_EVAL_REQUIRE_ALL` | unset | `1`/`true`: `axiom eval-agentic` fails if any fixture was skipped for a missing toolchain (same as `--require-all`). |
| `AXIOM_COMPILE_VERIFY_ROOT` / `AXIOM_COMPILE_VERIFY_MAX_STEPS` / `AXIOM_COMPILE_VERIFY` / `AXIOM_COMPILE_VERIFY_TIMEOUT_SECS` | see `compile_verify.rs` | Staging-directory controls for the `cargo check` compile verifier (`AXIOM_COMPILE_VERIFY=0\|false\|off` disables it; **not** an OS sandbox, see `docs/SECURITY-AUDIT.md` §3). The old `AXIOM_SANDBOX_*` names (deprecated in 0.6.0) were removed in 0.7.0 and are now ignored. |
| `AXIOM_EPISTEMIC_*` | see `docs/EPISTEMIC_DRIFT.md` | Epistemic validation thresholds. |

## Fleet / swarm (experimental)

| Variable | Default | Effect |
|---|---|---|
| `AXIOM_FLEET_KEY` / `AXIOM_FLEET_KEY_PREV` | unset | `AXIOM_FLEET_KEY` is the HMAC key for immunity/patch exchange and DWE fragments. It is required to merge: with no key, `POST /v1/immunity/merge` and `POST /v1/patches/merge` answer 401 to every request, and with a key they accept only exports whose HMAC verifies under `AXIOM_FLEET_KEY`. `AXIOM_FLEET_KEY_PREV` (the rotation predecessor) is accepted for DWE fragments only; the merge routes never verify against it, so during a rolling key rotation nodes holding different current keys refuse each other's exports until every node has the new key. |
| `AXIOM_MERGE_ALLOWED_HOSTS` | unset | Extra `Host` names (comma-separated) accepted on the two merge routes. `localhost` and IP literals are always accepted; any other name is refused with 403 unless listed (DNS-rebinding guard). A request carrying an `Origin` header is accepted only if that origin is in `AXIOM_CORS_ORIGINS`. |
| `AXIOM_DWE_LISTEN` / `AXIOM_DWE_PEERS` | unset | Enable DWE and list comma-separated peers. |

## Grounding

| Variable | Default | Effect |
|---|---|---|
| `AXIOM_VERIFY_RESPONSES` | off | Response grounding advisories on the proxy. |
| `AXIOM_CONFORMAL_THRESHOLD` / `AXIOM_CONFORMAL_DELTA` | `0.75` / `0.10` | Conformal factuality gate τ and coverage tolerance δ. |

## Training and tooling binaries (`--features tools`)

`AXIOM_BPE`, `AXIOM_BPE_OUT`, `AXIOM_BPE_VOCAB`, `AXIOM_CORPUS_OUT`,
`AXIOM_PAIR_DIRS`, `AXIOM_PAIRS_OUT`, `AXIOM_SYNTH`, `AXIOM_META_TRAIN_LR`,
`AXIOM_META_TRAIN_MAX_FILES`, `AXIOM_META_TRAIN_MAX_SEQS`,
`AXIOM_META_TRAIN_SEED`, `AXIOM_TRAIN_LAST_TOKEN_ONLY`, `AXIOM_VRAM_BUDGET_MB`,
`AXIOM_HARVEST_CHECKPOINT`, `AXIOM_EMB_DEVICE`, `AXIOM_SEARCH_TOPK`,
`AXIOM_SEARCH_MAX_PAGES` — read only by the trainers, crawlers and evals under
`axiom_engine_rs/src/bin/`; each binary's `--help` or module doc comment
describes its own knobs.

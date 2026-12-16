# Running axiom as an MCP server (use it from Claude / ChatGPT / Cline)

Axiom ships an MCP server that exposes **17 tools** (20 with
`--features experimental`) -- `axiom_compress_path`,
`axiom_evaluate_drift`, `axiom_expand`, `axiom_remember`, `axiom_recall`,
`axiom_forget`, `axiom_verify`, `axiom_validate_epistemic`, `axiom_immunity`,
`axiom_status`, `search`, `fetch`, `axiom_post_task`, `axiom_claim_task`,
`axiom_task_result`, `axiom_list_tasks`, `axiom_channels`, plus three
experimental, untrained predictive-reasoning tools --
`axiom_predict_states`, `axiom_sample_trajectories`,
`axiom_align_generation` -- to an LLM host. In this mode **the host model is
the brain and axiom is its toolkit**, which is the sanctioned,
zero-API-cost way to combine your ChatGPT/Claude *subscription* with axiom
(you drive your own app; it calls axiom's tools). The exact count (17 in a
default build, 20 with the feature) is enforced by a test
(`tools_list_exposes_tools_with_schemas` in
`axiom_engine_rs/src/mcp_stdio.rs`), so it won't silently drift out of sync
with this doc again.

> **Want your AI agent to set this up for you?** See
> [`AGENT-SETUP.md`](AGENT-SETUP.md) for copy-paste prompts that make **Codex**
> (ChatGPT) or a **Claude** agent build, run, and connect Axiom end to end --
> including the Windows-build and `404 /mcp` gotchas. For **Cline** (VS Code),
> see [`CLINE-SETUP.md`](CLINE-SETUP.md). This page below is the transport
> reference.

## Claude Code plugin -- one-command install (recommended)

This repository is also a Claude Code **plugin marketplace**, so you can install
Axiom's MCP server without hand-editing any config file. From inside Claude Code:

```text
/plugin marketplace add fernandogarzaaa/AXIOM-AETHER
/plugin install axiom@axiom-aether
```

The plugin registers the `axiom` MCP server (`axiom --mode mcp`) for you.

**Prerequisite:** the `axiom` binary must be on your `PATH` -- the plugin
manifest declares the server, it does not compile the engine. Install it with
`pip install axiom-aether` (prebuilt binary, see the README's "Install"),
`scripts/install.sh` (Linux/macOS), `scripts/install.ps1` (Windows), or
`cargo install --path axiom_engine_rs`. (`pip install axiom-engine` is a
different package -- the pure-Python reference implementation -- and does not
ship the `axiom` binary.) Verify with `axiom --version` before installing the
plugin, then run `axiom init` once to install the model under `~/.axiom/`.

The server finds the model `axiom init` installed on its own. To pin a
different trained checkpoint, use the manual `.mcp.json` route below and
append `"--checkpoint", "/absolute/path/to/checkpoint.bin"` to `args` -- an
absolute path, because the host starts the server in whatever project is
open (see [Where the stdio server keeps its state](#where-the-stdio-server-keeps-its-state)).

Manifest files: [`.claude-plugin/plugin.json`](../.claude-plugin/plugin.json),
[`.claude-plugin/marketplace.json`](../.claude-plugin/marketplace.json), and a
drop-in [`.mcp.json`](../.mcp.json) at the repository root for clients that read
it directly. The root `.mcp.json` is kept schema-only (no comment keys) so a
strict client cannot reject it; setup notes live here instead. It requires the
`axiom` binary on `PATH`, same as the plugin.

## Claude Desktop / Claude Code / Cline -- works today (stdio)

Axiom's MCP server speaks JSON-RPC over **stdio**, the transport Claude Desktop,
Claude Code, and Cline use for local MCP servers.

**Claude Desktop** -- add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "axiom": {
      "command": "axiom",
      "args": ["--mode", "mcp"]
    }
  }
}
```

This uses the model `axiom init` installed under `~/.axiom/models/`. To pin
another checkpoint, add `"--checkpoint", "/absolute/path/to/checkpoint.bin"`.

**Claude Code** -- register the same server once, for every project:

```bash
claude mcp add --scope user axiom -- axiom --mode mcp
```

Claude Code starts the server in the project you have open; its memory and
task board still live under `~/.axiom/`, so the same memory follows you from
repo to repo.

**Cline (VS Code)** -- add to `cline_mcp_settings.json` (see
[`CLINE-SETUP.md`](CLINE-SETUP.md) for the full configuration):

```json
{
  "mcpServers": {
    "axiom": {
      "command": "axiom",
      "args": ["--mode", "mcp"]
    }
  }
}
```

Then ask Claude/Cline to "compress this repo with axiom" or "check this code for
drift" and it will call the tools.

## Where the stdio server keeps its state

`axiom --mode mcp` keeps its state per user, under `~/.axiom/`
(`%USERPROFILE%\.axiom` on Windows), whatever directory the host starts it in.
Each variable, when set, wins over the default:

| State | Default | Override |
|---|---|---|
| Memory (`axiom_remember` / `axiom_recall`) | `~/.axiom/memory/` | `AXIOM_MEMORY_DIR` |
| Task board (`axiom_post_task` ...) | `~/.axiom/tasks/` | `AXIOM_TASK_DIR` |
| Master vibe (`axiom_compress_path`) | `~/.axiom/axiom_master_vibe.bin` | `AXIOM_VIBE_PATH` |
| Small offline model (`axiom init`) | `~/.axiom/models/axiom_kernel_v1.safetensors` | `--checkpoint` |

Share a store only among clients you trust equally. Any client using it can
select a memory scope, list task channels and report a result for a claimed
task by ID. Project names, channels and agent labels organize the data. They
do not authenticate a caller. Use separate stores or OS accounts when clients
need different permissions.

Recall searches `personal` plus the requested project scope, including for
graph neighbors. The reader embeds stored text with its own model and caches
the vectors in memory. A first search may take longer when many records are
present. Without a usable query vector, search can still find exact text.
This also applies to notes saved by `axiom run` with `AXIOM_RUN_REMEMBER=1`.

The default master vibe preserves a compatible existing file. Different model
shapes can use separate files such as `axiom_master_vibe.l4-d256.bin`.
An explicit `AXIOM_VIBE_PATH` always selects that file. Compression reports an
error if it cannot save the session there.

When copying a trained checkpoint, keep its `<stem>.meta.json` alongside it
so `--checkpoint` can read its dimensions. For a named tokenizer, set
`AXIOM_TOKENIZER` or place it beside the checkpoint. The installed tokenizer
can also serve as a fallback when its name and vocabulary match.

The HTTP server (`axiom --mode server`, including its `/mcp` route) is
unchanged: it still resolves these paths relative to the directory it is
started in (`checkpoints/memory/`, `checkpoints/tasks/`,
`axiom_master_vibe.bin`), which the launch scripts rely on.

### Moving existing memory

Releases through 0.7.0 wrote memory and tasks under `checkpoints/` and
`axiom_master_vibe.bin` in the project root. Stop the old server so those
files stay still. From the root of each trusted project, run

```bash
axiom import-state
```

The command reads `checkpoints/memory/*.jsonl`, `checkpoints/tasks/*.jsonl`
and the master vibe. It writes to the same locations as the stdio server,
including any overrides in the table above. Leave the overrides unset to
import into `~/.axiom/`.

You can repeat the command. Each updated log is replaced atomically. A retry
can finish an exact prefix of a source history while preserving local edits
and deletions. Tasks merge by channel and ID. A completed task stays completed,
and a local claim can only be finished on the destination board. The first
master vibe wins.

Keep the original queue offline after import. The command leaves the source
files in place, so restarting workers on both copies can run a task twice.
Before restarting HTTP or other legacy workers, set their `AXIOM_TASK_DIR`
to the same absolute destination as stdio. Check `axiom_recall` and
`axiom_list_tasks` before archiving the originals.

To keep using a project-local store instead, set the variable to an absolute
path in the server's `env`, for example
`"env": {"AXIOM_MEMORY_DIR": "/home/me/work/repo/checkpoints/memory"}`.

## ChatGPT connector / Claude remote -- remote HTTP transport

ChatGPT connectors (and Claude *remote* connectors) need a **remote** MCP server
over HTTP, not local stdio. Axiom exposes one -- start the server with the
transport enabled:

```bash
AXIOM_MCP_HTTP=1 \
AXIOM_MCP_TOKEN=$(openssl rand -hex 24) \
axiom --mode server --host 0.0.0.0 --port 8080
```

This serves the **same MCP tools** as the stdio path at `/mcp`, sharing one
dispatch against the live pipeline:

- `POST /mcp` -- a JSON-RPC 2.0 request (`initialize`, `tools/list`, `tools/call`)
  returns the JSON-RPC response.
- `GET /mcp` -- an SSE stream (keep-alive) for Streamable-HTTP clients that open a
  stream for server-initiated messages.

> **Authenticate before exposing it.** `/mcp` lets a caller drive Axiom's tools
> (read/compress paths, memory, etc.), so set **`AXIOM_MCP_TOKEN`** to require an
> `Authorization: Bearer <token>` header on every `/mcp` request. If it is unset,
> `/mcp` is open and the server prints a warning -- only acceptable on a trusted
> local network. The HTTP MCP context uses the auto-bootstrapped model by default;
> point it at a trained checkpoint with `--checkpoint <path>` just like the stdio
> server.

Then expose the endpoint to ChatGPT (publicly or via a tunnel like `cloudflared`
/ `ngrok`) and add it as a **custom connector** pointing at `https://<host>/mcp`,
configuring the bearer token in the connector's auth settings.

Axiom also exposes the two tools ChatGPT's **standard** connector mode requires --
`search` and `fetch` -- as first-class aliases over its semantic memory:

- `search(query)` -> ranked memory hits as `{"results":[{"id","title","url"}]}`.
- `fetch(id)` -> the full record for a `search` result id as
  `{"id","title","text","url","metadata"}`.

Both tools advertise an `outputSchema` and return their payload in the MCP
result's `structuredContent` (with a JSON text mirror in `content`), so standard
ChatGPT / company-knowledge connectors can validate and read the structured
result, not just the text.

So Axiom works as a standard ChatGPT connector (not only Developer Mode). Axiom's
richer tools (`axiom_compress_path`, `axiom_evaluate_drift`, `axiom_expand`,
`axiom_remember`, `axiom_recall`, `axiom_forget`, `axiom_verify`,
`axiom_validate_epistemic`, `axiom_immunity`, `axiom_status`, plus the
inter-agent task board tools) remain available under **Developer Mode** (arbitrary
MCP tools).

> **Caveat (verify against current ChatGPT docs):** connector behavior must be
> tested against your live ChatGPT, so treat first-time setup as needing a quick
> smoke test -- the `search`/`fetch` contract ChatGPT expects can change.

## What this is *not*

This does not let axiom call ChatGPT/Claude's models for free -- MCP is the host
calling axiom's tools, not the reverse. For axiom-initiated generation, use a
[generation backend](BACKENDS.md) (local via OpenDrop, or a cloud API key).
# llmtap

**Local LLM Traffic Inspector, Deterministic Cache & A/B Benchmark Proxy (TUI)**

`llmtap` is a single-binary, 100% FOSS (`MIT OR Apache-2.0`), OpenAI-compatible local HTTP proxy (`http://127.0.0.1:8080/v1/...`) that sits in front of local model servers (`ollama`, `llama-server`, `mlx_lm.server`, `vllm`, or the built-in `llmtap mock-server`). It requires zero API keys, zero cloud accounts, and binds to loopback (`127.0.0.1`) by default.

## Features

- **Zero-buffering SSE Stream Tee**: Inspects upstream HTTP status before forwarding bytes, then streams every SSE chunk downstream immediately via `axum::body::Body::from_stream` while measuring exact TTFT, ITL p50/p95, tokens/sec, and reassembling fragmented `delta.tool_calls` (including repeated names, reused `index: 0`, and UTF-8 boundary splits).
- **Deterministic local SQLite cache (WAL mode)**: Canonicalizes JSON object keys recursively before SHA-256 hashing so reordered payloads produce identical cache hits (`X-LLMTap-Cache: HIT`, `< 5 ms` replay for both JSON and `text/event-stream` SSE). Supports `deterministic`, `all`, and `off` modes, TTL expiry, and LRU eviction.
- **Smart routing & health-checked failover**: Alias routing, `max_prompt_chars` short/long model switching, unknown model pass-through, background health probing, and safe pre-byte retry failover (never splices mid-stream responses or retries `4xx`).
- **Live `ratatui` inspector TUI**: Real-time header health pills, scrollable trace list with `/` fuzzy filter, 4 tabs (`[1] Conv`, `[2] Tools`, `[3] Raw`, `[4] Metrics`), live cache mode toggle (`c`), async replay picker (`r`), trace exporter (`e`), and panic-safe terminal restoration.
- **Side-by-side A/B benchmarker**: Runs warmup + measured streaming iterations across 2+ targets from a JSONL prompt suite and emits a terminal table, Markdown side-by-side report (`--out-md`), and JSON results (`--out-json`).
- **Built-in offline `mock-server`**: Zero-dependency OpenAI-compatible streaming server with configurable TTFT, tokens/sec, `--fail-every N`, and `--emit-tool-call`.

## Installation

Build from source with a stable Rust toolchain (`edition = "2021"`):

```bash
cargo build --release
./target/release/llmtap --help
```

Optionally install onto your `PATH`:

```bash
cargo install --path .
```

## Quickstart with Built-In `mock-server`

No GPU or external LLM server required.

**Terminal 1 — start the built-in mock server:**

```bash
./target/release/llmtap mock-server \
  --bind 127.0.0.1:11435 \
  --model mock-fast \
  --ttft-ms 80 \
  --tok-per-sec 60 \
  --emit-tool-call
```

**Terminal 2 — start `llmtap` proxy pointed at `mock-server`:**

```bash
cat > /tmp/llmtap-mock.toml <<'EOF'
[server]
bind = "127.0.0.1:8080"

[cache]
mode = "deterministic"
db_path = "/tmp/llmtap-mock.db"
max_entries = 5000
ttl_secs = 604800

[[backends]]
name = "mock"
base_url = "http://127.0.0.1:11435"
health_path = "/health"
timeout_ms = 60000

[[routes]]
alias = "fast"
primary = { backend = "mock", model = "mock-fast" }
EOF

# Launch with live TUI (add --headless for structured JSONL logs)
./target/release/llmtap serve --config /tmp/llmtap-mock.toml
```

**Terminal 3 — send OpenAI-compatible requests:**

```bash
# Deterministic request #1 -> X-LLMTap-Cache: MISS (~80ms+)
curl -i -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fast","temperature":0,"messages":[{"role":"user","content":"Say hello"}]}'

# Deterministic request #2 (reordered JSON keys) -> X-LLMTap-Cache: HIT (<5ms)
curl -i -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"content":"Say hello","role":"user"}],"temperature":0.0,"model":"fast"}'

# Zero-buffering SSE streaming request with tool-call reassembly
curl -N -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "fast",
    "stream": true,
    "messages": [{"role": "user", "content": "Call get_weather for Tunis."}],
    "tools": [{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
  }'
```

## Configuration (`llmtap.toml`)

Copy [llmtap.example.toml](./llmtap.example.toml) to `llmtap.toml`:

```toml
[server]
bind = "127.0.0.1:8080"

[cache]
mode = "deterministic"      # "deterministic" | "all" | "off"
db_path = "./llmtap.db"
max_entries = 5000
ttl_secs = 604800           # 7 days

[[backends]]
name = "ollama"
base_url = "http://127.0.0.1:11434"
health_path = "/api/tags"
timeout_ms = 60000

[[backends]]
name = "llamacpp"
base_url = "http://127.0.0.1:8081"
health_path = "/health"
timeout_ms = 60000

[[routes]]
alias = "fast"
primary = { backend = "ollama", model = "qwen2.5:1.5b" }
fallback = [{ backend = "llamacpp", model = "default" }]

[[routes]]
alias = "auto"
max_prompt_chars = 600
short_target = { backend = "ollama", model = "qwen2.5:1.5b" }
long_target = { backend = "ollama", model = "qwen2.5:7b" }
```

### Pairing with Ollama and `llama-server` (`llama.cpp`)

Start the proxy with the bundled example config:

```bash
./target/release/llmtap serve --config ./llmtap.example.toml
```

- **Ollama**: Run `ollama serve` on `127.0.0.1:11434` (`health_path = "/api/tags"`). Point any OpenAI SDK client at `base_url = "http://127.0.0.1:8080/v1"`. Unknown model names pass through directly to the first configured backend.
- **`llama-server` (`llama.cpp`)**: Run `llama-server -m ./model.gguf --port 8081` (`health_path = "/health"`). Configure it as a primary or fallback backend in `llmtap.toml`.
- **Loopback safety**: `llmtap` refuses non-loopback bind addresses (such as `0.0.0.0:8080` or `[::]:8080`) unless `--allow-lan` is explicitly passed.

## Supported Endpoints & Custom Headers

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Streaming (`stream: true` SSE) and non-streaming JSON chat completions |
| `POST /v1/completions` | Legacy prompt completions (streaming + non-streaming) |
| `POST /v1/embeddings` | Transparent embeddings pass-through with trace/cache logging |
| `GET /v1/models` | Aggregates route aliases + models from healthy backends |
| `GET /healthz` | Returns proxy version, uptime, live cache stats, and per-backend health |

| Header | Direction | Meaning |
| --- | --- | --- |
| `X-LLMTap-Trace-Id` | Response | Unique trace ID persisted in SQLite |
| `X-LLMTap-Backend` | Response | Winning backend name |
| `X-LLMTap-Model` | Response | Resolved upstream model name |
| `X-LLMTap-Cache` | Response | `HIT`, `MISS`, or `BYPASS` |
| `X-LLMTap-TTFT-Ms` | Response | Time-to-first-token ms (non-streaming 2xx responses) |
| `X-LLMTap-Cache-Force: 1` | Request | Forces caching in `deterministic` mode |
| `X-LLMTap-Cache-Bypass: 1` | Request | Bypasses cache read/write in `deterministic` and `all` modes |

## CLI Reference

```bash
# 1. Start the proxy (live TUI by default, or --headless structured JSONL logging)
llmtap serve [--config ./llmtap.toml] [--bind 127.0.0.1:8080] \
  [--cache deterministic|all|off] [--headless] [--allow-lan] [--db-path ./llmtap.db]

# 2. Start the built-in offline mock OpenAI server
llmtap mock-server [--bind 127.0.0.1:11435] [--model mock-fast] \
  [--ttft-ms 80] [--tok-per-sec 60] [--fail-every 0] [--emit-tool-call] [--allow-lan]

# 3. Run a side-by-side A/B benchmark across 2+ targets
llmtap bench \
  --prompts ./examples/prompts.jsonl \
  --target a=http://127.0.0.1:11434,qwen2.5:1.5b \
  --target b=http://127.0.0.1:11434,qwen2.5:3b \
  --warmup 1 --runs 3 \
  --out-md ./ab-report.md --out-json ./ab-results.json

# 4. Inspect, export & replay saved traces
llmtap traces list [--limit 25] [--model <name>] [--tools-only] [--json] [--config <path>] [--db-path <path>]
llmtap traces show <trace-id> [--config <path>] [--db-path <path>]
llmtap traces export <trace-id> --format curl|json|md [--config <path>] [--db-path <path>]
llmtap replay <trace-id> [--backend <name>] [--model <name>] [--config <path>] [--db-path <path>]

# 5. Manage local SQLite cache
llmtap cache stats [--config <path>] [--db-path <path>]
llmtap cache clear [--older-than-days 7] [--config <path>] [--db-path <path>]
```

## Live TUI Guide

Launch `llmtap serve` in an interactive terminal to open the `ratatui` inspector (non-TTY invocations exit cleanly and suggest `--headless`).

### Tabs

- `[1] Conv` — Formatted system, user, assistant, and tool conversation view (including multimodal parts and history tool calls).
- `[2] Tools` — Reassembled emitted tool calls with pretty-printed JSON arguments (invalid JSON highlighted in **red**) plus declared request function schemas.
- `[3] Raw` — Metadata, redacted headers, and pretty-printed request/response JSON with clamped scrolling.
- `[4] Metrics` — Rolling TTFT and tokens/sec `Sparkline` charts per model plus global cache hit rate and estimated inference seconds saved.

### Keybindings

| Key | Action |
| --- | --- |
| `1` – `4` | Switch detail tab |
| `j` / `k` or `↓` / `↑` | Select trace |
| `J` / `K` / `PageDown` / `PageUp` | Scroll active detail pane |
| `/` | Live fuzzy filter across model, backend, prompt text, and tool names (`Esc` clears) |
| `r` | Open replay picker (same backend or alternate backend/custom model, runs async) |
| `c` | Cycle cache mode live (`deterministic` → `all` → `off`) |
| `e` | Export selected trace to a timestamped local file (`curl` / `json` / `md`) |
| `q` / `Ctrl-C` | Clean exit (restores terminal state via panic hook) |

## A/B Benchmarking Workflow

See [examples/prompts.jsonl](./examples/prompts.jsonl) for a sample suite covering plain chat, `expect_json: true`, `expect_tool` with OpenAI function schemas, and legacy `prompt` entries.

```bash
# Start two local models (or two mock-server instances on different ports)
./target/release/llmtap mock-server --bind 127.0.0.1:11435 --model mock-fast --ttft-ms 50 --tok-per-sec 80 --emit-tool-call
./target/release/llmtap mock-server --bind 127.0.0.1:11436 --model mock-slow --ttft-ms 150 --tok-per-sec 30 --emit-tool-call

# Run benchmark (sends X-LLMTap-Cache-Bypass: 1 so measurements are never cached)
./target/release/llmtap bench \
  --prompts ./examples/prompts.jsonl \
  --target fast=http://127.0.0.1:11435,mock-fast \
  --target slow=http://127.0.0.1:11436,mock-slow \
  --warmup 1 --runs 3 \
  --out-md ./ab-report.md \
  --out-json ./ab-results.json
```

The generated Markdown report contains a Summary Comparison table (median & p95 TTFT, median tok/s, median total latency, average length, JSON/tool pass rates) and per-prompt side-by-side output comparisons.

## Architecture Overview

```text
OpenAI-compatible client (curl / SDK)
                │
                ▼
┌──────────────────────────────────────────┐
│ llmtap Axum Proxy (127.0.0.1:8080)       │
│  ├─ config.rs   TOML + loopback guard    │
│  ├─ router.rs   Aliases, length, health  │
│  ├─ storage.rs  SQLite WAL + SHA-256 LRU │
│  ├─ sse.rs      Zero-buffer SSE tee      │
│  ├─ metrics.rs  Rolling ring buffers     │
│  ├─ tui.rs      ratatui 4-tab inspector  │
│  ├─ bench.rs    A/B JSONL runner/reports │
│  └─ mock_server.rs Offline mock backend  │
└──────────────────────────────────────────┘
                │
                ▼
   ollama / llama-server / mlx_lm.server / mock-server
```

- All SQLite (`rusqlite` bundled) operations run in WAL mode (`busy_timeout=5000`, `synchronous=NORMAL`) offloaded via `tokio::task::spawn_blocking`.
- In TUI mode, no stdout/stderr tracing subscriber is installed, terminal events are polled on a dedicated OS thread, and a panic hook restores raw mode and alternate screen.

## Development & Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

License: `MIT OR Apache-2.0`.

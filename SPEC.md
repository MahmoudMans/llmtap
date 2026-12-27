# llmtap — Local LLM Traffic Inspector, Cache & A/B Benchmark Proxy (TUI)

| Field | Value |
| --- | --- |
| Repository folder name | `llmtap` |
| Crate name | `llmtap` |
| Quick setup | `mkdir llmtap && cd llmtap && cargo init --name llmtap` |
| Language | Rust (Edition 2021 / 2024, stable toolchain via rustup) |
| License & Cost | 100% FOSS (MIT / Apache-2.0 crates), $0, zero API keys, zero cloud accounts |
| Platform | macOS & Linux (`127.0.0.1` loopback by default, 100% local & offline) |
| Domain | AI Developer Tooling / Local Proxy / Observability / Benchmarking |

## 1. Vision, Goals & Non-Goals

### Vision

`llmtap` is a single-binary, OpenAI-compatible local HTTP proxy (`http://127.0.0.1:8080/v1/...`) that sits in front of your free local model servers (`ollama`, `llama-server`, `mlx_lm.server`, `vllm`, or its built-in `llmtap mock-server`). While staying completely transparent to your client code, it gives you:

- **Real-time payload inspection**: View full prompts, system instructions, fragmented streaming tool calls, and raw JSON inside a crisp `ratatui` TUI.
- **Streaming performance telemetry**: Measure exact TTFT (Time-To-First-Token), inter-token latency (p50/p95), tokens/sec, and context sizes via a zero-buffering SSE Stream Tee.
- **Deterministic local SQLite caching**: Replay identical low-temperature/seeded dev requests instantaneously (< 5 ms, `X-LLMTap-Cache: HIT`) without re-running local inference.
- **Smart routing & health-checked failover**: Alias model names, route short vs. long prompts across different local models, and fall back automatically if a backend is down.
- **Side-by-side A/B benchmarking**: Run a local `prompts.jsonl` suite across two local quantizations or models and emit a Markdown comparison report (TTFT, tok/s, JSON/tool-call pass rate, side-by-side outputs).

### Goals

- Zero latency overhead on streaming: Forward every SSE chunk downstream the instant it arrives—never buffer the full completion before replying.
- Zero paid APIs or cloud dependencies: Built specifically for local/offline LLM runtimes (`127.0.0.1`).
- Instant demos & CI testing: Ships a built-in OpenAI-compatible `llmtap mock-server` simulating token streaming, configurable TTFT/speed, tool calls, and transient failures so everything runs and tests with zero external services installed.
- Single-file local persistence: Embedded SQLite (WAL mode via `rusqlite` bundled) stores both request traces and cached responses.

### Non-Goals (v1.0)

- Not an LLM inference engine itself (pairs cleanly with `ollama`, `llama-server`, `mlx_lm.server`, or your own `ggufkit`!).
- Not a multi-tenant cloud SaaS gateway, billing platform, or internet-facing reverse proxy.
- Does not require any cloud API keys or telemetry uploads.

## 2. 100% Free & Open-Source Stack (`Cargo.toml` Blueprint)

```toml
[package]
name = "llmtap"
version = "0.1.0"
edition = "2021"
license = "MIT OR Apache-2.0"

[dependencies]
# Async HTTP proxy & SSE streaming
tokio = { version = "1", features = ["full"] }
axum = "0.7"
reqwest = { version = "0.12", default-features = false, features = ["rustls-tls", "stream", "json"] }
futures-util = "0.3"
bytes = "1"
# Embedded SQLite cache & trace store
rusqlite = { version = "0.32", features = ["bundled"] }
# TUI, CLI, config, hashing & observability
ratatui = "0.29"
crossterm = "0.28"
clap = { version = "4", features = ["derive"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
toml = "0.8"
sha2 = "0.10"
hex = "0.4"
chrono = { version = "0.4", features = ["serde"] }
tracing = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter"] }
thiserror = "2"

[dev-dependencies]
tempfile = "3"
assert_cmd = "2"
predicates = "3"
```

## 3. System Architecture

Local OpenAI-compatible client → `llmtap` Axum HTTP proxy (`127.0.0.1:8080`) → smart router & health-checked failover → local LLM backends (`ollama`, `llama-server`, `mlx_lm.server`, `vllm`, or `llmtap mock-server`). A zero-buffering SSE Stream Tee feeds metrics/traces to SQLite (WAL mode) and the live `ratatui` TUI in parallel with forwarding raw bytes downstream.

## 4. Core Requirements & Technical Specifications

### 4.1 Declarative Configuration (`llmtap.toml`) & Loopback Safety

- Default bind address: `127.0.0.1:8080` (refuses `0.0.0.0` unless `--allow-lan` is explicitly passed).
- Example `llmtap.example.toml`:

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

### 4.2 OpenAI-Compatible Proxy & Zero-Buffering SSE Stream Tee (`src/proxy.rs`, `src/sse.rs`)

#### Supported Endpoints

- `POST /v1/chat/completions` — Full streaming (`"stream": true`, SSE) and non-streaming JSON.
- `POST /v1/completions` — Legacy prompt completions (streaming + non-streaming).
- `POST /v1/embeddings` — Transparent pass-through with latency/token logging.
- `GET /v1/models` — Aggregates configured route aliases plus models reported by healthy backends.
- `GET /healthz` — Returns proxy uptime, cache stats, and per-backend health status JSON.

#### Custom Response Headers

- `X-LLMTap-Trace-Id`: Unique trace identifier (`u64` or UUID-short).
- `X-LLMTap-Backend`: Selected backend name (e.g., `ollama`).
- `X-LLMTap-Model`: Resolved upstream model name.
- `X-LLMTap-Cache`: `HIT` or `MISS` (or `BYPASS` when cache mode is `off`).
- `X-LLMTap-TTFT-Ms`: Time to first token (included on non-streaming responses and logged on streaming).

#### Zero-Buffering SSE Stream Tee Rules

- Record `req_start = Instant::now()` before sending upstream request.
- Wrap the upstream byte stream: immediately yield every raw `Bytes` chunk downstream to the client while feeding a copy into an incremental line-buffered SSE parser (`data: <json>\n\n` until `data: [DONE]`).
- On the first non-empty `delta.content` or `delta.tool_calls` chunk, record `ttft_ms = req_start.elapsed().as_millis()`.
- Track inter-token chunk timestamps to compute p50 / p95 inter-token latency (ITL).
- Reassemble fragmented `delta.tool_calls`: Accumulate `index`, `id`, `function.name`, and concatenated `function.arguments` fragments into complete pretty-printable tool call objects.
- Record token counts: prefer upstream `usage.{prompt_tokens, completion_tokens}` when returned (e.g., `stream_options.include_usage`), otherwise compute an honest estimated token count (~bytes / 4 or SSE chunk count, explicitly marked `usage_estimated = true`).
- On stream completion (`[DONE]` or clean EOF), commit the full trace and (if cache-eligible and HTTP 200) persist the raw SSE chunk list into SQLite.

### 4.3 Deterministic Local SQLite Prompt Cache & Trace Store (`src/storage.rs`)

Single embedded SQLite database in WAL mode (`llmtap.db`).

#### Canonical Cache Key

```text
cache_key = SHA-256(
    resolved_backend_or_alias || "\0" ||
    resolved_model            || "\0" ||
    is_stream                 || "\0" ||
    canonical_sorted_json({ messages/prompt, tools, tool_choice, response_format, max_tokens, temperature, top_p, seed, stop })
)
```

(Sorting JSON object keys canonically ensures `{ "model": "a", "temperature": 0 }` and `{ "temperature": 0, "model": "a" }` produce the exact same cache hit!)

#### Cache Modes

- `deterministic` (default): Caches requests when `temperature == 0.0`, OR explicit `seed` is provided, OR client sets header `X-LLMTap-Cache-Force: 1`. High-temperature creative calls bypass cache automatically unless forced.
- `all`: Caches every 200 OK request (unless header `X-LLMTap-Cache-Bypass: 1` is present).
- `off`: Never reads or writes cache (still records full traces!).
- Eviction: Respects `ttl_secs` and evicts least-recently-hit (`last_hit_at ASC`) rows when row count exceeds `max_entries`.

#### Schema

- `traces`: `id TEXT PK`, `ts TEXT`, `backend TEXT`, `model TEXT`, `endpoint TEXT`, `stream INTEGER`, `cache_hit INTEGER`, `status_code INTEGER`, `ttft_ms REAL`, `total_ms REAL`, `itl_p50_ms REAL`, `itl_p95_ms REAL`, `prompt_tokens INTEGER`, `completion_tokens INTEGER`, `usage_estimated INTEGER`, `tok_per_sec REAL`, `has_tool_calls INTEGER`, `request_json TEXT`, `response_json TEXT`, `assembled_text TEXT`, `tool_calls_json TEXT`, `error_msg TEXT`.
- `cache`: `cache_key TEXT PK`, `model TEXT`, `is_stream INTEGER`, `response_headers_json TEXT`, `payload_blob BLOB`, `created_at INTEGER`, `last_hit_at INTEGER`, `hit_count INTEGER`.

(For cached streaming responses, store the recorded SSE chunks in `payload_blob` and replay them cleanly as `text/event-stream` immediately on hit!)

### 4.4 Smart Router & Health-Checked Fallback (`src/router.rs`)

- **Background health probe**: Lightweight periodic ping (`GET <health_path>`, default every 10s) maintaining each backend's Healthy / Unhealthy / LatencyMs state (shown live in the TUI header).
- **Alias & length routing**:
  - Resolves exact alias matches to `(backend, model)`.
  - Evaluates `max_prompt_chars` rules to route short prompts to a fast small model and long prompts to a larger local model.
  - Passes through unknown model names to the first configured default backend (zero friction with ad-hoc Ollama tags!).
- **Safe failover**:
  - Retries the next backend in `fallback` only if failure occurs before any response bytes were sent to the client (connection refused, DNS error, pre-byte timeout, or HTTP 500/502/503/504). Never splices half of backend A's response onto backend B's!

### 4.5 Live `ratatui` Inspector TUI (`src/tui.rs`)

```text
+-----------------------------------------------------------------------------+
| llmtap v0.1.0 | 127.0.0.1:8080 | ● ollama (12ms) ● llamacpp (down)          |
| cache: deterministic (42% hit, 18 saved) | reqs: 43 | avg tok/s: 54.2       |
+----------------------------------+------------------------------------------+
| Traces (/ filter)                | [1] Conv [2] Tools [3] Raw [4] Metrics   |
| > 14:22:08 qwen2.5:1.5b HIT 3ms  |  USER:                                   |
|   14:22:04 qwen2.5:7b   MS 210ms |   Summarize this stack trace in 2 lines. |
|   14:21:58 fast [TOOL]  MS 140ms |                                          |
|   14:21:41 auto->7b     MS 320ms |  ASSISTANT (qwen2.5:1.5b | 62 tok/s):    |
|                                  |   The panic comes from an out-of-bounds  |
|                                  |   slice index on line 42...              |
+----------------------------------+------------------------------------------+
| [1-4] tab  [/] search  [r] replay  [c] cache mode  [e] export  [q] quit     |
+----------------------------------+------------------------------------------+
```

#### 4 Detail Tabs

1. `[1] Conversation` — Clean formatted system / user / assistant / tool bubbles.
2. `[2] Tool Calls` — Lists declared function schemas plus reassembled model-emitted tool calls with pretty-printed JSON arguments (highlighting invalid JSON args in red!).
3. `[3] Raw JSON` — Full request & response JSON + HTTP headers.
4. `[4] Metrics` — Rolling TTFT and tokens/sec sparklines per model, plus total cache hits and estimated inference seconds saved.

#### Interactive Actions

- `/` live fuzzy filter across model, backend, prompt text, and tool name.
- `r` replay selected trace directly against the same backend OR a picked alternate local backend/model (instant visual comparison!).
- `c` cycle cache mode live (`deterministic` → `all` → `off`).
- `e` export selected trace as a reproducible `curl` command, raw JSON, or Markdown snippet.
- `q` quit cleanly (restores terminal state via panic hook).

### 4.6 Side-by-Side A/B Local Model Benchmarker (`src/bench.rs`)

Input format (`prompts.jsonl`, one JSON object per line):

```json
{"id": "json_extract", "messages": [{"role": "user", "content": "Return JSON with keys name and age for Ada, 36."}], "expect_json": true}
{"id": "tool_weather", "messages": [{"role": "user", "content": "Call get_weather for Tunis."}], "tools": [], "expect_tool": "get_weather"}
{"id": "short_code", "prompt": "Write a one-line Rust sum of a Vec<i32>."}
```

- Runs `--warmup` unrecorded requests (default 1) followed by `--runs` measured iterations (default 3) against each `--target <name=base_url,model>` spec (2 or more targets).
- Measures per target:
  - Median & p95 TTFT (ms)
  - Median tokens/sec
  - Median total latency (ms)
  - Average completion length (chars / tokens)
  - Valid-JSON pass rate (for `expect_json: true`)
  - Expected tool-call pass rate (for `expect_tool`)
- Outputs a crisp terminal summary plus `--out-md ab-report.md` (with side-by-side outputs!) and `--out-json ab-results.json`.

### 4.7 Built-In Local Mock LLM Server (`src/mock_server.rs`)

Run `llmtap mock-server` for zero-dependency offline demos and CI tests:

- Exposes `POST /v1/chat/completions` (both SSE streaming and JSON), `GET /v1/models`, and `GET /health`.
- Flags:
  - `--bind 127.0.0.1:11435`
  - `--model mock-fast`
  - `--ttft-ms 80`
  - `--tok-per-sec 60`
  - `--fail-every N` (returns HTTP 503 every Nth call to test failover!)
  - `--emit-tool-call` (streams fragmented multi-chunk `delta.tool_calls` JSON arguments when `tools` is present in the request—ideal for verifying stream reassembly!).

## 5. Complete CLI Reference

```text
# 1. Start the proxy with live ratatui TUI (or --headless JSONL logging)
llmtap serve [--config ./llmtap.toml] [--bind 127.0.0.1:8080] [--cache deterministic|all|off] [--headless]

# 2. Start the built-in offline mock OpenAI server
llmtap mock-server [--bind 127.0.0.1:11435] [--model mock-fast] [--ttft-ms 80] [--tok-per-sec 60] [--fail-every 0]

# 3. Run side-by-side A/B benchmark across 2+ local models
llmtap bench \
  --prompts ./examples/prompts.jsonl \
  --target a=http://127.0.0.1:11434,qwen2.5:1.5b \
  --target b=http://127.0.0.1:11434,qwen2.5:3b \
  --warmup 1 --runs 3 \
  --out-md ./ab-report.md --out-json ./ab-results.json

# 4. Inspect, export & replay saved traces
llmtap traces list [--limit 25] [--model <name>] [--tools-only] [--json]
llmtap traces show <trace-id>
llmtap traces export <trace-id> --format curl|json|md
llmtap replay <trace-id> [--backend <name>] [--model <name>]

# 5. Manage local SQLite cache
llmtap cache stats
llmtap cache clear [--older-than-days 7]
```

## 6. Repository & Module Structure

```text
llmtap/
├── Cargo.toml
├── SPEC.md
├── README.md
├── llmtap.example.toml
├── examples/
│   └── prompts.jsonl          # Sample A/B benchmark suite (text, JSON, tool calls)
├── src/
│   ├── main.rs                # Panic hook + CLI dispatch
│   ├── lib.rs                 # Reusable proxy/router/mock constructors for tests
│   ├── cli.rs                 # clap subcommands
│   ├── config.rs              # TOML config loader + loopback guard
│   ├── error.rs               # LlmtapError enum
│   ├── proxy.rs               # Axum handlers (/v1/chat/completions, /v1/models, /healthz)
│   ├── sse.rs                 # Incremental SSE parser, TTFT/ITL timer, tool_calls assembler
│   ├── router.rs              # Alias/length router, health prober, pre-byte failover
│   ├── storage.rs             # SQLite WAL store (traces + canonical-JSON cache + LRU/TTL)
│   ├── metrics.rs             # Rolling TTFT/tok/s stats & sparkline ring buffers
│   ├── tui.rs                 # Live ratatui inspector (4 tabs, replay, cache toggle, export)
│   ├── bench.rs               # A/B JSONL runner + Markdown/JSON report generator
│   └── mock_server.rs         # Built-in offline OpenAI-compatible streaming mock server
└── tests/
    ├── proxy_streaming.rs     # Zero-buffer SSE pass-through, TTFT, tool_calls reassembly
    ├── cache_behavior.rs      # Deterministic HIT/MISS, key canonicalization, temp bypass
    ├── failover_routing.rs    # Alias rewrite, length rule, backend-down automatic failover
    └── bench_e2e.rs           # A/B benchmark against 2 mock-servers + report verification
```

## 7. Step-by-Step Implementation Roadmap (7 Milestones)

| Milestone | Scope | Exit Criteria |
| --- | --- | --- |
| M1 — Config, Mock Server & Basic Proxy | `config.rs`, `error.rs`, `mock_server.rs`, `proxy.rs` (non-streaming `/v1/chat/completions`, `/v1/models`, `/healthz`). | Sending a `curl` OpenAI request to `llmtap serve` proxies cleanly to `llmtap mock-server` and returns valid JSON. |
| M2 — Zero-Buffering SSE Tee & Tool-Call Assembly | `sse.rs` incremental chunk forwarder, TTFT & ITL timers, fragmented `delta.tool_calls` reassembly. | Streaming tokens arrive in real time (verified by timestamps); fragmented tool calls reassemble into valid JSON. |
| M3 — SQLite Trace Store & Deterministic Cache | `storage.rs` (WAL, canonical sorted-JSON SHA-256 key, `deterministic`/`all`/`off`, TTL/LRU eviction, header flags), cache CLI commands. | Repeat `temp=0` call returns `X-LLMTap-Cache: HIT` in < 5 ms with identical SSE output; `temp=0.9` bypasses cache. |
| M4 — Smart Router & Health-Checked Failover | `router.rs` (aliases, `max_prompt_chars` routing, background health probe, safe pre-byte retry failover). | Killing primary mock backend fails over seamlessly to secondary backend with HTTP 200. |
| M5 — Live `ratatui` Inspector TUI | `metrics.rs`, `tui.rs` (live trace table, 4 tabs: Conv/Tools/Raw/Metrics, search, live cache toggle, replay, export). | TUI displays live streaming stats and sparklines without stalling proxy throughput; clean panic-safe exit. |
| M6 — A/B Benchmark Suite (`llmtap bench`) | `bench.rs` (warmup, multi-run medians/p95, JSON & tool-call checks, Markdown + JSON reports), `examples/prompts.jsonl`. | Running `llmtap bench` against two mock models produces accurate comparison table and side-by-side Markdown report. |
| M7 — CLI Trace Tools, Full Tests & Docs | `traces list/show/export`, `replay`, all 4 integration test files, clippy, `README.md` with Ollama/llama.cpp quickstart. | `cargo test`, `cargo clippy --all-targets -- -D warnings`, and `cargo fmt --check` all pass cleanly. |

## 8. Verification & Automated Testing Plan

### Automated Integration Tests (100% Offline via `mock-server`)

- `tests/proxy_streaming.rs`: Spins up an in-process `mock-server` (`--ttft-ms 80 --tok-per-sec 40 --emit-tool-call`) behind `llmtap` on ephemeral ports. Asserts first byte arrives well before full completion (proving zero buffering!), `ttft_ms >= 70`, and stored `tool_calls_json` contains the fully reassembled valid JSON arguments.
- `tests/cache_behavior.rs`:
  - Two requests with identical content but different JSON key order and `temperature: 0.0` → first is `MISS`, second is `HIT` (< 10 ms, byte-identical SSE/JSON payload).
  - Two identical requests with `temperature: 0.9` in `deterministic` mode → both return `MISS`.
  - `X-LLMTap-Cache-Force: 1` forces caching; `X-LLMTap-Cache-Bypass: 1` bypasses caching.
- `tests/failover_routing.rs`:
  - Configures alias `fast` with primary (returning HTTP 503) and fallback (healthy) → asserts client receives HTTP 200 and `X-LLMTap-Backend` matches the fallback.
  - Asserts short vs. long prompts hit `short_target` vs. `long_target` per `max_prompt_chars`.
- `tests/bench_e2e.rs`: Runs `llmtap bench` across two mock backends with differing TTFT/speeds (50 ms vs 150 ms) and verifies the generated Markdown report captures the faster backend accurately and validates JSON/tool-call pass rates.

### Quality Gate Commands

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

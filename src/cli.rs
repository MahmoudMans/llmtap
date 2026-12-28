use std::fmt::Write as _;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::Value;

use crate::config::CacheMode;
use crate::proxy::CompletedTrace;
use crate::sse::AssembledToolCall;
use crate::storage::StoredTrace;

#[derive(Debug, Parser)]
#[command(
    name = "llmtap",
    version,
    about = "Local LLM traffic inspector, cache & A/B benchmark proxy"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Start the OpenAI-compatible proxy with live TUI (or --headless logging)
    Serve(ServeArgs),
    /// Start the built-in offline OpenAI-compatible mock server
    MockServer(MockServerArgs),
    /// Run a side-by-side A/B benchmark across 2+ local model targets
    Bench(BenchArgs),
    /// Inspect and export recorded request traces
    Traces(TracesArgs),
    /// Replay a saved trace against the same or alternate backend/model
    Replay(ReplayArgs),
    /// Inspect or clear the local SQLite prompt cache
    Cache(CacheArgs),
}

#[derive(Debug, Clone, Args)]
pub struct ServeArgs {
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub bind: Option<String>,
    #[arg(long, value_enum)]
    pub cache: Option<CacheMode>,
    #[arg(long)]
    pub headless: bool,
    #[arg(long)]
    pub allow_lan: bool,
    #[arg(long)]
    pub db_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct MockServerArgs {
    #[arg(long, default_value = "127.0.0.1:11435")]
    pub bind: String,
    #[arg(long, default_value = "mock-fast")]
    pub model: String,
    #[arg(long, default_value_t = 80)]
    pub ttft_ms: u64,
    #[arg(long, default_value_t = 60)]
    pub tok_per_sec: u64,
    #[arg(long, default_value_t = 0)]
    pub fail_every: u64,
    #[arg(long)]
    pub emit_tool_call: bool,
    #[arg(long)]
    pub allow_lan: bool,
}

#[derive(Debug, Clone, Args)]
pub struct BenchArgs {
    #[arg(long)]
    pub prompts: PathBuf,
    #[arg(long, required = true)]
    pub target: Vec<String>,
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    #[arg(long, default_value_t = 3)]
    pub runs: usize,
    #[arg(long)]
    pub out_md: Option<PathBuf>,
    #[arg(long)]
    pub out_json: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct TracesArgs {
    #[command(subcommand)]
    pub command: TracesCommand,
}

#[derive(Debug, Clone, Subcommand)]
pub enum TracesCommand {
    /// List recorded traces
    List {
        #[arg(long, default_value_t = 25)]
        limit: usize,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        tools_only: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
    /// Show details for a single trace
    Show {
        trace_id: String,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
    /// Export a trace as curl, JSON, or Markdown
    Export {
        trace_id: String,
        #[arg(long, value_enum)]
        format: ExportFormat,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ExportFormat {
    Curl,
    Json,
    Md,
}

#[derive(Debug, Clone, Args)]
pub struct ReplayArgs {
    pub trace_id: String,
    #[arg(long)]
    pub backend: Option<String>,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub db_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct CacheArgs {
    #[command(subcommand)]
    pub command: CacheCommand,
}

#[derive(Debug, Clone, Subcommand)]
pub enum CacheCommand {
    /// Display SQLite cache statistics
    Stats {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
    /// Delete cached responses (all or older than N days)
    Clear {
        #[arg(long)]
        older_than_days: Option<u64>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
}

fn fmt_opt_latency(ms: Option<f64>) -> String {
    match ms {
        Some(v) if v.is_finite() => format!("{v:.1}ms"),
        Some(_) => "-".to_string(),
        None => "--".to_string(),
    }
}

fn fmt_opt_speed(tps: Option<f64>) -> String {
    match tps {
        Some(v) if v.is_finite() => format!("{v:.1}"),
        Some(_) => "-".to_string(),
        None => "--".to_string(),
    }
}

fn pretty_json_or_raw(raw: &str) -> String {
    serde_json::from_str::<Value>(raw)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok())
        .unwrap_or_else(|| raw.to_string())
}

fn fit_cell(value: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = value.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// Formats stored traces into a clean aligned terminal table for `llmtap traces list`.
pub fn format_traces_table(traces: &[StoredTrace]) -> String {
    if traces.is_empty() {
        return "No traces found.\n".to_string();
    }

    struct RowCells {
        id: String,
        ts: String,
        backend: String,
        model: String,
        status: String,
        cache: &'static str,
        ttft: String,
        total: String,
        tps: String,
        tools: &'static str,
        endpoint: String,
    }

    let raw_rows: Vec<RowCells> = traces
        .iter()
        .map(|trace| RowCells {
            id: trace.id.clone(),
            ts: trace.ts.chars().take(19).collect(),
            backend: trace.backend.clone(),
            model: trace.model.clone(),
            status: trace.status_code.to_string(),
            cache: if trace.cache_hit { "HIT" } else { "MISS" },
            ttft: fmt_opt_latency(trace.ttft_ms),
            total: fmt_opt_latency(Some(trace.total_ms)),
            tps: fmt_opt_speed(trace.tok_per_sec),
            tools: if trace.has_tool_calls { "yes" } else { "-" },
            endpoint: trace.endpoint.clone(),
        })
        .collect();

    let id_w = raw_rows
        .iter()
        .map(|r| r.id.chars().count())
        .max()
        .unwrap_or(0)
        .max("ID".len())
        .clamp(16, 24);
    let ts_w = 19usize;
    let backend_w = raw_rows
        .iter()
        .map(|r| r.backend.chars().count())
        .max()
        .unwrap_or(0)
        .max("Backend".len())
        .clamp(8, 20);
    let model_w = raw_rows
        .iter()
        .map(|r| r.model.chars().count())
        .max()
        .unwrap_or(0)
        .max("Model".len())
        .clamp(12, 28);
    let status_w = raw_rows
        .iter()
        .map(|r| r.status.chars().count())
        .max()
        .unwrap_or(0)
        .max("Status".len());
    let cache_w = 5usize;
    let ttft_w = raw_rows
        .iter()
        .map(|r| r.ttft.chars().count())
        .max()
        .unwrap_or(0)
        .max(9);
    let total_w = raw_rows
        .iter()
        .map(|r| r.total.chars().count())
        .max()
        .unwrap_or(0)
        .max(9);
    let tps_w = raw_rows
        .iter()
        .map(|r| r.tps.chars().count())
        .max()
        .unwrap_or(0)
        .max(7);
    let tools_w = 5usize;
    let endpoint_w = raw_rows
        .iter()
        .map(|r| r.endpoint.chars().count())
        .max()
        .unwrap_or(0)
        .max("Endpoint".len());

    let total_width = id_w
        + ts_w
        + backend_w
        + model_w
        + status_w
        + cache_w
        + ttft_w
        + total_w
        + tps_w
        + tools_w
        + endpoint_w
        + 10;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<id_w$} {:<ts_w$} {:<backend_w$} {:<model_w$} {:>status_w$} {:<cache_w$} {:>ttft_w$} {:>total_w$} {:>tps_w$} {:<tools_w$} Endpoint",
        "ID", "Timestamp", "Backend", "Model", "Status", "Cache", "TTFT", "Total", "Tok/s", "Tools"
    );
    let _ = writeln!(out, "{}", "-".repeat(total_width));

    for row in raw_rows {
        let id = fit_cell(&row.id, id_w);
        let backend = fit_cell(&row.backend, backend_w);
        let model = fit_cell(&row.model, model_w);
        let _ = writeln!(
            out,
            "{id:<id_w$} {:<ts_w$} {backend:<backend_w$} {model:<model_w$} {:>status_w$} {:<cache_w$} {:>ttft_w$} {:>total_w$} {:>tps_w$} {:<tools_w$} {}",
            row.ts, row.status, row.cache, row.ttft, row.total, row.tps, row.tools, row.endpoint
        );
    }

    out
}

/// Formats a single stored trace with full metadata, JSON payloads, assembled text, and tool calls
/// for `llmtap traces show`.
pub fn format_trace_detail(trace: &StoredTrace) -> String {
    let mut out = String::new();
    let cache = if trace.cache_hit { "HIT" } else { "MISS" };
    let est = if trace.usage_estimated { " (est)" } else { "" };

    let _ = writeln!(out, "Trace ID:    {}", trace.id);
    let _ = writeln!(out, "Timestamp:   {}", trace.ts);
    let _ = writeln!(out, "Endpoint:    {}", trace.endpoint);
    let _ = writeln!(out, "Backend:     {}", trace.backend);
    let _ = writeln!(out, "Model:       {}", trace.model);
    let _ = writeln!(out, "Status:      {}", trace.status_code);
    let _ = writeln!(out, "Stream:      {}", trace.stream);
    let _ = writeln!(out, "Cache:       {cache}");
    let _ = writeln!(out, "TTFT:        {}", fmt_opt_latency(trace.ttft_ms));
    let _ = writeln!(
        out,
        "Total:       {}",
        fmt_opt_latency(Some(trace.total_ms))
    );
    let _ = writeln!(
        out,
        "ITL p50/p95: {} / {}",
        fmt_opt_latency(trace.itl_p50_ms),
        fmt_opt_latency(trace.itl_p95_ms)
    );
    let _ = writeln!(
        out,
        "Tokens:      {} prompt / {} completion{est}",
        trace.prompt_tokens, trace.completion_tokens
    );
    let _ = writeln!(
        out,
        "Throughput:  {} tok/s",
        fmt_opt_speed(trace.tok_per_sec)
    );
    if let Some(ref err_msg) = trace.error_msg {
        let _ = writeln!(out, "Error:       {err_msg}");
    }

    let _ = writeln!(out, "\n--- Request JSON ---");
    let _ = writeln!(out, "{}", pretty_json_or_raw(&trace.request_json));

    if !trace.assembled_text.is_empty() {
        let _ = writeln!(out, "\n--- Assembled Output ---");
        let _ = writeln!(out, "{}", trace.assembled_text);
    }

    if let Some(ref tc_json) = trace.tool_calls_json {
        let _ = writeln!(out, "\n--- Tool Calls ---");
        match serde_json::from_str::<Vec<AssembledToolCall>>(tc_json) {
            Ok(calls) if !calls.is_empty() => {
                for tc in calls {
                    let validity = if tc.arguments_valid_json {
                        "valid JSON"
                    } else {
                        "INVALID JSON"
                    };
                    let _ = writeln!(
                        out,
                        "#{} {} ({}) [{validity}]",
                        tc.index, tc.function.name, tc.id
                    );
                    let _ = writeln!(out, "{}", tc.pretty_arguments());
                }
            }
            _ => {
                let _ = writeln!(out, "{}", pretty_json_or_raw(tc_json));
            }
        }
    }

    if let Some(ref resp_json) = trace.response_json {
        let _ = writeln!(out, "\n--- Response JSON ---");
        let _ = writeln!(out, "{}", pretty_json_or_raw(resp_json));
    }

    out
}

fn fmt_delta_ms(orig: Option<f64>, replay: Option<f64>) -> String {
    match (orig, replay) {
        (Some(o), Some(r)) if o.is_finite() && r.is_finite() => {
            let diff = r - o;
            if diff.is_finite() {
                format!("{diff:+.1}ms")
            } else {
                "-".to_string()
            }
        }
        (Some(_), Some(_)) => "-".to_string(),
        _ => "--".to_string(),
    }
}

fn fmt_delta_tps(orig: Option<f64>, replay: Option<f64>) -> String {
    match (orig, replay) {
        (Some(o), Some(r)) if o.is_finite() && r.is_finite() => {
            let diff = r - o;
            if diff.is_finite() {
                format!("{diff:+.1}")
            } else {
                "-".to_string()
            }
        }
        (Some(_), Some(_)) => "-".to_string(),
        _ => "--".to_string(),
    }
}

/// Formats a side-by-side comparison between an original trace and its replayed execution.
pub fn format_replay_report(original: &CompletedTrace, replayed: &CompletedTrace) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Replayed Trace: {} (from {})",
        replayed.id, original.id
    );
    let _ = writeln!(
        out,
        "Target:         {} / {} (original: {} / {})",
        replayed.backend, replayed.model, original.backend, original.model
    );
    let _ = writeln!(
        out,
        "Status:         HTTP {} (original: HTTP {})",
        replayed.status_code, original.status_code
    );
    let _ = writeln!(
        out,
        "\n{:<18} {:>12} {:>12} {:>12}",
        "Metric", "Original", "Replay", "Delta"
    );
    let _ = writeln!(out, "{}", "-".repeat(57));
    let _ = writeln!(
        out,
        "{:<18} {:>12} {:>12} {:>12}",
        "TTFT",
        fmt_opt_latency(original.ttft_ms),
        fmt_opt_latency(replayed.ttft_ms),
        fmt_delta_ms(original.ttft_ms, replayed.ttft_ms)
    );
    let _ = writeln!(
        out,
        "{:<18} {:>12} {:>12} {:>12}",
        "Total",
        fmt_opt_latency(Some(original.total_ms)),
        fmt_opt_latency(Some(replayed.total_ms)),
        fmt_delta_ms(Some(original.total_ms), Some(replayed.total_ms))
    );
    let _ = writeln!(
        out,
        "{:<18} {:>12} {:>12} {:>12}",
        "Throughput (tok/s)",
        fmt_opt_speed(original.tok_per_sec),
        fmt_opt_speed(replayed.tok_per_sec),
        fmt_delta_tps(original.tok_per_sec, replayed.tok_per_sec)
    );
    let token_delta =
        i128::from(replayed.completion_tokens) - i128::from(original.completion_tokens);
    let _ = writeln!(
        out,
        "{:<18} {:>12} {:>12} {:>+12}",
        "Completion tokens", original.completion_tokens, replayed.completion_tokens, token_delta
    );

    let same_output = original.assembled_text == replayed.assembled_text
        && original.tool_calls_json == replayed.tool_calls_json;
    let _ = writeln!(
        out,
        "\nOutput diff:    {}",
        if same_output { "IDENTICAL" } else { "CHANGED" }
    );

    if let Some(ref err_msg) = replayed.error_msg {
        let _ = writeln!(out, "Error:          {err_msg}");
    }

    if !same_output && !original.assembled_text.is_empty() {
        let _ = writeln!(out, "\n--- Original Output ---");
        let _ = writeln!(out, "{}", original.assembled_text);
    }

    if !replayed.assembled_text.is_empty() {
        let _ = writeln!(out, "\n--- Replay Output ---");
        let _ = writeln!(out, "{}", replayed.assembled_text);
    }

    if !replayed.tool_calls.is_empty() {
        let _ = writeln!(out, "\n--- Replay Tool Calls ---");
        for tc in &replayed.tool_calls {
            let validity = if tc.arguments_valid_json {
                "valid JSON"
            } else {
                "INVALID JSON"
            };
            let _ = writeln!(
                out,
                "#{} {} ({}) [{validity}]",
                tc.index, tc.function.name, tc.id
            );
            let _ = writeln!(out, "{}", tc.pretty_arguments());
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_serve_flags() {
        let cli = Cli::try_parse_from([
            "llmtap",
            "serve",
            "--config",
            "./llmtap.toml",
            "--bind",
            "127.0.0.1:9000",
            "--cache",
            "all",
            "--headless",
            "--allow-lan",
            "--db-path",
            "./tmp.db",
        ])
        .expect("serve parses");

        let Commands::Serve(args) = cli.command else {
            panic!("expected Serve command");
        };
        assert_eq!(args.config, Some(PathBuf::from("./llmtap.toml")));
        assert_eq!(args.bind.as_deref(), Some("127.0.0.1:9000"));
        assert_eq!(args.cache, Some(CacheMode::All));
        assert!(args.headless);
        assert!(args.allow_lan);
        assert_eq!(args.db_path, Some(PathBuf::from("./tmp.db")));
    }

    #[test]
    fn parses_mock_server_defaults_and_overrides() {
        let defaults = Cli::try_parse_from(["llmtap", "mock-server"]).expect("defaults parse");
        let Commands::MockServer(args) = defaults.command else {
            panic!("expected MockServer command");
        };
        assert_eq!(args.bind, "127.0.0.1:11435");
        assert_eq!(args.model, "mock-fast");
        assert_eq!(args.ttft_ms, 80);
        assert_eq!(args.tok_per_sec, 60);
        assert_eq!(args.fail_every, 0);
        assert!(!args.emit_tool_call);
        assert!(!args.allow_lan);

        let custom = Cli::try_parse_from([
            "llmtap",
            "mock-server",
            "--bind",
            "127.0.0.1:12000",
            "--model",
            "m1",
            "--ttft-ms",
            "25",
            "--tok-per-sec",
            "120",
            "--fail-every",
            "3",
            "--emit-tool-call",
            "--allow-lan",
        ])
        .expect("custom parses");
        let Commands::MockServer(args) = custom.command else {
            panic!("expected MockServer command");
        };
        assert_eq!(args.fail_every, 3);
        assert!(args.emit_tool_call);
        assert!(args.allow_lan);
    }

    #[test]
    fn parses_bench_command() {
        let cli = Cli::try_parse_from([
            "llmtap",
            "bench",
            "--prompts",
            "./examples/prompts.jsonl",
            "--target",
            "a=http://127.0.0.1:11434,qwen2.5:1.5b",
            "--target",
            "b=http://127.0.0.1:11434,qwen2.5:3b",
            "--warmup",
            "2",
            "--runs",
            "5",
            "--out-md",
            "./ab-report.md",
            "--out-json",
            "./ab-results.json",
        ])
        .expect("bench parses");
        let Commands::Bench(args) = cli.command else {
            panic!("expected Bench command");
        };
        assert_eq!(args.target.len(), 2);
        assert_eq!(args.warmup, 2);
        assert_eq!(args.runs, 5);
        assert_eq!(args.out_md, Some(PathBuf::from("./ab-report.md")));
        assert_eq!(args.out_json, Some(PathBuf::from("./ab-results.json")));
    }

    #[test]
    fn parses_traces_replay_and_cache_commands() {
        let list = Cli::try_parse_from([
            "llmtap",
            "traces",
            "list",
            "--limit",
            "10",
            "--model",
            "mock-fast",
            "--tools-only",
            "--json",
        ])
        .expect("traces list parses");
        assert!(matches!(
            list.command,
            Commands::Traces(TracesArgs {
                command: TracesCommand::List {
                    limit: 10,
                    tools_only: true,
                    json: true,
                    ..
                }
            })
        ));

        let show =
            Cli::try_parse_from(["llmtap", "traces", "show", "abc-123"]).expect("show parses");
        assert!(matches!(
            show.command,
            Commands::Traces(TracesArgs {
                command: TracesCommand::Show { trace_id, .. }
            }) if trace_id == "abc-123"
        ));

        let export =
            Cli::try_parse_from(["llmtap", "traces", "export", "abc-123", "--format", "curl"])
                .expect("export parses");
        assert!(matches!(
            export.command,
            Commands::Traces(TracesArgs {
                command: TracesCommand::Export {
                    format: ExportFormat::Curl,
                    ..
                }
            })
        ));

        let replay = Cli::try_parse_from([
            "llmtap",
            "replay",
            "abc-123",
            "--backend",
            "ollama",
            "--model",
            "qwen2.5:7b",
        ])
        .expect("replay parses");
        assert!(matches!(replay.command, Commands::Replay(_)));

        let stats = Cli::try_parse_from(["llmtap", "cache", "stats"]).expect("stats parses");
        assert!(matches!(
            stats.command,
            Commands::Cache(CacheArgs {
                command: CacheCommand::Stats { .. }
            })
        ));

        let clear = Cli::try_parse_from(["llmtap", "cache", "clear", "--older-than-days", "7"])
            .expect("clear parses");
        assert!(matches!(
            clear.command,
            Commands::Cache(CacheArgs {
                command: CacheCommand::Clear {
                    older_than_days: Some(7),
                    ..
                }
            })
        ));
    }

    #[test]
    fn parses_config_flag_on_traces_and_cache_subcommands() {
        let list = Cli::try_parse_from(["llmtap", "traces", "list", "--config", "./custom.toml"])
            .expect("traces list --config");
        assert!(matches!(
            list.command,
            Commands::Traces(TracesArgs {
                command: TracesCommand::List {
                    config: Some(ref p),
                    ..
                }
            }) if p == &PathBuf::from("./custom.toml")
        ));

        let show = Cli::try_parse_from([
            "llmtap",
            "traces",
            "show",
            "t-1",
            "--config",
            "./custom.toml",
        ])
        .expect("traces show --config");
        assert!(matches!(
            show.command,
            Commands::Traces(TracesArgs {
                command: TracesCommand::Show {
                    config: Some(ref p),
                    ..
                }
            }) if p == &PathBuf::from("./custom.toml")
        ));

        let export = Cli::try_parse_from([
            "llmtap",
            "traces",
            "export",
            "t-1",
            "--format",
            "curl",
            "--config",
            "./custom.toml",
        ])
        .expect("traces export --config");
        assert!(matches!(
            export.command,
            Commands::Traces(TracesArgs {
                command: TracesCommand::Export {
                    config: Some(ref p),
                    ..
                }
            }) if p == &PathBuf::from("./custom.toml")
        ));

        let stats = Cli::try_parse_from(["llmtap", "cache", "stats", "--config", "./custom.toml"])
            .expect("cache stats --config");
        assert!(matches!(
            stats.command,
            Commands::Cache(CacheArgs {
                command: CacheCommand::Stats {
                    config: Some(ref p),
                    ..
                }
            }) if p == &PathBuf::from("./custom.toml")
        ));

        let clear = Cli::try_parse_from(["llmtap", "cache", "clear", "--config", "./custom.toml"])
            .expect("cache clear --config");
        assert!(matches!(
            clear.command,
            Commands::Cache(CacheArgs {
                command: CacheCommand::Clear {
                    config: Some(ref p),
                    ..
                }
            }) if p == &PathBuf::from("./custom.toml")
        ));
    }

    #[test]
    fn formats_traces_table_and_detail_cleanly() {
        assert_eq!(format_traces_table(&[]), "No traces found.\n");

        let tc = AssembledToolCall::from_parts(
            0,
            "call_1".to_string(),
            "function".to_string(),
            "get_weather".to_string(),
            r#"{"city":"Tunis"}"#.to_string(),
        );
        let trace = StoredTrace {
            id: "abc-0001".to_string(),
            ts: "2026-12-28T01:02:03.456Z".to_string(),
            backend: "mock".to_string(),
            model: "mock-fast".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            stream: true,
            cache_hit: false,
            status_code: 200,
            ttft_ms: Some(45.2),
            total_ms: 150.7,
            itl_p50_ms: Some(20.0),
            itl_p95_ms: Some(25.0),
            prompt_tokens: 10,
            completion_tokens: 15,
            usage_estimated: true,
            tok_per_sec: Some(60.5),
            has_tool_calls: true,
            request_json: r#"{"model":"fast","messages":[{"role":"user","content":"weather"}]}"#
                .to_string(),
            response_json: None,
            assembled_text: String::new(),
            tool_calls_json: Some(serde_json::to_string(&vec![tc]).expect("tc json")),
            error_msg: Some("sample warning".to_string()),
        };

        let table = format_traces_table(std::slice::from_ref(&trace));
        assert!(table.contains("abc-0001"));
        assert!(table.contains("mock-fast"));
        assert!(table.contains("MISS"));
        assert!(table.contains("yes"));
        assert!(table.contains("45.2ms"));
        assert!(table.contains("60.5"));

        let detail = format_trace_detail(&trace);
        assert!(detail.contains("Trace ID:    abc-0001"));
        assert!(detail.contains("Error:       sample warning"));
        assert!(detail.contains("--- Request JSON ---"));
        assert!(detail.contains("--- Tool Calls ---"));
        assert!(detail.contains("#0 get_weather (call_1) [valid JSON]"));
        assert!(detail.contains("Tunis"));
    }

    #[test]
    fn shared_trace_export_formats_stored_trace_as_curl_json_and_md() {
        let tc = AssembledToolCall::from_parts(
            0,
            "call_exp".to_string(),
            "function".to_string(),
            "get_weather".to_string(),
            r#"{"city":"Tunis"}"#.to_string(),
        );
        let stored = StoredTrace {
            id: "exp-0001".to_string(),
            ts: "2026-12-28T01:02:03Z".to_string(),
            backend: "mock".to_string(),
            model: "mock-fast".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            stream: true,
            cache_hit: false,
            status_code: 200,
            ttft_ms: Some(30.0),
            total_ms: 120.0,
            itl_p50_ms: Some(15.0),
            itl_p95_ms: Some(20.0),
            prompt_tokens: 8,
            completion_tokens: 12,
            usage_estimated: false,
            tok_per_sec: Some(60.0),
            has_tool_calls: true,
            request_json: r#"{"model":"fast","stream":true,"messages":[{"role":"user","content":"it's sunny"}]}"#.to_string(),
            response_json: None,
            assembled_text: "Checking weather".to_string(),
            tool_calls_json: Some(serde_json::to_string(&vec![tc]).expect("tc json")),
            error_msg: None,
        };
        let completed = crate::proxy::CompletedTrace::from(stored);

        let curl =
            crate::tui::format_trace_export(&completed, "127.0.0.1:8080", ExportFormat::Curl);
        assert!(curl.contains("curl -sS -N -X POST 'http://127.0.0.1:8080/v1/chat/completions'"));
        assert!(curl.contains("it'\\''s sunny"));

        let json_out =
            crate::tui::format_trace_export(&completed, "127.0.0.1:8080", ExportFormat::Json);
        let parsed: Value = serde_json::from_str(&json_out).expect("valid exported json");
        assert_eq!(parsed["id"], "exp-0001");
        assert_eq!(parsed["tool_calls"][0]["function"]["name"], "get_weather");

        let md = crate::tui::format_trace_export(&completed, "127.0.0.1:8080", ExportFormat::Md);
        assert!(md.contains("# llmtap Trace `exp-0001`"));
        assert!(md.contains("## Tool Calls"));
        assert!(md.contains("get_weather"));
    }

    #[test]
    fn formats_replay_report_with_deltas_and_output_diff() {
        let base = StoredTrace {
            id: "orig-1".to_string(),
            ts: "2026-12-28T01:00:00Z".to_string(),
            backend: "slow".to_string(),
            model: "qwen2.5:7b".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            stream: false,
            cache_hit: false,
            status_code: 200,
            ttft_ms: Some(150.0),
            total_ms: 400.0,
            itl_p50_ms: None,
            itl_p95_ms: None,
            prompt_tokens: 10,
            completion_tokens: 20,
            usage_estimated: false,
            tok_per_sec: Some(50.0),
            has_tool_calls: false,
            request_json: "{}".to_string(),
            response_json: None,
            assembled_text: "original reply".to_string(),
            tool_calls_json: None,
            error_msg: None,
        };
        let original = CompletedTrace::from(base.clone());
        let mut replay_same = CompletedTrace::from(base);
        replay_same.id = "rep-1".to_string();
        replay_same.backend = "fast".to_string();
        replay_same.model = "qwen2.5:1.5b".to_string();
        replay_same.ttft_ms = Some(50.0);
        replay_same.total_ms = 200.0;
        replay_same.tok_per_sec = Some(80.0);
        replay_same.completion_tokens = 25;

        let same_report = format_replay_report(&original, &replay_same);
        assert!(same_report.contains("Replayed Trace: rep-1 (from orig-1)"));
        assert!(same_report.contains("-100.0ms"));
        assert!(same_report.contains("-200.0ms"));
        assert!(same_report.contains("+30.0"));
        assert!(same_report.contains("+5"));
        assert!(same_report.contains("Output diff:    IDENTICAL"));

        let mut replay_changed = replay_same;
        replay_changed.assembled_text = "different reply".to_string();
        let diff_report = format_replay_report(&original, &replay_changed);
        assert!(diff_report.contains("Output diff:    CHANGED"));
        assert!(diff_report.contains("--- Original Output ---"));
        assert!(diff_report.contains("original reply"));
        assert!(diff_report.contains("different reply"));
    }

    #[test]
    fn traces_table_aligns_columns_with_long_backend_and_model_names() {
        let make = |id: &str, backend: &str, model: &str, endpoint: &str| StoredTrace {
            id: id.to_string(),
            ts: "2026-12-28T01:02:03.456Z".to_string(),
            backend: backend.to_string(),
            model: model.to_string(),
            endpoint: endpoint.to_string(),
            stream: false,
            cache_hit: false,
            status_code: 200,
            ttft_ms: Some(45.2),
            total_ms: 150.7,
            itl_p50_ms: None,
            itl_p95_ms: None,
            prompt_tokens: 10,
            completion_tokens: 15,
            usage_estimated: false,
            tok_per_sec: Some(60.5),
            has_tool_calls: false,
            request_json: "{}".to_string(),
            response_json: None,
            assembled_text: String::new(),
            tool_calls_json: None,
            error_msg: None,
        };

        let overlong_model = "qwen2.5-coder:14b-instruct-q4_k_m-extra-long";
        let utf8_model = "modèle-🚀-très-long-pour-vérifier-le-découpage-utf8";
        let rows = vec![
            make(
                "short-1",
                "fast_backend",
                "mock-fast",
                "/v1/chat/completions",
            ),
            make(
                "medium-2",
                "slow_backend",
                "qwen2.5-coder:14b-q4_k_m",
                "/v1/completions",
            ),
            make("long-3", "mock", overlong_model, "/v1/embeddings"),
            make("utf8-4", "mock", utf8_model, "/v1/chat/completions"),
        ];

        let table = format_traces_table(&rows);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 6, "expected header + separator + 4 data rows");

        let header = lines[0];
        let char_pos = |line: &str, needle: &str| {
            let byte_idx = line
                .find(needle)
                .unwrap_or_else(|| panic!("missing {needle:?} in {line:?}"));
            line[..byte_idx].chars().count()
        };
        let char_end = |line: &str, needle: &str| char_pos(line, needle) + needle.chars().count();

        let ts_col = char_pos(header, "Timestamp");
        let backend_col = char_pos(header, "Backend");
        let model_col = char_pos(header, "Model");
        let status_end = char_end(header, "Status");
        let cache_col = char_pos(header, "Cache");
        let ttft_end = char_end(header, "TTFT");
        let total_end = char_end(header, "Total");
        let tps_end = char_end(header, "Tok/s");
        let tools_col = char_pos(header, "Tools");
        let endpoint_col = char_pos(header, "Endpoint");

        let expected_width = lines[2..]
            .iter()
            .map(|l| l.chars().count())
            .max()
            .unwrap_or(0)
            .max(header.chars().count());
        assert_eq!(lines[1].chars().count(), expected_width);

        for row in &lines[2..] {
            assert_eq!(
                char_pos(row, "2026-12-28T01:02:03"),
                ts_col,
                "ts misaligned: {row:?}"
            );
            assert_eq!(
                char_end(row, "200"),
                status_end,
                "status misaligned: {row:?}"
            );
            assert_eq!(
                char_pos(row, "MISS"),
                cache_col,
                "cache misaligned: {row:?}"
            );
            assert_eq!(
                char_end(row, "45.2ms"),
                ttft_end,
                "ttft misaligned: {row:?}"
            );
            assert_eq!(
                char_end(row, "150.7ms"),
                total_end,
                "total misaligned: {row:?}"
            );
            assert_eq!(char_end(row, "60.5"), tps_end, "tok/s misaligned: {row:?}");
            assert_eq!(
                row.chars().nth(tools_col),
                Some('-'),
                "tools misaligned at col {tools_col}: {row:?}"
            );
            assert_eq!(
                char_pos(row, "/v1/"),
                endpoint_col,
                "endpoint misaligned: {row:?}"
            );
        }

        assert_eq!(char_pos(lines[2], "fast_backend"), backend_col);
        assert_eq!(char_pos(lines[3], "slow_backend"), backend_col);
        assert_eq!(char_pos(lines[3], "qwen2.5-coder:14b-q4_k_m"), model_col);

        let expected_truncated =
            format!("{}…", overlong_model.chars().take(27).collect::<String>());
        assert_eq!(expected_truncated.chars().count(), 28);
        assert!(
            lines[4].contains(&expected_truncated),
            "expected truncated overlong model {expected_truncated:?} in {:?}",
            lines[4]
        );
        let expected_utf8 = format!("{}…", utf8_model.chars().take(27).collect::<String>());
        assert!(
            lines[5].contains(&expected_utf8),
            "expected truncated utf8 model {expected_utf8:?} in {:?}",
            lines[5]
        );
    }

    #[test]
    fn replay_report_handles_large_u64_tokens_and_non_finite_metrics() {
        assert_eq!(fmt_opt_latency(None), "--");
        assert_eq!(fmt_opt_latency(Some(f64::NAN)), "-");
        assert_eq!(fmt_opt_latency(Some(f64::INFINITY)), "-");
        assert_eq!(fmt_opt_latency(Some(f64::NEG_INFINITY)), "-");
        assert_eq!(fmt_opt_speed(None), "--");
        assert_eq!(fmt_opt_speed(Some(f64::NAN)), "-");
        assert_eq!(fmt_opt_speed(Some(f64::INFINITY)), "-");
        assert_eq!(fmt_opt_speed(Some(f64::NEG_INFINITY)), "-");

        let make_trace =
            |id: &str, completion_tokens: u64, ttft_ms: Option<f64>, tok_per_sec: Option<f64>| {
                CompletedTrace::from(StoredTrace {
                    id: id.to_string(),
                    ts: "2026-12-28T01:00:00Z".to_string(),
                    backend: "mock".to_string(),
                    model: "m".to_string(),
                    endpoint: "/v1/chat/completions".to_string(),
                    stream: false,
                    cache_hit: false,
                    status_code: 200,
                    ttft_ms,
                    total_ms: f64::NAN,
                    itl_p50_ms: None,
                    itl_p95_ms: None,
                    prompt_tokens: 1,
                    completion_tokens,
                    usage_estimated: false,
                    tok_per_sec,
                    has_tool_calls: false,
                    request_json: "{}".to_string(),
                    response_json: None,
                    assembled_text: "ok".to_string(),
                    tool_calls_json: None,
                    error_msg: None,
                })
            };

        let orig_one = make_trace("orig", 1, Some(f64::NAN), Some(f64::INFINITY));
        let replay_over_i64 = make_trace(
            "rep-i64",
            i64::MAX as u64 + 1,
            Some(f64::INFINITY),
            Some(f64::NAN),
        );
        let report_over_i64 = format_replay_report(&orig_one, &replay_over_i64);
        let expected_delta = format!("+{}", i64::MAX as u128);
        assert!(
            report_over_i64.contains(&expected_delta),
            "expected {expected_delta} in:\n{report_over_i64}"
        );
        assert!(!report_over_i64.contains("NaN"));
        assert!(!report_over_i64.contains("inf"));

        let orig_u64_max = make_trace("orig-max", u64::MAX, Some(10.0), Some(50.0));
        let replay_zero = make_trace("rep-zero", 0, Some(10.0), Some(50.0));
        let report_neg_max = format_replay_report(&orig_u64_max, &replay_zero);
        let expected_neg = format!("-{}", u64::MAX);
        assert!(
            report_neg_max.contains(&expected_neg),
            "expected {expected_neg} in:\n{report_neg_max}"
        );
    }
}

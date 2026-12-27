use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::config::CacheMode;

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
        db_path: Option<PathBuf>,
    },
    /// Show details for a single trace
    Show {
        trace_id: String,
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
    /// Export a trace as curl, JSON, or Markdown
    Export {
        trace_id: String,
        #[arg(long, value_enum)]
        format: ExportFormat,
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
        db_path: Option<PathBuf>,
    },
    /// Delete cached responses (all or older than N days)
    Clear {
        #[arg(long)]
        older_than_days: Option<u64>,
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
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
}

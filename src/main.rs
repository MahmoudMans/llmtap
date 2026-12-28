use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::{mpsc, Arc};

use chrono::Utc;
use clap::Parser;
use llmtap::cli::{CacheCommand, Cli, Commands, TracesCommand};
use llmtap::{
    format_replay_report, format_trace_detail, format_trace_export, format_traces_table,
    install_terminal_panic_hook, restore_terminal, run_bench, run_mock_server, run_proxy_server,
    CompletedTrace, Config, LlmtapError, ProxyState, Result, Storage, TraceQuery,
};
use serde_json::{Map, Value};
use tracing::field::{Field, Visit};
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

struct JsonFieldVisitor {
    fields: Map<String, Value>,
}

impl JsonFieldVisitor {
    fn new() -> Self {
        Self { fields: Map::new() }
    }
}

impl Visit for JsonFieldVisitor {
    fn record_f64(&mut self, field: &Field, value: f64) {
        let v = serde_json::Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null);
        self.fields.insert(field.name().to_string(), v);
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.fields
            .insert(field.name().to_string(), Value::from(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.fields
            .insert(field.name().to_string(), Value::from(value));
    }

    fn record_i128(&mut self, field: &Field, value: i128) {
        self.fields
            .insert(field.name().to_string(), Value::String(value.to_string()));
    }

    fn record_u128(&mut self, field: &Field, value: u128) {
        self.fields
            .insert(field.name().to_string(), Value::String(value.to_string()));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.fields
            .insert(field.name().to_string(), Value::Bool(value));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields
            .insert(field.name().to_string(), Value::String(value.to_string()));
    }

    fn record_error(&mut self, field: &Field, value: &(dyn std::error::Error + 'static)) {
        self.fields
            .insert(field.name().to_string(), Value::String(value.to_string()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.fields.insert(
            field.name().to_string(),
            Value::String(format!("{value:?}")),
        );
    }
}

struct JsonlStdoutLayer {
    tx: mpsc::SyncSender<String>,
}

impl JsonlStdoutLayer {
    fn new() -> Self {
        let (tx, rx) = mpsc::sync_channel::<String>(1024);
        let _ = std::thread::Builder::new()
            .name("llmtap-log-writer".to_string())
            .spawn(move || {
                while let Ok(first) = rx.recv() {
                    let stdout = std::io::stdout();
                    let mut lock = stdout.lock();
                    let _ = lock.write_all(first.as_bytes());
                    while let Ok(more) = rx.try_recv() {
                        let _ = lock.write_all(more.as_bytes());
                    }
                    let _ = lock.flush();
                }
            });
        Self { tx }
    }
}

impl<S: Subscriber> Layer<S> for JsonlStdoutLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        let mut visitor = JsonFieldVisitor::new();
        event.record(&mut visitor);

        let mut obj = Map::new();
        obj.insert("ts".to_string(), Value::String(Utc::now().to_rfc3339()));
        obj.insert(
            "level".to_string(),
            Value::String(meta.level().as_str().to_string()),
        );
        obj.insert(
            "target".to_string(),
            Value::String(meta.target().to_string()),
        );
        for (k, v) in visitor.fields {
            obj.entry(k).or_insert(v);
        }

        if let Ok(mut line) = serde_json::to_string(&Value::Object(obj)) {
            line.push('\n');
            let _ = self.tx.try_send(line);
        }
    }
}

fn default_env_filter(default_level: &str) -> EnvFilter {
    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level))
}

fn init_headless_jsonl_tracing() {
    let _ = tracing_subscriber::registry()
        .with(default_env_filter("info"))
        .with(JsonlStdoutLayer::new())
        .try_init();
}

fn init_stderr_tracing(default_level: &str) {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(default_env_filter(default_level))
        .with_ansi(std::io::stderr().is_terminal())
        .with_writer(std::io::stderr)
        .try_init();
}

#[tokio::main]
async fn main() {
    install_terminal_panic_hook();
    let cli = Cli::parse();

    // TUI mode (`llmtap serve` without `--headless`) intentionally installs no stdout/stderr
    // tracing subscriber so log lines never corrupt the alternate-screen ratatui display.
    match &cli.command {
        Commands::Serve(args) if !args.headless => {}
        Commands::Serve(_) => init_headless_jsonl_tracing(),
        Commands::MockServer(_) => init_stderr_tracing("info"),
        Commands::Bench(_) | Commands::Traces(_) | Commands::Replay(_) | Commands::Cache(_) => {
            init_stderr_tracing("warn")
        }
    }

    if let Err(err) = run(cli).await {
        restore_terminal();
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn load_config_blocking(config_path: Option<PathBuf>) -> Result<Config> {
    tokio::task::spawn_blocking(move || Config::load(config_path.as_deref()))
        .await
        .map_err(|err| LlmtapError::Config(format!("failed to join config load task: {err}")))?
}

async fn resolve_config_and_db_path(
    config_path: Option<PathBuf>,
    db_path: Option<PathBuf>,
) -> Result<(Config, PathBuf)> {
    tokio::task::spawn_blocking(move || {
        let config = match config_path {
            Some(path) => Config::load(Some(&path))?,
            None => match Config::load(None) {
                Ok(cfg) => cfg,
                Err(err) if db_path.is_none() => return Err(err),
                Err(_) => Config::default(),
            },
        };
        let resolved_db = db_path.unwrap_or_else(|| config.cache.db_path.clone());
        Ok((config, resolved_db))
    })
    .await
    .map_err(|err| LlmtapError::Config(format!("failed to join config load task: {err}")))?
}

async fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Serve(args) => {
            let mut config = load_config_blocking(args.config).await?;
            config.apply_cli_overrides(args.bind, args.cache, args.allow_lan, args.db_path);
            run_proxy_server(config, args.headless).await
        }
        Commands::MockServer(args) => run_mock_server(args.into()).await,
        Commands::Bench(args) => run_bench(args).await.map(|_| ()),
        Commands::Traces(traces_args) => match traces_args.command {
            TracesCommand::List {
                limit,
                model,
                tools_only,
                json,
                config,
                db_path,
            } => {
                let (_cfg, path) = resolve_config_and_db_path(config, db_path).await?;
                let storage = Storage::open(&path).await?;
                let traces = storage
                    .list_traces(TraceQuery {
                        limit,
                        model,
                        tools_only,
                    })
                    .await?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&traces)?);
                } else {
                    print!("{}", format_traces_table(&traces));
                }
                Ok(())
            }
            TracesCommand::Show {
                trace_id,
                config,
                db_path,
            } => {
                let (_cfg, path) = resolve_config_and_db_path(config, db_path).await?;
                let storage = Storage::open(&path).await?;
                let trace = storage.get_trace(&trace_id).await?.ok_or_else(|| {
                    LlmtapError::NotFound(format!("trace '{trace_id}' not found"))
                })?;
                print!("{}", format_trace_detail(&trace));
                Ok(())
            }
            TracesCommand::Export {
                trace_id,
                format,
                config,
                db_path,
            } => {
                let (cfg, path) = resolve_config_and_db_path(config, db_path).await?;
                let storage = Storage::open(&path).await?;
                let stored = storage.get_trace(&trace_id).await?.ok_or_else(|| {
                    LlmtapError::NotFound(format!("trace '{trace_id}' not found"))
                })?;
                let completed = CompletedTrace::from(stored);
                print!(
                    "{}",
                    format_trace_export(&completed, &cfg.server.bind, format)
                );
                Ok(())
            }
        },
        Commands::Replay(args) => {
            let mut config = load_config_blocking(args.config).await?;
            config.validate_backends_and_routes()?;
            if let Some(db_path) = args.db_path {
                config.cache.db_path = db_path;
            }
            let storage = Storage::open(&config.cache.db_path).await?;
            let stored = storage.get_trace(&args.trace_id).await?.ok_or_else(|| {
                LlmtapError::NotFound(format!("trace '{}' not found", args.trace_id))
            })?;
            let original = CompletedTrace::from(stored);
            let state = Arc::new(ProxyState::new_with_storage(config, storage));
            let replayed = state
                .replay_trace(&original, args.backend.as_deref(), args.model.as_deref())
                .await?;
            print!("{}", format_replay_report(&original, &replayed));
            Ok(())
        }
        Commands::Cache(cache_args) => match cache_args.command {
            CacheCommand::Stats { config, db_path } => {
                let (_cfg, path) = resolve_config_and_db_path(config, db_path).await?;
                let storage = Storage::open(&path).await?;
                let stats = storage.cache_stats().await?;
                println!("Database:       {}", path.display());
                println!(
                    "Cache entries:  {} ({} streaming)",
                    stats.entries, stats.stream_entries
                );
                println!("Total hits:     {}", stats.total_hits);
                println!("Payload bytes:  {}", stats.total_bytes);
                println!("DB size bytes:  {}", stats.db_size_bytes);
                println!("Stored traces:  {}", stats.trace_count);
                Ok(())
            }
            CacheCommand::Clear {
                older_than_days,
                config,
                db_path,
            } => {
                let (_cfg, path) = resolve_config_and_db_path(config, db_path).await?;
                let storage = Storage::open(&path).await?;
                let deleted = storage.cache_clear(older_than_days).await?;
                match older_than_days {
                    Some(days) => {
                        println!(
                            "Cleared {deleted} cache entries older than {days} day(s) from {}",
                            path.display()
                        );
                    }
                    None => {
                        println!("Cleared {deleted} cache entries from {}", path.display());
                    }
                }
                Ok(())
            }
        },
    }
}

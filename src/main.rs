use std::path::PathBuf;

use clap::Parser;
use llmtap::cli::{CacheCommand, Cli, Commands};
use llmtap::config::DEFAULT_DB_PATH;
use llmtap::{run_mock_server, run_proxy_server, Config, LlmtapError, Result, Storage};
use tracing_subscriber::EnvFilter;

fn install_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = crossterm::terminal::disable_raw_mode();
        default_hook(info);
    }));
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}

#[tokio::main]
async fn main() {
    install_panic_hook();
    init_tracing();

    if let Err(err) = run().await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn resolve_db_path(explicit: Option<PathBuf>) -> PathBuf {
    explicit.unwrap_or_else(|| {
        Config::load(None)
            .map(|c| c.cache.db_path)
            .unwrap_or_else(|_| PathBuf::from(DEFAULT_DB_PATH))
    })
}

async fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Serve(args) => {
            let mut config = Config::load(args.config.as_deref())?;
            config.apply_cli_overrides(args.bind, args.cache, args.allow_lan, args.db_path);
            run_proxy_server(config, args.headless).await
        }
        Commands::MockServer(args) => run_mock_server(args.into()).await,
        Commands::Bench(_) => Err(LlmtapError::NotImplemented(
            "llmtap bench is scheduled for Milestone 6".to_string(),
        )),
        Commands::Traces(_) => Err(LlmtapError::NotImplemented(
            "llmtap traces is scheduled for Milestone 7".to_string(),
        )),
        Commands::Replay(_) => Err(LlmtapError::NotImplemented(
            "llmtap replay is scheduled for Milestone 7".to_string(),
        )),
        Commands::Cache(cache_args) => match cache_args.command {
            CacheCommand::Stats { db_path } => {
                let path = resolve_db_path(db_path);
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
                db_path,
            } => {
                let path = resolve_db_path(db_path);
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

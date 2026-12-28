pub mod bench;
pub mod cli;
pub mod config;
pub mod error;
pub mod metrics;
pub mod mock_server;
pub mod proxy;
pub mod router;
pub mod sse;
pub mod storage;
pub mod tui;

pub use bench::{
    execute_benchmark, format_terminal_summary, load_prompts_jsonl, parse_prompts_jsonl,
    parse_target_spec, parse_targets, render_markdown_report, run_bench, validate_json_output,
    validate_tool_call, write_reports, BenchPrompt, BenchReport, BenchRunResult, BenchTarget,
    PromptComparison, PromptTargetResult, TargetSummary,
};
pub use cli::{format_replay_report, format_trace_detail, format_traces_table};
pub use config::{BackendConfig, CacheConfig, CacheMode, Config, RouteConfig, RouteTarget};
pub use error::{LlmtapError, Result};
pub use metrics::{
    MetricRingBuffer, MetricsSnapshot, MetricsTracker, ModelMetrics, ModelMetricsSnapshot,
    TraceMetricSample, DEFAULT_METRICS_CAPACITY,
};
pub use mock_server::{run_mock_server, spawn_mock_server, MockServerConfig, RunningServer};
pub use proxy::{
    build_proxy_router, run_proxy_server, spawn_proxy_server, spawn_proxy_server_with_options,
    spawn_proxy_server_with_state, CompletedTrace, ProxyState,
};
pub use router::{
    compute_prompt_bytes, compute_prompt_chars, join_url, BackendHealth, HealthStatus,
    ResolvedCandidate, SmartRouter, DEFAULT_HEALTH_INTERVAL,
};
pub use sse::{
    compute_percentile, estimate_tokens_from_bytes, extract_non_streaming_tool_calls,
    AssembledToolCall, AssembledToolFunction, SseCollector, SseEvent, SseParser, SseSummary,
};
pub use storage::{
    canonical_json_string, compute_cache_key, evaluate_cache_policy, CacheDecision, CacheEntry,
    CacheStats, CachedResponseMeta, Storage, StoredTrace, TraceQuery, HEADER_CACHE_BYPASS,
    HEADER_CACHE_FORCE,
};
pub use tui::{
    export_trace_to_dir, format_trace_export, install_terminal_panic_hook, restore_terminal,
    run_tui, ActiveModal, DetailTab, InputMode, ReplayOption, StatusToast, TuiAction, TuiApp,
    MAX_TUI_TRACES,
};

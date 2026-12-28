use std::borrow::Cow;
use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::Utc;
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, oneshot, Notify};

use crate::config::{BackendConfig, CacheMode, Config, MAX_BACKEND_TIMEOUT_MS};
use crate::error::{LlmtapError, Result};
use crate::mock_server::RunningServer;
use crate::router::{
    compute_prompt_bytes, compute_prompt_chars, join_url, HealthStatus, SmartRouter,
    DEFAULT_HEALTH_INTERVAL,
};
use crate::sse::{
    estimate_tokens_from_bytes, extract_non_streaming_tool_calls, select_primary_choice,
    AssembledToolCall, SseCollector,
};
use crate::storage::{
    compute_cache_key, evaluate_cache_policy, CacheDecision, CachedResponseMeta, Storage,
    StoredTrace,
};

pub const HEADER_TRACE_ID: &str = "x-llmtap-trace-id";
pub const HEADER_BACKEND: &str = "x-llmtap-backend";
pub const HEADER_MODEL: &str = "x-llmtap-model";
pub const HEADER_CACHE: &str = "x-llmtap-cache";
pub const HEADER_TTFT_MS: &str = "x-llmtap-ttft-ms";

const MAX_RECENT_TRACES: usize = 256;
const TRACE_BROADCAST_CAPACITY: usize = 256;
/// Maximum raw SSE byte payload retained in memory per trace for deterministic cache replay (16 MiB).
pub const MAX_RAW_SSE_CAPTURE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum raw SSE byte payload kept on `recent_traces` after cache persistence (1 MiB).
const MAX_RECENT_RAW_SSE_BYTES: usize = 1024 * 1024;
/// Maximum inbound HTTP request body size accepted by the proxy (32 MiB for large local contexts).
const MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Maximum time allowed to read an inbound HTTP request body.
const INBOUND_BODY_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum response body size accepted when probing `/v1/models` or `/api/tags` (4 MiB).
const MAX_MODELS_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
/// Grace period to await detached stream persistence tasks on shutdown.
const PERSISTENCE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
/// Maximum grace period to wait for upstream HTTP EOF once `data: [DONE]` has been observed.
/// Normal servers close chunked bodies immediately (<1ms, preserving HTTP keep-alive), while
/// buggy servers that hang after `[DONE]` close cleanly without waiting the full 60s timeout.
const POST_DONE_EOF_GRACE: Duration = Duration::from_millis(250);

fn clamped_backend_timeout(timeout_ms: u64) -> Duration {
    Duration::from_millis(timeout_ms.clamp(1, MAX_BACKEND_TIMEOUT_MS))
}

fn checked_std_deadline(start: Instant, timeout: Duration) -> Instant {
    start.checked_add(timeout).unwrap_or_else(|| {
        start
            .checked_add(Duration::from_millis(MAX_BACKEND_TIMEOUT_MS))
            .unwrap_or(start)
    })
}

fn checked_tokio_deadline(now: tokio::time::Instant, timeout: Duration) -> tokio::time::Instant {
    now.checked_add(timeout).unwrap_or_else(|| {
        now.checked_add(Duration::from_millis(MAX_BACKEND_TIMEOUT_MS))
            .unwrap_or(now)
    })
}

fn sanitize_replay_endpoint(endpoint: &str) -> &str {
    let valid = endpoint.starts_with("/v1/")
        && !endpoint.starts_with("//")
        && !endpoint.contains(['?', '#', '\\'])
        && !endpoint
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
        && !endpoint.split('/').any(|seg| seg == "..")
        && !endpoint.to_ascii_lowercase().contains("%2e");
    if valid {
        endpoint
    } else {
        "/v1/chat/completions"
    }
}

/// Complete telemetry & payload summary captured for every proxied LLM request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletedTrace {
    pub id: String,
    pub ts: String,
    pub backend: String,
    pub model: String,
    pub endpoint: String,
    pub stream: bool,
    pub cache_hit: bool,
    pub status_code: u16,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub usage_estimated: bool,
    pub tok_per_sec: Option<f64>,
    pub has_tool_calls: bool,
    pub request_json: String,
    pub response_json: Option<String>,
    pub assembled_text: String,
    pub tool_calls: Vec<AssembledToolCall>,
    pub tool_calls_json: Option<String>,
    pub error_msg: Option<String>,
    /// Sanitized HTTP request headers captured for Raw tab inspection.
    #[serde(default)]
    pub request_headers: Vec<(String, String)>,
    /// HTTP response headers returned to the client for Raw tab inspection.
    #[serde(default)]
    pub response_headers: Vec<(String, String)>,
    /// Raw SSE byte chunks recorded verbatim by the stream tee for deterministic cache replay.
    #[serde(skip)]
    pub raw_sse_chunks: Vec<Bytes>,
    /// True when the raw SSE payload exceeded [`MAX_RAW_SSE_CAPTURE_BYTES`] and capture was dropped.
    pub raw_sse_truncated: bool,
    pub malformed_sse_chunks: usize,
    pub saw_done: bool,
}

impl From<StoredTrace> for CompletedTrace {
    fn from(trace: StoredTrace) -> Self {
        let tool_calls: Vec<AssembledToolCall> = trace
            .tool_calls_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default();

        let is_ok_stream = trace.stream && trace.status_code < 400 && trace.response_json.is_none();
        let mut response_headers = vec![
            (
                header::CONTENT_TYPE.as_str().to_string(),
                if is_ok_stream {
                    "text/event-stream; charset=utf-8".to_string()
                } else {
                    "application/json".to_string()
                },
            ),
            (HEADER_TRACE_ID.to_string(), trace.id.clone()),
            (HEADER_BACKEND.to_string(), trace.backend.clone()),
            (HEADER_MODEL.to_string(), trace.model.clone()),
            (
                HEADER_CACHE.to_string(),
                if trace.cache_hit {
                    "HIT".to_string()
                } else {
                    "MISS".to_string()
                },
            ),
        ];
        if !trace.stream {
            if let Some(ttft) = trace.ttft_ms.filter(|v| v.is_finite() && *v >= 0.0) {
                response_headers.push((
                    HEADER_TTFT_MS.to_string(),
                    format!("{}", ttft.round() as u64),
                ));
            }
        }

        let saw_done = is_ok_stream && trace.error_msg.is_none();
        Self {
            id: trace.id,
            ts: trace.ts,
            backend: trace.backend,
            model: trace.model,
            endpoint: trace.endpoint,
            stream: trace.stream,
            cache_hit: trace.cache_hit,
            status_code: trace.status_code,
            ttft_ms: trace.ttft_ms,
            total_ms: trace.total_ms,
            itl_p50_ms: trace.itl_p50_ms,
            itl_p95_ms: trace.itl_p95_ms,
            prompt_tokens: trace.prompt_tokens,
            completion_tokens: trace.completion_tokens,
            usage_estimated: trace.usage_estimated,
            tok_per_sec: trace.tok_per_sec,
            has_tool_calls: trace.has_tool_calls || !tool_calls.is_empty(),
            request_json: trace.request_json,
            response_json: trace.response_json,
            assembled_text: trace.assembled_text,
            tool_calls,
            tool_calls_json: trace.tool_calls_json,
            error_msg: trace.error_msg,
            request_headers: vec![(
                header::CONTENT_TYPE.as_str().to_string(),
                "application/json".to_string(),
            )],
            response_headers,
            raw_sse_chunks: Vec::new(),
            raw_sse_truncated: false,
            malformed_sse_chunks: 0,
            saw_done,
        }
    }
}

/// Process-wide monotonic sequence counter so concurrent `ProxyState` instances sharing a SQLite
/// database never collide on `traces.id` within the same millisecond.
static GLOBAL_TRACE_SEQ: AtomicU64 = AtomicU64::new(0);

pub struct ProxyState {
    pub config: Config,
    pub client: reqwest::Client,
    pub started_at: Instant,
    router: Arc<SmartRouter>,
    storage: Storage,
    cache_mode: AtomicU8,
    runtime_cache_hits: AtomicU64,
    runtime_cache_misses: AtomicU64,
    recent_traces: RwLock<VecDeque<Arc<CompletedTrace>>>,
    trace_tx: broadcast::Sender<CompletedTrace>,
    pending_persistence: AtomicUsize,
    persistence_notify: Notify,
}

impl ProxyState {
    pub fn new_with_storage(config: Config, storage: Storage) -> Self {
        let initial_mode = config.cache.mode.to_u8();
        let client = reqwest::Client::builder()
            .tcp_nodelay(true)
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let router = Arc::new(SmartRouter::new(
            config.backends.clone(),
            config.routes.clone(),
            client.clone(),
        ));
        let (trace_tx, _) = broadcast::channel(TRACE_BROADCAST_CAPACITY);
        Self {
            config,
            client,
            started_at: Instant::now(),
            router,
            storage,
            cache_mode: AtomicU8::new(initial_mode),
            runtime_cache_hits: AtomicU64::new(0),
            runtime_cache_misses: AtomicU64::new(0),
            recent_traces: RwLock::new(VecDeque::with_capacity(MAX_RECENT_TRACES)),
            trace_tx,
            pending_persistence: AtomicUsize::new(0),
            persistence_notify: Notify::new(),
        }
    }

    pub fn router(&self) -> &Arc<SmartRouter> {
        &self.router
    }

    pub fn new(config: Config) -> Result<Self> {
        let storage = Storage::open_sync(&config.cache.db_path)?;
        Ok(Self::new_with_storage(config, storage))
    }

    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    pub fn cache_mode(&self) -> CacheMode {
        CacheMode::from_u8(self.cache_mode.load(Ordering::Relaxed))
    }

    pub fn set_cache_mode(&self, mode: CacheMode) {
        self.cache_mode.store(mode.to_u8(), Ordering::Relaxed);
    }

    pub fn cycle_cache_mode(&self) -> CacheMode {
        let mut current = self.cache_mode.load(Ordering::Relaxed);
        loop {
            let next = CacheMode::from_u8(current).next();
            match self.cache_mode.compare_exchange_weak(
                current,
                next.to_u8(),
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return next,
                Err(actual) => current = actual,
            }
        }
    }

    pub fn runtime_cache_hits(&self) -> u64 {
        self.runtime_cache_hits.load(Ordering::Relaxed)
    }

    pub fn runtime_cache_misses(&self) -> u64 {
        self.runtime_cache_misses.load(Ordering::Relaxed)
    }

    pub fn next_trace_id(&self) -> String {
        let epoch_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let pid_tag = std::process::id() & 0xffff;
        let seq = GLOBAL_TRACE_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{epoch_ms:x}-{pid_tag:04x}-{seq:04x}")
    }

    /// Subscribes to live completed traces as streams finish.
    pub fn subscribe_traces(&self) -> broadcast::Receiver<CompletedTrace> {
        self.trace_tx.subscribe()
    }

    /// Returns a snapshot of recent completed traces (oldest to newest).
    pub fn recent_traces(&self) -> Vec<CompletedTrace> {
        let guard = self
            .recent_traces
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.iter().map(|t| (**t).clone()).collect()
    }

    /// Returns a snapshot of Arc-wrapped recent completed traces (oldest to newest).
    pub fn recent_traces_arc(&self) -> Vec<Arc<CompletedTrace>> {
        let guard = self
            .recent_traces
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.iter().cloned().collect()
    }

    /// Looks up a recently completed trace by its `X-LLMTap-Trace-Id`.
    pub fn find_trace(&self, trace_id: &str) -> Option<CompletedTrace> {
        let guard = self
            .recent_traces
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .iter()
            .rev()
            .find(|t| t.id == trace_id)
            .map(|t| (**t).clone())
    }

    /// Waits up to `timeout` for detached stream trace/cache persistence tasks to finish.
    pub async fn drain_pending_persistence(&self, timeout: Duration) {
        let deadline = checked_tokio_deadline(tokio::time::Instant::now(), timeout);
        loop {
            let notified = self.persistence_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.pending_persistence.load(Ordering::Acquire) == 0 {
                return;
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return;
            }
        }
    }

    pub fn record_trace(&self, trace: CompletedTrace) {
        tracing::info!(
            trace_id = %trace.id,
            endpoint = %trace.endpoint,
            backend = %trace.backend,
            model = %trace.model,
            stream = trace.stream,
            cache_hit = trace.cache_hit,
            status = trace.status_code,
            ttft_ms = ?trace.ttft_ms,
            total_ms = trace.total_ms,
            itl_p50_ms = ?trace.itl_p50_ms,
            itl_p95_ms = ?trace.itl_p95_ms,
            prompt_tokens = trace.prompt_tokens,
            completion_tokens = trace.completion_tokens,
            usage_estimated = trace.usage_estimated,
            tok_per_sec = ?trace.tok_per_sec,
            has_tool_calls = trace.has_tool_calls,
            "trace completed"
        );

        let broadcast_trace = if self.trace_tx.receiver_count() > 0 {
            let mut copy = trace.clone();
            copy.raw_sse_chunks = Vec::new();
            Some(copy)
        } else {
            None
        };

        {
            let mut guard = self
                .recent_traces
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.len() >= MAX_RECENT_TRACES {
                guard.pop_front();
            }
            guard.push_back(Arc::new(trace));
        }

        if let Some(bt) = broadcast_trace {
            let _ = self.trace_tx.send(bt);
        }
    }

    fn find_backend(&self, name: &str) -> Option<&BackendConfig> {
        self.config.backends.iter().find(|b| b.name == name)
    }

    pub fn resolve_target(
        &self,
        requested_model: Option<&str>,
        prompt_chars: usize,
    ) -> Result<(&BackendConfig, String)> {
        let candidates = self
            .router
            .resolve_candidates(requested_model, prompt_chars)?;
        let first = candidates
            .into_iter()
            .next()
            .ok_or_else(|| LlmtapError::NoHealthyBackends("no backends configured".to_string()))?;
        let backend = self.find_backend(&first.backend.name).ok_or_else(|| {
            LlmtapError::NoHealthyBackends(format!(
                "backend '{}' is not configured",
                first.backend.name
            ))
        })?;
        Ok((backend, first.model))
    }

    /// Replays a previously captured trace asynchronously against the same backend/model or an
    /// explicit alternate target, bypassing the cache and recording the fresh trace into SQLite
    /// and the live broadcast channel.
    pub async fn replay_trace(
        self: &Arc<Self>,
        trace: &CompletedTrace,
        target_backend: Option<&str>,
        target_model: Option<&str>,
    ) -> Result<CompletedTrace> {
        let mut payload: Value = serde_json::from_str(&trace.request_json).map_err(|err| {
            LlmtapError::BadRequest(format!(
                "trace '{}' request_json is invalid JSON: {err}",
                trace.id
            ))
        })?;
        if !payload.is_object() {
            return Err(LlmtapError::BadRequest(format!(
                "trace '{}' request_json must be a JSON object",
                trace.id
            )));
        }

        let requested_backend = target_backend.map(str::trim).filter(|s| !s.is_empty());
        let requested_model = target_model.map(str::trim).filter(|s| !s.is_empty());

        let (backend, resolved_model) = match (requested_backend, requested_model) {
            (Some(name), model_opt) => {
                let b = self.find_backend(name).cloned().ok_or_else(|| {
                    LlmtapError::BadRequest(format!("unknown backend '{name}' for replay"))
                })?;
                (b, model_opt.unwrap_or(trace.model.as_str()).to_string())
            }
            (None, Some(requested)) if self.config.routes.iter().any(|r| r.alias == requested) => {
                let prompt_chars = compute_prompt_chars(&payload);
                let candidates = self
                    .router
                    .resolve_candidates(Some(requested), prompt_chars)?;
                let ordered = self.router.order_candidates_by_health(candidates);
                let candidate = ordered.into_iter().next().ok_or_else(|| {
                    LlmtapError::NoHealthyBackends(format!(
                        "route alias '{requested}' resolved to no candidates for replay"
                    ))
                })?;
                (candidate.backend, candidate.model)
            }
            (None, model_opt) => {
                let b = self
                    .find_backend(&trace.backend)
                    .or_else(|| self.config.backends.first())
                    .cloned()
                    .ok_or_else(|| {
                        LlmtapError::NoHealthyBackends(
                            "no backends configured for replay".to_string(),
                        )
                    })?;
                (b, model_opt.unwrap_or(trace.model.as_str()).to_string())
            }
        };

        if let Some(obj) = payload.as_object_mut() {
            obj.insert("model".to_string(), Value::String(resolved_model.clone()));
        }

        let endpoint = sanitize_replay_endpoint(&trace.endpoint);
        let allow_stream = endpoint != "/v1/embeddings";
        let wants_stream = allow_stream
            && payload
                .get("stream")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let prompt_bytes = compute_prompt_bytes(&payload);
        let request_json =
            serde_json::to_string(&payload).unwrap_or_else(|_| trace.request_json.clone());
        let request_headers = vec![
            (
                header::CONTENT_TYPE.as_str().to_string(),
                "application/json".to_string(),
            ),
            ("x-llmtap-replay-of".to_string(), trace.id.clone()),
        ];

        let new_trace_id = self.next_trace_id();
        let req_start = Instant::now();
        let timeout = clamped_backend_timeout(backend.timeout_ms);
        let url = join_url(&backend.base_url, endpoint);

        let send_result =
            tokio::time::timeout(timeout, self.client.post(&url).json(&payload).send()).await;

        let upstream_resp = match send_result {
            Ok(Ok(resp)) => resp,
            Ok(Err(err)) => {
                self.router.mark_unhealthy(&backend.name);
                let is_timeout = err.is_timeout();
                let status_code = if is_timeout { 504 } else { 502 };
                let msg = format!("replay against backend '{}' failed: {err}", backend.name);
                let failed = CompletedTrace {
                    id: new_trace_id,
                    ts: Utc::now().to_rfc3339(),
                    backend: backend.name,
                    model: resolved_model,
                    endpoint: endpoint.to_string(),
                    stream: wants_stream,
                    cache_hit: false,
                    status_code,
                    ttft_ms: None,
                    total_ms: req_start.elapsed().as_secs_f64() * 1000.0,
                    itl_p50_ms: None,
                    itl_p95_ms: None,
                    prompt_tokens: estimate_tokens_from_bytes(prompt_bytes),
                    completion_tokens: 0,
                    usage_estimated: true,
                    tok_per_sec: None,
                    has_tool_calls: false,
                    request_json,
                    response_json: None,
                    assembled_text: String::new(),
                    tool_calls: Vec::new(),
                    tool_calls_json: None,
                    error_msg: Some(msg.clone()),
                    request_headers,
                    response_headers: Vec::new(),
                    raw_sse_chunks: Vec::new(),
                    raw_sse_truncated: false,
                    malformed_sse_chunks: 0,
                    saw_done: false,
                };
                let _ = self.storage.insert_trace(StoredTrace::from(&failed)).await;
                self.record_trace(failed);
                return Err(if is_timeout {
                    LlmtapError::UpstreamTimeout(msg)
                } else {
                    LlmtapError::UpstreamTransport(msg)
                });
            }
            Err(_) => {
                self.router.mark_unhealthy(&backend.name);
                let msg = format!(
                    "replay against backend '{}' timed out after {}ms",
                    backend.name,
                    timeout.as_millis()
                );
                let failed = CompletedTrace {
                    id: new_trace_id,
                    ts: Utc::now().to_rfc3339(),
                    backend: backend.name,
                    model: resolved_model,
                    endpoint: endpoint.to_string(),
                    stream: wants_stream,
                    cache_hit: false,
                    status_code: 504,
                    ttft_ms: None,
                    total_ms: req_start.elapsed().as_secs_f64() * 1000.0,
                    itl_p50_ms: None,
                    itl_p95_ms: None,
                    prompt_tokens: estimate_tokens_from_bytes(prompt_bytes),
                    completion_tokens: 0,
                    usage_estimated: true,
                    tok_per_sec: None,
                    has_tool_calls: false,
                    request_json,
                    response_json: None,
                    assembled_text: String::new(),
                    tool_calls: Vec::new(),
                    tool_calls_json: None,
                    error_msg: Some(msg.clone()),
                    request_headers,
                    response_headers: Vec::new(),
                    raw_sse_chunks: Vec::new(),
                    raw_sse_truncated: false,
                    malformed_sse_chunks: 0,
                    saw_done: false,
                };
                let _ = self.storage.insert_trace(StoredTrace::from(&failed)).await;
                self.record_trace(failed);
                return Err(LlmtapError::UpstreamTimeout(msg));
            }
        };

        let status = StatusCode::from_u16(upstream_resp.status().as_u16())
            .unwrap_or(StatusCode::BAD_GATEWAY);
        if is_retryable_status(status) {
            self.router.mark_unhealthy(&backend.name);
        } else if status.is_success() {
            self.router
                .mark_healthy(&backend.name, req_start.elapsed().as_millis() as u64);
        }

        let content_type = upstream_resp.headers().get(header::CONTENT_TYPE).cloned();
        let stream_sse = allow_stream
            && status.is_success()
            && status != StatusCode::NO_CONTENT
            && (is_event_stream_content_type(content_type.as_ref())
                || (wants_stream && !is_json_content_type(content_type.as_ref())));

        let replayed = if stream_sse {
            let resolved_ct = content_type
                .as_ref()
                .and_then(|v| v.to_str().ok())
                .unwrap_or("text/event-stream; charset=utf-8")
                .to_string();
            let mut collector = SseCollector::new(req_start, prompt_bytes);
            let mut stream = upstream_resp.bytes_stream();
            let mut stream_err: Option<String> = None;
            let mut timed_out = false;

            loop {
                let wait = if collector.is_done() {
                    timeout.min(POST_DONE_EOF_GRACE)
                } else {
                    timeout
                };
                match tokio::time::timeout(wait, stream.next()).await {
                    Ok(Some(Ok(chunk))) => {
                        if !chunk.is_empty() {
                            collector.push_chunk(&chunk);
                        }
                    }
                    Ok(Some(Err(err))) => {
                        self.router.mark_unhealthy(&backend.name);
                        stream_err = Some(format!("replay stream error: {err}"));
                        break;
                    }
                    Ok(None) => break,
                    Err(_) => {
                        timed_out = true;
                        break;
                    }
                }
            }

            let summary = collector.finish();
            if timed_out && !summary.saw_done {
                self.router.mark_unhealthy(&backend.name);
                stream_err = Some(format!(
                    "replay stream idle timeout after {}ms",
                    timeout.as_millis()
                ));
            }
            let response_headers = vec![
                (header::CONTENT_TYPE.as_str().to_string(), resolved_ct),
                (HEADER_TRACE_ID.to_string(), new_trace_id.clone()),
                (HEADER_BACKEND.to_string(), backend.name.clone()),
                (HEADER_MODEL.to_string(), resolved_model.clone()),
                (HEADER_CACHE.to_string(), "BYPASS".to_string()),
            ];

            CompletedTrace {
                id: new_trace_id,
                ts: Utc::now().to_rfc3339(),
                backend: backend.name,
                model: resolved_model,
                endpoint: endpoint.to_string(),
                stream: true,
                cache_hit: false,
                status_code: status.as_u16(),
                ttft_ms: summary.ttft_ms,
                total_ms: summary.total_ms,
                itl_p50_ms: summary.itl_p50_ms,
                itl_p95_ms: summary.itl_p95_ms,
                prompt_tokens: summary.prompt_tokens,
                completion_tokens: summary.completion_tokens,
                usage_estimated: summary.usage_estimated,
                tok_per_sec: summary.tok_per_sec,
                has_tool_calls: summary.has_tool_calls,
                request_json,
                response_json: None,
                assembled_text: summary.assembled_text,
                tool_calls: summary.tool_calls,
                tool_calls_json: summary.tool_calls_json,
                error_msg: stream_err,
                request_headers,
                response_headers,
                raw_sse_chunks: Vec::new(),
                raw_sse_truncated: false,
                malformed_sse_chunks: summary.malformed_chunks,
                saw_done: summary.saw_done,
            }
        } else {
            let mut resp_bytes = Vec::new();
            let mut body_stream = upstream_resp.bytes_stream();
            let mut body_err: Option<(u16, LlmtapError)> = None;
            let deadline = checked_std_deadline(req_start, timeout);

            loop {
                let remaining = deadline
                    .checked_duration_since(Instant::now())
                    .unwrap_or(Duration::ZERO);
                if remaining.is_zero() {
                    let msg = format!("replay body timed out after {}ms", timeout.as_millis());
                    body_err = Some((504, LlmtapError::UpstreamTimeout(msg)));
                    break;
                }
                match tokio::time::timeout(remaining, body_stream.next()).await {
                    Ok(Some(Ok(chunk))) => {
                        if resp_bytes.len().saturating_add(chunk.len()) > MAX_REQUEST_BODY_BYTES {
                            let msg = format!(
                                "replay response body exceeded {} byte limit",
                                MAX_REQUEST_BODY_BYTES
                            );
                            body_err = Some((502, LlmtapError::UpstreamTransport(msg)));
                            break;
                        }
                        resp_bytes.extend_from_slice(&chunk);
                    }
                    Ok(Some(Err(err))) => {
                        let is_timeout = err.is_timeout();
                        let msg = format!("replay body read failed: {err}");
                        let mapped = if is_timeout {
                            (504, LlmtapError::UpstreamTimeout(msg))
                        } else {
                            (502, LlmtapError::UpstreamTransport(msg))
                        };
                        body_err = Some(mapped);
                        break;
                    }
                    Ok(None) => break,
                    Err(_) => {
                        let msg = format!("replay body timed out after {}ms", timeout.as_millis());
                        body_err = Some((504, LlmtapError::UpstreamTimeout(msg)));
                        break;
                    }
                }
            }

            if let Some((err_status, err)) = body_err {
                self.router.mark_unhealthy(&backend.name);
                let failed = CompletedTrace {
                    id: new_trace_id,
                    ts: Utc::now().to_rfc3339(),
                    backend: backend.name,
                    model: resolved_model,
                    endpoint: endpoint.to_string(),
                    stream: wants_stream,
                    cache_hit: false,
                    status_code: err_status,
                    ttft_ms: None,
                    total_ms: req_start.elapsed().as_secs_f64() * 1000.0,
                    itl_p50_ms: None,
                    itl_p95_ms: None,
                    prompt_tokens: estimate_tokens_from_bytes(prompt_bytes),
                    completion_tokens: 0,
                    usage_estimated: true,
                    tok_per_sec: None,
                    has_tool_calls: false,
                    request_json,
                    response_json: None,
                    assembled_text: String::new(),
                    tool_calls: Vec::new(),
                    tool_calls_json: None,
                    error_msg: Some(err.to_string()),
                    request_headers,
                    response_headers: Vec::new(),
                    raw_sse_chunks: Vec::new(),
                    raw_sse_truncated: false,
                    malformed_sse_chunks: 0,
                    saw_done: false,
                };
                let _ = self.storage.insert_trace(StoredTrace::from(&failed)).await;
                self.record_trace(failed);
                return Err(err);
            }

            let elapsed = req_start.elapsed();
            let total_ms = elapsed.as_secs_f64() * 1000.0;
            let resolved_ct = content_type
                .as_ref()
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let mut response_headers = vec![
                (header::CONTENT_TYPE.as_str().to_string(), resolved_ct),
                (HEADER_TRACE_ID.to_string(), new_trace_id.clone()),
                (HEADER_BACKEND.to_string(), backend.name.clone()),
                (HEADER_MODEL.to_string(), resolved_model.clone()),
                (HEADER_CACHE.to_string(), "BYPASS".to_string()),
            ];
            if status.is_success() {
                response_headers
                    .push((HEADER_TTFT_MS.to_string(), elapsed.as_millis().to_string()));
            }

            build_non_streaming_trace(NonStreamingTraceInput {
                trace_id: new_trace_id,
                backend: backend.name,
                model: resolved_model,
                endpoint: endpoint.to_string(),
                stream: wants_stream,
                status_code: status.as_u16(),
                total_ms,
                prompt_bytes,
                request_json,
                request_headers,
                response_headers,
                resp_bytes: &resp_bytes,
            })
        };

        if let Err(err) = self
            .storage
            .insert_trace(StoredTrace::from(&replayed))
            .await
        {
            tracing::warn!(trace_id = %replayed.id, error = %err, "failed to persist replayed trace");
        }
        self.record_trace(replayed.clone());
        Ok(replayed)
    }
}

async fn not_found_handler(uri: axum::http::Uri) -> LlmtapError {
    LlmtapError::NotFound(format!("unknown endpoint: {}", uri.path()))
}

pub fn build_proxy_router(state: Arc<ProxyState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route("/v1/models", get(models_handler))
        .route("/healthz", get(healthz_handler))
        .fallback(not_found_handler)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .with_state(state)
}

pub async fn spawn_proxy_server_with_options(
    config: Config,
    health_interval: Duration,
) -> Result<(RunningServer, Arc<ProxyState>)> {
    let addr = config.validate()?;
    let storage = Storage::open(&config.cache.db_path).await?;
    let listener = TcpListener::bind(addr).await?;
    let local_addr = listener.local_addr()?;
    let state = Arc::new(ProxyState::new_with_storage(config, storage));
    let router = build_proxy_router(Arc::clone(&state));

    let (probe_tx, probe_rx) = tokio::sync::watch::channel(false);
    let prober_handle = state
        .router()
        .spawn_health_prober(health_interval, probe_rx);

    let (tx, rx) = oneshot::channel::<()>();
    let server_state = Arc::clone(&state);
    let handle = tokio::spawn(async move {
        let res = axum::serve(listener, router)
            .tcp_nodelay(true)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await
            .map_err(|err| LlmtapError::Internal(format!("proxy server error: {err}")));
        let _ = probe_tx.send(true);
        let _ = prober_handle.await;
        server_state
            .drain_pending_persistence(PERSISTENCE_DRAIN_TIMEOUT)
            .await;
        res
    });

    Ok((RunningServer::new(local_addr, tx, handle), state))
}

pub async fn spawn_proxy_server_with_state(
    config: Config,
) -> Result<(RunningServer, Arc<ProxyState>)> {
    spawn_proxy_server_with_options(config, DEFAULT_HEALTH_INTERVAL).await
}

pub async fn spawn_proxy_server(config: Config) -> Result<RunningServer> {
    let (server, _state) = spawn_proxy_server_with_state(config).await?;
    Ok(server)
}

pub async fn run_proxy_server(config: Config, headless: bool) -> Result<()> {
    let cache_mode = config.cache.mode;
    let (server, state) = spawn_proxy_server_with_state(config).await?;
    let bind_addr = server.addr;

    if headless {
        tracing::info!(
            addr = %bind_addr,
            cache_mode = %cache_mode,
            headless = true,
            "llmtap proxy listening"
        );
        let ctrl_c_result = tokio::signal::ctrl_c().await.map_err(LlmtapError::Io);
        tracing::info!("llmtap proxy shutting down");
        let shutdown_result = server.shutdown().await;
        state
            .drain_pending_persistence(PERSISTENCE_DRAIN_TIMEOUT)
            .await;
        ctrl_c_result.and(shutdown_result)
    } else {
        let tui_result = crate::tui::run_tui(Arc::clone(&state), bind_addr).await;
        let shutdown_result = server.shutdown().await;
        state
            .drain_pending_persistence(PERSISTENCE_DRAIN_TIMEOUT)
            .await;
        tui_result.and(shutdown_result)
    }
}

struct CacheWriteSpec {
    cache_key: String,
    max_entries: usize,
    ttl_secs: u64,
    content_type: String,
}

struct StreamTraceMeta {
    state: Arc<ProxyState>,
    trace_id: String,
    backend: String,
    model: String,
    endpoint: String,
    status_code: u16,
    request_json: String,
    request_headers: Vec<(String, String)>,
    response_headers: Vec<(String, String)>,
    cache_write: Option<CacheWriteSpec>,
}

struct PersistenceGuard {
    state: Arc<ProxyState>,
}

impl PersistenceGuard {
    fn new(state: Arc<ProxyState>) -> Self {
        state.pending_persistence.fetch_add(1, Ordering::AcqRel);
        Self { state }
    }
}

impl Drop for PersistenceGuard {
    fn drop(&mut self) {
        if self
            .state
            .pending_persistence
            .fetch_sub(1, Ordering::AcqRel)
            == 1
        {
            self.state.persistence_notify.notify_waiters();
        }
    }
}

/// Zero-buffering SSE stream tee that yields every upstream `Bytes` chunk immediately downstream
/// while feeding a zero-copy reference into [`SseCollector`] and collecting raw chunks for
/// trace/cache completion on `[DONE]`/EOF (or partial completion on drop/error/idle timeout).
struct SseTeeStream {
    upstream: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, reqwest::Error>> + Send>>,
    idle_timeout: Duration,
    idle_sleep: Pin<Box<tokio::time::Sleep>>,
    done_deadline_armed: bool,
    collector: Option<SseCollector>,
    raw_chunks: Vec<Bytes>,
    raw_bytes_captured: usize,
    max_raw_capture_bytes: usize,
    capture_raw_chunks: bool,
    raw_chunks_truncated: bool,
    meta: Option<StreamTraceMeta>,
    finalizing: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    pending_terminal: Option<Option<std::result::Result<Bytes, std::io::Error>>>,
    finished: bool,
}

impl SseTeeStream {
    fn new<S>(
        upstream: S,
        collector: SseCollector,
        meta: StreamTraceMeta,
        idle_timeout: Duration,
        max_raw_capture_bytes: usize,
    ) -> Self
    where
        S: Stream<Item = std::result::Result<Bytes, reqwest::Error>> + Send + 'static,
    {
        let idle_timeout = idle_timeout.clamp(
            Duration::from_millis(1),
            Duration::from_millis(MAX_BACKEND_TIMEOUT_MS),
        );
        let initial_deadline = checked_tokio_deadline(tokio::time::Instant::now(), idle_timeout);
        let capture_raw_chunks = meta.cache_write.is_some() && max_raw_capture_bytes > 0;
        Self {
            upstream: Box::pin(upstream),
            idle_timeout,
            idle_sleep: Box::pin(tokio::time::sleep_until(initial_deadline)),
            done_deadline_armed: false,
            collector: Some(collector),
            raw_chunks: Vec::new(),
            raw_bytes_captured: 0,
            max_raw_capture_bytes,
            capture_raw_chunks,
            raw_chunks_truncated: false,
            meta: Some(meta),
            finalizing: None,
            pending_terminal: None,
            finished: false,
        }
    }

    fn take_completed_trace(
        &mut self,
        error_msg: Option<String>,
        error_if_not_done: Option<String>,
    ) -> Option<(CompletedTrace, StreamTraceMeta)> {
        let (Some(collector), Some(meta)) = (self.collector.take(), self.meta.take()) else {
            return None;
        };
        let raw_chunks = std::mem::take(&mut self.raw_chunks);
        let raw_sse_truncated = self.raw_chunks_truncated;
        let summary = collector.finish();
        let resolved_error = error_msg.or(if summary.saw_done {
            None
        } else {
            error_if_not_done
        });

        let trace = CompletedTrace {
            id: meta.trace_id.clone(),
            ts: Utc::now().to_rfc3339(),
            backend: meta.backend.clone(),
            model: meta.model.clone(),
            endpoint: meta.endpoint.clone(),
            stream: true,
            cache_hit: false,
            status_code: meta.status_code,
            ttft_ms: summary.ttft_ms,
            total_ms: summary.total_ms,
            itl_p50_ms: summary.itl_p50_ms,
            itl_p95_ms: summary.itl_p95_ms,
            prompt_tokens: summary.prompt_tokens,
            completion_tokens: summary.completion_tokens,
            usage_estimated: summary.usage_estimated,
            tok_per_sec: summary.tok_per_sec,
            has_tool_calls: summary.has_tool_calls,
            request_json: meta.request_json.clone(),
            response_json: None,
            assembled_text: summary.assembled_text,
            tool_calls: summary.tool_calls,
            tool_calls_json: summary.tool_calls_json,
            error_msg: resolved_error,
            request_headers: meta.request_headers.clone(),
            response_headers: meta.response_headers.clone(),
            raw_sse_chunks: raw_chunks,
            raw_sse_truncated,
            malformed_sse_chunks: summary.malformed_chunks,
            saw_done: summary.saw_done,
        };

        Some((trace, meta))
    }

    fn begin_finalize(
        &mut self,
        error_msg: Option<String>,
        error_if_not_done: Option<String>,
        mark_unhealthy_if_not_done: bool,
        terminal: Option<std::result::Result<Bytes, std::io::Error>>,
    ) {
        if self.finished || self.finalizing.is_some() {
            return;
        }
        let Some((trace, meta)) = self.take_completed_trace(error_msg, error_if_not_done) else {
            self.finished = true;
            self.pending_terminal = Some(terminal);
            return;
        };

        let resolved_terminal = if trace.error_msg.is_none() {
            None
        } else {
            if mark_unhealthy_if_not_done && !trace.saw_done {
                meta.state.router.mark_unhealthy(&meta.backend);
            }
            terminal
        };

        self.pending_terminal = Some(resolved_terminal);
        // Spawn persistence onto the Tokio runtime so dropping SseTeeStream while finalization is
        // Poll::Pending (e.g. client disconnects right after `[DONE]` under SQLite contention)
        // detaches the JoinHandle instead of cancelling trace and cache writes mid-flight.
        self.finalizing = Some(if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let guard = PersistenceGuard::new(Arc::clone(&meta.state));
            let join = handle.spawn(persist_stream_trace_and_cache(trace, meta, Some(guard)));
            Box::pin(async move {
                let _ = join.await;
            })
        } else {
            Box::pin(persist_stream_trace_and_cache(trace, meta, None))
        });
    }
}

async fn persist_stream_trace_and_cache(
    mut trace: CompletedTrace,
    meta: StreamTraceMeta,
    _guard: Option<PersistenceGuard>,
) {
    let state = Arc::clone(&meta.state);
    if let Some(cache_spec) = meta.cache_write {
        if trace.status_code == 200
            && trace.error_msg.is_none()
            && !trace.raw_sse_truncated
            && !trace.raw_sse_chunks.is_empty()
        {
            let total_len: usize = trace.raw_sse_chunks.iter().map(Bytes::len).sum();
            let mut blob = Vec::with_capacity(total_len);
            for chunk in &trace.raw_sse_chunks {
                blob.extend_from_slice(chunk);
            }
            let cached_meta = CachedResponseMeta {
                content_type: cache_spec.content_type,
                prompt_tokens: trace.prompt_tokens,
                completion_tokens: trace.completion_tokens,
                usage_estimated: trace.usage_estimated,
                assembled_text: trace.assembled_text.clone(),
                tool_calls_json: trace.tool_calls_json.clone(),
                has_tool_calls: trace.has_tool_calls,
            };
            if let Ok(headers_json) = serde_json::to_string(&cached_meta) {
                if let Err(err) = state
                    .storage
                    .cache_put(
                        cache_spec.cache_key,
                        trace.model.clone(),
                        true,
                        headers_json,
                        blob,
                        cache_spec.max_entries,
                        cache_spec.ttl_secs,
                    )
                    .await
                {
                    tracing::warn!(trace_id = %trace.id, error = %err, "failed to persist streaming cache entry");
                }
            }
        }
    }

    let raw_sse_bytes: usize = trace.raw_sse_chunks.iter().map(Bytes::len).sum();
    if raw_sse_bytes > MAX_RECENT_RAW_SSE_BYTES {
        trace.raw_sse_chunks = Vec::new();
    }

    let stored = StoredTrace::from(&trace);
    if let Err(err) = state.storage.insert_trace(stored).await {
        tracing::warn!(trace_id = %trace.id, error = %err, "failed to persist streaming trace");
    }
    state.record_trace(trace);
}

impl Stream for SseTeeStream {
    type Item = std::result::Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.finished {
            return Poll::Ready(None);
        }

        if let Some(fut) = this.finalizing.as_mut() {
            return match fut.as_mut().poll(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(()) => {
                    this.finalizing = None;
                    this.finished = true;
                    Poll::Ready(this.pending_terminal.take().flatten())
                }
            };
        }

        match this.upstream.as_mut().poll_next(cx) {
            Poll::Pending => match this.idle_sleep.as_mut().poll(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(()) => {
                    let msg = format!(
                        "upstream stream idle timeout after {}ms",
                        this.idle_timeout.as_millis()
                    );
                    this.begin_finalize(
                        None,
                        Some(msg.clone()),
                        true,
                        Some(Err(std::io::Error::new(std::io::ErrorKind::TimedOut, msg))),
                    );
                    if let Some(fut) = this.finalizing.as_mut() {
                        match fut.as_mut().poll(cx) {
                            Poll::Pending => Poll::Pending,
                            Poll::Ready(()) => {
                                this.finalizing = None;
                                this.finished = true;
                                Poll::Ready(this.pending_terminal.take().flatten())
                            }
                        }
                    } else {
                        this.finished = true;
                        Poll::Ready(this.pending_terminal.take().flatten())
                    }
                }
            },
            Poll::Ready(Some(Ok(chunk))) => {
                if !chunk.is_empty() {
                    if let Some(collector) = this.collector.as_mut() {
                        collector.push_chunk(&chunk);
                    }
                    let saw_done = this.collector.as_ref().is_some_and(SseCollector::is_done);
                    let now = tokio::time::Instant::now();
                    if saw_done {
                        if !this.done_deadline_armed {
                            this.done_deadline_armed = true;
                            let grace = this.idle_timeout.min(POST_DONE_EOF_GRACE);
                            this.idle_sleep
                                .as_mut()
                                .reset(checked_tokio_deadline(now, grace));
                        }
                    } else {
                        this.idle_sleep
                            .as_mut()
                            .reset(checked_tokio_deadline(now, this.idle_timeout));
                    }
                    if this.capture_raw_chunks && !this.raw_chunks_truncated {
                        if this.raw_bytes_captured.saturating_add(chunk.len())
                            <= this.max_raw_capture_bytes
                        {
                            this.raw_bytes_captured += chunk.len();
                            this.raw_chunks.push(chunk.clone());
                        } else {
                            this.raw_chunks = Vec::new();
                            this.raw_chunks_truncated = true;
                        }
                    }
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                if let Some(meta) = this.meta.as_ref() {
                    meta.state.router.mark_unhealthy(&meta.backend);
                }
                let msg = format!("upstream stream error: {err}");
                this.begin_finalize(
                    Some(msg.clone()),
                    None,
                    false,
                    Some(Err(std::io::Error::other(msg))),
                );
                if let Some(fut) = this.finalizing.as_mut() {
                    match fut.as_mut().poll(cx) {
                        Poll::Pending => Poll::Pending,
                        Poll::Ready(()) => {
                            this.finalizing = None;
                            this.finished = true;
                            Poll::Ready(this.pending_terminal.take().flatten())
                        }
                    }
                } else {
                    this.finished = true;
                    Poll::Ready(this.pending_terminal.take().flatten())
                }
            }
            Poll::Ready(None) => {
                this.begin_finalize(None, None, false, None);
                if let Some(fut) = this.finalizing.as_mut() {
                    match fut.as_mut().poll(cx) {
                        Poll::Pending => Poll::Pending,
                        Poll::Ready(()) => {
                            this.finalizing = None;
                            this.finished = true;
                            Poll::Ready(this.pending_terminal.take().flatten())
                        }
                    }
                } else {
                    this.finished = true;
                    Poll::Ready(this.pending_terminal.take().flatten())
                }
            }
        }
    }
}

impl Drop for SseTeeStream {
    fn drop(&mut self) {
        if !self.finished && self.finalizing.is_none() {
            if let Some((trace, meta)) = self.take_completed_trace(
                None,
                Some("client disconnected before stream completed".to_string()),
            ) {
                self.finished = true;
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    let guard = PersistenceGuard::new(Arc::clone(&meta.state));
                    handle.spawn(persist_stream_trace_and_cache(trace, meta, Some(guard)));
                } else {
                    meta.state.record_trace(trace);
                }
            }
        }
    }
}

async fn read_inbound_body(body: Body) -> std::result::Result<Bytes, LlmtapError> {
    match tokio::time::timeout(
        INBOUND_BODY_READ_TIMEOUT,
        axum::body::to_bytes(body, MAX_REQUEST_BODY_BYTES),
    )
    .await
    {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(err)) => Err(LlmtapError::BadRequest(format!(
            "failed to read request body: {err}"
        ))),
        Err(_) => Err(LlmtapError::BadRequest(format!(
            "request body read timed out after {}s",
            INBOUND_BODY_READ_TIMEOUT.as_secs()
        ))),
    }
}

async fn chat_completions_handler(
    State(state): State<Arc<ProxyState>>,
    req_headers: HeaderMap,
    body: Body,
) -> std::result::Result<Response, LlmtapError> {
    let raw_body = read_inbound_body(body).await?;
    forward_endpoint(state, "/v1/chat/completions", req_headers, raw_body, true).await
}

async fn completions_handler(
    State(state): State<Arc<ProxyState>>,
    req_headers: HeaderMap,
    body: Body,
) -> std::result::Result<Response, LlmtapError> {
    let raw_body = read_inbound_body(body).await?;
    forward_endpoint(state, "/v1/completions", req_headers, raw_body, true).await
}

async fn embeddings_handler(
    State(state): State<Arc<ProxyState>>,
    req_headers: HeaderMap,
    body: Body,
) -> std::result::Result<Response, LlmtapError> {
    let raw_body = read_inbound_body(body).await?;
    forward_endpoint(state, "/v1/embeddings", req_headers, raw_body, false).await
}

async fn forward_endpoint(
    state: Arc<ProxyState>,
    path: &str,
    req_headers: HeaderMap,
    raw_body: axum::body::Bytes,
    allow_stream: bool,
) -> std::result::Result<Response, LlmtapError> {
    let mut payload: Value = serde_json::from_slice(&raw_body)
        .map_err(|err| LlmtapError::BadRequest(format!("invalid JSON body: {err}")))?;
    drop(raw_body);
    if !payload.is_object() {
        return Err(LlmtapError::BadRequest(
            "request body must be a JSON object".to_string(),
        ));
    }
    let requested_model = match payload.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Some(_) => {
            return Err(LlmtapError::BadRequest(
                "'model' field must be a string".to_string(),
            ));
        }
    };
    let prompt_chars = compute_prompt_chars(&payload);
    let prompt_bytes = compute_prompt_bytes(&payload);
    let wants_stream = allow_stream
        && payload
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);

    let raw_candidates = state
        .router
        .resolve_candidates(requested_model.as_deref(), prompt_chars)?;
    let candidates = state.router.order_candidates_by_health(raw_candidates);
    let original_request_json = serde_json::to_string(&payload).unwrap_or_default();
    let captured_request_headers = capture_request_headers(&req_headers);

    let trace_id = state.next_trace_id();
    let req_start = Instant::now();

    let cache_mode = state.cache_mode();
    let cache_decision = evaluate_cache_policy(cache_mode, &payload, &req_headers);
    let cache_header = match cache_decision {
        CacheDecision::UseCache => "MISS",
        CacheDecision::Bypass { header } => header,
    };

    // Pre-byte failover loop: checks cache per candidate in health-priority order so a recovered
    // primary is never shadowed by an earlier fallback cache entry, and only retries the next
    // candidate before ANY response bytes are sent downstream.
    let mut selected: Option<(
        crate::router::ResolvedCandidate,
        reqwest::Response,
        StatusCode,
        Duration,
        Instant,
        Option<String>,
    )> = None;
    let mut saw_cache_miss = false;
    let total_candidates = candidates.len();
    for (idx, candidate) in candidates.into_iter().enumerate() {
        let candidate_cache_key = if cache_decision == CacheDecision::UseCache {
            let cache_scope = cache_backend_scope(&candidate.backend.name, path);
            let key = compute_cache_key(&cache_scope, &candidate.model, wants_stream, &payload);
            match state
                .storage
                .cache_get(&key, state.config.cache.ttl_secs)
                .await
            {
                Ok(Some(entry)) => {
                    state.runtime_cache_hits.fetch_add(1, Ordering::Relaxed);
                    let elapsed = req_start.elapsed();
                    let total_ms = elapsed.as_secs_f64() * 1000.0;
                    let ttft_header_ms = elapsed.as_millis();
                    let meta: CachedResponseMeta =
                        serde_json::from_str(&entry.response_headers_json).unwrap_or_else(|_| {
                            CachedResponseMeta {
                                content_type: if entry.is_stream {
                                    "text/event-stream; charset=utf-8".to_string()
                                } else {
                                    "application/json".to_string()
                                },
                                prompt_tokens: 0,
                                completion_tokens: 0,
                                usage_estimated: true,
                                assembled_text: String::new(),
                                tool_calls_json: None,
                                has_tool_calls: false,
                            }
                        });

                    let response_json = if entry.is_stream {
                        None
                    } else {
                        std::str::from_utf8(&entry.payload_blob)
                            .ok()
                            .map(str::to_owned)
                    };
                    let tool_calls: Vec<AssembledToolCall> = meta
                        .tool_calls_json
                        .as_deref()
                        .and_then(|s| serde_json::from_str(s).ok())
                        .unwrap_or_default();

                    let mut response = Response::new(Body::from(entry.payload_blob));
                    *response.status_mut() = StatusCode::OK;
                    let headers = response.headers_mut();
                    if let Ok(ct) = HeaderValue::from_str(&meta.content_type) {
                        headers.insert(header::CONTENT_TYPE, ct);
                    } else {
                        headers.insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static(if entry.is_stream {
                                "text/event-stream; charset=utf-8"
                            } else {
                                "application/json"
                            }),
                        );
                    }
                    if entry.is_stream {
                        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
                        insert_header_safe(headers, "x-accel-buffering", "no");
                    }
                    insert_header_safe(headers, HEADER_TRACE_ID, &trace_id);
                    insert_header_safe(headers, HEADER_BACKEND, &candidate.backend.name);
                    insert_header_safe(headers, HEADER_MODEL, &candidate.model);
                    insert_header_safe(headers, HEADER_CACHE, "HIT");
                    if !entry.is_stream {
                        insert_header_safe(headers, HEADER_TTFT_MS, &ttft_header_ms.to_string());
                    }
                    let captured_response_headers = capture_response_headers(response.headers());

                    let trace = CompletedTrace {
                        id: trace_id.clone(),
                        ts: Utc::now().to_rfc3339(),
                        backend: candidate.backend.name.clone(),
                        model: candidate.model.clone(),
                        endpoint: path.to_string(),
                        stream: entry.is_stream,
                        cache_hit: true,
                        status_code: StatusCode::OK.as_u16(),
                        ttft_ms: Some(total_ms),
                        total_ms,
                        itl_p50_ms: None,
                        itl_p95_ms: None,
                        prompt_tokens: meta.prompt_tokens,
                        completion_tokens: meta.completion_tokens,
                        usage_estimated: meta.usage_estimated,
                        tok_per_sec: None,
                        has_tool_calls: meta.has_tool_calls,
                        request_json: original_request_json,
                        response_json,
                        assembled_text: meta.assembled_text,
                        tool_calls,
                        tool_calls_json: meta.tool_calls_json,
                        error_msg: None,
                        request_headers: captured_request_headers,
                        response_headers: captured_response_headers,
                        raw_sse_chunks: Vec::new(),
                        raw_sse_truncated: false,
                        malformed_sse_chunks: 0,
                        saw_done: entry.is_stream,
                    };

                    if let Err(err) = state.storage.insert_trace(StoredTrace::from(&trace)).await {
                        tracing::warn!(trace_id = %trace.id, error = %err, "failed to persist cache-hit trace");
                    }
                    state.record_trace(trace);
                    return Ok(response);
                }
                Ok(None) => {
                    saw_cache_miss = true;
                }
                Err(err) => {
                    tracing::warn!(cache_key = %key, error = %err, "cache lookup failed; falling through to upstream");
                }
            }
            Some(key)
        } else {
            None
        };

        let is_last = idx + 1 == total_candidates;
        let url = join_url(&candidate.backend.base_url, path);
        let timeout = clamped_backend_timeout(candidate.backend.timeout_ms);
        let attempt_start = Instant::now();

        let prev_model = payload.as_object_mut().and_then(|obj| {
            obj.insert("model".to_string(), Value::String(candidate.model.clone()))
        });
        let mut upstream_req = state.client.post(&url).json(&payload);
        if let Some(obj) = payload.as_object_mut() {
            match prev_model {
                Some(prev) => {
                    obj.insert("model".to_string(), prev);
                }
                None => {
                    obj.remove("model");
                }
            }
        }
        if let Some(auth) = req_headers.get(header::AUTHORIZATION) {
            upstream_req = upstream_req.header(header::AUTHORIZATION, auth);
        }

        // Apply timeout to pre-byte connect + response headers (NOT total SSE stream lifetime).
        let send_result = tokio::time::timeout(timeout, upstream_req.send()).await;
        let upstream_resp = match send_result {
            Ok(Ok(resp)) => resp,
            Ok(Err(err)) => {
                state.router.mark_unhealthy(&candidate.backend.name);
                let is_timeout = err.is_timeout();
                let msg = if is_timeout {
                    format!("backend '{}' timed out: {err}", candidate.backend.name)
                } else {
                    format!("backend '{}' request failed: {err}", candidate.backend.name)
                };
                if !is_last {
                    tracing::warn!(
                        trace_id = %trace_id,
                        backend = %candidate.backend.name,
                        error = %msg,
                        "pre-byte failure; failing over to next candidate"
                    );
                    continue;
                }
                if saw_cache_miss {
                    state.runtime_cache_misses.fetch_add(1, Ordering::Relaxed);
                }
                let status_code = if is_timeout { 504 } else { 502 };
                let err_val = if is_timeout {
                    LlmtapError::UpstreamTimeout(msg.clone())
                } else {
                    LlmtapError::UpstreamTransport(msg.clone())
                };
                let err_resp = error_response_with_trace_headers(
                    err_val,
                    &trace_id,
                    &candidate.backend.name,
                    &candidate.model,
                    cache_header,
                );
                let failed_trace = CompletedTrace {
                    id: trace_id,
                    ts: Utc::now().to_rfc3339(),
                    backend: candidate.backend.name,
                    model: candidate.model,
                    endpoint: path.to_string(),
                    stream: wants_stream,
                    cache_hit: false,
                    status_code,
                    ttft_ms: None,
                    total_ms: req_start.elapsed().as_secs_f64() * 1000.0,
                    itl_p50_ms: None,
                    itl_p95_ms: None,
                    prompt_tokens: estimate_tokens_from_bytes(prompt_bytes),
                    completion_tokens: 0,
                    usage_estimated: true,
                    tok_per_sec: None,
                    has_tool_calls: false,
                    request_json: original_request_json,
                    response_json: None,
                    assembled_text: String::new(),
                    tool_calls: Vec::new(),
                    tool_calls_json: None,
                    error_msg: Some(msg),
                    request_headers: captured_request_headers,
                    response_headers: capture_response_headers(err_resp.headers()),
                    raw_sse_chunks: Vec::new(),
                    raw_sse_truncated: false,
                    malformed_sse_chunks: 0,
                    saw_done: false,
                };
                let _ = state
                    .storage
                    .insert_trace(StoredTrace::from(&failed_trace))
                    .await;
                state.record_trace(failed_trace);
                return Ok(err_resp);
            }
            Err(_) => {
                state.router.mark_unhealthy(&candidate.backend.name);
                let msg = format!(
                    "backend '{}' timed out waiting for response headers after {}ms",
                    candidate.backend.name,
                    timeout.as_millis()
                );
                if !is_last {
                    tracing::warn!(
                        trace_id = %trace_id,
                        backend = %candidate.backend.name,
                        error = %msg,
                        "pre-byte header timeout; failing over to next candidate"
                    );
                    continue;
                }
                if saw_cache_miss {
                    state.runtime_cache_misses.fetch_add(1, Ordering::Relaxed);
                }
                let err_resp = error_response_with_trace_headers(
                    LlmtapError::UpstreamTimeout(msg.clone()),
                    &trace_id,
                    &candidate.backend.name,
                    &candidate.model,
                    cache_header,
                );
                let failed_trace = CompletedTrace {
                    id: trace_id,
                    ts: Utc::now().to_rfc3339(),
                    backend: candidate.backend.name,
                    model: candidate.model,
                    endpoint: path.to_string(),
                    stream: wants_stream,
                    cache_hit: false,
                    status_code: 504,
                    ttft_ms: None,
                    total_ms: req_start.elapsed().as_secs_f64() * 1000.0,
                    itl_p50_ms: None,
                    itl_p95_ms: None,
                    prompt_tokens: estimate_tokens_from_bytes(prompt_bytes),
                    completion_tokens: 0,
                    usage_estimated: true,
                    tok_per_sec: None,
                    has_tool_calls: false,
                    request_json: original_request_json,
                    response_json: None,
                    assembled_text: String::new(),
                    tool_calls: Vec::new(),
                    tool_calls_json: None,
                    error_msg: Some(msg),
                    request_headers: captured_request_headers,
                    response_headers: capture_response_headers(err_resp.headers()),
                    raw_sse_chunks: Vec::new(),
                    raw_sse_truncated: false,
                    malformed_sse_chunks: 0,
                    saw_done: false,
                };
                let _ = state
                    .storage
                    .insert_trace(StoredTrace::from(&failed_trace))
                    .await;
                state.record_trace(failed_trace);
                return Ok(err_resp);
            }
        };

        let status = StatusCode::from_u16(upstream_resp.status().as_u16())
            .unwrap_or(StatusCode::BAD_GATEWAY);
        if is_retryable_status(status) {
            state.router.mark_unhealthy(&candidate.backend.name);
            if !is_last {
                tracing::warn!(
                    trace_id = %trace_id,
                    backend = %candidate.backend.name,
                    status = status.as_u16(),
                    "pre-byte retryable HTTP status; failing over to next candidate"
                );
                continue;
            }
        } else if status.is_success() {
            state.router.mark_healthy(
                &candidate.backend.name,
                attempt_start.elapsed().as_millis() as u64,
            );
        }

        selected = Some((
            candidate,
            upstream_resp,
            status,
            timeout,
            attempt_start,
            candidate_cache_key,
        ));
        break;
    }

    drop(payload);

    if saw_cache_miss {
        state.runtime_cache_misses.fetch_add(1, Ordering::Relaxed);
    }

    let Some((winner, upstream_resp, status, timeout, attempt_start, cache_key)) = selected else {
        return Err(LlmtapError::NoHealthyBackends(
            "all candidate backends failed".to_string(),
        ));
    };

    let backend_name = winner.backend.name;
    let resolved_model = winner.model;
    let request_json = original_request_json;

    // Inspect upstream content-type BEFORE sending any body bytes downstream.
    let content_type = upstream_resp.headers().get(header::CONTENT_TYPE).cloned();
    let stream_sse = allow_stream
        && status.is_success()
        && status != StatusCode::NO_CONTENT
        && (is_event_stream_content_type(content_type.as_ref())
            || (wants_stream && !is_json_content_type(content_type.as_ref())));

    if stream_sse {
        let resolved_ct = content_type
            .as_ref()
            .and_then(|v| v.to_str().ok())
            .unwrap_or("text/event-stream; charset=utf-8")
            .to_string();
        let mut resp_headers_map = HeaderMap::new();
        if let Some(ct) = content_type {
            resp_headers_map.insert(header::CONTENT_TYPE, ct);
        } else {
            resp_headers_map.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream; charset=utf-8"),
            );
        }
        resp_headers_map.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        insert_header_safe(&mut resp_headers_map, "x-accel-buffering", "no");
        insert_header_safe(&mut resp_headers_map, HEADER_TRACE_ID, &trace_id);
        insert_header_safe(&mut resp_headers_map, HEADER_BACKEND, &backend_name);
        insert_header_safe(&mut resp_headers_map, HEADER_MODEL, &resolved_model);
        insert_header_safe(&mut resp_headers_map, HEADER_CACHE, cache_header);
        let captured_response_headers = capture_response_headers(&resp_headers_map);

        let cache_write = cache_key.map(|key| CacheWriteSpec {
            cache_key: key,
            max_entries: state.config.cache.max_entries,
            ttl_secs: state.config.cache.ttl_secs,
            content_type: resolved_ct,
        });
        let collector = SseCollector::new(req_start, prompt_bytes);
        let meta = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: trace_id.clone(),
            backend: backend_name.clone(),
            model: resolved_model.clone(),
            endpoint: path.to_string(),
            status_code: status.as_u16(),
            request_json,
            request_headers: captured_request_headers,
            response_headers: captured_response_headers,
            cache_write,
        };
        let tee_stream = SseTeeStream::new(
            upstream_resp.bytes_stream(),
            collector,
            meta,
            timeout,
            MAX_RAW_SSE_CAPTURE_BYTES,
        );

        let mut response = Response::new(Body::from_stream(tee_stream));
        *response.status_mut() = status;
        *response.headers_mut() = resp_headers_map;

        return Ok(response);
    }

    let mut resp_bytes = Vec::new();
    let mut body_stream = upstream_resp.bytes_stream();
    let mut body_err: Option<(u16, LlmtapError)> = None;
    let deadline = checked_std_deadline(attempt_start, timeout);

    loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .unwrap_or(Duration::ZERO);
        if remaining.is_zero() {
            let msg = format!(
                "backend '{backend_name}' body timed out after {}ms",
                timeout.as_millis()
            );
            body_err = Some((504, LlmtapError::UpstreamTimeout(msg)));
            break;
        }
        match tokio::time::timeout(remaining, body_stream.next()).await {
            Ok(Some(Ok(chunk))) => {
                if resp_bytes.len().saturating_add(chunk.len()) > MAX_REQUEST_BODY_BYTES {
                    let msg = format!(
                        "backend '{backend_name}' response body exceeded {} byte limit",
                        MAX_REQUEST_BODY_BYTES
                    );
                    body_err = Some((502, LlmtapError::UpstreamTransport(msg)));
                    break;
                }
                resp_bytes.extend_from_slice(&chunk);
            }
            Ok(Some(Err(err))) => {
                let is_timeout = err.is_timeout();
                let msg = if is_timeout {
                    format!("backend '{backend_name}' body timed out: {err}")
                } else {
                    format!("backend '{backend_name}' body read failed: {err}")
                };
                let mapped = if is_timeout {
                    (504, LlmtapError::UpstreamTimeout(msg))
                } else {
                    (502, LlmtapError::UpstreamTransport(msg))
                };
                body_err = Some(mapped);
                break;
            }
            Ok(None) => break,
            Err(_) => {
                let msg = format!(
                    "backend '{backend_name}' body timed out after {}ms",
                    timeout.as_millis()
                );
                body_err = Some((504, LlmtapError::UpstreamTimeout(msg)));
                break;
            }
        }
    }

    if let Some((err_status, err)) = body_err {
        state.router.mark_unhealthy(&backend_name);
        let msg = err.to_string();
        let err_resp = error_response_with_trace_headers(
            err,
            &trace_id,
            &backend_name,
            &resolved_model,
            cache_header,
        );
        let failed_trace = CompletedTrace {
            id: trace_id,
            ts: Utc::now().to_rfc3339(),
            backend: backend_name,
            model: resolved_model,
            endpoint: path.to_string(),
            stream: wants_stream,
            cache_hit: false,
            status_code: err_status,
            ttft_ms: None,
            total_ms: req_start.elapsed().as_secs_f64() * 1000.0,
            itl_p50_ms: None,
            itl_p95_ms: None,
            prompt_tokens: estimate_tokens_from_bytes(prompt_bytes),
            completion_tokens: 0,
            usage_estimated: true,
            tok_per_sec: None,
            has_tool_calls: false,
            request_json,
            response_json: None,
            assembled_text: String::new(),
            tool_calls: Vec::new(),
            tool_calls_json: None,
            error_msg: Some(msg),
            request_headers: captured_request_headers,
            response_headers: capture_response_headers(err_resp.headers()),
            raw_sse_chunks: Vec::new(),
            raw_sse_truncated: false,
            malformed_sse_chunks: 0,
            saw_done: false,
        };
        let _ = state
            .storage
            .insert_trace(StoredTrace::from(&failed_trace))
            .await;
        state.record_trace(failed_trace);
        return Ok(err_resp);
    }

    let elapsed = req_start.elapsed();
    let total_ms = elapsed.as_secs_f64() * 1000.0;
    let ttft_header_ms = elapsed.as_millis();

    let mut resp_headers_map = HeaderMap::new();
    if let Some(ct) = content_type.clone() {
        resp_headers_map.insert(header::CONTENT_TYPE, ct);
    } else {
        resp_headers_map.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
    }
    insert_header_safe(&mut resp_headers_map, HEADER_TRACE_ID, &trace_id);
    insert_header_safe(&mut resp_headers_map, HEADER_BACKEND, &backend_name);
    insert_header_safe(&mut resp_headers_map, HEADER_MODEL, &resolved_model);
    insert_header_safe(&mut resp_headers_map, HEADER_CACHE, cache_header);
    if status.is_success() {
        insert_header_safe(
            &mut resp_headers_map,
            HEADER_TTFT_MS,
            &ttft_header_ms.to_string(),
        );
    }
    let captured_response_headers = capture_response_headers(&resp_headers_map);

    let resp_bytes = Bytes::from(resp_bytes);

    let trace = build_non_streaming_trace(NonStreamingTraceInput {
        trace_id: trace_id.clone(),
        backend: backend_name.clone(),
        model: resolved_model.clone(),
        endpoint: path.to_string(),
        stream: wants_stream,
        status_code: status.as_u16(),
        total_ms,
        prompt_bytes,
        request_json,
        request_headers: captured_request_headers,
        response_headers: captured_response_headers,
        resp_bytes: &resp_bytes,
    });

    if let Some(key) = cache_key {
        if status == StatusCode::OK {
            let resolved_ct = content_type
                .as_ref()
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let cached_meta = CachedResponseMeta {
                content_type: resolved_ct,
                prompt_tokens: trace.prompt_tokens,
                completion_tokens: trace.completion_tokens,
                usage_estimated: trace.usage_estimated,
                assembled_text: trace.assembled_text.clone(),
                tool_calls_json: trace.tool_calls_json.clone(),
                has_tool_calls: trace.has_tool_calls,
            };
            if let Ok(headers_json) = serde_json::to_string(&cached_meta) {
                if let Err(err) = state
                    .storage
                    .cache_put(
                        key,
                        resolved_model.clone(),
                        false,
                        headers_json,
                        resp_bytes.to_vec(),
                        state.config.cache.max_entries,
                        state.config.cache.ttl_secs,
                    )
                    .await
                {
                    tracing::warn!(trace_id = %trace.id, error = %err, "failed to persist non-streaming cache entry");
                }
            }
        }
    }

    if let Err(err) = state.storage.insert_trace(StoredTrace::from(&trace)).await {
        tracing::warn!(trace_id = %trace.id, error = %err, "failed to persist non-streaming trace");
    }
    state.record_trace(trace);

    let mut response = Response::new(Body::from(resp_bytes));
    *response.status_mut() = status;
    *response.headers_mut() = resp_headers_map;

    Ok(response)
}

struct NonStreamingTraceInput<'a> {
    trace_id: String,
    backend: String,
    model: String,
    endpoint: String,
    stream: bool,
    status_code: u16,
    total_ms: f64,
    prompt_bytes: usize,
    request_json: String,
    request_headers: Vec<(String, String)>,
    response_headers: Vec<(String, String)>,
    resp_bytes: &'a [u8],
}

fn build_non_streaming_trace(input: NonStreamingTraceInput<'_>) -> CompletedTrace {
    let parsed = serde_json::from_slice::<Value>(input.resp_bytes).ok();
    let response_json = std::str::from_utf8(input.resp_bytes)
        .ok()
        .map(str::to_owned);

    let assembled_text = parsed
        .as_ref()
        .and_then(select_primary_choice)
        .and_then(|choice| {
            choice
                .pointer("/message/content")
                .and_then(Value::as_str)
                .or_else(|| choice.get("text").and_then(Value::as_str))
        })
        .unwrap_or("")
        .to_string();

    let tool_calls = parsed
        .as_ref()
        .map(extract_non_streaming_tool_calls)
        .unwrap_or_default();
    let has_tool_calls = !tool_calls.is_empty();
    let tool_calls_json = if has_tool_calls {
        serde_json::to_string(&tool_calls).ok()
    } else {
        None
    };

    let usage = parsed
        .as_ref()
        .and_then(|v| v.get("usage"))
        .and_then(Value::as_object);
    let upstream_pt = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64);
    let upstream_ct = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64);

    let tool_bytes: usize = tool_calls
        .iter()
        .map(|tc| tc.function.name.len() + tc.function.arguments.len())
        .sum();
    let est_pt = estimate_tokens_from_bytes(input.prompt_bytes);
    let est_ct = estimate_tokens_from_bytes(assembled_text.len() + tool_bytes);

    let (prompt_tokens, completion_tokens, usage_estimated) = match (upstream_pt, upstream_ct) {
        (Some(pt), Some(ct)) => (pt, ct, false),
        (Some(pt), None) if input.endpoint == "/v1/embeddings" => (pt, 0, false),
        (Some(pt), None) => (pt, est_ct, true),
        (None, Some(ct)) => (est_pt, ct, true),
        (None, None) => (est_pt, est_ct, true),
    };

    let tok_per_sec = if completion_tokens > 0 && input.total_ms > 0.0 {
        let rate = completion_tokens as f64 / (input.total_ms / 1000.0);
        rate.is_finite().then_some(rate)
    } else {
        None
    };

    let error_msg = if input.status_code >= 400 {
        parsed
            .as_ref()
            .and_then(|v| v.pointer("/error/message").and_then(Value::as_str))
            .map(str::to_owned)
            .or_else(|| Some(format!("upstream HTTP {}", input.status_code)))
    } else {
        None
    };

    let ttft_ms = if input.status_code < 400 {
        Some(input.total_ms)
    } else {
        None
    };

    CompletedTrace {
        id: input.trace_id,
        ts: Utc::now().to_rfc3339(),
        backend: input.backend,
        model: input.model,
        endpoint: input.endpoint,
        stream: input.stream,
        cache_hit: false,
        status_code: input.status_code,
        ttft_ms,
        total_ms: input.total_ms,
        itl_p50_ms: None,
        itl_p95_ms: None,
        prompt_tokens,
        completion_tokens,
        usage_estimated,
        tok_per_sec,
        has_tool_calls,
        request_json: input.request_json,
        response_json,
        assembled_text,
        tool_calls,
        tool_calls_json,
        error_msg,
        request_headers: input.request_headers,
        response_headers: input.response_headers,
        raw_sse_chunks: Vec::new(),
        raw_sse_truncated: false,
        malformed_sse_chunks: 0,
        saw_done: false,
    }
}

async fn read_bounded_json(
    mut resp: reqwest::Response,
    max_bytes: usize,
    deadline: tokio::time::Instant,
) -> Option<Value> {
    let mut buf = Vec::new();
    loop {
        match tokio::time::timeout_at(deadline, resp.chunk()).await {
            Ok(Ok(Some(chunk))) => {
                if buf.len().saturating_add(chunk.len()) > max_bytes {
                    return None;
                }
                buf.extend_from_slice(&chunk);
            }
            Ok(Ok(None)) => break,
            Ok(Err(_)) | Err(_) => return None,
        }
    }
    serde_json::from_slice(&buf).ok()
}

async fn models_handler(State(state): State<Arc<ProxyState>>) -> impl IntoResponse {
    let mut seen = HashSet::new();
    let mut models = Vec::new();
    let created = unix_secs();

    for route in &state.config.routes {
        if seen.insert(route.alias.clone()) {
            models.push(json!({
                "id": route.alias,
                "object": "model",
                "created": created,
                "owned_by": "llmtap-route"
            }));
        }
    }

    let probe_timeout = Duration::from_secs(2);
    let probe_futs = state.config.backends.iter().map(|backend| {
        let client = state.client.clone();
        let backend_name = backend.name.clone();
        let base_url = backend.base_url.clone();
        let is_unhealthy = state.router.backend_status(&backend.name) == HealthStatus::Unhealthy;
        async move {
            if is_unhealthy {
                return Vec::new();
            }
            let deadline = checked_tokio_deadline(tokio::time::Instant::now(), probe_timeout);
            let models_url = join_url(&base_url, "/v1/models");
            let tags_url = join_url(&base_url, "/api/tags");

            let openai_fut = async {
                let resp = tokio::time::timeout_at(deadline, client.get(&models_url).send())
                    .await
                    .ok()?
                    .ok()?;
                if !resp.status().is_success() {
                    return None;
                }
                let json_body =
                    read_bounded_json(resp, MAX_MODELS_RESPONSE_BYTES, deadline).await?;
                json_body.get("data").and_then(Value::as_array).cloned()
            };

            let ollama_fut = async {
                let resp = tokio::time::timeout_at(deadline, client.get(&tags_url).send())
                    .await
                    .ok()?
                    .ok()?;
                if !resp.status().is_success() {
                    return None;
                }
                let json_body =
                    read_bounded_json(resp, MAX_MODELS_RESPONSE_BYTES, deadline).await?;
                let items = json_body.get("models").and_then(Value::as_array)?;
                Some(
                    items
                        .iter()
                        .filter_map(|m| m.get("name").and_then(Value::as_str))
                        .map(|name| {
                            json!({
                                "id": name,
                                "object": "model",
                                "created": created,
                                "owned_by": backend_name.clone()
                            })
                        })
                        .collect::<Vec<_>>(),
                )
            };

            let (openai_models, ollama_models) = tokio::join!(openai_fut, ollama_fut);
            if let Some(items) = openai_models {
                if !items.is_empty() || ollama_models.is_none() {
                    return items;
                }
            }
            ollama_models.unwrap_or_default()
        }
    });

    for items in futures_util::future::join_all(probe_futs).await {
        for item in items {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                if seen.insert(id.to_string()) {
                    models.push(item);
                }
            }
        }
    }

    Json(json!({
        "object": "list",
        "data": models
    }))
}

async fn healthz_handler(State(state): State<Arc<ProxyState>>) -> impl IntoResponse {
    state
        .router
        .probe_unhealthy_or_unknown(Duration::from_millis(200))
        .await;
    let backend_statuses: Vec<Value> = state
        .router
        .health_snapshot()
        .into_iter()
        .map(|h| {
            json!({
                "name": h.name,
                "base_url": h.base_url,
                "status": h.status.as_str(),
                "healthy": h.is_healthy(),
                "latency_ms": h.latency_ms
            })
        })
        .collect();

    let cache_stats = state.storage.cache_stats().await.unwrap_or_default();

    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_secs": state.started_at.elapsed().as_secs(),
        "cache": {
            "mode": state.cache_mode().as_str(),
            "entries": cache_stats.entries,
            "hits": state.runtime_cache_hits(),
            "misses": state.runtime_cache_misses(),
            "total_cached_hits": cache_stats.total_hits,
            "payload_bytes": cache_stats.total_bytes
        },
        "backends": backend_statuses
    }))
}

/// Scopes the cache backend namespace by endpoint so `/v1/completions` and `/v1/embeddings`
/// never collide with `/v1/chat/completions` on minimal/overlapping request payloads, while
/// keeping `/v1/chat/completions` verbatim with `compute_cache_key(backend, model, stream, body)`.
fn cache_backend_scope<'a>(backend: &'a str, endpoint: &str) -> Cow<'a, str> {
    if endpoint == "/v1/chat/completions" {
        Cow::Borrowed(backend)
    } else {
        Cow::Owned(format!("{backend}\x1f{endpoint}"))
    }
}

fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

fn is_json_content_type(ct: Option<&HeaderValue>) -> bool {
    ct.and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("json"))
}

fn is_event_stream_content_type(ct: Option<&HeaderValue>) -> bool {
    ct.and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("text/event-stream"))
}

fn insert_header_safe(headers: &mut axum::http::HeaderMap, name: &'static str, value: &str) {
    if let Ok(header_value) = HeaderValue::from_str(value) {
        headers.insert(name, header_value);
    }
}

fn error_response_with_trace_headers(
    err: LlmtapError,
    trace_id: &str,
    backend: &str,
    model: &str,
    cache_header: &str,
) -> Response {
    let mut response = err.into_response();
    let headers = response.headers_mut();
    insert_header_safe(headers, HEADER_TRACE_ID, trace_id);
    insert_header_safe(headers, HEADER_BACKEND, backend);
    insert_header_safe(headers, HEADER_MODEL, model);
    insert_header_safe(headers, HEADER_CACHE, cache_header);
    response
}

fn capture_request_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(name, value)| {
            let key = name.as_str().to_string();
            let redacted = matches!(
                key.as_str(),
                "authorization"
                    | "proxy-authorization"
                    | "cookie"
                    | "x-api-key"
                    | "api-key"
                    | "x-goog-api-key"
            );
            let val = if redacted {
                "[REDACTED]".to_string()
            } else {
                value
                    .to_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|_| "<binary>".to_string())
            };
            (key, val)
        })
        .collect()
}

fn capture_response_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(name, value)| {
            let key = name.as_str().to_string();
            let val = if key == "set-cookie" {
                "[REDACTED]".to_string()
            } else {
                value
                    .to_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|_| "<binary>".to_string())
            };
            (key, val)
        })
        .collect()
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use futures_util::{stream, StreamExt};

    use super::*;

    fn test_state() -> Arc<ProxyState> {
        let mut cfg = Config::default();
        cfg.cache.db_path = PathBuf::from(":memory:");
        Arc::new(ProxyState::new(cfg).expect("in-memory proxy state"))
    }

    #[tokio::test]
    async fn sse_tee_stream_caps_raw_capture_without_dropping_downstream_bytes() {
        let state = test_state();
        let trace_id = state.next_trace_id();
        let req_start = Instant::now();

        let chunks = vec![
            Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"alpha\"}}]}\n\n"),
            Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\" beta\"}}]}\n\n"),
            Bytes::from_static(b"data: [DONE]\n\n"),
        ];
        let expected_all: Vec<u8> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
        let upstream = stream::iter(chunks.into_iter().map(Ok::<Bytes, reqwest::Error>));

        let meta = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: trace_id.clone(),
            backend: "mock".to_string(),
            model: "test-model".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: "{}".to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: Some(CacheWriteSpec {
                cache_key: "cap-test-key".to_string(),
                max_entries: 16,
                ttl_secs: 3600,
                content_type: "text/event-stream; charset=utf-8".to_string(),
            }),
        };

        // Cap below total payload size so capture truncates while downstream forwarding stays verbatim.
        let mut tee = SseTeeStream::new(
            upstream,
            SseCollector::new(req_start, 16),
            meta,
            Duration::from_secs(5),
            40,
        );

        let mut received = Vec::new();
        while let Some(item) = tee.next().await {
            let chunk = item.expect("tee yields chunk");
            received.extend_from_slice(&chunk);
        }

        assert_eq!(received, expected_all);
        let trace = state.find_trace(&trace_id).expect("trace committed");
        assert!(trace.raw_sse_truncated);
        assert!(trace.raw_sse_chunks.is_empty());
        assert_eq!(trace.assembled_text, "alpha beta");
        assert!(trace.saw_done);
        assert!(trace.error_msg.is_none());
    }

    #[tokio::test]
    async fn sse_tee_stream_closes_cleanly_on_post_done_upstream_hang() {
        let state = test_state();
        let trace_id = state.next_trace_id();
        let req_start = Instant::now();

        let done_chunks = stream::iter(vec![
            Ok::<Bytes, reqwest::Error>(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
            )),
            Ok::<Bytes, reqwest::Error>(Bytes::from_static(b"data: [DONE]\n\n")),
        ]);
        // Append a permanently pending stream simulating an upstream that never closes EOF after [DONE].
        let hanging_upstream = done_chunks.chain(stream::pending());

        let meta = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: trace_id.clone(),
            backend: "mock".to_string(),
            model: "test-model".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: "{}".to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: Some(CacheWriteSpec {
                cache_key: "cap-test-key".to_string(),
                max_entries: 16,
                ttl_secs: 3600,
                content_type: "text/event-stream; charset=utf-8".to_string(),
            }),
        };

        let mut tee = SseTeeStream::new(
            hanging_upstream,
            SseCollector::new(req_start, 8),
            meta,
            Duration::from_millis(60),
            MAX_RAW_SSE_CAPTURE_BYTES,
        );

        let mut chunks_seen = 0usize;
        while let Some(item) = tee.next().await {
            assert!(item.is_ok(), "post-[DONE] hang should close cleanly");
            chunks_seen += 1;
        }
        assert_eq!(chunks_seen, 2);

        let trace = state.find_trace(&trace_id).expect("trace committed");
        assert!(trace.saw_done);
        assert!(trace.error_msg.is_none());
        assert_eq!(trace.assembled_text, "ok");
    }

    #[tokio::test]
    async fn sse_tee_stream_caps_post_done_hang_grace_even_with_long_idle_timeout() {
        let state = test_state();
        let trace_id = state.next_trace_id();
        let req_start = Instant::now();

        let done_chunks = stream::iter(vec![
            Ok::<Bytes, reqwest::Error>(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"fast-done\"}}]}\n\n",
            )),
            Ok::<Bytes, reqwest::Error>(Bytes::from_static(b"data: [DONE]\n\n")),
        ]);
        let hanging_upstream = done_chunks.chain(stream::pending());

        let meta = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: trace_id.clone(),
            backend: "mock".to_string(),
            model: "test-model".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: "{}".to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: Some(CacheWriteSpec {
                cache_key: "cap-test-key".to_string(),
                max_entries: 16,
                ttl_secs: 3600,
                content_type: "text/event-stream; charset=utf-8".to_string(),
            }),
        };

        // Even with a 60s backend idle timeout, a post-[DONE] upstream hang must finish promptly.
        let mut tee = SseTeeStream::new(
            hanging_upstream,
            SseCollector::new(req_start, 8),
            meta,
            Duration::from_secs(60),
            MAX_RAW_SSE_CAPTURE_BYTES,
        );

        let elapsed = tokio::time::timeout(Duration::from_secs(2), async {
            let start = Instant::now();
            while let Some(item) = tee.next().await {
                assert!(item.is_ok(), "post-[DONE] hang should close cleanly");
            }
            start.elapsed()
        })
        .await
        .expect("stream must not hang for 60s after [DONE]");

        assert!(
            elapsed < Duration::from_secs(1),
            "post-[DONE] grace took too long: {elapsed:?}"
        );
        let trace = state.find_trace(&trace_id).expect("trace committed");
        assert!(trace.saw_done);
        assert!(trace.error_msg.is_none());
        assert_eq!(trace.assembled_text, "fast-done");
    }

    #[tokio::test]
    async fn sse_tee_stream_drop_during_pending_finalization_still_persists_trace_and_cache() {
        use std::task::{RawWaker, RawWakerVTable, Waker};

        fn noop_waker() -> Waker {
            unsafe fn clone(_: *const ()) -> RawWaker {
                RawWaker::new(std::ptr::null(), &VTABLE)
            }
            unsafe fn noop(_: *const ()) {}
            static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
            // SAFETY: noop vtable performs no dereferences of the null data pointer.
            unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let mut cfg = Config::default();
        cfg.cache.db_path = dir.path().join("drop_mid_finalize.db");
        let state = Arc::new(ProxyState::new(cfg).expect("proxy state"));
        let mut trace_rx = state.subscribe_traces();
        let trace_id = state.next_trace_id();
        let req_start = Instant::now();

        let chunks = vec![
            Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"safe\"}}]}\n\n"),
            Bytes::from_static(b"data: [DONE]\n\n"),
        ];
        let upstream = stream::iter(chunks.into_iter().map(Ok::<Bytes, reqwest::Error>));
        let meta = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: trace_id.clone(),
            backend: "mock".to_string(),
            model: "test-model".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: r#"{"model":"test-model","stream":true,"temperature":0}"#.to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: Some(CacheWriteSpec {
                cache_key: "drop-mid-finalize-key".to_string(),
                max_entries: 16,
                ttl_secs: 3600,
                content_type: "text/event-stream; charset=utf-8".to_string(),
            }),
        };

        let mut tee = SseTeeStream::new(
            upstream,
            SseCollector::new(req_start, 16),
            meta,
            Duration::from_secs(5),
            MAX_RAW_SSE_CAPTURE_BYTES,
        );

        // Drain the two SSE chunks so the next poll observes upstream EOF and enters `finalizing`.
        assert!(tee.next().await.expect("chunk 1").is_ok());
        assert!(tee.next().await.expect("chunk 2").is_ok());

        // Poll once at EOF (enters `begin_finalize` and returns Poll::Pending while SQLite runs),
        // then IMMEDIATELY drop `tee` simulating a client disconnect mid-finalization.
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let _ = Pin::new(&mut tee).poll_next(&mut cx);
        drop(tee);

        let committed = tokio::time::timeout(Duration::from_secs(2), trace_rx.recv())
            .await
            .expect("detached finalization must still broadcast trace")
            .expect("trace ok");
        assert_eq!(committed.id, trace_id);
        assert_eq!(committed.assembled_text, "safe");
        assert!(committed.saw_done);
        assert!(committed.error_msg.is_none());

        let stored = state
            .storage()
            .get_trace(&trace_id)
            .await
            .expect("db get")
            .expect("trace persisted in SQLite");
        assert_eq!(stored.assembled_text, "safe");

        let cached = state
            .storage()
            .cache_get("drop-mid-finalize-key", 3600)
            .await
            .expect("cache get")
            .expect("cache entry persisted in SQLite");
        assert!(cached.is_stream);
    }

    #[tokio::test]
    async fn sse_tee_stream_pre_done_idle_timeout_marks_backend_unhealthy() {
        let state = test_state();
        state.router().mark_healthy("ollama", 5);
        assert_eq!(
            state.router().backend_status("ollama"),
            HealthStatus::Healthy
        );

        let trace_id = state.next_trace_id();
        let req_start = Instant::now();
        let stalled_upstream = stream::iter(vec![Ok::<Bytes, reqwest::Error>(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"half\"}}]}\n\n",
        ))])
        .chain(stream::pending());

        let meta = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: trace_id.clone(),
            backend: "ollama".to_string(),
            model: "test-model".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: "{}".to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: None,
        };

        let mut tee = SseTeeStream::new(
            stalled_upstream,
            SseCollector::new(req_start, 8),
            meta,
            Duration::from_millis(40),
            MAX_RAW_SSE_CAPTURE_BYTES,
        );

        assert!(tee.next().await.expect("first chunk").is_ok());
        assert!(
            tee.next().await.expect("idle timeout err").is_err(),
            "stalled pre-[DONE] stream must error downstream"
        );
        assert_eq!(
            state.router().backend_status("ollama"),
            HealthStatus::Unhealthy
        );
        let trace = state.find_trace(&trace_id).expect("partial trace recorded");
        assert_eq!(trace.assembled_text, "half");
        assert!(trace.error_msg.is_some());
    }

    #[test]
    fn trace_ids_are_unique_across_separate_proxy_states_and_endpoints_isolate_cache_keys() {
        let s1 = test_state();
        let s2 = test_state();
        let id1 = s1.next_trace_id();
        let id2 = s2.next_trace_id();
        assert_ne!(
            id1, id2,
            "separate ProxyState instances must not collide on trace ID"
        );

        let minimal = json!({"temperature": 0.0});
        let chat_key = compute_cache_key(
            &cache_backend_scope("primary", "/v1/chat/completions"),
            "m",
            false,
            &minimal,
        );
        let cmpl_key = compute_cache_key(
            &cache_backend_scope("primary", "/v1/completions"),
            "m",
            false,
            &minimal,
        );
        let emb_key = compute_cache_key(
            &cache_backend_scope("primary", "/v1/embeddings"),
            "m",
            false,
            &minimal,
        );
        assert_ne!(chat_key, cmpl_key);
        assert_ne!(chat_key, emb_key);
        assert_ne!(cmpl_key, emb_key);
    }

    #[test]
    fn compute_prompt_counts_array_prompts_and_message_tool_calls() {
        let array_prompt = json!({ "prompt": ["hello", " world"] });
        assert_eq!(compute_prompt_chars(&array_prompt), 11);
        assert_eq!(compute_prompt_bytes(&array_prompt), 11);

        let tool_msg = json!({
            "messages": [{
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{"id": "c1", "function": {"name": "ping", "arguments": "{}"}}]
            }]
        });
        assert!(compute_prompt_chars(&tool_msg) > 20);
        assert!(compute_prompt_bytes(&tool_msg) > 20);
    }

    #[tokio::test]
    async fn sse_tee_stream_done_without_trailing_newline_stays_clean_on_drop_and_idle_timeout() {
        // Case A: Client drops immediately after receiving `data: [DONE]` WITHOUT trailing newline.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut cfg = Config::default();
        cfg.cache.db_path = dir.path().join("done_no_nl.db");
        let state = Arc::new(ProxyState::new(cfg).expect("proxy state"));
        state.router().mark_healthy("ollama", 5);
        let mut trace_rx = state.subscribe_traces();

        let tid_drop = state.next_trace_id();
        let drop_upstream = stream::iter(vec![
            Ok::<Bytes, reqwest::Error>(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"done-no-nl\"}}]}\n\n",
            )),
            Ok::<Bytes, reqwest::Error>(Bytes::from_static(b"data: [DONE]")),
        ])
        .chain(stream::pending());

        let meta_drop = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: tid_drop.clone(),
            backend: "ollama".to_string(),
            model: "test-model".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: r#"{"model":"test-model","stream":true,"temperature":0}"#.to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: Some(CacheWriteSpec {
                cache_key: "done-no-nl-drop-key".to_string(),
                max_entries: 16,
                ttl_secs: 3600,
                content_type: "text/event-stream; charset=utf-8".to_string(),
            }),
        };

        let mut tee_drop = SseTeeStream::new(
            drop_upstream,
            SseCollector::new(Instant::now(), 16),
            meta_drop,
            Duration::from_secs(5),
            MAX_RAW_SSE_CAPTURE_BYTES,
        );
        assert!(tee_drop.next().await.expect("c1").is_ok());
        assert!(tee_drop.next().await.expect("c2").is_ok());
        // Client disconnects right after reading `data: [DONE]` without trailing newline.
        drop(tee_drop);

        let committed_drop = tokio::time::timeout(Duration::from_secs(2), trace_rx.recv())
            .await
            .expect("trace broadcast")
            .expect("trace ok");
        assert_eq!(committed_drop.id, tid_drop);
        assert!(committed_drop.saw_done);
        assert_eq!(
            committed_drop.error_msg, None,
            "completed stream ending with unterminated `data: [DONE]` must not record disconnect error"
        );
        assert!(
            state
                .storage()
                .cache_get("done-no-nl-drop-key", 3600)
                .await
                .expect("cache get")
                .is_some(),
            "completed stream ending with unterminated `data: [DONE]` must still populate cache"
        );

        // Case B: Upstream hangs after sending `data: [DONE]` WITHOUT trailing newline.
        let tid_hang = state.next_trace_id();
        let hang_upstream = stream::iter(vec![
            Ok::<Bytes, reqwest::Error>(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"hang-no-nl\"}}]}\n\n",
            )),
            Ok::<Bytes, reqwest::Error>(Bytes::from_static(b"data: [DONE]")),
        ])
        .chain(stream::pending());

        let meta_hang = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: tid_hang.clone(),
            backend: "ollama".to_string(),
            model: "test-model".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: r#"{"model":"test-model","stream":true,"temperature":0}"#.to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: Some(CacheWriteSpec {
                cache_key: "done-no-nl-hang-key".to_string(),
                max_entries: 16,
                ttl_secs: 3600,
                content_type: "text/event-stream; charset=utf-8".to_string(),
            }),
        };

        let mut tee_hang = SseTeeStream::new(
            hang_upstream,
            SseCollector::new(Instant::now(), 16),
            meta_hang,
            Duration::from_millis(50),
            MAX_RAW_SSE_CAPTURE_BYTES,
        );
        while let Some(item) = tee_hang.next().await {
            assert!(
                item.is_ok(),
                "post-[DONE] hang without trailing newline must close cleanly, got {item:?}"
            );
        }
        assert_eq!(
            state.router().backend_status("ollama"),
            HealthStatus::Healthy,
            "post-[DONE] hang without trailing newline must not falsely mark backend unhealthy"
        );
        let trace_hang = state.find_trace(&tid_hang).expect("hang trace");
        assert!(trace_hang.saw_done);
        assert_eq!(trace_hang.error_msg, None);
        assert!(
            state
                .storage()
                .cache_get("done-no-nl-hang-key", 3600)
                .await
                .expect("cache get")
                .is_some(),
            "post-[DONE] hang without trailing newline must still populate cache"
        );
    }

    #[test]
    fn stored_trace_to_completed_trace_respects_non_streaming_json_on_stream_request() {
        let stored = StoredTrace {
            id: "non-stream-on-stream-req".to_string(),
            ts: "2026-12-28T00:00:00Z".to_string(),
            backend: "mock".to_string(),
            model: "m".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            stream: true,
            cache_hit: false,
            status_code: 200,
            ttft_ms: Some(12.0),
            total_ms: 12.0,
            itl_p50_ms: None,
            itl_p95_ms: None,
            prompt_tokens: 4,
            completion_tokens: 4,
            usage_estimated: false,
            tok_per_sec: Some(100.0),
            has_tool_calls: false,
            request_json: r#"{"model":"m","stream":true}"#.to_string(),
            response_json: Some(r#"{"choices":[{"message":{"content":"json"}}]}"#.to_string()),
            assembled_text: "json".to_string(),
            tool_calls_json: None,
            error_msg: None,
        };
        let completed = CompletedTrace::from(stored);
        assert!(!completed.saw_done);
        assert!(completed
            .response_headers
            .iter()
            .any(|(k, v)| k == "content-type" && v == "application/json"));
    }

    #[tokio::test]
    async fn sse_tee_stream_skips_raw_capture_when_cache_write_is_none() {
        let state = test_state();
        let mut trace_rx = state.subscribe_traces();
        let trace_id = state.next_trace_id();
        let req_start = Instant::now();

        let chunks = vec![
            Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"),
            Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n"),
            Bytes::from_static(b"data: [DONE]\n\n"),
        ];
        let expected_all: Vec<u8> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
        let upstream = stream::iter(chunks.into_iter().map(Ok::<Bytes, reqwest::Error>));

        let meta = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: trace_id.clone(),
            backend: "mock".to_string(),
            model: "test-model".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: "{}".to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: None,
        };

        let mut tee = SseTeeStream::new(
            upstream,
            SseCollector::new(req_start, 16),
            meta,
            Duration::from_secs(5),
            MAX_RAW_SSE_CAPTURE_BYTES,
        );

        let mut received = Vec::new();
        while let Some(item) = tee.next().await {
            let chunk = item.expect("tee yields chunk");
            received.extend_from_slice(&chunk);
        }

        assert_eq!(received, expected_all);
        let trace = state.find_trace(&trace_id).expect("trace committed");
        assert!(trace.raw_sse_chunks.is_empty());
        assert!(!trace.raw_sse_truncated);
        assert_eq!(trace.assembled_text, "hello world");

        let broadcast = tokio::time::timeout(Duration::from_secs(1), trace_rx.recv())
            .await
            .expect("broadcast received")
            .expect("broadcast ok");
        assert!(broadcast.raw_sse_chunks.is_empty());
    }

    #[tokio::test]
    async fn extreme_backend_timeout_ms_does_not_panic_in_deadlines_or_sse_tee() {
        let extreme = BackendConfig {
            name: "extreme".to_string(),
            base_url: "http://127.0.0.1:11434".to_string(),
            health_path: "/health".to_string(),
            timeout_ms: u64::MAX,
        };
        let zero = BackendConfig {
            name: "zero".to_string(),
            base_url: "http://127.0.0.1:11434".to_string(),
            health_path: "/health".to_string(),
            timeout_ms: 0,
        };

        let max_timeout = clamped_backend_timeout(extreme.timeout_ms);
        assert_eq!(max_timeout, Duration::from_millis(MAX_BACKEND_TIMEOUT_MS));
        assert_eq!(
            clamped_backend_timeout(zero.timeout_ms),
            Duration::from_millis(1)
        );

        let now_std = Instant::now();
        let _ = checked_std_deadline(now_std, Duration::MAX);
        let _ = checked_std_deadline(now_std, max_timeout);

        let now_tokio = tokio::time::Instant::now();
        let _ = checked_tokio_deadline(now_tokio, Duration::MAX);
        let _ = checked_tokio_deadline(now_tokio, max_timeout);

        let state = test_state();
        let trace_id = state.next_trace_id();
        let chunks = vec![
            Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"safe\"}}]}\n\n"),
            Bytes::from_static(b"data: [DONE]\n\n"),
        ];
        let upstream = stream::iter(chunks.into_iter().map(Ok::<Bytes, reqwest::Error>));
        let meta = StreamTraceMeta {
            state: Arc::clone(&state),
            trace_id: trace_id.clone(),
            backend: "extreme".to_string(),
            model: "m".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            status_code: 200,
            request_json: "{}".to_string(),
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            cache_write: None,
        };
        let mut tee = SseTeeStream::new(
            upstream,
            SseCollector::new(now_std, 8),
            meta,
            Duration::from_millis(u64::MAX),
            MAX_RAW_SSE_CAPTURE_BYTES,
        );
        while let Some(item) = tee.next().await {
            assert!(item.is_ok());
        }
        assert!(state.find_trace(&trace_id).is_some());
    }

    #[test]
    fn replay_endpoint_sanitization_blocks_traversal_and_query_injection() {
        assert_eq!(
            sanitize_replay_endpoint("/v1/chat/completions"),
            "/v1/chat/completions"
        );
        assert_eq!(
            sanitize_replay_endpoint("/v1/completions"),
            "/v1/completions"
        );
        assert_eq!(sanitize_replay_endpoint("/v1/embeddings"), "/v1/embeddings");
        assert_eq!(
            sanitize_replay_endpoint("/../../admin"),
            "/v1/chat/completions"
        );
        assert_eq!(
            sanitize_replay_endpoint("/v1/chat/completions?override=1"),
            "/v1/chat/completions"
        );
        assert_eq!(
            sanitize_replay_endpoint("/v1/../admin"),
            "/v1/chat/completions"
        );
        assert_eq!(
            sanitize_replay_endpoint("/v1/chat/completions#frag"),
            "/v1/chat/completions"
        );
        assert_eq!(
            sanitize_replay_endpoint("/v1/chat\\completions"),
            "/v1/chat/completions"
        );
        assert_eq!(
            sanitize_replay_endpoint("//evil.local/v1/chat/completions"),
            "/v1/chat/completions"
        );
    }

    #[test]
    fn capture_request_headers_redacts_api_key_variants() {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", HeaderValue::from_static("Bearer secret"));
        headers.insert("proxy-authorization", HeaderValue::from_static("Basic abc"));
        headers.insert("cookie", HeaderValue::from_static("sid=123"));
        headers.insert("x-api-key", HeaderValue::from_static("sk-ant-1"));
        headers.insert("api-key", HeaderValue::from_static("azure-key"));
        headers.insert("x-goog-api-key", HeaderValue::from_static("goog-key"));
        headers.insert("x-request-id", HeaderValue::from_static("req-42"));

        let captured = capture_request_headers(&headers);
        for sensitive in [
            "authorization",
            "proxy-authorization",
            "cookie",
            "x-api-key",
            "api-key",
            "x-goog-api-key",
        ] {
            assert!(
                captured
                    .iter()
                    .any(|(k, v)| k == sensitive && v == "[REDACTED]"),
                "expected {sensitive} to be redacted"
            );
        }
        assert!(captured
            .iter()
            .any(|(k, v)| k == "x-request-id" && v == "req-42"));
    }
}

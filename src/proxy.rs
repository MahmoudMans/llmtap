use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use crate::config::{BackendConfig, CacheMode, Config};
use crate::error::{LlmtapError, Result};
use crate::mock_server::RunningServer;

pub const HEADER_TRACE_ID: &str = "x-llmtap-trace-id";
pub const HEADER_BACKEND: &str = "x-llmtap-backend";
pub const HEADER_MODEL: &str = "x-llmtap-model";
pub const HEADER_CACHE: &str = "x-llmtap-cache";
pub const HEADER_TTFT_MS: &str = "x-llmtap-ttft-ms";

pub struct ProxyState {
    pub config: Config,
    pub client: reqwest::Client,
    pub started_at: Instant,
    trace_counter: AtomicU64,
}

impl ProxyState {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            client: reqwest::Client::new(),
            started_at: Instant::now(),
            trace_counter: AtomicU64::new(0),
        }
    }

    pub fn next_trace_id(&self) -> String {
        let epoch_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let seq = self.trace_counter.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{epoch_ms:x}-{seq:04x}")
    }

    fn find_backend(&self, name: &str) -> Option<&BackendConfig> {
        self.config.backends.iter().find(|b| b.name == name)
    }

    pub fn resolve_target(
        &self,
        requested_model: Option<&str>,
        prompt_chars: usize,
    ) -> Result<(&BackendConfig, String)> {
        if let Some(model_name) = requested_model {
            if let Some(route) = self.config.routes.iter().find(|r| r.alias == model_name) {
                let target = if let (Some(max_chars), Some(short_t), Some(long_t)) = (
                    route.max_prompt_chars,
                    route.short_target.as_ref(),
                    route.long_target.as_ref(),
                ) {
                    if prompt_chars <= max_chars {
                        short_t
                    } else {
                        long_t
                    }
                } else if let Some(primary) = route.primary.as_ref() {
                    primary
                } else {
                    return Err(LlmtapError::Config(format!(
                        "route '{}' has no resolvable target",
                        route.alias
                    )));
                };

                let backend = self.find_backend(&target.backend).ok_or_else(|| {
                    LlmtapError::NoHealthyBackends(format!(
                        "backend '{}' referenced by route '{}' is not configured",
                        target.backend, route.alias
                    ))
                })?;
                return Ok((backend, target.model.clone()));
            }
        }

        let default_backend =
            self.config.backends.first().ok_or_else(|| {
                LlmtapError::NoHealthyBackends("no backends configured".to_string())
            })?;
        let model = requested_model.unwrap_or("default").to_string();
        Ok((default_backend, model))
    }
}

pub fn build_proxy_router(state: Arc<ProxyState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route("/v1/models", get(models_handler))
        .route("/healthz", get(healthz_handler))
        .with_state(state)
}

pub async fn spawn_proxy_server(config: Config) -> Result<RunningServer> {
    let addr = config.validate()?;
    let listener = TcpListener::bind(addr).await?;
    let local_addr = listener.local_addr()?;
    let state = Arc::new(ProxyState::new(config));
    let router = build_proxy_router(state);

    let (tx, rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await
            .map_err(|err| LlmtapError::Internal(format!("proxy server error: {err}")))
    });

    Ok(RunningServer::new(local_addr, tx, handle))
}

pub async fn run_proxy_server(config: Config, headless: bool) -> Result<()> {
    let cache_mode = config.cache.mode;
    let server = spawn_proxy_server(config).await?;
    tracing::info!(
        addr = %server.addr,
        cache_mode = %cache_mode,
        headless,
        "llmtap proxy listening"
    );
    tokio::signal::ctrl_c().await?;
    tracing::info!("llmtap proxy shutting down");
    server.shutdown().await
}

async fn chat_completions_handler(
    State(state): State<Arc<ProxyState>>,
    body: axum::body::Bytes,
) -> std::result::Result<Response, LlmtapError> {
    forward_json_endpoint(state, "/v1/chat/completions", body).await
}

async fn completions_handler(
    State(state): State<Arc<ProxyState>>,
    body: axum::body::Bytes,
) -> std::result::Result<Response, LlmtapError> {
    forward_json_endpoint(state, "/v1/completions", body).await
}

async fn embeddings_handler(
    State(state): State<Arc<ProxyState>>,
    body: axum::body::Bytes,
) -> std::result::Result<Response, LlmtapError> {
    forward_json_endpoint(state, "/v1/embeddings", body).await
}

async fn forward_json_endpoint(
    state: Arc<ProxyState>,
    path: &str,
    raw_body: axum::body::Bytes,
) -> std::result::Result<Response, LlmtapError> {
    let mut payload: Value = serde_json::from_slice(&raw_body)
        .map_err(|err| LlmtapError::BadRequest(format!("invalid JSON body: {err}")))?;
    let requested_model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let prompt_chars = compute_prompt_chars(&payload);

    let (backend, resolved_model) =
        state.resolve_target(requested_model.as_deref(), prompt_chars)?;
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_string(), Value::String(resolved_model.clone()));
    }

    let url = join_url(&backend.base_url, path);
    let timeout = Duration::from_millis(backend.timeout_ms.max(1));
    let trace_id = state.next_trace_id();
    let cache_header = if state.config.cache.mode == CacheMode::Off {
        "BYPASS"
    } else {
        "MISS"
    };

    let req_start = Instant::now();
    let upstream_resp = state
        .client
        .post(&url)
        .timeout(timeout)
        .json(&payload)
        .send()
        .await
        .map_err(|err| {
            if err.is_timeout() {
                LlmtapError::UpstreamTimeout(format!("backend '{}' timed out: {err}", backend.name))
            } else {
                LlmtapError::UpstreamTransport(format!(
                    "backend '{}' request failed: {err}",
                    backend.name
                ))
            }
        })?;

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream_resp.headers().get(header::CONTENT_TYPE).cloned();
    let resp_bytes = upstream_resp.bytes().await.map_err(|err| {
        if err.is_timeout() {
            LlmtapError::UpstreamTimeout(format!(
                "backend '{}' body timed out: {err}",
                backend.name
            ))
        } else {
            LlmtapError::UpstreamTransport(format!(
                "backend '{}' body read failed: {err}",
                backend.name
            ))
        }
    })?;
    let ttft_ms = req_start.elapsed().as_millis();

    let mut response = Response::new(Body::from(resp_bytes));
    *response.status_mut() = status;
    let headers = response.headers_mut();
    if let Some(ct) = content_type {
        headers.insert(header::CONTENT_TYPE, ct);
    } else {
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
    }
    insert_header_safe(headers, HEADER_TRACE_ID, &trace_id);
    insert_header_safe(headers, HEADER_BACKEND, &backend.name);
    insert_header_safe(headers, HEADER_MODEL, &resolved_model);
    insert_header_safe(headers, HEADER_CACHE, cache_header);
    insert_header_safe(headers, HEADER_TTFT_MS, &ttft_ms.to_string());

    Ok(response)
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
    for backend in &state.config.backends {
        let url = join_url(&backend.base_url, "/v1/models");
        let Ok(resp) = state.client.get(&url).timeout(probe_timeout).send().await else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(json_body) = resp.json::<Value>().await else {
            continue;
        };
        if let Some(items) = json_body.get("data").and_then(Value::as_array) {
            for item in items {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    if seen.insert(id.to_string()) {
                        models.push(item.clone());
                    }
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
    let probe_timeout = Duration::from_secs(2);
    let mut backend_statuses = Vec::with_capacity(state.config.backends.len());

    for backend in &state.config.backends {
        let url = join_url(&backend.base_url, &backend.health_path);
        let start = Instant::now();
        let (healthy, latency_ms) = match state.client.get(&url).timeout(probe_timeout).send().await
        {
            Ok(resp) if resp.status().is_success() => {
                (true, Some(start.elapsed().as_millis() as u64))
            }
            _ => (false, None),
        };
        backend_statuses.push(json!({
            "name": backend.name,
            "base_url": backend.base_url,
            "healthy": healthy,
            "latency_ms": latency_ms
        }));
    }

    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_secs": state.started_at.elapsed().as_secs(),
        "cache": {
            "mode": state.config.cache.mode.as_str(),
            "entries": 0,
            "hits": 0,
            "misses": 0
        },
        "backends": backend_statuses
    }))
}

fn join_url(base_url: &str, path: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let suffix = path.trim_start_matches('/');
    format!("{base}/{suffix}")
}

fn insert_header_safe(headers: &mut axum::http::HeaderMap, name: &'static str, value: &str) {
    if let Ok(header_value) = HeaderValue::from_str(value) {
        headers.insert(name, header_value);
    }
}

fn compute_prompt_chars(payload: &Value) -> usize {
    if let Some(messages) = payload.get("messages").and_then(Value::as_array) {
        return messages
            .iter()
            .filter_map(|m| m.get("content"))
            .map(content_value_chars)
            .sum();
    }
    if let Some(prompt) = payload.get("prompt").and_then(Value::as_str) {
        return prompt.chars().count();
    }
    if let Some(input) = payload.get("input").and_then(Value::as_str) {
        return input.chars().count();
    }
    0
}

fn content_value_chars(value: &Value) -> usize {
    match value {
        Value::String(s) => s.chars().count(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .map(|t| t.chars().count())
            .sum(),
        _ => 0,
    }
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

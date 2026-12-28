use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::stream;
use serde_json::{json, Map, Value};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::cli::MockServerArgs;
use crate::config::validate_bind_addr;
use crate::error::{LlmtapError, Result};

const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_MOCK_TTFT_MS: u64 = 86_400_000;

fn clamped_ttft_duration(ttft_ms: u64) -> Duration {
    Duration::from_millis(ttft_ms.min(MAX_MOCK_TTFT_MS))
}

/// Handle to a running background Axum server bound on a local port.
pub struct RunningServer {
    pub addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: JoinHandle<Result<()>>,
}

impl RunningServer {
    pub fn new(
        addr: SocketAddr,
        shutdown_tx: oneshot::Sender<()>,
        handle: JoinHandle<Result<()>>,
    ) -> Self {
        Self {
            addr,
            shutdown_tx: Some(shutdown_tx),
            handle,
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub async fn shutdown(mut self) -> Result<()> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        match tokio::time::timeout(SHUTDOWN_DRAIN_TIMEOUT, &mut self.handle).await {
            Ok(join_res) => join_res
                .map_err(|err| LlmtapError::Internal(format!("server task join error: {err}")))?,
            Err(_) => {
                self.handle.abort();
                let _ = (&mut self.handle).await;
                Ok(())
            }
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

#[derive(Debug, Clone)]
pub struct MockServerConfig {
    pub bind: String,
    pub model: String,
    pub ttft_ms: u64,
    pub tok_per_sec: u64,
    pub fail_every: u64,
    pub emit_tool_call: bool,
    pub allow_lan: bool,
}

impl Default for MockServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:11435".to_string(),
            model: "mock-fast".to_string(),
            ttft_ms: 80,
            tok_per_sec: 60,
            fail_every: 0,
            emit_tool_call: false,
            allow_lan: false,
        }
    }
}

impl From<MockServerArgs> for MockServerConfig {
    fn from(args: MockServerArgs) -> Self {
        Self {
            bind: args.bind,
            model: args.model,
            ttft_ms: args.ttft_ms,
            tok_per_sec: args.tok_per_sec,
            fail_every: args.fail_every,
            emit_tool_call: args.emit_tool_call,
            allow_lan: args.allow_lan,
        }
    }
}

struct MockState {
    config: MockServerConfig,
    started_at: Instant,
    request_count: AtomicU64,
}

impl MockState {
    fn next_request_should_fail(&self) -> bool {
        let count = self.request_count.fetch_add(1, Ordering::SeqCst) + 1;
        self.config.fail_every > 0 && count.is_multiple_of(self.config.fail_every)
    }

    fn token_delay(&self) -> Duration {
        let tps = self.config.tok_per_sec.max(1);
        Duration::from_secs_f64(1.0 / tps as f64).max(Duration::from_millis(1))
    }
}

/// Maximum inbound HTTP request body size accepted by the mock server (32 MiB, matching proxy).
const MAX_MOCK_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;

pub fn build_mock_router(config: MockServerConfig) -> Router {
    let state = Arc::new(MockState {
        config,
        started_at: Instant::now(),
        request_count: AtomicU64::new(0),
    });

    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .layer(DefaultBodyLimit::max(MAX_MOCK_REQUEST_BODY_BYTES))
        .with_state(state)
}

pub async fn spawn_mock_server(config: MockServerConfig) -> Result<RunningServer> {
    let addr = validate_bind_addr(&config.bind, config.allow_lan)?;
    let listener = TcpListener::bind(addr).await?;
    let local_addr = listener.local_addr()?;
    let router = build_mock_router(config);

    let (tx, rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await
            .map_err(|err| LlmtapError::Internal(format!("mock server error: {err}")))
    });

    Ok(RunningServer::new(local_addr, tx, handle))
}

pub async fn run_mock_server(config: MockServerConfig) -> Result<()> {
    let model = config.model.clone();
    let server = spawn_mock_server(config).await?;
    tracing::info!(addr = %server.addr, model = %model, "mock-server listening");
    tokio::signal::ctrl_c().await?;
    tracing::info!("mock-server shutting down");
    server.shutdown().await
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn fail_503_response() -> Response {
    let body = json!({
        "error": {
            "message": "mock-server simulated transient failure (HTTP 503)",
            "type": "server_error",
            "code": "mock_unavailable"
        }
    });
    (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
}

fn sse_response(rx: mpsc::Receiver<std::result::Result<Bytes, std::io::Error>>) -> Response {
    let body_stream = stream::unfold(rx, |mut receiver| async move {
        receiver.recv().await.map(|item| (item, receiver))
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(body_stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn health_handler(State(state): State<Arc<MockState>>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "model": state.config.model,
        "uptime_secs": state.started_at.elapsed().as_secs()
    }))
}

async fn models_handler(State(state): State<Arc<MockState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.config.model,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "llmtap-mock"
        }]
    }))
}

async fn embeddings_handler(
    State(state): State<Arc<MockState>>,
    Json(req): Json<Value>,
) -> Response {
    if state.next_request_should_fail() {
        return fail_503_response();
    }

    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&state.config.model)
        .to_string();
    let input_text = match req.get("input") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    };
    let prompt_tokens = estimate_tokens(&input_text);
    let seed = input_text
        .bytes()
        .fold(0u64, |acc, b| acc.wrapping_add(u64::from(b)));
    let embedding: Vec<f64> = (0..8)
        .map(|i| {
            let v = ((seed.wrapping_add(i * 17)) % 100) as f64 / 100.0;
            (v * 1000.0).round() / 1000.0
        })
        .collect();

    Json(json!({
        "object": "list",
        "data": [{
            "object": "embedding",
            "index": 0,
            "embedding": embedding
        }],
        "model": model,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens
        }
    }))
    .into_response()
}

async fn completions_handler(
    State(state): State<Arc<MockState>>,
    Json(req): Json<Value>,
) -> Response {
    if state.next_request_should_fail() {
        return fail_503_response();
    }

    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&state.config.model)
        .to_string();
    let prompt = match req.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };
    let is_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = req
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let text = generate_text_reply(&prompt);
    let prompt_tokens = estimate_tokens(&prompt);
    let tokens = split_into_token_chunks(&text);
    let completion_tokens = tokens.len().max(1);
    let created = unix_secs();
    let id = format!("cmpl-mock-{}", unix_secs());

    if !is_stream {
        if state.config.ttft_ms > 0 {
            tokio::time::sleep(clamped_ttft_duration(state.config.ttft_ms)).await;
        }
        return Json(json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "text": text,
                "index": 0,
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        }))
        .into_response();
    }

    let ttft_ms = state.config.ttft_ms;
    let delay = state.token_delay();
    let (tx, rx) = mpsc::channel(32);

    tokio::spawn(async move {
        if ttft_ms > 0 {
            tokio::select! {
                _ = tx.closed() => return,
                _ = tokio::time::sleep(clamped_ttft_duration(ttft_ms)) => {}
            }
        }
        for (idx, tok) in tokens.iter().enumerate() {
            if idx > 0 {
                tokio::select! {
                    _ = tx.closed() => return,
                    _ = tokio::time::sleep(delay) => {}
                }
            }
            let payload = json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{
                    "text": tok,
                    "index": 0,
                    "finish_reason": Value::Null
                }]
            });
            let line = format!("data: {payload}\n\n");
            if tx.send(Ok(Bytes::from(line))).await.is_err() {
                return;
            }
        }
        let mut final_chunk = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "text": "",
                "index": 0,
                "finish_reason": "stop"
            }]
        });
        if include_usage {
            final_chunk["usage"] = json!({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            });
        }
        let _ = tx
            .send(Ok(Bytes::from(format!("data: {final_chunk}\n\n"))))
            .await;
        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
    });

    sse_response(rx)
}

async fn chat_completions_handler(
    State(state): State<Arc<MockState>>,
    Json(req): Json<Value>,
) -> Response {
    if state.next_request_should_fail() {
        return fail_503_response();
    }

    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&state.config.model)
        .to_string();
    let is_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = req
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let prompt_text = extract_messages_text(&req);
    let prompt_tokens = estimate_tokens(&prompt_text);
    let tools = req.get("tools").and_then(Value::as_array);
    let emit_tool = state.config.emit_tool_call && tools.is_some_and(|arr| !arr.is_empty());
    let created = unix_secs();
    let id = format!(
        "chatcmpl-mock-{}",
        state.request_count.load(Ordering::SeqCst)
    );

    if emit_tool {
        let lower_prompt = prompt_text.to_lowercase();
        let selected_tool = tools.and_then(|arr| {
            arr.iter()
                .find(|t| {
                    t.pointer("/function/name")
                        .and_then(Value::as_str)
                        .is_some_and(|name| {
                            !name.is_empty() && lower_prompt.contains(&name.to_lowercase())
                        })
                })
                .or_else(|| arr.first())
        });
        let (tool_name, tool_args) = build_mock_tool_call(selected_tool, &prompt_text);
        let call_id = format!("call_mock_{}", state.request_count.load(Ordering::SeqCst));
        let completion_tokens = estimate_tokens(&tool_args).max(1);

        if !is_stream {
            if state.config.ttft_ms > 0 {
                tokio::time::sleep(clamped_ttft_duration(state.config.ttft_ms)).await;
            }
            return Json(json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": Value::Null,
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": tool_args
                            }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                }
            }))
            .into_response();
        }

        let ttft_ms = state.config.ttft_ms;
        let delay = state.token_delay();
        let fragments = split_utf8_chunks(&tool_args, 5);
        let (tx, rx) = mpsc::channel(32);

        tokio::spawn(async move {
            if ttft_ms > 0 {
                tokio::select! {
                    _ = tx.closed() => return,
                    _ = tokio::time::sleep(clamped_ttft_duration(ttft_ms)) => {}
                }
            }
            let first = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": ""
                            }
                        }]
                    },
                    "finish_reason": Value::Null
                }]
            });
            if tx
                .send(Ok(Bytes::from(format!("data: {first}\n\n"))))
                .await
                .is_err()
            {
                return;
            }

            for frag in fragments {
                tokio::select! {
                    _ = tx.closed() => return,
                    _ = tokio::time::sleep(delay) => {}
                }
                let chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": {
                                    "arguments": frag
                                }
                            }]
                        },
                        "finish_reason": Value::Null
                    }]
                });
                if tx
                    .send(Ok(Bytes::from(format!("data: {chunk}\n\n"))))
                    .await
                    .is_err()
                {
                    return;
                }
            }

            let mut done_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "tool_calls"
                }]
            });
            if include_usage {
                done_chunk["usage"] = json!({
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                });
            }
            let _ = tx
                .send(Ok(Bytes::from(format!("data: {done_chunk}\n\n"))))
                .await;
            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
        });

        return sse_response(rx);
    }

    let reply = generate_text_reply(&prompt_text);
    let tokens = split_into_token_chunks(&reply);
    let completion_tokens = tokens.len().max(1);

    if !is_stream {
        if state.config.ttft_ms > 0 {
            tokio::time::sleep(clamped_ttft_duration(state.config.ttft_ms)).await;
        }
        return Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": reply
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        }))
        .into_response();
    }

    let ttft_ms = state.config.ttft_ms;
    let delay = state.token_delay();
    let (tx, rx) = mpsc::channel(32);

    tokio::spawn(async move {
        if ttft_ms > 0 {
            tokio::select! {
                _ = tx.closed() => return,
                _ = tokio::time::sleep(clamped_ttft_duration(ttft_ms)) => {}
            }
        }
        for (idx, tok) in tokens.iter().enumerate() {
            if idx > 0 {
                tokio::select! {
                    _ = tx.closed() => return,
                    _ = tokio::time::sleep(delay) => {}
                }
            }
            let mut delta = Map::new();
            if idx == 0 {
                delta.insert("role".to_string(), Value::String("assistant".to_string()));
            }
            delta.insert("content".to_string(), Value::String(tok.clone()));
            let chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": Value::Object(delta),
                    "finish_reason": Value::Null
                }]
            });
            if tx
                .send(Ok(Bytes::from(format!("data: {chunk}\n\n"))))
                .await
                .is_err()
            {
                return;
            }
        }

        let mut done_chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        });
        if include_usage {
            done_chunk["usage"] = json!({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            });
        }
        let _ = tx
            .send(Ok(Bytes::from(format!("data: {done_chunk}\n\n"))))
            .await;
        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
    });

    sse_response(rx)
}

fn extract_messages_text(req: &Value) -> String {
    let Some(messages) = req.get("messages").and_then(Value::as_array) else {
        return String::new();
    };
    messages
        .iter()
        .filter_map(|m| m.get("content").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n")
}

fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    text.len().div_ceil(4).max(1)
}

fn generate_text_reply(prompt: &str) -> String {
    let lower = prompt.to_lowercase();
    if lower.contains("json") {
        if lower.contains("ada") {
            return r#"{"name":"Ada","age":36}"#.to_string();
        }
        return r#"{"status":"ok","count":3}"#.to_string();
    }
    if lower.contains("vec<i32>") {
        return "let sum: i32 = nums.iter().sum();".to_string();
    }
    let snippet: String = prompt.chars().take(32).collect();
    if snippet.is_empty() {
        "Mock response from llmtap local OpenAI server ready for streaming telemetry.".to_string()
    } else {
        format!(
            "Mock response from llmtap for '{snippet}' demonstrating local streaming tokens and latency measurement."
        )
    }
}

fn build_mock_tool_call(tool: Option<&Value>, prompt: &str) -> (String, String) {
    let name = tool
        .and_then(|t| t.pointer("/function/name"))
        .and_then(Value::as_str)
        .unwrap_or("get_weather")
        .to_string();

    let mut args = Map::new();
    let lower = prompt.to_lowercase();
    if let Some(props) = tool
        .and_then(|t| t.pointer("/function/parameters/properties"))
        .and_then(Value::as_object)
    {
        for key in props.keys() {
            let val = match key.as_str() {
                "city" | "location" => {
                    if lower.contains("tunis") {
                        Value::String("Tunis".to_string())
                    } else {
                        Value::String("Paris".to_string())
                    }
                }
                "unit" => Value::String("celsius".to_string()),
                "expression" => Value::String("14 * 7".to_string()),
                _ => Value::String("sample".to_string()),
            };
            args.insert(key.clone(), val);
        }
    } else {
        let city = if lower.contains("tunis") {
            "Tunis"
        } else {
            "Paris"
        };
        args.insert("city".to_string(), Value::String(city.to_string()));
        args.insert("unit".to_string(), Value::String("celsius".to_string()));
    }

    let serialized = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into());
    (name, serialized)
}

fn split_into_token_chunks(text: &str) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return vec![String::new()];
    }
    words
        .into_iter()
        .enumerate()
        .map(|(i, w)| {
            if i == 0 {
                w.to_string()
            } else {
                format!(" {w}")
            }
        })
        .collect()
}

/// Splits a UTF-8 string into at most `target_parts` valid char-boundary slices.
fn split_utf8_chunks(input: &str, target_parts: usize) -> Vec<String> {
    let chars: Vec<char> = input.chars().collect();
    if chars.is_empty() {
        return vec![String::new()];
    }
    let parts = target_parts.max(1).min(chars.len());
    let chunk_size = chars.len().div_ceil(parts);
    chars
        .chunks(chunk_size)
        .map(|slice| slice.iter().collect::<String>())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_chunk_splitter_preserves_multibyte_chars() {
        let text = r#"{"city":"Tunis 🌍","note":"مرحبا"}"#;
        let parts = split_utf8_chunks(text, 5);
        assert!(parts.len() >= 4);
        assert_eq!(parts.concat(), text);
    }

    #[tokio::test]
    async fn mock_server_serves_health_models_and_non_streaming_chat() {
        let server = spawn_mock_server(MockServerConfig {
            bind: "127.0.0.1:0".to_string(),
            model: "mock-unit".to_string(),
            ttft_ms: 0,
            tok_per_sec: 1000,
            fail_every: 0,
            emit_tool_call: false,
            allow_lan: false,
        })
        .await
        .expect("mock server starts");
        let client = reqwest::Client::new();

        let health: Value = client
            .get(format!("{}/health", server.base_url()))
            .send()
            .await
            .expect("health response")
            .json()
            .await
            .expect("health json");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["model"], "mock-unit");

        let models: Value = client
            .get(format!("{}/v1/models", server.base_url()))
            .send()
            .await
            .expect("models response")
            .json()
            .await
            .expect("models json");
        assert_eq!(models["data"][0]["id"], "mock-unit");

        let chat: Value = client
            .post(format!("{}/v1/chat/completions", server.base_url()))
            .json(&json!({
                "model": "mock-unit",
                "messages": [{"role": "user", "content": "Hello mock"}]
            }))
            .send()
            .await
            .expect("chat response")
            .json()
            .await
            .expect("chat json");
        assert_eq!(chat["model"], "mock-unit");
        assert!(chat["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));

        server.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn mock_server_fail_every_and_tool_call_streaming() {
        let server = spawn_mock_server(MockServerConfig {
            bind: "127.0.0.1:0".to_string(),
            model: "mock-tool".to_string(),
            ttft_ms: 0,
            tok_per_sec: 1000,
            fail_every: 2,
            emit_tool_call: true,
            allow_lan: false,
        })
        .await
        .expect("mock server starts");
        let client = reqwest::Client::new();
        let url = format!("{}/v1/chat/completions", server.base_url());
        let body = json!({
            "model": "mock-tool",
            "stream": true,
            "messages": [{"role": "user", "content": "Call get_weather for Tunis."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } }
                    }
                }
            }]
        });

        let first = client.post(&url).json(&body).send().await.expect("first");
        assert_eq!(first.status(), StatusCode::OK);
        let sse = first.text().await.expect("sse text");
        assert!(sse.contains("data: [DONE]"));
        let mut args = String::new();
        let mut frag_count = 0usize;
        for line in sse.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                if payload == "[DONE]" {
                    continue;
                }
                let val: Value = serde_json::from_str(payload).expect("valid chunk json");
                if let Some(piece) = val.pointer("/choices/0/delta/tool_calls/0/function/arguments")
                {
                    if let Some(s) = piece.as_str() {
                        if !s.is_empty() {
                            frag_count += 1;
                            args.push_str(s);
                        }
                    }
                }
            }
        }
        assert!(frag_count >= 2, "expected fragmented tool call args");
        let parsed_args: Value = serde_json::from_str(&args).expect("reassembled valid JSON");
        assert_eq!(parsed_args["city"], "Tunis");

        let second = client.post(&url).json(&body).send().await.expect("second");
        assert_eq!(second.status(), StatusCode::SERVICE_UNAVAILABLE);

        server.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn mock_server_selects_matching_tool_and_handles_array_completions_prompt() {
        let server = spawn_mock_server(MockServerConfig {
            bind: "127.0.0.1:0".to_string(),
            model: "mock-multi".to_string(),
            ttft_ms: 0,
            tok_per_sec: 1000,
            fail_every: 0,
            emit_tool_call: true,
            allow_lan: false,
        })
        .await
        .expect("mock server starts");
        let client = reqwest::Client::new();

        // Multi-tool request where prompt names the second tool (`get_weather`).
        let chat: Value = client
            .post(format!("{}/v1/chat/completions", server.base_url()))
            .json(&json!({
                "model": "mock-multi",
                "messages": [{"role": "user", "content": "Call get_weather for Tunis."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "calculate",
                            "parameters": {
                                "type": "object",
                                "properties": { "expression": { "type": "string" } }
                            }
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {
                                "type": "object",
                                "properties": { "city": { "type": "string" } }
                            }
                        }
                    }
                ]
            }))
            .send()
            .await
            .expect("chat response")
            .json()
            .await
            .expect("chat json");
        assert_eq!(
            chat["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );

        // Legacy `/v1/completions` with array `prompt`.
        let cmpl_resp = client
            .post(format!("{}/v1/completions", server.base_url()))
            .json(&json!({
                "model": "mock-multi",
                "prompt": ["Write a one-line ", "Rust sum of a Vec<i32>."]
            }))
            .send()
            .await
            .expect("completions response");
        assert_eq!(cmpl_resp.status(), StatusCode::OK);
        let cmpl: Value = cmpl_resp.json().await.expect("completions json");
        let text = cmpl["choices"][0]["text"].as_str().expect("text");
        assert!(
            text.contains("iter().sum()"),
            "expected array prompt to be joined, got: {text}"
        );

        server.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn shutdown_completes_within_drain_timeout_when_streaming_client_hangs() {
        let server = spawn_mock_server(MockServerConfig {
            bind: "127.0.0.1:0".to_string(),
            model: "mock-hang".to_string(),
            ttft_ms: 60_000,
            tok_per_sec: 60,
            fail_every: 0,
            emit_tool_call: false,
            allow_lan: false,
        })
        .await
        .expect("mock server starts");

        let client = reqwest::Client::new();
        let hanging_resp = client
            .post(format!("{}/v1/chat/completions", server.base_url()))
            .json(&json!({
                "model": "mock-hang",
                "stream": true,
                "messages": [{"role": "user", "content": "hang"}]
            }))
            .send()
            .await
            .expect("headers arrive immediately before ttft sleep");
        assert_eq!(hanging_resp.status(), StatusCode::OK);

        // Keep `hanging_resp` open across shutdown() to simulate a stuck SSE client connection.
        let start = Instant::now();
        let res = tokio::time::timeout(
            SHUTDOWN_DRAIN_TIMEOUT + Duration::from_secs(2),
            server.shutdown(),
        )
        .await;
        let elapsed = start.elapsed();

        assert!(
            res.is_ok(),
            "RunningServer::shutdown() hung past drain timeout ({elapsed:?})"
        );
        assert!(res.expect("timeout ok").is_ok(), "shutdown returned error");
        drop(hanging_resp);
    }

    #[tokio::test]
    async fn ttft_sleep_is_clamped_and_drop_signals_shutdown() {
        assert_eq!(
            clamped_ttft_duration(u64::MAX),
            Duration::from_millis(MAX_MOCK_TTFT_MS)
        );
        assert_eq!(clamped_ttft_duration(42), Duration::from_millis(42));

        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _ = rx.await;
            Ok(())
        });
        let server = RunningServer::new("127.0.0.1:0".parse().expect("socket addr"), tx, handle);
        drop(server);
    }
}

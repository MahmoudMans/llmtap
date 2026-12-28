use std::collections::HashSet;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::post;
use axum::Router;
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use llmtap::config::{
    BackendConfig, CacheConfig, CacheMode, Config, RouteConfig, RouteTarget, ServerConfig,
};
use llmtap::{
    spawn_mock_server, spawn_proxy_server_with_state, AssembledToolCall, AssembledToolFunction,
    CompletedTrace, DetailTab, MockServerConfig, Storage, TuiApp,
};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

fn build_streaming_test_config(mock_base_url: String, model: &str) -> Config {
    Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            allow_lan: false,
        },
        cache: CacheConfig {
            mode: CacheMode::Deterministic,
            db_path: std::path::PathBuf::from(":memory:"),
            ..CacheConfig::default()
        },
        backends: vec![BackendConfig {
            name: "mock".to_string(),
            base_url: mock_base_url,
            health_path: "/health".to_string(),
            timeout_ms: 15_000,
        }],
        routes: vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "mock".to_string(),
                model: model.to_string(),
            }),
            fallback: Vec::new(),
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    }
}

#[tokio::test]
async fn streaming_tool_calls_zero_buffering_ttft_and_reassembly() {
    // SPEC Section 8: mock-server (--ttft-ms 80 --tok-per-sec 40 --emit-tool-call)
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-tool".to_string(),
        ttft_ms: 80,
        tok_per_sec: 40,
        fail_every: 0,
        emit_tool_call: true,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) =
        spawn_proxy_server_with_state(build_streaming_test_config(mock.base_url(), "mock-tool"))
            .await
            .expect("proxy starts");
    let mut trace_rx = state.subscribe_traces();

    let client = reqwest::Client::new();
    let req_body = json!({
        "model": "fast",
        "stream": true,
        "temperature": 0.0,
        "messages": [
            {"role": "user", "content": "Call get_weather for Tunis in celsius."}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "unit": { "type": "string" }
                    },
                    "required": ["city"]
                }
            }
        }]
    });

    let req_start = Instant::now();
    let mut resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&req_body)
        .send()
        .await
        .expect("streaming request succeeds");

    assert_eq!(resp.status(), StatusCode::OK);
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        content_type.contains("text/event-stream"),
        "expected text/event-stream content-type, got '{content_type}'"
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("mock")
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("mock-tool")
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("x-llmtap-trace-id header")
        .to_string();

    let mut first_byte_elapsed: Option<Duration> = None;
    let mut chunk_timestamps: Vec<Duration> = Vec::new();
    let mut received_bytes = Vec::new();

    while let Some(chunk) = resp.chunk().await.expect("read SSE chunk") {
        if chunk.is_empty() {
            continue;
        }
        let elapsed = req_start.elapsed();
        if first_byte_elapsed.is_none() {
            first_byte_elapsed = Some(elapsed);
        }
        chunk_timestamps.push(elapsed);
        received_bytes.extend_from_slice(&chunk);
    }
    let total_elapsed = req_start.elapsed();

    let first_byte = first_byte_elapsed.expect("received at least one SSE chunk");
    let tail_duration = total_elapsed.saturating_sub(first_byte);

    // Proof of zero buffering: chunks arrive incrementally over the lifetime of the stream and
    // the first byte arrives well before stream completion (mock emits 5 fragments at 40 tok/s => ~125ms tail).
    assert!(
        chunk_timestamps.len() >= 3,
        "expected multiple streamed chunks, got {}",
        chunk_timestamps.len()
    );
    assert!(
        tail_duration >= Duration::from_millis(75),
        "first SSE byte did not arrive well before completion (first={first_byte:?}, total={total_elapsed:?}, tail={tail_duration:?})"
    );
    assert!(
        first_byte < total_elapsed.mul_f64(0.75),
        "expected first byte well before completion (first={first_byte:?}, total={total_elapsed:?})"
    );

    let received_text = String::from_utf8(received_bytes.clone()).expect("valid utf8 SSE body");
    assert!(received_text.contains("data: [DONE]"));

    // Trace is guaranteed committed synchronously before EOF is flushed downstream.
    let trace = state
        .find_trace(&trace_id)
        .expect("completed trace stored in ProxyState");
    let broadcast_trace = tokio::time::timeout(Duration::from_secs(1), trace_rx.recv())
        .await
        .expect("broadcast trace did not time out")
        .expect("broadcast trace received");
    assert_eq!(broadcast_trace.id, trace_id);

    assert!(trace.stream);
    assert_eq!(trace.status_code, 200);
    assert_eq!(trace.endpoint, "/v1/chat/completions");
    assert_eq!(trace.backend, "mock");
    assert_eq!(trace.model, "mock-tool");
    assert!(trace.saw_done);
    assert_eq!(trace.malformed_sse_chunks, 0);
    assert!(trace.error_msg.is_none());

    let ttft_ms = trace.ttft_ms.expect("ttft_ms recorded");
    assert!(
        ttft_ms >= 70.0,
        "expected ttft_ms >= 70.0 for --ttft-ms 80 mock, got {ttft_ms}"
    );
    assert!(
        trace.total_ms > ttft_ms + 50.0,
        "expected total_ms ({}) > ttft_ms ({}) + 50",
        trace.total_ms,
        ttft_ms
    );

    let itl_p50 = trace.itl_p50_ms.expect("itl_p50_ms recorded");
    let itl_p95 = trace.itl_p95_ms.expect("itl_p95_ms recorded");
    assert!(itl_p50 >= 10.0, "expected itl_p50 >= 10ms, got {itl_p50}");
    assert!(
        itl_p95 >= itl_p50,
        "expected itl_p95 ({itl_p95}) >= itl_p50 ({itl_p50})"
    );
    assert!(trace.usage_estimated);
    assert!(trace.prompt_tokens > 0);
    assert!(trace.completion_tokens > 0);
    assert!(trace.tok_per_sec.is_some_and(|tps| tps > 0.0));

    // Verify fragmented delta.tool_calls reassembly into valid parsed JSON arguments.
    assert!(trace.has_tool_calls);
    assert_eq!(trace.tool_calls.len(), 1);
    assert_eq!(trace.tool_calls[0].function.name, "get_weather");
    assert!(trace.tool_calls[0].arguments_valid_json);

    let tool_calls_json = trace
        .tool_calls_json
        .as_deref()
        .expect("tool_calls_json populated");
    let parsed_tool_calls: Value =
        serde_json::from_str(tool_calls_json).expect("tool_calls_json is valid JSON");
    assert_eq!(parsed_tool_calls[0]["type"], "function");
    assert_eq!(parsed_tool_calls[0]["function"]["name"], "get_weather");
    assert_eq!(parsed_tool_calls[0]["arguments_valid_json"], true);
    let raw_args_str = parsed_tool_calls[0]["function"]["arguments"]
        .as_str()
        .expect("raw arguments string");
    let parsed_args: Value =
        serde_json::from_str(raw_args_str).expect("reassembled arguments are valid JSON");
    assert_eq!(parsed_args["city"], "Tunis");
    assert_eq!(parsed_args["unit"], "celsius");
    assert_eq!(
        parsed_tool_calls[0]["function"]["parsed_arguments"],
        parsed_args
    );

    // Raw SSE chunks captured by the tee reproduce the downstream bytes verbatim.
    let tee_bytes: Vec<u8> = trace
        .raw_sse_chunks
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
    assert_eq!(tee_bytes, received_bytes);

    // Verify trace persisted to SQLite with full TTFT/ITL/tool_calls telemetry.
    let stored = state
        .storage()
        .get_trace(&trace_id)
        .await
        .expect("sqlite lookup")
        .expect("streaming trace persisted");
    assert!(stored.ttft_ms.is_some_and(|v| v >= 70.0));
    assert!(stored.has_tool_calls);
    assert!(stored.itl_p50_ms.is_some());
    assert!(stored.itl_p95_ms.is_some());
    let stored_tcs: Value =
        serde_json::from_str(stored.tool_calls_json.as_deref().expect("stored tool json"))
            .expect("valid stored tool_calls_json");
    assert_eq!(
        stored_tcs[0]["function"]["parsed_arguments"]["city"],
        "Tunis"
    );
    assert_eq!(
        stored_tcs[0]["function"]["parsed_arguments"]["unit"],
        "celsius"
    );

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn streaming_chat_text_zero_buffering_and_usage_accounting() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-text".to_string(),
        ttft_ms: 80,
        tok_per_sec: 40,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) =
        spawn_proxy_server_with_state(build_streaming_test_config(mock.base_url(), "mock-text"))
            .await
            .expect("proxy starts");
    let client = reqwest::Client::new();

    // 1. With stream_options.include_usage = true -> exact upstream usage (usage_estimated = false)
    let req_start = Instant::now();
    let mut resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "temperature": 0.0,
            "stream_options": { "include_usage": true },
            "messages": [{"role": "user", "content": "Explain zero-buffering SSE streaming."}]
        }))
        .send()
        .await
        .expect("chat stream succeeds");

    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();

    let mut first_byte: Option<Duration> = None;
    let mut chunk_count = 0usize;
    let mut received = Vec::new();
    while let Some(chunk) = resp.chunk().await.expect("chunk") {
        if !chunk.is_empty() {
            if first_byte.is_none() {
                first_byte = Some(req_start.elapsed());
            }
            chunk_count += 1;
            received.extend_from_slice(&chunk);
        }
    }
    let total_elapsed = req_start.elapsed();
    let first_byte = first_byte.expect("first byte");
    assert!(
        chunk_count >= 5,
        "expected >= 5 streamed chunks, got {chunk_count}"
    );
    assert!(
        total_elapsed.saturating_sub(first_byte) >= Duration::from_millis(150),
        "expected first byte well before full text stream completion (first={first_byte:?}, total={total_elapsed:?})"
    );

    let trace = state.find_trace(&trace_id).expect("trace recorded");
    assert!(!trace.usage_estimated, "upstream usage must be preferred");
    assert!(trace.prompt_tokens > 0);
    assert!(trace.completion_tokens >= 10);
    assert!(trace.ttft_ms.expect("ttft") >= 70.0);
    assert!(trace.itl_p50_ms.expect("itl p50") >= 10.0);
    assert!(trace.itl_p95_ms.expect("itl p95") >= trace.itl_p50_ms.unwrap());
    assert!(trace.assembled_text.contains("Mock response from llmtap"));
    assert!(!trace.has_tool_calls);
    assert!(trace.saw_done);
    let tee_bytes: Vec<u8> = trace
        .raw_sse_chunks
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
    assert_eq!(tee_bytes, received);

    // 2. Without stream_options.include_usage -> honest estimated counts (usage_estimated = true)
    let resp_est = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Explain zero-buffering SSE streaming."}]
        }))
        .send()
        .await
        .expect("chat stream without usage");
    let trace_id_est = resp_est
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let _body = resp_est.bytes().await.expect("full body");

    let trace_est = state
        .find_trace(&trace_id_est)
        .expect("estimated trace recorded");
    assert!(trace_est.usage_estimated);
    assert!(trace_est.prompt_tokens > 0);
    assert!(trace_est.completion_tokens > 0);
    assert_eq!(trace_est.assembled_text, trace.assembled_text);

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn streaming_legacy_completions_zero_buffering_and_metrics() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-cmpl".to_string(),
        ttft_ms: 80,
        tok_per_sec: 40,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) =
        spawn_proxy_server_with_state(build_streaming_test_config(mock.base_url(), "mock-cmpl"))
            .await
            .expect("proxy starts");

    let client = reqwest::Client::new();
    let req_start = Instant::now();
    let mut resp = client
        .post(format!("{}/v1/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "temperature": 0.0,
            "prompt": "Legacy prompt completion test for streaming telemetry"
        }))
        .send()
        .await
        .expect("completions stream");

    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();

    let mut first_byte: Option<Duration> = None;
    let mut received = Vec::new();
    while let Some(chunk) = resp.chunk().await.expect("chunk") {
        if !chunk.is_empty() {
            if first_byte.is_none() {
                first_byte = Some(req_start.elapsed());
            }
            received.extend_from_slice(&chunk);
        }
    }
    let total_elapsed = req_start.elapsed();
    let first_byte = first_byte.expect("first byte");
    assert!(
        total_elapsed.saturating_sub(first_byte) >= Duration::from_millis(120),
        "expected legacy completion stream to be zero-buffered (first={first_byte:?}, total={total_elapsed:?})"
    );

    let trace = state.find_trace(&trace_id).expect("trace recorded");
    assert_eq!(trace.endpoint, "/v1/completions");
    assert!(trace.stream);
    assert!(trace.ttft_ms.expect("ttft") >= 70.0);
    assert!(trace.itl_p50_ms.is_some());
    assert!(trace.itl_p95_ms.is_some());
    assert!(trace.assembled_text.contains("Mock response from llmtap"));
    assert!(trace.saw_done);
    let tee_bytes: Vec<u8> = trace
        .raw_sse_chunks
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
    assert_eq!(tee_bytes, received);

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn streaming_upstream_http_503_is_inspected_before_sse_streaming() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fail".to_string(),
        ttft_ms: 0,
        tok_per_sec: 100,
        fail_every: 1,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) =
        spawn_proxy_server_with_state(build_streaming_test_config(mock.base_url(), "mock-fail"))
            .await
            .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Trigger 503"}]
        }))
        .send()
        .await
        .expect("proxy returns 503");

    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        ct.contains("application/json"),
        "expected JSON error body, got '{ct}'"
    );
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();

    assert!(
        resp.headers().get("x-llmtap-ttft-ms").is_none(),
        "HTTP 503 error must not emit x-llmtap-ttft-ms header"
    );

    let err_json: Value = resp.json().await.expect("valid error JSON");
    assert_eq!(err_json["error"]["code"], "mock_unavailable");

    let trace = state.find_trace(&trace_id).expect("503 trace recorded");
    assert_eq!(trace.status_code, 503);
    assert!(trace.error_msg.is_some());
    assert!(
        trace.ttft_ms.is_none(),
        "HTTP 503 error must not record synthetic ttft_ms, got {:?}",
        trace.ttft_ms
    );

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn streaming_early_client_disconnect_commits_partial_trace() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-slow".to_string(),
        ttft_ms: 30,
        tok_per_sec: 15,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) =
        spawn_proxy_server_with_state(build_streaming_test_config(mock.base_url(), "mock-slow"))
            .await
            .expect("proxy starts");
    let mut trace_rx = state.subscribe_traces();

    let mut resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Abort mid-stream please"}]
        }))
        .send()
        .await
        .expect("stream starts");
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();

    // Read only the first 2 chunks and drop the HTTP response abruptly.
    let mut got = 0usize;
    while got < 2 {
        let chunk = resp.chunk().await.expect("read chunk").expect("some chunk");
        if !chunk.is_empty() {
            got += 1;
        }
    }
    drop(resp);

    let partial = tokio::time::timeout(Duration::from_secs(3), trace_rx.recv())
        .await
        .expect("partial trace committed on drop")
        .expect("broadcast trace ok");
    assert_eq!(partial.id, trace_id);
    assert!(partial.ttft_ms.is_some());
    assert!(!partial.assembled_text.is_empty());
    assert!(!partial.saw_done);
    assert!(partial.error_msg.is_some());

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn streaming_handles_adversarial_tcp_splits_utf8_boundaries_and_malformed_json() {
    // Build a synthetic upstream SSE payload containing BOM, keepalives, CRLF, multi-byte UTF-8
    // split mid-character across HTTP chunks, malformed JSON, and fragmented tool calls.
    let full_sse = concat!(
        "\u{FEFF}: keep-alive\r\n\r\n",
        "data: {\"id\":\"adv-1\",\"model\":\"adv\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\r\n\r\n",
        "data: {\"id\":\"adv-1\",\"model\":\"adv\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Tunis 🌍 \"}}]}\r\n\r\n",
        "data: {malformed-json-payload\r\n\r\n",
        "data: {\"id\":\"adv-1\",\"model\":\"adv\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"مرحبا\",\"tool_calls\":[{\"index\":0,\"id\":\"call_adv\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\r\n\r\n",
        "data: {\"id\":\"adv-1\",\"model\":\"adv\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tunis 🌍\\\"}\"}}]}}]}\r\n\r\n",
        "data: [DONE]\r\n\r\n",
    );
    let expected_bytes = full_sse.as_bytes().to_vec();

    // Split into awkward 7-byte chunks (guaranteed to bisect UTF-8 codepoints, `\r\n`, and JSON).
    let wire_chunks: Vec<Bytes> = expected_bytes
        .chunks(7)
        .map(Bytes::copy_from_slice)
        .collect();

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind adversarial upstream");
    let upstream_addr = listener.local_addr().expect("upstream addr");

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let chunks = wire_chunks.clone();
            async move {
                let body_stream = stream::iter(chunks.into_iter().map(Ok::<Bytes, std::io::Error>));
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(body_stream))
                    .expect("sse response")
            }
        }),
    );

    let (tx, rx) = oneshot::channel::<()>();
    let upstream_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        format!("http://{upstream_addr}"),
        "adv",
    ))
    .await
    .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "adversarial test"}]
        }))
        .send()
        .await
        .expect("adversarial request succeeds");
    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let received = resp.bytes().await.expect("body bytes");
    assert_eq!(
        received.as_ref(),
        expected_bytes.as_slice(),
        "proxy must pass raw SSE bytes downstream verbatim"
    );

    let trace = state
        .find_trace(&trace_id)
        .expect("adversarial trace recorded");
    assert_eq!(trace.assembled_text, "Tunis 🌍 مرحبا");
    assert_eq!(trace.malformed_sse_chunks, 1);
    assert!(trace.saw_done);
    assert!(trace.has_tool_calls);
    assert_eq!(trace.tool_calls.len(), 1);
    assert_eq!(trace.tool_calls[0].id, "call_adv");
    assert_eq!(trace.tool_calls[0].function.name, "lookup");
    assert!(trace.tool_calls[0].arguments_valid_json);
    assert_eq!(
        trace.tool_calls[0].function.parsed_arguments,
        Some(json!({"city": "Tunis 🌍"}))
    );

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = tx.send(());
    let _ = upstream_handle.await;
}

#[tokio::test]
async fn streaming_active_long_stream_survives_per_chunk_timeout_while_stalls_abort() {
    // Part A: Active stream lasting ~600ms (> timeout_ms=220ms) with ~40ms/token must succeed.
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-long".to_string(),
        ttft_ms: 40,
        tok_per_sec: 25,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let mut cfg = build_streaming_test_config(mock.base_url(), "mock-long");
    cfg.backends[0].timeout_ms = 220;
    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Stream longer than timeout_ms without stalling"}]
        }))
        .send()
        .await
        .expect("request starts");
    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();

    let body = resp
        .text()
        .await
        .expect("active stream exceeding total timeout_ms must complete cleanly");
    assert!(body.contains("data: [DONE]"));

    let trace = state.find_trace(&trace_id).expect("trace recorded");
    assert!(trace.saw_done);
    assert!(trace.error_msg.is_none());
    assert!(
        trace.total_ms >= 250.0,
        "expected total_ms >= 250ms to verify stream outlived timeout_ms=220ms, got {}",
        trace.total_ms
    );

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");

    // Part B: Mid-stream idle stall past timeout_ms aborts cleanly & commits partial trace.
    let stall_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stall upstream");
    let stall_addr = stall_listener.local_addr().expect("stall addr");

    let stall_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async {
                let first = stream::iter(vec![Ok::<Bytes, std::io::Error>(Bytes::from_static(
                    b"data: {\"id\":\"stall-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"before-stall\"}}]}\n\n",
                ))]);
                let body = first.chain(stream::pending());
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(body))
                    .expect("stall sse response")
            }),
        )
        .route(
            "/v1/completions",
            post(|| async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                StatusCode::OK
            }),
        );
    let (stall_tx, stall_rx) = oneshot::channel::<()>();
    let stall_handle = tokio::spawn(async move {
        let _ = axum::serve(stall_listener, stall_app)
            .with_graceful_shutdown(async move {
                let _ = stall_rx.await;
            })
            .await;
    });

    let mut stall_cfg = build_streaming_test_config(format!("http://{stall_addr}"), "stall-model");
    stall_cfg.backends[0].timeout_ms = 160;
    let (stall_proxy, stall_state) = spawn_proxy_server_with_state(stall_cfg)
        .await
        .expect("stall proxy starts");
    let mut trace_rx = stall_state.subscribe_traces();

    let mut resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", stall_proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Trigger mid-stream idle timeout"}]
        }))
        .send()
        .await
        .expect("headers arrive immediately");
    assert_eq!(resp.status(), StatusCode::OK);
    let stall_trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();

    let mut got_err = false;
    let mut partial_bytes = Vec::new();
    while let Some(next) = resp.chunk().await.transpose() {
        match next {
            Ok(chunk) => partial_bytes.extend_from_slice(&chunk),
            Err(_) => {
                got_err = true;
                break;
            }
        }
    }
    assert!(
        got_err,
        "stalled SSE stream must surface an error downstream after idle timeout"
    );
    assert!(String::from_utf8_lossy(&partial_bytes).contains("before-stall"));

    let partial_trace = tokio::time::timeout(Duration::from_secs(2), trace_rx.recv())
        .await
        .expect("partial trace broadcast")
        .expect("trace ok");
    assert_eq!(partial_trace.id, stall_trace_id);
    assert_eq!(partial_trace.assembled_text, "before-stall");
    assert!(!partial_trace.saw_done);
    assert!(
        partial_trace
            .error_msg
            .as_deref()
            .is_some_and(|m| m.contains("idle timeout")),
        "expected idle timeout error_msg, got {:?}",
        partial_trace.error_msg
    );

    // Part C: Pre-byte header stall past timeout_ms returns HTTP 504 Gateway Timeout.
    let header_timeout_resp = reqwest::Client::new()
        .post(format!("{}/v1/completions", stall_proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "prompt": "Trigger pre-byte timeout"
        }))
        .send()
        .await
        .expect("504 response received");
    assert_eq!(header_timeout_resp.status(), StatusCode::GATEWAY_TIMEOUT);

    stall_proxy.shutdown().await.expect("stall proxy shutdown");
    let _ = stall_tx.send(());
    let _ = stall_handle.await;
}

#[tokio::test]
async fn streaming_mid_stream_upstream_tcp_reset_commits_partial_trace_and_errors_downstream() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind raw tcp upstream");
    let upstream_addr = listener.local_addr().expect("upstream addr");

    let upstream_task = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut req_buf = [0u8; 4096];
            let n = socket.read(&mut req_buf).await.unwrap_or(0);
            let req_head = String::from_utf8_lossy(&req_buf[..n]);
            if req_head.starts_with("GET /health ") {
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}",
                    )
                    .await;
                continue;
            }

            let headers = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Content-Type: text/event-stream; charset=utf-8\r\n",
                "Transfer-Encoding: chunked\r\n",
                "\r\n"
            );
            socket
                .write_all(headers.as_bytes())
                .await
                .expect("write headers");

            let chunk1 =
                "data: {\"id\":\"rst-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n";
            let frame1 = format!("{:x}\r\n{chunk1}\r\n", chunk1.len());
            socket
                .write_all(frame1.as_bytes())
                .await
                .expect("write chunk 1");
            socket.flush().await.expect("flush 1");

            tokio::time::sleep(Duration::from_millis(25)).await;

            let chunk2 =
                "data: {\"id\":\"rst-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" partial\"}}]}\n\n";
            let frame2 = format!("{:x}\r\n{chunk2}\r\n", chunk2.len());
            socket
                .write_all(frame2.as_bytes())
                .await
                .expect("write chunk 2");
            socket.flush().await.expect("flush 2");

            // Abruptly close socket WITHOUT writing chunked EOF terminator `0\r\n\r\n`.
            drop(socket);
            break;
        }
    });

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        format!("http://{upstream_addr}"),
        "rst-model",
    ))
    .await
    .expect("proxy starts");
    let mut trace_rx = state.subscribe_traces();

    let mut resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Trigger upstream TCP abort"}]
        }))
        .send()
        .await
        .expect("initial 200 headers");
    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();

    let mut received = Vec::new();
    let mut saw_stream_err = false;
    loop {
        match resp.chunk().await {
            Ok(Some(chunk)) => received.extend_from_slice(&chunk),
            Ok(None) => break,
            Err(_) => {
                saw_stream_err = true;
                break;
            }
        }
    }
    assert!(
        saw_stream_err,
        "client must observe stream error when upstream truncates chunked SSE response"
    );
    let received_text = String::from_utf8_lossy(&received);
    assert!(received_text.contains("Hello"));
    assert!(received_text.contains(" partial"));

    let partial = tokio::time::timeout(Duration::from_secs(2), trace_rx.recv())
        .await
        .expect("partial trace broadcast")
        .expect("trace ok");
    assert_eq!(partial.id, trace_id);
    assert_eq!(partial.assembled_text, "Hello partial");
    assert!(partial.ttft_ms.is_some());
    assert!(!partial.saw_done);
    assert!(
        partial
            .error_msg
            .as_deref()
            .is_some_and(|m| m.contains("upstream stream error")),
        "expected upstream stream error_msg, got {:?}",
        partial.error_msg
    );

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = upstream_task.await;
}

#[tokio::test]
async fn streaming_repeated_tool_name_reused_zero_index_and_empty_data_keepalives_e2e() {
    let full_sse = concat!(
        "data:\n",
        "data: {\"id\":\"quirk-1\",\"model\":\"quirk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n",
        "data: {\"id\":\"quirk-1\",\"model\":\"quirk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\\\"Tunis\\\"}\"}}]}}]}\n",
        "data: {\"id\":\"quirk-1\",\"model\":\"quirk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_b\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{\\\"tz\\\":\\\"UTC\\\"}\"}}]}}]}\n",
        "data: [DONE]\n\n",
    );
    let expected = full_sse.as_bytes().to_vec();

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind quirk upstream");
    let upstream_addr = listener.local_addr().expect("addr");

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let body = expected.clone();
            async move {
                let chunks: Vec<_> = body
                    .chunks(19)
                    .map(|c| Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(c)))
                    .collect();
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(stream::iter(chunks)))
                    .expect("sse response")
            }
        }),
    );
    let (tx, rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        format!("http://{upstream_addr}"),
        "quirk",
    ))
    .await
    .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Call two tools"}]
        }))
        .send()
        .await
        .expect("request succeeds");
    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let body = resp.bytes().await.expect("body");
    assert_eq!(body.as_ref(), full_sse.as_bytes());

    let trace = state.find_trace(&trace_id).expect("trace committed");
    assert!(trace.saw_done);
    assert_eq!(trace.malformed_sse_chunks, 0);
    assert!(trace.has_tool_calls);
    assert_eq!(trace.tool_calls.len(), 2);
    assert_eq!(trace.tool_calls[0].id, "call_a");
    assert_eq!(trace.tool_calls[0].function.name, "get_weather");
    assert!(trace.tool_calls[0].arguments_valid_json);
    assert_eq!(
        trace.tool_calls[0].function.parsed_arguments,
        Some(json!({"city": "Tunis"}))
    );
    assert_eq!(trace.tool_calls[1].id, "call_b");
    assert_eq!(trace.tool_calls[1].function.name, "get_time");
    assert!(trace.tool_calls[1].arguments_valid_json);
    assert_eq!(
        trace.tool_calls[1].function.parsed_arguments,
        Some(json!({"tz": "UTC"}))
    );

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn streaming_reused_zero_index_fragmented_idless_continuations_e2e() {
    let full_sse = concat!(
        "data: {\"id\":\"reuse-1\",\"model\":\"reuse\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}]}}]}\n\n",
        "data: {\"id\":\"reuse-1\",\"model\":\"reuse\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
        "data: {\"id\":\"reuse-1\",\"model\":\"reuse\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tunis\\\"}\"}}]}}]}\n\n",
        "data: {\"id\":\"reuse-1\",\"model\":\"reuse\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_b\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{\\\"tz\\\":\"}}]}}]}\n\n",
        "data: {\"id\":\"reuse-1\",\"model\":\"reuse\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Africa/\"}}]}}]}\n\n",
        "data: {\"id\":\"reuse-1\",\"model\":\"reuse\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"Tunis\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n",
    );
    let expected = full_sse.as_bytes().to_vec();

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind reuse upstream");
    let upstream_addr = listener.local_addr().expect("addr");

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let body = expected.clone();
            async move {
                let chunks: Vec<_> = body
                    .chunks(13)
                    .map(|c| Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(c)))
                    .collect();
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(stream::iter(chunks)))
                    .expect("sse response")
            }
        }),
    );
    let (tx, rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        format!("http://{upstream_addr}"),
        "reuse",
    ))
    .await
    .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Call two tools reusing index 0"}]
        }))
        .send()
        .await
        .expect("request succeeds");
    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let body = resp.bytes().await.expect("body");
    assert_eq!(body.as_ref(), full_sse.as_bytes());

    let trace = state.find_trace(&trace_id).expect("trace committed");
    assert!(trace.saw_done);
    assert_eq!(trace.malformed_sse_chunks, 0);
    assert!(trace.has_tool_calls);
    assert_eq!(trace.tool_calls.len(), 2);

    assert_eq!(trace.tool_calls[0].index, 0);
    assert_eq!(trace.tool_calls[0].id, "call_a");
    assert_eq!(trace.tool_calls[0].function.name, "get_weather");
    assert!(trace.tool_calls[0].arguments_valid_json);
    assert_eq!(
        trace.tool_calls[0].function.parsed_arguments,
        Some(json!({"city": "Tunis"}))
    );

    assert_eq!(trace.tool_calls[1].index, 1);
    assert_eq!(trace.tool_calls[1].id, "call_b");
    assert_eq!(trace.tool_calls[1].function.name, "get_time");
    assert!(trace.tool_calls[1].arguments_valid_json);
    assert_eq!(
        trace.tool_calls[1].function.parsed_arguments,
        Some(json!({"tz": "Africa/Tunis"}))
    );

    let tool_calls_json = trace
        .tool_calls_json
        .as_deref()
        .expect("tool_calls_json populated");
    let parsed: Value = serde_json::from_str(tool_calls_json).expect("valid tool_calls_json");
    assert_eq!(parsed[0]["function"]["parsed_arguments"]["city"], "Tunis");
    assert_eq!(
        parsed[1]["function"]["parsed_arguments"]["tz"],
        "Africa/Tunis"
    );

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn streaming_noop_flush_multi_choice_and_object_placeholder_e2e() {
    let full_sse = concat!(
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":1,\"delta\":{\"content\":\"IGNORE-ALT\"}}]}\n\n",
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Checking \",\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":{}}}]}}]}\n\n",
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tunis\\\"}\"}}]}}]}\n\n",
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":1,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_alt\",\"type\":\"function\",\"function\":{\"name\":\"wrong_tool\",\"arguments\":\"{\\\"bad\\\":true}\"}}]}}]}\n\n",
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"now.\",\"tool_calls\":[{\"index\":0,\"id\":\"call_b\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{\\\"tz\\\":\"}}]}}]}\n\n",
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}]}}]}\n\n",
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"UTC\\\"}\"}}]}}]}\n\n",
        "data: {\"id\":\"edge-1\",\"model\":\"edge\",\"choices\":[{\"index\":1,\"delta\":{},\"finish_reason\":\"length\"},{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n",
    );
    let expected = full_sse.as_bytes().to_vec();

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind edge upstream");
    let upstream_addr = listener.local_addr().expect("addr");

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let body = expected.clone();
            async move {
                let chunks: Vec<_> = body
                    .chunks(11)
                    .map(|c| Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(c)))
                    .collect();
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(stream::iter(chunks)))
                    .expect("sse response")
            }
        }),
    );
    let (tx, rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        format!("http://{upstream_addr}"),
        "edge",
    ))
    .await
    .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Edge case streaming test"}]
        }))
        .send()
        .await
        .expect("request succeeds");
    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let body = resp.bytes().await.expect("body");
    assert_eq!(body.as_ref(), full_sse.as_bytes());

    let trace = state.find_trace(&trace_id).expect("trace committed");
    assert!(trace.saw_done);
    assert_eq!(trace.malformed_sse_chunks, 0);
    assert_eq!(trace.assembled_text, "Checking now.");
    assert!(trace.has_tool_calls);
    assert_eq!(trace.tool_calls.len(), 2);

    assert_eq!(trace.tool_calls[0].index, 0);
    assert_eq!(trace.tool_calls[0].id, "call_a");
    assert_eq!(trace.tool_calls[0].function.name, "get_weather");
    assert!(trace.tool_calls[0].arguments_valid_json);
    assert_eq!(
        trace.tool_calls[0].function.parsed_arguments,
        Some(json!({"city": "Tunis"}))
    );

    assert_eq!(trace.tool_calls[1].index, 1);
    assert_eq!(trace.tool_calls[1].id, "call_b");
    assert_eq!(trace.tool_calls[1].function.name, "get_time");
    assert!(trace.tool_calls[1].arguments_valid_json);
    assert_eq!(
        trace.tool_calls[1].function.parsed_arguments,
        Some(json!({"tz": "UTC"}))
    );

    let tool_calls_json = trace
        .tool_calls_json
        .as_deref()
        .expect("tool_calls_json populated");
    let parsed: Value = serde_json::from_str(tool_calls_json).expect("valid tool_calls_json");
    assert_eq!(parsed[0]["function"]["parsed_arguments"]["city"], "Tunis");
    assert_eq!(parsed[1]["function"]["parsed_arguments"]["tz"], "UTC");

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn streaming_concurrent_parallel_streams_preserve_isolation_and_zero_buffering() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-parallel".to_string(),
        ttft_ms: 80,
        tok_per_sec: 40,
        fail_every: 0,
        emit_tool_call: true,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        mock.base_url(),
        "mock-parallel",
    ))
    .await
    .expect("proxy starts");

    let base_url = proxy.base_url();
    let client = reqwest::Client::new();
    let mut handles = Vec::new();

    for i in 0..12usize {
        let client = client.clone();
        let url = format!("{base_url}/v1/chat/completions");
        let is_tool = i % 2 == 0;
        handles.push(tokio::spawn(async move {
            let body = if is_tool {
                json!({
                    "model": "fast",
                    "stream": true,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": format!("Request {i} weather Tunis")}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "unit": {"type": "string"}
                                }
                            }
                        }
                    }]
                })
            } else {
                json!({
                    "model": "fast",
                    "stream": true,
                    "temperature": 0.0,
                    "stream_options": { "include_usage": true },
                    "messages": [{"role": "user", "content": format!("Parallel stream #{i}")}]
                })
            };

            let start = Instant::now();
            let mut resp = client.post(url).json(&body).send().await.expect("send");
            assert_eq!(resp.status(), StatusCode::OK);
            let trace_id = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("trace id")
                .to_string();

            let mut first: Option<Duration> = None;
            let mut raw = Vec::new();
            while let Some(chunk) = resp.chunk().await.expect("chunk") {
                if !chunk.is_empty() {
                    if first.is_none() {
                        first = Some(start.elapsed());
                    }
                    raw.extend_from_slice(&chunk);
                }
            }
            let total = start.elapsed();
            let first = first.expect("first byte");
            (trace_id, is_tool, first, total, raw)
        }));
    }

    let mut seen_ids = HashSet::new();
    for handle in handles {
        let (trace_id, is_tool, first, total, raw) = handle.await.expect("join");
        assert!(
            seen_ids.insert(trace_id.clone()),
            "duplicate trace_id under concurrency: {trace_id}"
        );
        let tail = total.saturating_sub(first);
        assert!(
            tail >= Duration::from_millis(60),
            "parallel stream {trace_id} did not stream incrementally (first={first:?}, total={total:?})"
        );

        let trace = state
            .find_trace(&trace_id)
            .expect("parallel trace recorded");
        assert!(trace.saw_done);
        assert!(trace.error_msg.is_none());
        assert!(!trace.raw_sse_truncated);
        assert!(trace.ttft_ms.expect("ttft") >= 70.0);

        let tee_bytes: Vec<u8> = trace
            .raw_sse_chunks
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect();
        assert_eq!(tee_bytes, raw);

        if is_tool {
            assert!(trace.has_tool_calls);
            assert_eq!(trace.tool_calls[0].function.name, "get_weather");
            assert!(trace.tool_calls[0].arguments_valid_json);
        } else {
            assert!(!trace.has_tool_calls);
            assert!(!trace.usage_estimated);
            assert!(trace.assembled_text.contains("Mock response from llmtap"));
        }
    }

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn streaming_validates_non_object_body_and_forwards_authorization_header() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind auth upstream");
    let upstream_addr = listener.local_addr().expect("addr");

    let app = Router::new().route(
        "/v1/chat/completions",
        post(|headers: HeaderMap| async move {
            let auth_ok = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                == Some("Bearer local-test-secret");
            if !auth_ok {
                return Response::builder()
                    .status(StatusCode::UNAUTHORIZED)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"error":{"message":"missing auth"}}"#))
                    .expect("401 response");
            }
            let sse = concat!(
                "data: {\"id\":\"auth-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"authorized\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .body(Body::from(sse))
                .expect("200 sse response")
        }),
    );
    let (tx, rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        format!("http://{upstream_addr}"),
        "auth-model",
    ))
    .await
    .expect("proxy starts");
    let client = reqwest::Client::new();

    // Non-object JSON body must be rejected with HTTP 400 Bad Request.
    let bad_resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .header(header::CONTENT_TYPE, "application/json")
        .body("[]")
        .send()
        .await
        .expect("400 response");
    assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

    // Authorization header must be forwarded upstream on streaming requests.
    let ok_resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .header(header::AUTHORIZATION, "Bearer local-test-secret")
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "auth check"}]
        }))
        .send()
        .await
        .expect("200 auth response");
    assert_eq!(ok_resp.status(), StatusCode::OK);
    let trace_id = ok_resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let body = ok_resp.text().await.expect("sse text");
    assert!(body.contains("authorized"));

    let trace = state.find_trace(&trace_id).expect("trace committed");
    assert_eq!(trace.assembled_text, "authorized");
    assert!(trace.saw_done);

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = tx.send(());
    let _ = handle.await;
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn pick_ephemeral_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

#[tokio::test]
async fn cli_serve_and_mock_server_binary_stream_sse_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_llmtap");
    let mock_port = pick_ephemeral_port();
    let proxy_port = pick_ephemeral_port();

    let temp_dir = tempfile::tempdir().expect("temp dir");
    let cfg_path = temp_dir.path().join("llmtap.toml");
    let db_path = temp_dir.path().join("llmtap.db");
    let config_toml = format!(
        r#"[server]
bind = "127.0.0.1:{proxy_port}"

[cache]
mode = "deterministic"
db_path = "{}"

[[backends]]
name = "mock"
base_url = "http://127.0.0.1:{mock_port}"
health_path = "/health"
timeout_ms = 15000

[[routes]]
alias = "fast"
primary = {{ backend = "mock", model = "mock-cli" }}
"#,
        db_path.display()
    );
    std::fs::write(&cfg_path, config_toml).expect("write config");

    let _mock_child = ChildGuard(
        Command::new(bin)
            .args([
                "mock-server",
                "--bind",
                &format!("127.0.0.1:{mock_port}"),
                "--model",
                "mock-cli",
                "--ttft-ms",
                "80",
                "--tok-per-sec",
                "40",
                "--emit-tool-call",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn llmtap mock-server"),
    );

    let _proxy_child = ChildGuard(
        Command::new(bin)
            .args([
                "serve",
                "--headless",
                "--config",
                cfg_path.to_str().expect("utf8 cfg path"),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn llmtap serve"),
    );

    let client = reqwest::Client::new();
    let health_url = format!("http://127.0.0.1:{proxy_port}/healthz");
    let ready_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Ok(resp) = client.get(&health_url).send().await {
            if resp.status() == StatusCode::OK {
                if let Ok(v) = resp.json::<Value>().await {
                    if v["backends"][0]["healthy"] == Value::Bool(true) {
                        break;
                    }
                }
            }
        }
        assert!(
            Instant::now() < ready_deadline,
            "timed out waiting for llmtap CLI mock-server and serve to become healthy"
        );
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    let start = Instant::now();
    let mut resp = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Check weather in Tunis"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string"}
                        }
                    }
                }
            }]
        }))
        .send()
        .await
        .expect("CLI streaming request succeeds");

    assert_eq!(resp.status(), StatusCode::OK);
    let cli_trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("x-llmtap-trace-id header")
        .to_string();
    assert_eq!(
        resp.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("mock")
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("mock-cli")
    );

    let mut first_byte: Option<Duration> = None;
    let mut chunk_count = 0usize;
    let mut body = Vec::new();
    while let Some(chunk) = resp.chunk().await.expect("read CLI chunk") {
        if !chunk.is_empty() {
            if first_byte.is_none() {
                first_byte = Some(start.elapsed());
            }
            chunk_count += 1;
            body.extend_from_slice(&chunk);
        }
    }
    let total = start.elapsed();
    let first = first_byte.expect("at least one chunk");
    assert!(
        chunk_count >= 3,
        "expected >= 3 streamed chunks via CLI binary, got {chunk_count}"
    );
    assert!(
        total.saturating_sub(first) >= Duration::from_millis(75),
        "CLI binary buffered SSE stream (first={first:?}, total={total:?})"
    );
    let body_text = String::from_utf8(body).expect("utf8 SSE");
    assert!(body_text.contains("get_weather"));
    assert!(body_text.contains("Tunis"));
    assert!(body_text.contains("data: [DONE]"));

    let storage = Storage::open(&db_path).await.expect("open cli db");
    let stored = storage
        .get_trace(&cli_trace_id)
        .await
        .expect("sqlite lookup")
        .expect("cli streaming trace persisted");
    assert!(stored.ttft_ms.is_some_and(|v| v >= 70.0));
    assert!(stored.has_tool_calls);
    let parsed_tcs: Value =
        serde_json::from_str(stored.tool_calls_json.as_deref().expect("stored tool json"))
            .expect("valid stored tool_calls_json");
    assert_eq!(parsed_tcs[0]["function"]["name"], "get_weather");
    assert_eq!(
        parsed_tcs[0]["function"]["parsed_arguments"]["city"],
        "Tunis"
    );
}

fn make_large_tui_trace(id: &str, target_payload_bytes: usize) -> CompletedTrace {
    let chunk_text = "x".repeat(4096);
    let msg_count = (target_payload_bytes / 4096).max(4);
    let messages: Vec<Value> = (0..msg_count)
        .map(|i| {
            json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": format!("msg-{i}: {chunk_text}")
            })
        })
        .collect();
    let request_json = serde_json::to_string(&json!({
        "model": "fast",
        "stream": true,
        "messages": messages,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "unit": { "type": "string" }
                    },
                    "required": ["city"]
                }
            }
        }]
    }))
    .expect("serialize large request_json");

    let tool_calls = vec![AssembledToolCall {
        index: 0,
        id: format!("call_{id}"),
        call_type: "function".to_string(),
        function: AssembledToolFunction {
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Tunis","unit":"celsius"}"#.to_string(),
            parsed_arguments: Some(json!({"city": "Tunis", "unit": "celsius"})),
        },
        arguments_valid_json: true,
    }];
    let tool_calls_json = serde_json::to_string(&tool_calls).ok();

    CompletedTrace {
        id: id.to_string(),
        ts: "2026-12-28T00:00:00Z".to_string(),
        backend: "mock".to_string(),
        model: "mock-tui".to_string(),
        endpoint: "/v1/chat/completions".to_string(),
        stream: true,
        cache_hit: false,
        status_code: 200,
        ttft_ms: Some(18.0),
        total_ms: 95.0,
        itl_p50_ms: Some(5.0),
        itl_p95_ms: Some(8.0),
        prompt_tokens: 1024,
        completion_tokens: 64,
        usage_estimated: false,
        tok_per_sec: Some(200.0),
        has_tool_calls: true,
        request_json,
        response_json: None,
        assembled_text: "Mock large trace response for TUI stress.".to_string(),
        tool_calls,
        tool_calls_json,
        error_msg: None,
        request_headers: vec![("content-type".to_string(), "application/json".to_string())],
        response_headers: vec![
            (
                "content-type".to_string(),
                "text/event-stream; charset=utf-8".to_string(),
            ),
            ("x-llmtap-trace-id".to_string(), id.to_string()),
        ],
        raw_sse_chunks: Vec::new(),
        raw_sse_truncated: false,
        malformed_sse_chunks: 0,
        saw_done: true,
    }
}

#[tokio::test]
async fn streaming_throughput_does_not_stall_during_concurrent_tui_updates_and_rendering() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-tui-load".to_string(),
        ttft_ms: 20,
        tok_per_sec: 200,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        mock.base_url(),
        "mock-tui-load",
    ))
    .await
    .expect("proxy starts");

    let mut trace_rx = state.subscribe_traces();
    let tui_state = state.clone();
    let tui_bind = proxy.base_url();
    let (tui_stop_tx, mut tui_stop_rx) = oneshot::channel::<()>();

    let tui_handle = tokio::spawn(async move {
        let backend = TestBackend::new(140, 40);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        let mut app = TuiApp::new(
            tui_bind,
            CacheMode::Deterministic,
            tui_state.router().health_snapshot(),
        );
        app.push_trace(make_large_tui_trace("seed-large-0", 256 * 1024));

        let mut tick = tokio::time::interval(Duration::from_millis(25));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        let mut seen_live_ids = HashSet::new();
        let mut render_count = 0usize;
        let mut lagged_count = 0usize;
        let mut synthetic_pushed = 1usize;

        loop {
            tokio::select! {
                _ = &mut tui_stop_rx => {
                    while let Ok(trace) = trace_rx.try_recv() {
                        seen_live_ids.insert(trace.id.clone());
                        app.push_trace(trace);
                    }
                    terminal.draw(|f| app.render(f)).expect("final draw");
                    render_count += 1;
                    break;
                }
                recv_res = trace_rx.recv() => {
                    match recv_res {
                        Ok(trace) => {
                            seen_live_ids.insert(trace.id.clone());
                            app.push_trace(trace);
                            while let Ok(more) = trace_rx.try_recv() {
                                seen_live_ids.insert(more.id.clone());
                                app.push_trace(more);
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                            lagged_count += 1;
                            for arc_trace in tui_state.recent_traces_arc() {
                                seen_live_ids.insert(arc_trace.id.clone());
                                app.push_trace((*arc_trace).clone());
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = tick.tick() => {
                    if synthetic_pushed < 3 {
                        app.push_trace(make_large_tui_trace(
                            &format!("seed-large-{synthetic_pushed}"),
                            256 * 1024,
                        ));
                        synthetic_pushed += 1;
                    }
                    app.set_backends(tui_state.router().health_snapshot());
                    app.set_active_tab(DetailTab::ALL[render_count % DetailTab::ALL.len()]);
                    if render_count.is_multiple_of(3) {
                        let _snapshot = tui_state.recent_traces_arc();
                    }
                    terminal.draw(|f| app.render(f)).expect("tui draw");
                    render_count += 1;
                }
            }
        }

        (seen_live_ids, render_count, lagged_count)
    });

    let base_url = proxy.base_url();
    let client = reqwest::Client::new();
    let overall_start = Instant::now();

    let mut stream_handles = Vec::with_capacity(16);
    for i in 0..16usize {
        let client = client.clone();
        let url = format!("{base_url}/v1/chat/completions");
        stream_handles.push(tokio::spawn(async move {
            let start = Instant::now();
            let mut resp = client
                .post(url)
                .json(&json!({
                    "model": "fast",
                    "stream": true,
                    "temperature": 0.7,
                    "messages": [{"role": "user", "content": format!("Concurrent TUI streaming request #{i}")}]
                }))
                .send()
                .await
                .expect("streaming request sends");
            assert_eq!(resp.status(), StatusCode::OK);
            let trace_id = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("trace id header")
                .to_string();

            let mut first: Option<Duration> = None;
            let mut chunk_count = 0usize;
            let mut raw = Vec::new();
            while let Some(chunk) = resp.chunk().await.expect("read stream chunk") {
                if !chunk.is_empty() {
                    if first.is_none() {
                        first = Some(start.elapsed());
                    }
                    chunk_count += 1;
                    raw.extend_from_slice(&chunk);
                }
            }
            let total = start.elapsed();
            let first = first.expect("received at least one SSE chunk");
            let text = String::from_utf8(raw).expect("valid utf8 SSE");
            assert!(text.contains("data: [DONE]"));
            (trace_id, first, total, chunk_count)
        }));
    }

    let mut non_stream_handles = Vec::with_capacity(4);
    for i in 0..4usize {
        let client = client.clone();
        let url = format!("{base_url}/v1/chat/completions");
        non_stream_handles.push(tokio::spawn(async move {
            let resp = client
                .post(url)
                .json(&json!({
                    "model": "fast",
                    "stream": false,
                    "temperature": 0.7,
                    "messages": [{"role": "user", "content": format!("Concurrent TUI non-stream #{i}")}]
                }))
                .send()
                .await
                .expect("non-stream request sends");
            assert_eq!(resp.status(), StatusCode::OK);
            let trace_id = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("trace id header")
                .to_string();
            let body: Value = resp.json().await.expect("valid JSON response");
            assert!(body["choices"][0]["message"]["content"].is_string());
            trace_id
        }));
    }

    let mut expected_ids = HashSet::new();
    for handle in stream_handles {
        let (trace_id, first, total, chunk_count) = handle.await.expect("stream join");
        assert!(
            expected_ids.insert(trace_id.clone()),
            "duplicate trace_id: {trace_id}"
        );
        assert!(
            first < Duration::from_millis(350),
            "TTFT stalled during concurrent TUI updates (trace={trace_id}, first={first:?})"
        );
        let tail = total.saturating_sub(first);
        assert!(
            tail >= Duration::from_millis(30),
            "stream {trace_id} buffered instead of streaming incrementally (first={first:?}, total={total:?}, tail={tail:?})"
        );
        assert!(
            chunk_count >= 3,
            "expected >= 3 SSE chunks, got {chunk_count}"
        );
    }
    for handle in non_stream_handles {
        let trace_id = handle.await.expect("non-stream join");
        assert!(expected_ids.insert(trace_id));
    }

    let overall_elapsed = overall_start.elapsed();
    assert!(
        overall_elapsed < Duration::from_secs(3),
        "concurrent streams + TUI load took too long ({overall_elapsed:?})"
    );

    // Allow broadcast receiver a brief beat to drain the final non-streaming/streaming traces.
    tokio::time::sleep(Duration::from_millis(30)).await;
    let _ = tui_stop_tx.send(());
    let (seen_live_ids, render_count, lagged_count) = tui_handle.await.expect("tui task join");

    assert_eq!(lagged_count, 0, "TUI broadcast receiver must not lag");
    assert!(
        render_count >= 3,
        "expected multiple concurrent TUI renders across tabs, got {render_count}"
    );
    for id in &expected_ids {
        assert!(
            seen_live_ids.contains(id),
            "TUI missed live trace {id} during concurrent load"
        );
    }

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test(flavor = "current_thread")]
async fn streaming_does_not_starve_on_single_worker_with_large_tui_payload_render() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-single-worker".to_string(),
        ttft_ms: 20,
        tok_per_sec: 200,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) = spawn_proxy_server_with_state(build_streaming_test_config(
        mock.base_url(),
        "mock-single-worker",
    ))
    .await
    .expect("proxy starts");

    let mut trace_rx = state.subscribe_traces();
    let tui_state = state.clone();
    let tui_bind = proxy.base_url();
    let (tui_stop_tx, mut tui_stop_rx) = oneshot::channel::<()>();

    let tui_handle = tokio::spawn(async move {
        let backend = TestBackend::new(140, 40);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        let mut app = TuiApp::new(
            tui_bind,
            CacheMode::Deterministic,
            tui_state.router().health_snapshot(),
        );
        let large_id = "large-1mb-selected";
        app.push_trace(make_large_tui_trace(large_id, 1024 * 1024));
        // Push one newer small trace and select the 1 MiB trace at the bottom so `push_trace`
        // keeps the 1 MiB trace pinned as selected throughout live updates.
        app.push_trace(make_large_tui_trace("newest-small-anchor", 4096));
        app.select_last();
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some(large_id));

        let mut tick = tokio::time::interval(Duration::from_millis(15));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        let mut seen_live_ids = HashSet::new();
        let mut render_count = 0usize;

        loop {
            tokio::select! {
                _ = &mut tui_stop_rx => {
                    while let Ok(trace) = trace_rx.try_recv() {
                        seen_live_ids.insert(trace.id.clone());
                        app.push_trace(trace);
                    }
                    terminal.draw(|f| app.render(f)).expect("final draw");
                    render_count += 1;
                    break;
                }
                recv_res = trace_rx.recv() => {
                    match recv_res {
                        Ok(trace) => {
                            seen_live_ids.insert(trace.id.clone());
                            app.push_trace(trace);
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                            for arc_trace in tui_state.recent_traces_arc() {
                                seen_live_ids.insert(arc_trace.id.clone());
                                app.push_trace((*arc_trace).clone());
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = tick.tick() => {
                    let tab = if render_count.is_multiple_of(2) {
                        DetailTab::Conversation
                    } else {
                        DetailTab::Tools
                    };
                    app.set_active_tab(tab);
                    assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some(large_id));
                    terminal.draw(|f| app.render(f)).expect("single-worker draw");
                    render_count += 1;
                }
            }
        }

        (seen_live_ids, render_count)
    });

    let base_url = proxy.base_url();
    let client = reqwest::Client::new();
    let mut handles = Vec::with_capacity(4);
    for i in 0..4usize {
        let client = client.clone();
        let url = format!("{base_url}/v1/chat/completions");
        handles.push(tokio::spawn(async move {
            let start = Instant::now();
            let mut resp = client
                .post(url)
                .json(&json!({
                    "model": "fast",
                    "stream": true,
                    "temperature": 0.7,
                    "messages": [{"role": "user", "content": format!("Single-worker stream #{i}")}]
                }))
                .send()
                .await
                .expect("stream request sends");
            assert_eq!(resp.status(), StatusCode::OK);
            let trace_id = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("trace id")
                .to_string();

            let mut first: Option<Duration> = None;
            let mut raw = Vec::new();
            while let Some(chunk) = resp.chunk().await.expect("chunk") {
                if !chunk.is_empty() {
                    if first.is_none() {
                        first = Some(start.elapsed());
                    }
                    raw.extend_from_slice(&chunk);
                }
            }
            let total = start.elapsed();
            let first = first.expect("first chunk");
            let text = String::from_utf8(raw).expect("valid utf8 SSE");
            assert!(text.contains("data: [DONE]"));
            (trace_id, first, total)
        }));
    }

    let mut expected_ids = HashSet::new();
    for handle in handles {
        let (trace_id, first, total) = handle.await.expect("stream join");
        expected_ids.insert(trace_id.clone());
        assert!(
            first < Duration::from_millis(500),
            "single-worker stream {trace_id} TTFT starved during 1 MiB TUI render (first={first:?})"
        );
        let tail = total.saturating_sub(first);
        assert!(
            tail >= Duration::from_millis(30),
            "single-worker stream {trace_id} did not stream incrementally (first={first:?}, total={total:?}, tail={tail:?})"
        );
    }

    tokio::time::sleep(Duration::from_millis(30)).await;
    let _ = tui_stop_tx.send(());
    let (seen_live_ids, render_count) = tui_handle.await.expect("tui join");
    assert!(
        render_count >= 4,
        "expected >= 4 single-worker renders across Conversation/Tools, got {render_count}"
    );
    for id in &expected_ids {
        assert!(
            seen_live_ids.contains(id),
            "single-worker TUI missed trace {id}"
        );
    }

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

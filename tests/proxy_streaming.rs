use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::Response;
use axum::routing::post;
use axum::Router;
use bytes::Bytes;
use futures_util::stream;
use llmtap::config::{
    BackendConfig, CacheConfig, CacheMode, Config, RouteConfig, RouteTarget, ServerConfig,
};
use llmtap::{spawn_mock_server, spawn_proxy_server_with_state, MockServerConfig};
use serde_json::{json, Value};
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

    let err_json: Value = resp.json().await.expect("valid error JSON");
    assert_eq!(err_json["error"]["code"], "mock_unavailable");

    let trace = state.find_trace(&trace_id).expect("503 trace recorded");
    assert_eq!(trace.status_code, 503);
    assert!(trace.error_msg.is_some());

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

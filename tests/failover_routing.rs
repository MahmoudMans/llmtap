use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use llmtap::config::{
    BackendConfig, CacheConfig, CacheMode, Config, RouteConfig, RouteTarget, ServerConfig,
};
use llmtap::{
    spawn_mock_server, spawn_proxy_server_with_options, spawn_proxy_server_with_state,
    HealthStatus, MockServerConfig,
};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

fn base_config(backends: Vec<BackendConfig>, routes: Vec<RouteConfig>) -> Config {
    Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            allow_lan: false,
        },
        cache: CacheConfig {
            mode: CacheMode::Deterministic,
            db_path: PathBuf::from(":memory:"),
            ..CacheConfig::default()
        },
        backends,
        routes,
    }
}

fn closed_localhost_url() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);
    format!("http://127.0.0.1:{port}")
}

#[tokio::test]
async fn alias_fast_fails_over_on_503_to_healthy_fallback() {
    let primary = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "primary-model".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 1, // Always returns HTTP 503
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("primary starts");
    let fallback = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "fallback-model".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("fallback starts");

    let cfg = base_config(
        vec![
            BackendConfig {
                name: "primary".to_string(),
                base_url: primary.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: fallback.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "primary".to_string(),
                model: "primary-model".to_string(),
            }),
            fallback: vec![RouteTarget {
                backend: "fallback".to_string(),
                model: "fallback-model".to_string(),
            }],
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    );

    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");
    let client = reqwest::Client::new();

    // Non-streaming failover on 503
    let resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "Fail over on 503"}]
        }))
        .send()
        .await
        .expect("request");
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("fallback")
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("fallback-model")
    );
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let body: Value = resp.json().await.expect("valid JSON");
    assert_eq!(body["model"], "fallback-model");

    // Original client request (alias "fast") is preserved in trace while winning backend/model recorded.
    let trace = state.find_trace(&trace_id).expect("trace stored");
    let stored_req: Value = serde_json::from_str(&trace.request_json).expect("req json");
    assert_eq!(stored_req["model"], "fast");
    assert_eq!(trace.backend, "fallback");
    assert_eq!(trace.model, "fallback-model");

    // Streaming SSE failover on 503
    let sse_resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Streaming failover"}]
        }))
        .send()
        .await
        .expect("sse request");
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_trace_id = sse_resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("sse trace id")
        .to_string();
    assert_eq!(
        sse_resp
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("fallback")
    );
    assert_eq!(
        sse_resp
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("fallback-model")
    );
    let sse_text = sse_resp.text().await.expect("sse text");
    assert!(sse_text.contains("data: [DONE]"));
    let sse_stored = state
        .storage()
        .get_trace(&sse_trace_id)
        .await
        .expect("db lookup")
        .expect("sse failover trace persisted");
    assert_eq!(sse_stored.backend, "fallback");
    assert_eq!(sse_stored.model, "fallback-model");
    assert!(sse_stored.stream);
    assert_eq!(sse_stored.status_code, 200);

    proxy.shutdown().await.expect("proxy shutdown");
    primary.shutdown().await.expect("primary shutdown");
    fallback.shutdown().await.expect("fallback shutdown");
}

#[tokio::test]
async fn killing_primary_backend_fails_over_seamlessly_and_updates_healthz_and_models() {
    let primary = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "primary-live".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("primary starts");
    let fallback = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "fallback-live".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("fallback starts");

    let cfg = base_config(
        vec![
            BackendConfig {
                name: "primary".to_string(),
                base_url: primary.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: fallback.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![
            RouteConfig {
                alias: "fast".to_string(),
                primary: Some(RouteTarget {
                    backend: "primary".to_string(),
                    model: "primary-live".to_string(),
                }),
                fallback: vec![RouteTarget {
                    backend: "fallback".to_string(),
                    model: "fallback-live".to_string(),
                }],
                max_prompt_chars: None,
                short_target: None,
                long_target: None,
            },
            RouteConfig {
                alias: "auto".to_string(),
                primary: None,
                fallback: Vec::new(),
                max_prompt_chars: Some(40),
                short_target: Some(RouteTarget {
                    backend: "primary".to_string(),
                    model: "primary-live".to_string(),
                }),
                long_target: Some(RouteTarget {
                    backend: "fallback".to_string(),
                    model: "fallback-live".to_string(),
                }),
            },
        ],
    );

    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");
    let client = reqwest::Client::new();

    // Initially primary serves requests.
    let first = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "Before kill"}]
        }))
        .send()
        .await
        .expect("first");
    assert_eq!(first.status(), StatusCode::OK);
    let first_trace_id = first
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("first trace id")
        .to_string();
    assert_eq!(
        first
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("primary")
    );
    let first_body: Value = first.json().await.expect("first json");
    assert_eq!(first_body["model"], "primary-live");
    assert!(first_body["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    let first_stored = state
        .storage()
        .get_trace(&first_trace_id)
        .await
        .expect("db lookup")
        .expect("first trace persisted");
    assert_eq!(first_stored.backend, "primary");
    assert_eq!(first_stored.model, "primary-live");

    // Kill primary backend.
    primary.shutdown().await.expect("kill primary");

    // Next request fails over seamlessly to fallback.
    let second = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "After kill"}]
        }))
        .send()
        .await
        .expect("second");
    assert_eq!(second.status(), StatusCode::OK);
    let second_trace_id = second
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("second trace id")
        .to_string();
    assert_eq!(
        second
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("fallback")
    );
    let second_body: Value = second.json().await.expect("second json");
    assert_eq!(second_body["model"], "fallback-live");
    assert!(second_body["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    let second_stored = state
        .storage()
        .get_trace(&second_trace_id)
        .await
        .expect("db lookup")
        .expect("second trace persisted");
    assert_eq!(second_stored.backend, "fallback");
    assert_eq!(second_stored.model, "fallback-live");

    // /healthz reports primary unhealthy and fallback healthy with latency_ms.
    let health: Value = client
        .get(format!("{}/healthz", proxy.base_url()))
        .send()
        .await
        .expect("healthz")
        .json()
        .await
        .expect("health json");
    assert_eq!(health["backends"][0]["name"], "primary");
    assert_eq!(health["backends"][0]["healthy"], false);
    assert_eq!(health["backends"][0]["status"], "unhealthy");
    assert_eq!(health["backends"][1]["name"], "fallback");
    assert_eq!(health["backends"][1]["healthy"], true);
    assert_eq!(health["backends"][1]["status"], "healthy");
    assert!(health["backends"][1]["latency_ms"].is_u64());

    // /v1/models aggregates route aliases + healthy backend models (without dead primary model).
    let models: Value = client
        .get(format!("{}/v1/models", proxy.base_url()))
        .send()
        .await
        .expect("models")
        .json()
        .await
        .expect("models json");
    let ids: Vec<&str> = models["data"]
        .as_array()
        .expect("array")
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(ids.contains(&"fast"));
    assert!(ids.contains(&"auto"));
    assert!(ids.contains(&"fallback-live"));
    assert!(!ids.contains(&"primary-live"));

    proxy.shutdown().await.expect("proxy shutdown");
    fallback.shutdown().await.expect("fallback shutdown");
}

#[tokio::test]
async fn unreachable_closed_port_primary_fails_over_to_fallback() {
    let fallback = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "fallback-up".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("fallback starts");

    let cfg = base_config(
        vec![
            BackendConfig {
                name: "dead-primary".to_string(),
                base_url: closed_localhost_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: fallback.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "dead-primary".to_string(),
                model: "unreachable-m".to_string(),
            }),
            fallback: vec![RouteTarget {
                backend: "fallback".to_string(),
                model: "fallback-up".to_string(),
            }],
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    );

    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "Closed port failover"}]
        }))
        .send()
        .await
        .expect("request");
    assert_eq!(resp.status(), StatusCode::OK);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    assert_eq!(
        resp.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("fallback")
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("fallback-up")
    );
    let body: Value = resp.json().await.expect("valid json");
    assert_eq!(body["model"], "fallback-up");
    assert!(body["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    let stored = state
        .storage()
        .get_trace(&trace_id)
        .await
        .expect("db lookup")
        .expect("closed-port failover trace persisted");
    assert_eq!(stored.backend, "fallback");
    assert_eq!(stored.model, "fallback-up");
    assert_eq!(stored.status_code, 200);

    proxy.shutdown().await.expect("proxy shutdown");
    fallback.shutdown().await.expect("fallback shutdown");
}

#[tokio::test]
async fn length_based_auto_route_and_unknown_model_passthrough() {
    let small = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "qwen-small".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("small starts");
    let large = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "qwen-large".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("large starts");

    let cfg = base_config(
        vec![
            BackendConfig {
                name: "small".to_string(),
                base_url: small.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "large".to_string(),
                base_url: large.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![RouteConfig {
            alias: "auto".to_string(),
            primary: None,
            fallback: Vec::new(),
            max_prompt_chars: Some(60),
            short_target: Some(RouteTarget {
                backend: "small".to_string(),
                model: "qwen-small".to_string(),
            }),
            long_target: Some(RouteTarget {
                backend: "large".to_string(),
                model: "qwen-large".to_string(),
            }),
        }],
    );

    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");
    let client = reqwest::Client::new();
    let chat_url = format!("{}/v1/chat/completions", proxy.base_url());
    let cmpl_url = format!("{}/v1/completions", proxy.base_url());

    // Short chat prompt (<= 60 chars) -> small
    let r_short = client
        .post(&chat_url)
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "Hi!"}]
        }))
        .send()
        .await
        .expect("short chat");
    assert_eq!(r_short.status(), StatusCode::OK);
    let r_short_id = r_short
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("r_short trace id")
        .to_string();
    assert_eq!(
        r_short
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("small")
    );
    assert_eq!(
        r_short
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("qwen-small")
    );
    let r_short_body: Value = r_short.json().await.expect("r_short json");
    assert_eq!(r_short_body["model"], "qwen-small");
    assert!(r_short_body["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // Long chat prompt (> 60 chars) -> large
    let long_prompt = "x".repeat(80);
    let r_long = client
        .post(&chat_url)
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "user", "content": long_prompt}]
        }))
        .send()
        .await
        .expect("long chat");
    assert_eq!(r_long.status(), StatusCode::OK);
    let r_long_id = r_long
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("r_long trace id")
        .to_string();
    assert_eq!(
        r_long
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("large")
    );
    assert_eq!(
        r_long
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("qwen-large")
    );
    let r_long_body: Value = r_long.json().await.expect("r_long json");
    assert_eq!(r_long_body["model"], "qwen-large");
    assert!(r_long_body["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // Legacy /v1/completions short vs long prompt routing
    let c_short = client
        .post(&cmpl_url)
        .json(&json!({"model": "auto", "prompt": "short"}))
        .send()
        .await
        .expect("short cmpl");
    assert_eq!(c_short.status(), StatusCode::OK);
    let c_short_id = c_short
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("c_short trace id")
        .to_string();
    assert_eq!(
        c_short
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("qwen-small")
    );
    let c_short_body: Value = c_short.json().await.expect("c_short json");
    assert_eq!(c_short_body["model"], "qwen-small");
    assert!(c_short_body["choices"][0]["text"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    let c_long = client
        .post(&cmpl_url)
        .json(&json!({"model": "auto", "prompt": "y".repeat(61)}))
        .send()
        .await
        .expect("long cmpl");
    assert_eq!(c_long.status(), StatusCode::OK);
    let c_long_id = c_long
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("c_long trace id")
        .to_string();
    assert_eq!(
        c_long
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("qwen-large")
    );
    let c_long_body: Value = c_long.json().await.expect("c_long json");
    assert_eq!(c_long_body["model"], "qwen-large");
    assert!(c_long_body["choices"][0]["text"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // Unknown model name passes through to first configured backend ("small").
    let unknown = client
        .post(&chat_url)
        .json(&json!({
            "model": "custom-ollama:7b",
            "messages": [{"role": "user", "content": "pass through"}]
        }))
        .send()
        .await
        .expect("unknown");
    assert_eq!(unknown.status(), StatusCode::OK);
    let unknown_id = unknown
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("unknown trace id")
        .to_string();
    assert_eq!(
        unknown
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("small")
    );
    assert_eq!(
        unknown
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("custom-ollama:7b")
    );
    let unknown_body: Value = unknown.json().await.expect("unknown json");
    assert_eq!(unknown_body["model"], "custom-ollama:7b");
    assert!(unknown_body["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    for (tid, expected_backend, expected_model) in [
        (&r_short_id, "small", "qwen-small"),
        (&r_long_id, "large", "qwen-large"),
        (&c_short_id, "small", "qwen-small"),
        (&c_long_id, "large", "qwen-large"),
        (&unknown_id, "small", "custom-ollama:7b"),
    ] {
        let row = state
            .storage()
            .get_trace(tid)
            .await
            .expect("db lookup")
            .expect("trace row persisted");
        assert_eq!(row.backend, expected_backend);
        assert_eq!(row.model, expected_model);
        assert_eq!(row.status_code, 200);
    }

    proxy.shutdown().await.expect("proxy shutdown");
    small.shutdown().await.expect("small shutdown");
    large.shutdown().await.expect("large shutdown");
}

#[tokio::test]
async fn pre_byte_4xx_does_not_fail_over_and_mid_stream_abort_never_splices() {
    let fallback_hits = Arc::new(AtomicUsize::new(0));
    let fb_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind fb");
    let fb_addr = fb_listener.local_addr().expect("fb addr");
    let fb_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(move |State(hits): State<Arc<AtomicUsize>>| async move {
                hits.fetch_add(1, Ordering::SeqCst);
                Json(json!({
                    "id": "fb-should-not-hit",
                    "object": "chat.completion",
                    "model": "fb",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "WRONG"}}]
                }))
            }),
        )
        .with_state(Arc::clone(&fallback_hits));
    let (fb_tx, fb_rx) = oneshot::channel::<()>();
    let fb_handle = tokio::spawn(async move {
        let _ = axum::serve(fb_listener, fb_app)
            .with_graceful_shutdown(async move {
                let _ = fb_rx.await;
            })
            .await;
    });

    // Part A: Primary returning 400 must NOT retry on fallback.
    let err400_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind 400");
    let err400_addr = err400_listener.local_addr().expect("400 addr");
    let err400_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(|| async {
                Response::builder()
                    .status(StatusCode::BAD_REQUEST)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"error":{"message":"invalid param"}}"#))
                    .expect("400 response")
            }),
        );
    let (e_tx, e_rx) = oneshot::channel::<()>();
    let e_handle = tokio::spawn(async move {
        let _ = axum::serve(err400_listener, err400_app)
            .with_graceful_shutdown(async move {
                let _ = e_rx.await;
            })
            .await;
    });

    let cfg_400 = base_config(
        vec![
            BackendConfig {
                name: "primary".to_string(),
                base_url: format!("http://{err400_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: format!("http://{fb_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "primary".to_string(),
                model: "m1".to_string(),
            }),
            fallback: vec![RouteTarget {
                backend: "fallback".to_string(),
                model: "fb".to_string(),
            }],
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    );

    let (proxy_400, _) = spawn_proxy_server_with_state(cfg_400)
        .await
        .expect("proxy 400");
    let r400 = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy_400.base_url()))
        .json(&json!({"model": "fast", "messages": [{"role": "user", "content": "bad"}]}))
        .send()
        .await
        .expect("400 req");
    assert_eq!(r400.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        r400.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("primary")
    );
    assert_eq!(fallback_hits.load(Ordering::SeqCst), 0);
    proxy_400.shutdown().await.expect("proxy 400 shutdown");
    let _ = e_tx.send(());
    let _ = e_handle.await;

    // Part B: Primary sends 1 SSE chunk then drops socket -> must NEVER splice fallback!
    let drop_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind drop");
    let drop_addr = drop_listener.local_addr().expect("drop addr");
    let drop_task = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = drop_listener.accept().await else {
                return;
            };
            let mut buf = [0u8; 4096];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            let head = String::from_utf8_lossy(&buf[..n]);
            if head.starts_with("GET /health ") {
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}",
                    )
                    .await;
                continue;
            }
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n";
            let _ = socket.write_all(headers.as_bytes()).await;
            let chunk = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"half\"}}]}\n\n";
            let frame = format!("{:x}\r\n{chunk}\r\n", chunk.len());
            let _ = socket.write_all(frame.as_bytes()).await;
            let _ = socket.flush().await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            drop(socket);
            break;
        }
    });

    let cfg_drop = base_config(
        vec![
            BackendConfig {
                name: "primary".to_string(),
                base_url: format!("http://{drop_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: format!("http://{fb_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "primary".to_string(),
                model: "m1".to_string(),
            }),
            fallback: vec![RouteTarget {
                backend: "fallback".to_string(),
                model: "fb".to_string(),
            }],
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    );

    let (proxy_drop, _) = spawn_proxy_server_with_state(cfg_drop)
        .await
        .expect("proxy drop");
    let mut sse_resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy_drop.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "drop mid-stream"}]
        }))
        .send()
        .await
        .expect("headers arrive");
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut saw_err = false;
    while let Some(res) = sse_resp.chunk().await.transpose() {
        if res.is_err() {
            saw_err = true;
            break;
        }
    }
    assert!(saw_err, "client must receive error on mid-stream drop");
    assert_eq!(
        fallback_hits.load(Ordering::SeqCst),
        0,
        "must never splice fallback after streaming bytes started"
    );

    proxy_drop.shutdown().await.expect("proxy drop shutdown");
    let _ = drop_task.await;
    let _ = fb_tx.send(());
    let _ = fb_handle.await;
}

#[tokio::test]
async fn background_health_prober_marks_killed_primary_and_routes_directly_to_fallback() {
    let primary_hits = Arc::new(AtomicUsize::new(0));
    let p_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind p");
    let p_addr = p_listener.local_addr().expect("p addr");
    let p_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(move |State(hits): State<Arc<AtomicUsize>>| async move {
                hits.fetch_add(1, Ordering::SeqCst);
                Json(json!({
                    "id": "p1",
                    "object": "chat.completion",
                    "model": "p-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from primary"}}]
                }))
            }),
        )
        .with_state(Arc::clone(&primary_hits));
    let (p_tx, p_rx) = oneshot::channel::<()>();
    let p_handle = tokio::spawn(async move {
        let _ = axum::serve(p_listener, p_app)
            .with_graceful_shutdown(async move {
                let _ = p_rx.await;
            })
            .await;
    });

    let fallback = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "fb-direct".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("fallback starts");

    let cfg = base_config(
        vec![
            BackendConfig {
                name: "primary".to_string(),
                base_url: format!("http://{p_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: fallback.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "primary".to_string(),
                model: "p-model".to_string(),
            }),
            fallback: vec![RouteTarget {
                backend: "fallback".to_string(),
                model: "fb-direct".to_string(),
            }],
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    );

    let (proxy, state) = spawn_proxy_server_with_options(cfg, Duration::from_millis(60))
        .await
        .expect("proxy starts");

    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if state.router().backend_status("primary") == HealthStatus::Healthy
                && state.router().backend_status("fallback") == HealthStatus::Healthy
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("both backends healthy initially");

    // Shut down primary and wait for background prober to mark it unhealthy.
    let _ = p_tx.send(());
    let _ = p_handle.await;

    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if state.router().backend_status("primary") == HealthStatus::Unhealthy {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("prober marks primary unhealthy");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "Direct to fallback"}]
        }))
        .send()
        .await
        .expect("direct fallback request");
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("fallback")
    );
    assert_eq!(primary_hits.load(Ordering::SeqCst), 0);

    proxy.shutdown().await.expect("proxy shutdown");
    fallback.shutdown().await.expect("fallback shutdown");
}

#[tokio::test]
async fn pre_byte_timeout_failover_gives_fallback_full_timeout_budget() {
    let p_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind p");
    let p_addr = p_listener.local_addr().expect("p addr");
    let p_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(|| async {
                tokio::time::sleep(Duration::from_millis(400)).await;
                Json(json!({
                    "id": "p-late",
                    "object": "chat.completion",
                    "model": "p-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "too late"}}]
                }))
            }),
        );
    let (p_tx, p_rx) = oneshot::channel::<()>();
    let p_handle = tokio::spawn(async move {
        let _ = axum::serve(p_listener, p_app)
            .with_graceful_shutdown(async move {
                let _ = p_rx.await;
            })
            .await;
    });

    // Fallback sends headers immediately and delays body by 120ms.
    // Primary consumes ~200ms before timing out; fallback has timeout_ms=250 so only a
    // per-candidate attempt budget allows its 120ms body to complete cleanly.
    let fb_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind fb");
    let fb_addr = fb_listener.local_addr().expect("fb addr");
    let fb_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(|| async {
                let payload = json!({
                    "id": "fb-ok",
                    "object": "chat.completion",
                    "model": "fb-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from fallback"}}]
                })
                .to_string();
                let stream = futures_util::stream::once(async move {
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from(payload))
                });
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from_stream(stream))
                    .expect("delayed json response")
            }),
        );
    let (fb_tx, fb_rx) = oneshot::channel::<()>();
    let fb_handle = tokio::spawn(async move {
        let _ = axum::serve(fb_listener, fb_app)
            .with_graceful_shutdown(async move {
                let _ = fb_rx.await;
            })
            .await;
    });

    let dir = tempfile::tempdir().expect("tempdir");
    let mut cfg = base_config(
        vec![
            BackendConfig {
                name: "primary".to_string(),
                base_url: format!("http://{p_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 200,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: format!("http://{fb_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 250,
            },
        ],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "primary".to_string(),
                model: "p-model".to_string(),
            }),
            fallback: vec![RouteTarget {
                backend: "fallback".to_string(),
                model: "fb-model".to_string(),
            }],
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    );
    cfg.cache.db_path = dir.path().join("timeout_budget.db");

    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "Timeout budget failover"}]
        }))
        .send()
        .await
        .expect("request");
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("fallback")
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("fb-model")
    );
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let body: Value = resp.json().await.expect("valid json");
    assert_eq!(body["model"], "fb-model");
    assert_eq!(body["choices"][0]["message"]["content"], "from fallback");

    let stored = state
        .storage()
        .get_trace(&trace_id)
        .await
        .expect("db lookup")
        .expect("trace persisted");
    assert_eq!(stored.backend, "fallback");
    assert_eq!(stored.model, "fb-model");
    assert_eq!(stored.status_code, 200);

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = p_tx.send(());
    let _ = p_handle.await;
    let _ = fb_tx.send(());
    let _ = fb_handle.await;
}

#[tokio::test]
async fn recovered_primary_is_not_shadowed_by_earlier_fallback_cache_entry() {
    use std::sync::atomic::AtomicBool;

    let primary_up = Arc::new(AtomicBool::new(false));
    let p_flag_health = Arc::clone(&primary_up);
    let p_flag_chat = Arc::clone(&primary_up);

    let p_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind p");
    let p_addr = p_listener.local_addr().expect("p addr");
    let p_app = Router::new()
        .route(
            "/health",
            get(move || {
                let flag = Arc::clone(&p_flag_health);
                async move {
                    if flag.load(Ordering::SeqCst) {
                        (StatusCode::OK, Json(json!({"status": "ok"})))
                    } else {
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({"status": "down"})),
                        )
                    }
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move || {
                let flag = Arc::clone(&p_flag_chat);
                async move {
                    if flag.load(Ordering::SeqCst) {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "p-ok",
                                "object": "chat.completion",
                                "model": "p-model",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "from primary"}}]
                            })),
                        )
                    } else {
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({"error": {"message": "down"}})),
                        )
                    }
                }
            }),
        );
    let (p_tx, p_rx) = oneshot::channel::<()>();
    let p_handle = tokio::spawn(async move {
        let _ = axum::serve(p_listener, p_app)
            .with_graceful_shutdown(async move {
                let _ = p_rx.await;
            })
            .await;
    });

    let fallback = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "fb-model".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("fallback starts");

    let dir = tempfile::tempdir().expect("tempdir");
    let mut cfg = base_config(
        vec![
            BackendConfig {
                name: "primary".to_string(),
                base_url: format!("http://{p_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: fallback.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "primary".to_string(),
                model: "p-model".to_string(),
            }),
            fallback: vec![RouteTarget {
                backend: "fallback".to_string(),
                model: "fb-model".to_string(),
            }],
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    );
    cfg.cache.db_path = dir.path().join("recovery_cache.db");

    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");
    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());
    let req_body = json!({
        "model": "fast",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Cache shadowing check"}]
    });

    // 1. Primary down -> fails over to fallback (MISS), caches under fallback.
    let r1 = client.post(&url).json(&req_body).send().await.expect("r1");
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(
        r1.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("fallback")
    );
    assert_eq!(
        r1.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let _ = r1.bytes().await.expect("r1 body");

    // 2. Primary recovers and passes health probe -> must NOT be shadowed by fallback's cache.
    primary_up.store(true, Ordering::SeqCst);
    state.router().probe_all().await;

    let r2 = client.post(&url).json(&req_body).send().await.expect("r2");
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(
        r2.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("primary")
    );
    assert_eq!(
        r2.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let body2: Value = r2.json().await.expect("r2 json");
    assert_eq!(body2["choices"][0]["message"]["content"], "from primary");

    // 3. Repeat hits primary cache.
    let r3 = client.post(&url).json(&req_body).send().await.expect("r3");
    assert_eq!(r3.status(), StatusCode::OK);
    assert_eq!(
        r3.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("primary")
    );
    assert_eq!(
        r3.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    let body3: Value = r3.json().await.expect("r3 json");
    assert_eq!(body3, body2);

    proxy.shutdown().await.expect("proxy shutdown");
    fallback.shutdown().await.expect("fallback shutdown");
    let _ = p_tx.send(());
    let _ = p_handle.await;
}

#[tokio::test]
async fn non_streaming_mid_body_failure_records_failed_trace_and_marks_unhealthy() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind tcp");
    let addr = listener.local_addr().expect("addr");
    let tcp_task = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut buf = [0u8; 4096];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            let head = String::from_utf8_lossy(&buf[..n]);
            if head.starts_with("GET /health ") {
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}",
                    )
                    .await;
                continue;
            }
            let _ = socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 200\r\n\r\n{\"partial\":",
                )
                .await;
            let _ = socket.flush().await;
            drop(socket);
            break;
        }
    });

    let dir = tempfile::tempdir().expect("tempdir");
    let mut cfg = base_config(
        vec![BackendConfig {
            name: "primary".to_string(),
            base_url: format!("http://{addr}"),
            health_path: "/health".to_string(),
            timeout_ms: 5000,
        }],
        Vec::new(),
    );
    cfg.cache.db_path = dir.path().join("mid_body.db");

    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "broken-model",
            "messages": [{"role": "user", "content": "Trigger mid-body drop"}]
        }))
        .send()
        .await
        .expect("error response");
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("x-llmtap-trace-id header")
        .to_string();
    assert_eq!(
        resp.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("primary")
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("broken-model")
    );

    assert_eq!(
        state.router().backend_status("primary"),
        HealthStatus::Unhealthy
    );
    let stored = state
        .storage()
        .get_trace(&trace_id)
        .await
        .expect("db lookup")
        .expect("failed trace persisted");
    assert_eq!(stored.status_code, 502);
    assert!(stored.error_msg.is_some());

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = tcp_task.await;
}

#[tokio::test]
async fn models_endpoint_probes_concurrently_and_supports_ollama_api_tags_fallback() {
    use std::time::Instant;

    let openai_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind openai");
    let openai_addr = openai_listener.local_addr().expect("openai addr");
    let openai_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/models",
            get(|| async {
                tokio::time::sleep(Duration::from_millis(250)).await;
                Json(json!({
                    "object": "list",
                    "data": [{
                        "id": "model-openai",
                        "object": "model",
                        "created": 1,
                        "owned_by": "openai"
                    }]
                }))
            }),
        );
    let (o_tx, o_rx) = oneshot::channel::<()>();
    let o_handle = tokio::spawn(async move {
        let _ = axum::serve(openai_listener, openai_app)
            .with_graceful_shutdown(async move {
                let _ = o_rx.await;
            })
            .await;
    });

    let ollama_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ollama");
    let ollama_addr = ollama_listener.local_addr().expect("ollama addr");
    let ollama_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/v1/models", get(|| async { StatusCode::NOT_FOUND }))
        .route(
            "/api/tags",
            get(|| async {
                tokio::time::sleep(Duration::from_millis(250)).await;
                Json(json!({
                    "models": [
                        {"name": "ollama-qwen:7b"},
                        {"name": "model-openai"}
                    ]
                }))
            }),
        );
    let (ol_tx, ol_rx) = oneshot::channel::<()>();
    let ol_handle = tokio::spawn(async move {
        let _ = axum::serve(ollama_listener, ollama_app)
            .with_graceful_shutdown(async move {
                let _ = ol_rx.await;
            })
            .await;
    });

    let cfg = base_config(
        vec![
            BackendConfig {
                name: "openai".to_string(),
                base_url: format!("http://{openai_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "ollama".to_string(),
                base_url: format!("http://{ollama_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "openai".to_string(),
                model: "model-openai".to_string(),
            }),
            fallback: Vec::new(),
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    );

    let (proxy, _state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");

    let start = Instant::now();
    let resp = reqwest::Client::new()
        .get(format!("{}/v1/models", proxy.base_url()))
        .send()
        .await
        .expect("models response");
    let elapsed = start.elapsed();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.expect("models json");

    let items = body["data"].as_array().expect("models data array");
    let ids: Vec<&str> = items.iter().filter_map(|m| m["id"].as_str()).collect();
    assert_eq!(
        ids,
        vec!["fast", "model-openai", "ollama-qwen:7b"],
        "expected deterministic deduplicated order: alias, openai, ollama"
    );
    let ollama_entry = items
        .iter()
        .find(|m| m["id"] == "ollama-qwen:7b")
        .expect("ollama model entry");
    assert_eq!(ollama_entry["object"], "model");
    assert_eq!(ollama_entry["owned_by"], "ollama");
    assert!(ollama_entry["created"].is_u64());
    assert!(
        elapsed < Duration::from_millis(420),
        "expected concurrent probing (<420ms for two 250ms backends), got {elapsed:?}"
    );

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = o_tx.send(());
    let _ = o_handle.await;
    let _ = ol_tx.send(());
    let _ = ol_handle.await;
}

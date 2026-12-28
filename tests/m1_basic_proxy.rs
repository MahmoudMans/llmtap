use assert_cmd::Command;
use llmtap::config::{
    BackendConfig, CacheConfig, CacheMode, Config, RouteConfig, RouteTarget, ServerConfig,
};
use llmtap::{
    spawn_mock_server, spawn_proxy_server, spawn_proxy_server_with_state, LlmtapError,
    MockServerConfig, Storage,
};
use predicates::prelude::*;
use serde_json::{json, Value};

fn build_test_config(mock_base_url: String, cache_mode: CacheMode) -> Config {
    Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            allow_lan: false,
        },
        cache: CacheConfig {
            mode: cache_mode,
            db_path: std::path::PathBuf::from(":memory:"),
            ..CacheConfig::default()
        },
        backends: vec![BackendConfig {
            name: "mock".to_string(),
            base_url: mock_base_url,
            health_path: "/health".to_string(),
            timeout_ms: 10_000,
        }],
        routes: vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "mock".to_string(),
                model: "mock-fast".to_string(),
            }),
            fallback: Vec::new(),
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    }
}

#[tokio::test]
async fn proxy_forwards_openai_endpoints_with_custom_headers() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fast".to_string(),
        ttft_ms: 25,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) =
        spawn_proxy_server_with_state(build_test_config(mock.base_url(), CacheMode::Deterministic))
            .await
            .expect("proxy starts");

    let client = reqwest::Client::new();

    // 1. POST /v1/chat/completions via route alias "fast"
    let chat_resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "Hello via proxy"}]
        }))
        .send()
        .await
        .expect("chat request");
    assert_eq!(chat_resp.status(), 200);

    let chat_trace_id = chat_resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id header")
        .to_string();
    assert!(!chat_trace_id.is_empty());
    assert_eq!(
        chat_resp
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("mock")
    );
    assert_eq!(
        chat_resp
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("mock-fast")
    );
    assert_eq!(
        chat_resp
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let ttft_ms: u64 = chat_resp
        .headers()
        .get("x-llmtap-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .expect("ttft header")
        .parse()
        .expect("numeric ttft");
    assert!(ttft_ms >= 20, "expected ttft_ms >= 20, got {ttft_ms}");

    let chat_json: Value = chat_resp.json().await.expect("valid chat json");
    assert_eq!(chat_json["model"], "mock-fast");
    assert!(chat_json["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // 2. POST /v1/completions
    let cmpl_resp = client
        .post(format!("{}/v1/completions", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "prompt": "Write a one-line Rust sum of a Vec<i32>."
        }))
        .send()
        .await
        .expect("completions request");
    assert_eq!(cmpl_resp.status(), 200);
    let cmpl_trace_id = cmpl_resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("completions trace id")
        .to_string();
    assert_eq!(
        cmpl_resp
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("mock")
    );
    assert_eq!(
        cmpl_resp
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("mock-fast")
    );
    assert_eq!(
        cmpl_resp
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let cmpl_ttft_ms: u64 = cmpl_resp
        .headers()
        .get("x-llmtap-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .expect("completions ttft header")
        .parse()
        .expect("numeric completions ttft");
    assert!(cmpl_ttft_ms >= 20);
    let cmpl_json: Value = cmpl_resp.json().await.expect("valid completions json");
    assert_eq!(cmpl_json["object"], "text_completion");
    assert!(cmpl_json["choices"][0]["text"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // 3. POST /v1/embeddings
    let emb_resp = client
        .post(format!("{}/v1/embeddings", proxy.base_url()))
        .json(&json!({
            "model": "fast",
            "input": "hello embeddings"
        }))
        .send()
        .await
        .expect("embeddings request");
    assert_eq!(emb_resp.status(), 200);
    let emb_trace_id = emb_resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("embeddings trace id")
        .to_string();
    assert_eq!(
        emb_resp
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("mock")
    );
    assert_eq!(
        emb_resp
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("mock-fast")
    );
    assert_eq!(
        emb_resp
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let _emb_ttft_ms: u64 = emb_resp
        .headers()
        .get("x-llmtap-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .expect("embeddings ttft header")
        .parse()
        .expect("numeric embeddings ttft");
    let emb_json: Value = emb_resp.json().await.expect("valid embeddings json");
    assert!(emb_json["data"][0]["embedding"]
        .as_array()
        .is_some_and(|arr| !arr.is_empty()));

    // Verify all 3 traces persisted to SQLite with accurate fields.
    let chat_stored = state
        .storage()
        .get_trace(&chat_trace_id)
        .await
        .expect("chat trace query")
        .expect("chat trace stored");
    assert_eq!(chat_stored.endpoint, "/v1/chat/completions");
    assert_eq!(chat_stored.status_code, 200);
    assert!(chat_stored.prompt_tokens > 0);
    assert!(!chat_stored.assembled_text.is_empty());
    assert!(chat_stored.response_json.is_some());

    let cmpl_stored = state
        .storage()
        .get_trace(&cmpl_trace_id)
        .await
        .expect("cmpl trace query")
        .expect("cmpl trace stored");
    assert_eq!(cmpl_stored.endpoint, "/v1/completions");
    assert_eq!(cmpl_stored.status_code, 200);
    assert!(cmpl_stored.prompt_tokens > 0);
    assert!(!cmpl_stored.assembled_text.is_empty());
    assert!(cmpl_stored.response_json.is_some());

    let emb_stored = state
        .storage()
        .get_trace(&emb_trace_id)
        .await
        .expect("emb trace query")
        .expect("emb trace stored");
    assert_eq!(emb_stored.endpoint, "/v1/embeddings");
    assert_eq!(emb_stored.status_code, 200);
    assert!(emb_stored.prompt_tokens > 0);
    assert_eq!(emb_stored.completion_tokens, 0);
    assert!(!emb_stored.usage_estimated);

    // 4. GET /v1/models aggregates aliases and backend models
    let models_json: Value = client
        .get(format!("{}/v1/models", proxy.base_url()))
        .send()
        .await
        .expect("models request")
        .json()
        .await
        .expect("valid models json");
    let model_ids: Vec<&str> = models_json["data"]
        .as_array()
        .expect("models array")
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(model_ids.contains(&"fast"));
    assert!(model_ids.contains(&"mock-fast"));

    // 5. GET /healthz reports proxy uptime, cache stats, and healthy backend
    let health_json: Value = client
        .get(format!("{}/healthz", proxy.base_url()))
        .send()
        .await
        .expect("healthz request")
        .json()
        .await
        .expect("valid healthz json");
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["cache"]["mode"], "deterministic");
    assert_eq!(health_json["backends"][0]["name"], "mock");
    assert_eq!(health_json["backends"][0]["healthy"], true);
    assert!(health_json["backends"][0]["latency_ms"].is_u64());

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn proxy_sets_cache_bypass_header_when_cache_mode_off() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fast".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let (proxy, state) =
        spawn_proxy_server_with_state(build_test_config(mock.base_url(), CacheMode::Off))
            .await
            .expect("proxy starts");

    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "mock-fast",
            "messages": [{"role": "user", "content": "Bypass test"}]
        }))
        .send()
        .await
        .expect("chat request");
    assert_eq!(resp.status(), 200);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id header")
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
        Some("mock-fast")
    );
    assert_eq!(
        resp.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("BYPASS")
    );
    assert!(resp
        .headers()
        .get("x-llmtap-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.parse::<u64>().is_ok()));

    let body: Value = resp.json().await.expect("valid json body");
    assert_eq!(body["model"], "mock-fast");
    assert!(body["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    assert_eq!(
        state.storage().cache_stats().await.expect("stats").entries,
        0
    );
    let stored = state
        .storage()
        .get_trace(&trace_id)
        .await
        .expect("get trace")
        .expect("bypass trace stored");
    assert!(!stored.cache_hit);
    assert!(!stored.assembled_text.is_empty());

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn spawn_proxy_refuses_non_loopback_bind_without_allow_lan() {
    let config = Config {
        server: ServerConfig {
            bind: "0.0.0.0:0".to_string(),
            allow_lan: false,
        },
        ..Config::default()
    };
    let result = spawn_proxy_server(config).await;
    assert!(matches!(result, Err(LlmtapError::UnsafeBindAddress { .. })));
}

#[test]
fn cli_help_lists_all_subcommands_and_rejects_non_loopback() {
    let bin = env!("CARGO_BIN_EXE_llmtap");

    Command::new(bin)
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("serve"))
        .stdout(predicate::str::contains("mock-server"))
        .stdout(predicate::str::contains("bench"))
        .stdout(predicate::str::contains("traces"))
        .stdout(predicate::str::contains("replay"))
        .stdout(predicate::str::contains("cache"));

    Command::new(bin)
        .args(["serve", "--headless", "--bind", "0.0.0.0:0"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--allow-lan"));
}

#[tokio::test]
async fn cli_serve_headless_emits_structured_jsonl_to_stdout() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command as StdCommand, Stdio};
    use std::time::{Duration, Instant};

    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-jsonl".to_string(),
        ttft_ms: 5,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let proxy_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("reserve proxy port");
    let proxy_port = proxy_listener.local_addr().expect("addr").port();
    drop(proxy_listener);

    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("headless.db");
    let cfg_path = tmp.path().join("llmtap.toml");
    let cfg_toml = format!(
        r#"[server]
bind = "127.0.0.1:{proxy_port}"

[cache]
mode = "deterministic"
db_path = "{}"

[[backends]]
name = "mock"
base_url = "{}"
health_path = "/health"
timeout_ms = 5000
"#,
        db_path.display(),
        mock.base_url()
    );
    std::fs::write(&cfg_path, cfg_toml).expect("write config");

    let bin = env!("CARGO_BIN_EXE_llmtap");
    let mut child = StdCommand::new(bin)
        .args([
            "serve",
            "--headless",
            "--config",
            cfg_path.to_str().expect("utf8 path"),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llmtap serve --headless");

    let stdout = child.stdout.take().expect("piped stdout");
    let (line_tx, mut line_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let reader_thread = std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(std::result::Result::ok) {
            if line_tx.send(line).is_err() {
                break;
            }
        }
    });

    let client = reqwest::Client::new();
    let health_url = format!("http://127.0.0.1:{proxy_port}/healthz");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Ok(resp) = client.get(&health_url).send().await {
            if resp.status() == 200 {
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "headless proxy did not become ready"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let chat_resp = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-jsonl",
            "messages": [{"role": "user", "content": "jsonl test"}]
        }))
        .send()
        .await
        .expect("chat succeeds");
    assert_eq!(chat_resp.status(), 200);
    let chat_trace_id = chat_resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id header")
        .to_string();
    assert_eq!(
        chat_resp
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("mock")
    );
    assert_eq!(
        chat_resp
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("mock-jsonl")
    );
    assert_eq!(
        chat_resp
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let chat_body: Value = chat_resp.json().await.expect("valid json body");
    assert_eq!(chat_body["model"], "mock-jsonl");
    assert!(chat_body["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    let mut saw_listening = false;
    let mut saw_trace = false;
    let collect_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while !(saw_listening && saw_trace) {
        let remaining = collect_deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(!remaining.is_zero(), "timed out waiting for headless JSONL events (listening={saw_listening}, trace={saw_trace})");
        if let Ok(Some(line)) = tokio::time::timeout(remaining, line_rx.recv()).await {
            let parsed: Value = serde_json::from_str(&line).unwrap_or_else(|err| {
                panic!("stdout line is not valid JSONL: {err} | line={line}")
            });
            assert!(parsed.get("ts").and_then(Value::as_str).is_some());
            assert!(parsed.get("level").and_then(Value::as_str).is_some());
            match parsed.get("message").and_then(Value::as_str) {
                Some("llmtap proxy listening") => {
                    assert_eq!(parsed["headless"], Value::Bool(true));
                    saw_listening = true;
                }
                Some("trace completed") => {
                    assert_eq!(parsed["model"], Value::String("mock-jsonl".to_string()));
                    assert_eq!(parsed["backend"], Value::String("mock".to_string()));
                    assert_eq!(parsed["status"], Value::from(200));
                    saw_trace = true;
                }
                _ => {}
            }
        }
    }

    let _ = child.kill();
    let _ = child.wait();
    let _ = reader_thread.join();

    let storage = Storage::open(&db_path).await.expect("open headless db");
    assert_eq!(
        storage
            .journal_mode()
            .await
            .expect("journal_mode")
            .to_lowercase(),
        "wal"
    );
    let stored = storage
        .get_trace(&chat_trace_id)
        .await
        .expect("get trace")
        .expect("headless trace persisted");
    assert_eq!(stored.model, "mock-jsonl");
    assert_eq!(stored.backend, "mock");
    assert_eq!(stored.status_code, 200);

    mock.shutdown().await.expect("mock shutdown");
}

#[test]
fn cli_serve_non_tty_exits_cleanly_without_stdout_pollution_and_releases_port() {
    use std::process::{Command as StdCommand, Stdio};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("reserve free port");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);

    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("non_tty.db");

    let bin = env!("CARGO_BIN_EXE_llmtap");
    let output = StdCommand::new(bin)
        .args([
            "serve",
            "--bind",
            &format!("127.0.0.1:{port}"),
            "--db-path",
            db_path.to_str().expect("utf8 db path"),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run llmtap serve without TTY");

    assert!(
        !output.status.success(),
        "expected non-zero exit when stdin/stdout is not a TTY"
    );
    assert!(
        output.stdout.is_empty(),
        "expected ZERO bytes on stdout (no stray ANSI escape codes), got {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--headless"),
        "expected helpful --headless guidance on stderr, got: {stderr}"
    );

    // Ensure the TCP port is cleanly released immediately after exit.
    let rebind = std::net::TcpListener::bind(format!("127.0.0.1:{port}"));
    assert!(
        rebind.is_ok(),
        "expected TCP port {port} to be released after non-TTY exit: {:?}",
        rebind.err()
    );
}

#[tokio::test]
async fn unknown_routes_return_json_404_error() {
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fast".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock server starts");

    let proxy = spawn_proxy_server(build_test_config(mock.base_url(), CacheMode::Deterministic))
        .await
        .expect("proxy starts");

    let client = reqwest::Client::new();
    let url = format!("{}/v1/unknown", proxy.base_url());

    for resp in [
        client.get(&url).send().await.expect("GET /v1/unknown"),
        client
            .post(&url)
            .json(&json!({"model": "fast"}))
            .send()
            .await
            .expect("POST /v1/unknown"),
    ] {
        assert_eq!(resp.status(), 404);
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            content_type.contains("application/json"),
            "expected application/json content-type, got {content_type:?}"
        );
        let body: Value = resp.json().await.expect("valid json 404 body");
        assert_eq!(body["error"]["code"], "not_found");
        assert_eq!(body["error"]["type"], "llmtap_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("/v1/unknown")),
            "expected error.message to contain /v1/unknown, got {body}"
        );
    }

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

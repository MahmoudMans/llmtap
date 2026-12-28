use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

use assert_cmd::Command;
use llmtap::config::{
    BackendConfig, CacheConfig, CacheMode, Config, RouteConfig, RouteTarget, ServerConfig,
};
use llmtap::{
    spawn_mock_server, spawn_proxy_server_with_state, MockServerConfig, Storage, TraceQuery,
};
use predicates::prelude::*;
use serde_json::{json, Value};

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn build_config(
    backends: Vec<BackendConfig>,
    routes: Vec<RouteConfig>,
    db_path: PathBuf,
) -> Config {
    Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            allow_lan: false,
        },
        cache: CacheConfig {
            mode: CacheMode::Deterministic,
            db_path,
            ..CacheConfig::default()
        },
        backends,
        routes,
    }
}

#[tokio::test]
async fn cli_traces_list_show_and_export_end_to_end() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("cli_traces.db");
    let db_arg = db_path.to_str().expect("utf8 db path").to_string();

    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-cli".to_string(),
        ttft_ms: 15,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: true,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let cfg = build_config(
        vec![BackendConfig {
            name: "mock".to_string(),
            base_url: mock.base_url(),
            health_path: "/health".to_string(),
            timeout_ms: 10_000,
        }],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "mock".to_string(),
                model: "mock-cli".to_string(),
            }),
            fallback: Vec::new(),
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
        db_path.clone(),
    );

    let (proxy, _state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");
    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());

    // 1. Deterministic MISS
    let det_req = json!({
        "model": "fast",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Hello CLI traces"}]
    });
    let r1 = client.post(&url).json(&det_req).send().await.expect("r1");
    assert_eq!(r1.status(), 200);
    assert_eq!(
        r1.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let miss_id = r1
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id 1")
        .to_string();
    let _ = r1.bytes().await.expect("b1");

    // 2. Deterministic HIT
    let r2 = client.post(&url).json(&det_req).send().await.expect("r2");
    assert_eq!(r2.status(), 200);
    assert_eq!(
        r2.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    let hit_id = r2
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id 2")
        .to_string();
    let _ = r2.bytes().await.expect("b2");

    // 3. Streaming tool-call trace
    let r3 = client
        .post(&url)
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "Call get_weather for Tunis."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    }
                }
            }]
        }))
        .send()
        .await
        .expect("r3");
    assert_eq!(r3.status(), 200);
    assert_eq!(
        r3.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let tool_id = r3
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id 3")
        .to_string();
    let _ = r3.bytes().await.expect("b3");

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");

    let bin = env!("CARGO_BIN_EXE_llmtap");

    // `traces list` tabular output
    let list_out = Command::new(bin)
        .args(["traces", "list", "--db-path", &db_arg])
        .output()
        .expect("traces list output");
    assert!(list_out.status.success());
    let list_stdout = String::from_utf8(list_out.stdout).expect("utf8 traces list");
    assert!(list_stdout.contains("ID"));
    assert!(list_stdout.contains(&miss_id));
    assert!(list_stdout.contains(&hit_id));
    assert!(list_stdout.contains(&tool_id));
    assert!(list_stdout.contains("HIT"));
    assert!(list_stdout.contains("MISS"));
    assert!(list_stdout.contains("yes"));
    let list_lines: Vec<&str> = list_stdout.lines().collect();
    assert_eq!(list_lines.len(), 5, "header + separator + 3 traces");
    let endpoint_col = list_lines[0]
        .find("Endpoint")
        .map(|i| list_lines[0][..i].chars().count())
        .expect("Endpoint header");
    for row in &list_lines[2..] {
        let row_endpoint_col = row
            .find("/v1/")
            .map(|i| row[..i].chars().count())
            .expect("row endpoint");
        assert_eq!(row_endpoint_col, endpoint_col, "misaligned row: {row:?}");
    }

    // `traces list --limit 1 --json`
    let limit_out = Command::new(bin)
        .args([
            "traces",
            "list",
            "--limit",
            "1",
            "--json",
            "--db-path",
            &db_arg,
        ])
        .output()
        .expect("limit output");
    assert!(limit_out.status.success());
    let limit_json: Vec<Value> = serde_json::from_slice(&limit_out.stdout).expect("valid json");
    assert_eq!(limit_json.len(), 1);
    assert_eq!(limit_json[0]["id"], tool_id);

    // `traces list --tools-only --model mock-cli --json`
    let tools_out = Command::new(bin)
        .args([
            "traces",
            "list",
            "--tools-only",
            "--model",
            "mock-cli",
            "--json",
            "--db-path",
            &db_arg,
        ])
        .output()
        .expect("tools output");
    assert!(tools_out.status.success());
    let tools_json: Vec<Value> = serde_json::from_slice(&tools_out.stdout).expect("valid json");
    assert_eq!(tools_json.len(), 1);
    assert_eq!(tools_json[0]["id"], tool_id);
    assert_eq!(tools_json[0]["has_tool_calls"], true);

    // `traces show`
    Command::new(bin)
        .args(["traces", "show", &tool_id, "--db-path", &db_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains(&tool_id))
        .stdout(predicate::str::contains("Request JSON"))
        .stdout(predicate::str::contains("Tool Calls"))
        .stdout(predicate::str::contains("get_weather"))
        .stdout(predicate::str::contains("Tunis"));

    Command::new(bin)
        .args(["traces", "show", "nonexistent-id", "--db-path", &db_arg])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not found"));

    // `traces export --format curl|json|md`
    Command::new(bin)
        .args([
            "traces",
            "export",
            &tool_id,
            "--format",
            "curl",
            "--db-path",
            &db_arg,
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("curl -sS -N"))
        .stdout(predicate::str::contains("Content-Type: application/json"))
        .stdout(predicate::str::contains("get_weather"));

    let export_json_out = Command::new(bin)
        .args([
            "traces",
            "export",
            &tool_id,
            "--format",
            "json",
            "--db-path",
            &db_arg,
        ])
        .output()
        .expect("export json");
    assert!(export_json_out.status.success());
    let exported: Value = serde_json::from_slice(&export_json_out.stdout).expect("valid json");
    assert_eq!(exported["id"], tool_id);
    assert_eq!(exported["tool_calls"][0]["function"]["name"], "get_weather");

    Command::new(bin)
        .args([
            "traces",
            "export",
            &tool_id,
            "--format",
            "md",
            "--db-path",
            &db_arg,
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("# llmtap Trace"))
        .stdout(predicate::str::contains("## Request"))
        .stdout(predicate::str::contains("## Tool Calls"))
        .stdout(predicate::str::contains("get_weather"));
}

#[tokio::test]
async fn cli_replay_executes_against_alternate_backend_and_persists_trace() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("cli_replay.db");
    let cfg_path = dir.path().join("llmtap.toml");

    let slow = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-slow".to_string(),
        ttft_ms: 80,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("slow mock starts");
    let fast = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fast".to_string(),
        ttft_ms: 10,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("fast mock starts");

    let config_toml = format!(
        r#"[server]
bind = "127.0.0.1:0"

[cache]
mode = "deterministic"
db_path = "{}"

[[backends]]
name = "slow"
base_url = "{}"
health_path = "/health"
timeout_ms = 10000

[[backends]]
name = "fast"
base_url = "{}"
health_path = "/health"
timeout_ms = 10000
"#,
        db_path.display(),
        slow.base_url(),
        fast.base_url()
    );
    std::fs::write(&cfg_path, &config_toml).expect("write config");

    let cfg = Config::from_toml_str(&config_toml).expect("config parses");
    let (proxy, _state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "mock-slow",
            "messages": [{"role": "user", "content": "Replay me fast"}]
        }))
        .send()
        .await
        .expect("initial req");
    let orig_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("orig trace id")
        .to_string();
    let _ = resp.bytes().await.expect("orig body");
    proxy.shutdown().await.expect("proxy shutdown");

    let bin = env!("CARGO_BIN_EXE_llmtap");
    let cfg_arg = cfg_path.to_str().expect("utf8 cfg").to_string();
    let db_arg = db_path.to_str().expect("utf8 db").to_string();
    let orig_clone = orig_id.clone();
    let cfg_clone = cfg_arg.clone();
    let db_clone = db_arg.clone();

    tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .env_remove("RUST_LOG")
            .args([
                "replay",
                &orig_clone,
                "--backend",
                "fast",
                "--model",
                "mock-fast",
                "--config",
                &cfg_arg,
                "--db-path",
                &db_arg,
            ])
            .assert()
            .success()
            .stdout(predicate::str::contains("Replayed Trace:"))
            .stdout(predicate::str::contains("fast / mock-fast"))
            .stdout(predicate::str::contains("Total"))
            .stdout(predicate::str::contains("Mock response from llmtap"))
            .stderr(predicate::str::is_empty());

        // When RUST_LOG=info is explicitly set, logs appear on piped stderr WITHOUT ANSI escapes.
        let verbose_out = Command::new(bin)
            .env("RUST_LOG", "info")
            .args([
                "replay",
                &orig_clone,
                "--backend",
                "fast",
                "--model",
                "mock-fast",
                "--config",
                &cfg_clone,
                "--db-path",
                &db_clone,
            ])
            .output()
            .expect("verbose replay output");
        assert!(verbose_out.status.success());
        let verbose_stderr = String::from_utf8(verbose_out.stderr).expect("utf8 stderr");
        assert!(
            verbose_stderr.contains("trace completed"),
            "expected RUST_LOG=info trace log on stderr, got: {verbose_stderr:?}"
        );
        assert!(
            !verbose_stderr.contains('\x1b'),
            "expected no ANSI escape codes on non-TTY stderr, got: {verbose_stderr:?}"
        );
    })
    .await
    .expect("replay task joins");

    let storage = Storage::open(&db_path).await.expect("open db");
    let traces = storage
        .list_traces(TraceQuery {
            limit: 10,
            model: None,
            tools_only: false,
        })
        .await
        .expect("list traces");
    assert_eq!(traces.len(), 3);
    assert!(traces
        .iter()
        .any(|t| t.id == orig_id && t.backend == "slow" && t.model == "mock-slow"));
    assert!(traces
        .iter()
        .any(|t| t.id != orig_id && t.backend == "fast" && t.model == "mock-fast"));

    slow.shutdown().await.expect("slow shutdown");
    fast.shutdown().await.expect("fast shutdown");
}

#[tokio::test]
async fn cli_cache_stats_clear_help_and_loopback_allow_lan() {
    let bin = env!("CARGO_BIN_EXE_llmtap");

    // 1. `--help` lists all subcommands.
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

    // 2. `cache stats` and `cache clear` against a populated temp DB.
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("cache_cli.db");
    let db_arg = db_path.to_str().expect("utf8 db").to_string();
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-cache".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock starts");
    let (proxy, _state) = spawn_proxy_server_with_state(build_config(
        vec![BackendConfig {
            name: "mock".to_string(),
            base_url: mock.base_url(),
            health_path: "/health".to_string(),
            timeout_ms: 5000,
        }],
        Vec::new(),
        db_path.clone(),
    ))
    .await
    .expect("proxy starts");
    let _ = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "mock-cache",
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "cache me"}]
        }))
        .send()
        .await
        .expect("req")
        .bytes()
        .await
        .expect("body");
    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");

    Command::new(bin)
        .args(["cache", "stats", "--db-path", &db_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains("Cache entries:  1"));
    Command::new(bin)
        .args([
            "cache",
            "clear",
            "--older-than-days",
            "7",
            "--db-path",
            &db_arg,
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Cleared 0 cache entries"));
    Command::new(bin)
        .args(["cache", "clear", "--db-path", &db_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains("Cleared 1 cache entries"));

    // 3. Loopback guard rejects 0.0.0.0:0 without --allow-lan.
    Command::new(bin)
        .args(["serve", "--headless", "--bind", "0.0.0.0:0"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--allow-lan"));

    // 4. With --allow-lan, 0.0.0.0:0 is accepted and starts listening.
    let lan_db = dir.path().join("lan.db");
    let mut child = ChildGuard(
        std::process::Command::new(bin)
            .args([
                "serve",
                "--headless",
                "--bind",
                "0.0.0.0:0",
                "--allow-lan",
                "--db-path",
                lan_db.to_str().expect("utf8 lan db"),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn serve --allow-lan"),
    );

    let stdout = child.0.stdout.take().expect("piped stdout");
    let listening_line = tokio::task::spawn_blocking(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            line.clear();
            if reader.read_line(&mut line).unwrap_or(0) > 0
                && line.contains("llmtap proxy listening")
            {
                return Some(line);
            }
        }
        None
    })
    .await
    .expect("read task joins");

    assert!(
        listening_line.is_some(),
        "expected serve --allow-lan to start listening on 0.0.0.0:0"
    );
}

#[tokio::test]
async fn cli_replay_resolves_configured_route_alias() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("cli_replay_alias.db");
    let cfg_path = dir.path().join("llmtap.toml");

    let slow = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-slow".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("slow mock starts");
    let fast = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fast".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("fast mock starts");

    let config_toml = format!(
        r#"[server]
bind = "127.0.0.1:0"

[cache]
mode = "deterministic"
db_path = "{}"

[[backends]]
name = "slow"
base_url = "{}"
health_path = "/health"
timeout_ms = 10000

[[backends]]
name = "fast"
base_url = "{}"
health_path = "/health"
timeout_ms = 10000

[[routes]]
alias = "fast_alias"
primary = {{ backend = "fast", model = "mock-fast" }}
"#,
        db_path.display(),
        slow.base_url(),
        fast.base_url()
    );
    std::fs::write(&cfg_path, &config_toml).expect("write config");

    let cfg = Config::from_toml_str(&config_toml).expect("config parses");
    let (proxy, _state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "mock-slow",
            "messages": [{"role": "user", "content": "Replay via alias"}]
        }))
        .send()
        .await
        .expect("initial req");
    let orig_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("orig trace id")
        .to_string();
    let _ = resp.bytes().await.expect("orig body");
    proxy.shutdown().await.expect("proxy shutdown");

    let bin = env!("CARGO_BIN_EXE_llmtap");
    let cfg_arg = cfg_path.to_str().expect("utf8 cfg").to_string();
    let db_arg = db_path.to_str().expect("utf8 db").to_string();
    let orig_clone = orig_id.clone();

    tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .env_remove("RUST_LOG")
            .args([
                "replay",
                &orig_clone,
                "--model",
                "fast_alias",
                "--config",
                &cfg_arg,
                "--db-path",
                &db_arg,
            ])
            .assert()
            .success()
            .stdout(predicate::str::contains("fast / mock-fast"));
    })
    .await
    .expect("replay task joins");

    let storage = Storage::open(&db_path).await.expect("open db");
    let traces = storage
        .list_traces(TraceQuery {
            limit: 10,
            model: None,
            tools_only: false,
        })
        .await
        .expect("list traces");
    assert_eq!(traces.len(), 2);
    assert!(traces
        .iter()
        .any(|t| t.id != orig_id && t.backend == "fast" && t.model == "mock-fast"));

    slow.shutdown().await.expect("slow shutdown");
    fast.shutdown().await.expect("fast shutdown");
}

#[tokio::test]
async fn cli_traces_and_cache_respect_custom_config_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("custom.db");
    let cfg_path = dir.path().join("custom.toml");

    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-cfg".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let cfg_toml = format!(
        r#"[server]
bind = "127.0.0.1:9191"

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
    std::fs::write(&cfg_path, &cfg_toml).expect("write custom config");

    let mut proxy_cfg = Config::from_toml_str(&cfg_toml).expect("config parses");
    proxy_cfg.server.bind = "127.0.0.1:0".to_string();
    let (proxy, _state) = spawn_proxy_server_with_state(proxy_cfg)
        .await
        .expect("proxy starts");
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .json(&json!({
            "model": "mock-cfg",
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Custom config CLI check"}]
        }))
        .send()
        .await
        .expect("chat req");
    assert_eq!(resp.status(), 200);
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();
    let _ = resp.bytes().await.expect("body");
    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");

    let bin = env!("CARGO_BIN_EXE_llmtap");
    let cfg_arg = cfg_path.to_str().expect("utf8 cfg").to_string();

    Command::new(bin)
        .args(["traces", "list", "--config", &cfg_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains(&trace_id));

    Command::new(bin)
        .args(["traces", "show", &trace_id, "--config", &cfg_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains(&trace_id))
        .stdout(predicate::str::contains("Custom config CLI check"));

    Command::new(bin)
        .args([
            "traces", "export", &trace_id, "--format", "curl", "--config", &cfg_arg,
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "http://127.0.0.1:9191/v1/chat/completions",
        ));

    Command::new(bin)
        .args(["cache", "stats", "--config", &cfg_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains("Cache entries:  1"));

    Command::new(bin)
        .args(["cache", "clear", "--config", &cfg_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains("Cleared 1 cache entries"));

    Command::new(bin)
        .args(["traces", "list", "--config", "/nonexistent/path.toml"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("failed to read config"));
}

#[tokio::test]
async fn cli_traces_export_curl_rewrites_wildcard_binds_to_loopback() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("wildcard_export.db");
    let cfg_v4 = dir.path().join("v4.toml");
    let cfg_v6 = dir.path().join("v6.toml");

    let storage = Storage::open(&db_path).await.expect("open db");
    storage
        .insert_trace(llmtap::StoredTrace {
            id: "wc-trace-1".to_string(),
            ts: "2026-12-28T01:00:00Z".to_string(),
            backend: "mock".to_string(),
            model: "mock-fast".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            stream: false,
            cache_hit: false,
            status_code: 200,
            ttft_ms: Some(10.0),
            total_ms: 20.0,
            itl_p50_ms: None,
            itl_p95_ms: None,
            prompt_tokens: 4,
            completion_tokens: 8,
            usage_estimated: false,
            tok_per_sec: Some(40.0),
            has_tool_calls: false,
            request_json: r#"{"model":"mock-fast","messages":[{"role":"user","content":"hi"}]}"#
                .to_string(),
            response_json: Some(r#"{"choices":[]}"#.to_string()),
            assembled_text: "hi".to_string(),
            tool_calls_json: None,
            error_msg: None,
        })
        .await
        .expect("insert trace");
    drop(storage);

    let toml_v4 = format!(
        r#"[server]
bind = "0.0.0.0:8080"
allow_lan = true

[cache]
mode = "deterministic"
db_path = "{}"

[[backends]]
name = "mock"
base_url = "http://127.0.0.1:11435"
health_path = "/health"
timeout_ms = 5000
"#,
        db_path.display()
    );
    let toml_v6 = toml_v4.replace("0.0.0.0:8080", "[::]:8080");
    std::fs::write(&cfg_v4, toml_v4).expect("write v4 cfg");
    std::fs::write(&cfg_v6, toml_v6).expect("write v6 cfg");

    let bin = env!("CARGO_BIN_EXE_llmtap");
    Command::new(bin)
        .args([
            "traces",
            "export",
            "wc-trace-1",
            "--format",
            "curl",
            "--config",
            cfg_v4.to_str().expect("v4 utf8"),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "http://127.0.0.1:8080/v1/chat/completions",
        ))
        .stdout(predicate::str::contains("0.0.0.0").not());

    Command::new(bin)
        .args([
            "traces",
            "export",
            "wc-trace-1",
            "--format",
            "curl",
            "--config",
            cfg_v6.to_str().expect("v6 utf8"),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "http://[::1]:8080/v1/chat/completions",
        ))
        .stdout(predicate::str::contains("[::]:8080").not());
}

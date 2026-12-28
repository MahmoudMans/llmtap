use std::path::PathBuf;
use std::time::{Duration, Instant};

use assert_cmd::Command;
use llmtap::config::{
    BackendConfig, CacheConfig, CacheMode, Config, RouteConfig, RouteTarget, ServerConfig,
};
use llmtap::{
    spawn_mock_server, spawn_proxy_server_with_state, MockServerConfig, Storage, StoredTrace,
    TraceQuery,
};
use predicates::prelude::*;
use serde_json::{json, Value};

fn build_cache_test_config(
    mock_base_url: String,
    db_path: PathBuf,
    mode: CacheMode,
    max_entries: usize,
    ttl_secs: u64,
) -> Config {
    Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            allow_lan: false,
        },
        cache: CacheConfig {
            mode,
            db_path,
            max_entries,
            ttl_secs,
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
                model: "mock-cache".to_string(),
            }),
            fallback: Vec::new(),
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
    }
}

#[tokio::test]
async fn deterministic_json_canonicalization_miss_then_fast_hit_and_trace_persistence() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("llmtap.db");

    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-cache".to_string(),
        ttft_ms: 80,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let (proxy, state) = spawn_proxy_server_with_state(build_cache_test_config(
        mock.base_url(),
        db_path,
        CacheMode::Deterministic,
        100,
        3600,
    ))
    .await
    .expect("proxy starts");

    assert_eq!(
        state
            .storage()
            .journal_mode()
            .await
            .expect("journal_mode")
            .to_lowercase(),
        "wal"
    );

    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());

    // First request: key order A with temperature: 0.0 -> MISS
    let raw_a = r#"{"model":"fast","temperature":0.0,"messages":[{"role":"user","content":"Canonical key test"}]}"#;
    let t1_start = Instant::now();
    let resp1 = client
        .post(&url)
        .header("content-type", "application/json")
        .body(raw_a)
        .send()
        .await
        .expect("req 1");
    let status1 = resp1.status();
    let trace_id1 = resp1
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id 1")
        .to_string();
    let cache1 = resp1
        .headers()
        .get("x-llmtap-cache")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let body1 = resp1.bytes().await.expect("body 1");
    let elapsed1 = t1_start.elapsed();
    assert_eq!(status1, 200);
    assert_eq!(cache1.as_deref(), Some("MISS"));
    assert!(
        elapsed1 >= Duration::from_millis(70),
        "expected MISS to hit upstream (>=70ms), got {elapsed1:?}"
    );

    // Second request: reordered keys + integral 0 -> HIT (< 10ms, byte-identical body)
    let raw_b = r#"{"messages":[{"content":"Canonical key test","role":"user"}],"temperature":0,"model":"fast"}"#;
    let t2_start = Instant::now();
    let resp2 = client
        .post(&url)
        .header("content-type", "application/json")
        .body(raw_b)
        .send()
        .await
        .expect("req 2");
    let status2 = resp2.status();
    let trace_id2 = resp2
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id 2")
        .to_string();
    let ttft2: u64 = resp2
        .headers()
        .get("x-llmtap-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .expect("hit ttft header")
        .parse()
        .expect("numeric hit ttft");
    let cache2 = resp2
        .headers()
        .get("x-llmtap-cache")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let body2 = resp2.bytes().await.expect("body 2");
    let elapsed2 = t2_start.elapsed();
    assert_eq!(status2, 200);
    assert_ne!(trace_id1, trace_id2);
    assert_eq!(cache2.as_deref(), Some("HIT"));
    assert!(
        ttft2 < 10,
        "expected non-stream HIT ttft < 10ms, got {ttft2}"
    );
    assert!(
        elapsed2 < Duration::from_millis(10),
        "expected HIT in < 10ms, got {elapsed2:?}"
    );
    assert_eq!(body1, body2);

    // Verify traces persisted to SQLite (1 MISS, 1 HIT) and live /healthz metrics match.
    let traces = state
        .storage()
        .list_traces(TraceQuery {
            limit: 10,
            model: None,
            tools_only: false,
        })
        .await
        .expect("list traces");
    assert_eq!(traces.len(), 2);
    assert_eq!(traces.iter().filter(|t| t.cache_hit).count(), 1);
    assert_eq!(traces.iter().filter(|t| !t.cache_hit).count(), 1);
    let hit_trace = traces
        .iter()
        .find(|t| t.id == trace_id2)
        .expect("hit trace");
    assert!(hit_trace.cache_hit);
    assert!(!hit_trace.assembled_text.is_empty());
    assert!(hit_trace.prompt_tokens > 0);
    assert!(hit_trace.completion_tokens > 0);

    let health: Value = client
        .get(format!("{}/healthz", proxy.base_url()))
        .send()
        .await
        .expect("healthz")
        .json()
        .await
        .expect("health json");
    assert_eq!(health["cache"]["mode"], "deterministic");
    assert_eq!(health["cache"]["entries"], 1);
    assert_eq!(health["cache"]["hits"], 1);
    assert_eq!(health["cache"]["misses"], 1);
    assert_eq!(health["cache"]["total_cached_hits"], 1);

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn deterministic_streaming_sse_hit_replays_identical_bytes_under_10ms() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("stream_cache.db");

    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-cache".to_string(),
        ttft_ms: 80,
        tok_per_sec: 40,
        fail_every: 0,
        emit_tool_call: true,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let (proxy, state) = spawn_proxy_server_with_state(build_cache_test_config(
        mock.base_url(),
        db_path,
        CacheMode::Deterministic,
        100,
        3600,
    ))
    .await
    .expect("proxy starts");

    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());

    let stream_a = r#"{"model":"fast","stream":true,"temperature":0.0,"messages":[{"role":"user","content":"Call get_weather for Tunis."}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string"}}}}}]}"#;
    let t1 = Instant::now();
    let r1 = client
        .post(&url)
        .header("content-type", "application/json")
        .body(stream_a)
        .send()
        .await
        .expect("stream 1");
    assert_eq!(r1.status(), 200);
    let trace_id1 = r1
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("stream trace id 1")
        .to_string();
    assert_eq!(
        r1.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let body1 = r1.bytes().await.expect("stream 1 bytes");
    assert!(t1.elapsed() >= Duration::from_millis(120));

    // Reordered keys with temperature: 0 -> fast byte-identical SSE replay
    let stream_b = r#"{"tools":[{"function":{"parameters":{"properties":{"unit":{"type":"string"},"city":{"type":"string"}},"type":"object"},"name":"get_weather"},"type":"function"}],"messages":[{"content":"Call get_weather for Tunis.","role":"user"}],"temperature":0,"stream":true,"model":"fast"}"#;
    let t2 = Instant::now();
    let r2 = client
        .post(&url)
        .header("content-type", "application/json")
        .body(stream_b)
        .send()
        .await
        .expect("stream 2");
    assert_eq!(r2.status(), 200);
    let trace_id2 = r2
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("stream trace id 2")
        .to_string();
    assert_ne!(trace_id1, trace_id2);
    assert!(
        r2.headers().get("x-llmtap-ttft-ms").is_none(),
        "streaming cache HIT must not emit x-llmtap-ttft-ms header"
    );
    assert_eq!(
        r2.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    assert!(r2
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/event-stream")));
    let body2 = r2.bytes().await.expect("stream 2 bytes");
    let elapsed2 = t2.elapsed();
    assert!(
        elapsed2 < Duration::from_millis(10),
        "expected streaming HIT in < 10ms, got {elapsed2:?}"
    );
    assert_eq!(body1, body2);

    let stream_hit_trace = state
        .storage()
        .get_trace(&trace_id2)
        .await
        .expect("get stream hit")
        .expect("stream hit persisted");
    assert!(stream_hit_trace.cache_hit);
    assert!(stream_hit_trace.has_tool_calls);
    assert!(stream_hit_trace.prompt_tokens > 0);
    assert!(stream_hit_trace.completion_tokens > 0);
    let stored_tcs: Value = serde_json::from_str(
        stream_hit_trace
            .tool_calls_json
            .as_deref()
            .expect("tool_calls_json"),
    )
    .expect("valid tool calls json");
    assert_eq!(stored_tcs[0]["function"]["name"], "get_weather");

    // Same request with stream: false must NOT collide with streaming cache entry.
    let non_stream = client
        .post(&url)
        .json(&json!({
            "model": "fast",
            "stream": false,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Call get_weather for Tunis."}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}}}}]
        }))
        .send()
        .await
        .expect("non-stream");
    assert_eq!(non_stream.status(), 200);
    assert_eq!(
        non_stream
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let _ = non_stream.bytes().await.expect("non-stream body");

    // Explicit `seed` without temperature also caches in deterministic mode.
    let seeded_body = json!({
        "model": "fast",
        "seed": 42,
        "messages": [{"role": "user", "content": "Seeded deterministic check"}]
    });
    let s1 = client
        .post(&url)
        .json(&seeded_body)
        .send()
        .await
        .expect("s1");
    assert_eq!(s1.status(), 200);
    assert_eq!(
        s1.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let s1_body = s1.bytes().await.expect("s1 body");

    let s2 = client
        .post(&url)
        .json(&seeded_body)
        .send()
        .await
        .expect("s2");
    assert_eq!(s2.status(), 200);
    assert_eq!(
        s2.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    let s2_body = s2.bytes().await.expect("s2 body");
    assert_eq!(s1_body, s2_body);

    let stats = state.storage().cache_stats().await.expect("stats");
    assert_eq!(stats.stream_entries, 1);
    assert_eq!(stats.entries, 3);

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn deterministic_mode_bypasses_high_temperature_unless_forced() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("temp_bypass.db");

    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-cache".to_string(),
        ttft_ms: 40,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let (proxy, state) = spawn_proxy_server_with_state(build_cache_test_config(
        mock.base_url(),
        db_path,
        CacheMode::Deterministic,
        100,
        3600,
    ))
    .await
    .expect("proxy starts");

    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());
    let creative = json!({
        "model": "fast",
        "temperature": 0.9,
        "messages": [{"role": "user", "content": "Be creative"}]
    });

    // Both high-temperature calls bypass cache in deterministic mode.
    for _ in 0..2 {
        let resp = client.post(&url).json(&creative).send().await.expect("req");
        assert_eq!(resp.status(), 200);
        assert_eq!(
            resp.headers()
                .get("x-llmtap-cache")
                .and_then(|v| v.to_str().ok()),
            Some("MISS")
        );
        let _ = resp.bytes().await.expect("body");
    }
    assert_eq!(
        state.storage().cache_stats().await.expect("stats").entries,
        0
    );

    // X-LLMTap-Cache-Force: 1 forces caching for high-temperature requests.
    let f1 = client
        .post(&url)
        .header("x-llmtap-cache-force", "1")
        .json(&creative)
        .send()
        .await
        .expect("f1");
    assert_eq!(f1.status(), 200);
    let f1_trace_id = f1
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("f1 trace id")
        .to_string();
    assert_eq!(
        f1.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let f1_body = f1.bytes().await.expect("f1 body");

    let t_hit = Instant::now();
    let f2 = client
        .post(&url)
        .header("x-llmtap-cache-force", "1")
        .json(&creative)
        .send()
        .await
        .expect("f2");
    assert_eq!(f2.status(), 200);
    let f2_trace_id = f2
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("f2 trace id")
        .to_string();
    assert_ne!(f1_trace_id, f2_trace_id);
    let f2_ttft: u64 = f2
        .headers()
        .get("x-llmtap-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .expect("f2 ttft header")
        .parse()
        .expect("numeric f2 ttft");
    assert!(
        f2_ttft < 10,
        "expected forced HIT ttft < 10ms, got {f2_ttft}"
    );
    assert_eq!(
        f2.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    let f2_body = f2.bytes().await.expect("f2 body");
    assert!(t_hit.elapsed() < Duration::from_millis(10));
    assert_eq!(f1_body, f2_body);

    // X-LLMTap-Cache-Bypass: 1 overrides even forced / cached entries and hits upstream.
    let t_bypass = Instant::now();
    let b = client
        .post(&url)
        .header("x-llmtap-cache-force", "1")
        .header("x-llmtap-cache-bypass", "1")
        .json(&creative)
        .send()
        .await
        .expect("bypass");
    assert_eq!(b.status(), 200);
    assert_eq!(
        b.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("BYPASS")
    );
    let _ = b.bytes().await.expect("bypass body");
    assert!(
        t_bypass.elapsed() >= Duration::from_millis(30),
        "expected bypass to hit upstream (>=30ms), got {:?}",
        t_bypass.elapsed()
    );

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn all_mode_off_mode_and_live_atomic_mode_switching() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("modes.db");

    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-cache".to_string(),
        ttft_ms: 10,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let (proxy, state) = spawn_proxy_server_with_state(build_cache_test_config(
        mock.base_url(),
        db_path,
        CacheMode::All,
        100,
        3600,
    ))
    .await
    .expect("proxy starts");

    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());
    let body = json!({
        "model": "fast",
        "temperature": 0.9,
        "messages": [{"role": "user", "content": "Cache mode matrix"}]
    });

    // Mode=all caches temperature=0.9
    let r1 = client.post(&url).json(&body).send().await.expect("r1");
    assert_eq!(r1.status(), 200);
    let r1_id = r1
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("r1 trace id")
        .to_string();
    assert_eq!(
        r1.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let r1_body = r1.bytes().await.expect("r1 body");

    let r2 = client.post(&url).json(&body).send().await.expect("r2");
    assert_eq!(r2.status(), 200);
    let r2_id = r2
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("r2 trace id")
        .to_string();
    assert_ne!(r1_id, r2_id);
    assert_eq!(
        r2.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    let r2_body = r2.bytes().await.expect("r2 body");
    assert_eq!(r1_body, r2_body);

    // Mode=all honors X-LLMTap-Cache-Bypass: 1
    let bypassed = client
        .post(&url)
        .header("x-llmtap-cache-bypass", "1")
        .json(&body)
        .send()
        .await
        .expect("bypassed");
    assert_eq!(bypassed.status(), 200);
    assert_eq!(
        bypassed
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("BYPASS")
    );
    let _ = bypassed.bytes().await.expect("bypassed body");

    // Live switch to Off via atomic toggle: returns BYPASS and still stores trace.
    assert_eq!(state.cycle_cache_mode(), CacheMode::Off);
    let off_resp = client.post(&url).json(&body).send().await.expect("off");
    assert_eq!(off_resp.status(), 200);
    assert_eq!(
        off_resp
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("BYPASS")
    );
    let _ = off_resp.bytes().await.expect("off body");
    assert_eq!(state.cycle_cache_mode(), CacheMode::Deterministic);
    assert_eq!(
        state
            .storage()
            .list_traces(TraceQuery {
                limit: 10,
                model: None,
                tools_only: false,
            })
            .await
            .expect("traces")
            .len(),
        4
    );

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn cache_ttl_expiry_and_lru_eviction_end_to_end() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ttl_db = dir.path().join("ttl.db");
    let lru_db = dir.path().join("lru.db");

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
    let client = reqwest::Client::new();

    // Part A: TTL expiry (ttl_secs = 1)
    let (ttl_proxy, _) = spawn_proxy_server_with_state(build_cache_test_config(
        mock.base_url(),
        ttl_db,
        CacheMode::Deterministic,
        10,
        1,
    ))
    .await
    .expect("ttl proxy starts");
    let ttl_url = format!("{}/v1/chat/completions", ttl_proxy.base_url());
    let req_a = json!({
        "model": "fast",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Prompt A"}]
    });

    let r1 = client.post(&ttl_url).json(&req_a).send().await.expect("r1");
    assert_eq!(r1.status(), 200);
    assert_eq!(
        r1.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let b1 = r1.bytes().await.expect("b1");

    let r2 = client.post(&ttl_url).json(&req_a).send().await.expect("r2");
    assert_eq!(r2.status(), 200);
    assert_eq!(
        r2.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    let b2 = r2.bytes().await.expect("b2");
    assert_eq!(b1, b2);

    tokio::time::sleep(Duration::from_millis(1150)).await;
    let r3 = client.post(&ttl_url).json(&req_a).send().await.expect("r3");
    assert_eq!(r3.status(), 200);
    assert_eq!(
        r3.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let _ = r3.bytes().await.expect("b3");
    ttl_proxy.shutdown().await.expect("ttl proxy shutdown");

    // Part B: LRU eviction (max_entries = 2): insert A, B -> hit A -> insert C => evicts B.
    let (lru_proxy, _) = spawn_proxy_server_with_state(build_cache_test_config(
        mock.base_url(),
        lru_db,
        CacheMode::Deterministic,
        2,
        3600,
    ))
    .await
    .expect("lru proxy starts");
    let lru_url = format!("{}/v1/chat/completions", lru_proxy.base_url());
    let req_b = json!({
        "model": "fast",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Prompt B"}]
    });
    let req_c = json!({
        "model": "fast",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Prompt C"}]
    });

    for (req, expected) in [
        (&req_a, "MISS"),
        (&req_b, "MISS"),
        (&req_a, "HIT"),
        (&req_c, "MISS"),
        (&req_a, "HIT"),
        (&req_c, "HIT"),
        (&req_b, "MISS"),
    ] {
        let resp = client
            .post(&lru_url)
            .json(req)
            .send()
            .await
            .expect("lru req");
        assert_eq!(resp.status(), 200);
        assert_eq!(
            resp.headers()
                .get("x-llmtap-cache")
                .and_then(|v| v.to_str().ok()),
            Some(expected)
        );
        let _ = resp.bytes().await.expect("lru body");
    }

    lru_proxy.shutdown().await.expect("lru proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn cli_cache_stats_and_clear_commands() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("cli_cache.db");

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

    let (proxy, _state) = spawn_proxy_server_with_state(build_cache_test_config(
        mock.base_url(),
        db_path.clone(),
        CacheMode::Deterministic,
        10,
        3600,
    ))
    .await
    .expect("proxy starts");
    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());
    let req = json!({
        "model": "fast",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "CLI stats test"}]
    });

    for _ in 0..2 {
        let _ = client
            .post(&url)
            .json(&req)
            .send()
            .await
            .expect("req")
            .bytes()
            .await
            .expect("body");
    }
    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");

    let bin = env!("CARGO_BIN_EXE_llmtap");
    let db_arg = db_path.to_str().expect("utf8 db path");

    Command::new(bin)
        .args(["cache", "stats", "--db-path", db_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains("Cache entries:  1 (0 streaming)"))
        .stdout(predicate::str::contains("Total hits:     1"))
        .stdout(predicate::str::contains("Stored traces:  2"));

    Command::new(bin)
        .args([
            "cache",
            "clear",
            "--older-than-days",
            "7",
            "--db-path",
            db_arg,
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "Cleared 0 cache entries older than 7 day(s)",
        ));

    Command::new(bin)
        .args(["cache", "clear", "--db-path", db_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains("Cleared 1 cache entries"));

    Command::new(bin)
        .args(["cache", "stats", "--db-path", db_arg])
        .assert()
        .success()
        .stdout(predicate::str::contains("Cache entries:  0 (0 streaming)"));
}

#[tokio::test]
async fn streaming_cache_persists_when_client_closes_immediately_after_done() {
    use axum::body::Body;
    use axum::http::{header, StatusCode};
    use axum::response::Response;
    use axum::routing::{get, post};
    use axum::Router;
    use bytes::Bytes;
    use futures_util::stream;
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind sse upstream");
    let addr = listener.local_addr().expect("addr");

    let app = Router::new()
        .route("/health", get(|| async { axum::Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(|| async {
                let initial = stream::iter(vec![
                    Ok::<Bytes, std::io::Error>(Bytes::from_static(
                        b"data: {\"id\":\"done-drop\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"cached-after-done\"}}]}\n\n",
                    )),
                    Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n")),
                ]);
                let trailing_pause = stream::once(async {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    Ok::<Bytes, std::io::Error>(Bytes::new())
                });
                let body = futures_util::StreamExt::chain(initial, trailing_pause);
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(body))
                    .expect("sse response")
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

    let dir = tempfile::tempdir().expect("tempdir");
    let (proxy, state) = spawn_proxy_server_with_state(build_cache_test_config(
        format!("http://{addr}"),
        dir.path().join("drop_after_done.db"),
        CacheMode::Deterministic,
        10,
        3600,
    ))
    .await
    .expect("proxy starts");

    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());
    let req_body = json!({
        "model": "fast",
        "stream": true,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Drop immediately after DONE"}]
    });

    let mut r1 = client.post(&url).json(&req_body).send().await.expect("r1");
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(
        r1.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let mut seen = Vec::new();
    while let Some(chunk) = r1.chunk().await.expect("chunk") {
        seen.extend_from_slice(&chunk);
        if seen
            .windows(b"data: [DONE]".len())
            .any(|w| w == b"data: [DONE]")
        {
            break;
        }
    }
    // Drop client response immediately upon seeing `[DONE]`, before upstream EOF arrives.
    drop(r1);

    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if state
                .storage()
                .cache_stats()
                .await
                .is_ok_and(|s| s.entries == 1)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("streaming cache entry persisted after post-[DONE] client drop");

    let t_hit = Instant::now();
    let r2 = client.post(&url).json(&req_body).send().await.expect("r2");
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(
        r2.headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    assert!(r2
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/event-stream")));
    let body2 = r2.text().await.expect("hit body");
    assert!(
        t_hit.elapsed() < Duration::from_millis(10),
        "expected cached SSE HIT in < 10ms, got {:?}",
        t_hit.elapsed()
    );
    assert!(body2.contains("cached-after-done"));
    assert!(body2.contains("data: [DONE]"));

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn embeddings_all_mode_isolates_dimensions_and_encoding_format() {
    let dir = tempfile::tempdir().expect("tempdir");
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

    let (proxy, _state) = spawn_proxy_server_with_state(build_cache_test_config(
        mock.base_url(),
        dir.path().join("embeddings_cache.db"),
        CacheMode::All,
        100,
        3600,
    ))
    .await
    .expect("proxy starts");

    let client = reqwest::Client::new();
    let url = format!("{}/v1/embeddings", proxy.base_url());
    let dim256 = json!({"model": "fast", "input": "hello", "dimensions": 256});
    let dim512 = json!({"model": "fast", "input": "hello", "dimensions": 512});
    let base64 =
        json!({"model": "fast", "input": "hello", "dimensions": 256, "encoding_format": "base64"});

    for (payload, expected) in [
        (&dim256, "MISS"),
        (&dim256, "HIT"),
        (&dim512, "MISS"),
        (&base64, "MISS"),
    ] {
        let resp = client.post(&url).json(payload).send().await.expect("emb");
        assert_eq!(resp.status(), 200);
        assert_eq!(
            resp.headers()
                .get("x-llmtap-cache")
                .and_then(|v| v.to_str().ok()),
            Some(expected)
        );
        let _ = resp.bytes().await.expect("emb body");
    }

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

#[tokio::test]
async fn cache_stats_db_size_includes_wal_and_shm_sidecars() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("wal_stats.db");
    let storage = Storage::open(&db_path).await.expect("open wal storage");

    let big_payload = "x".repeat(24_576);
    for i in 0..4 {
        storage
            .insert_trace(StoredTrace {
                id: format!("wal-trace-{i}"),
                ts: "2026-12-28T01:00:00Z".to_string(),
                backend: "mock".to_string(),
                model: "mock-wal".to_string(),
                endpoint: "/v1/chat/completions".to_string(),
                stream: false,
                cache_hit: false,
                status_code: 200,
                ttft_ms: Some(10.0),
                total_ms: 20.0,
                itl_p50_ms: None,
                itl_p95_ms: None,
                prompt_tokens: 10,
                completion_tokens: 20,
                usage_estimated: false,
                tok_per_sec: Some(50.0),
                has_tool_calls: false,
                request_json: format!(r#"{{"prompt":"{big_payload}"}}"#),
                response_json: Some(format!(r#"{{"text":"{big_payload}"}}"#)),
                assembled_text: big_payload.clone(),
                tool_calls_json: None,
                error_msg: None,
            })
            .await
            .expect("insert trace");
    }

    let sidecar_len = |suffix: &str| {
        let mut path = db_path.as_os_str().to_os_string();
        path.push(suffix);
        std::fs::metadata(std::path::Path::new(&path))
            .map(|m| m.len())
            .unwrap_or(0)
    };
    let db_len = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
    let wal_len = sidecar_len("-wal");
    let shm_len = sidecar_len("-shm");
    assert!(wal_len > 0, "expected active WAL file > 0 bytes");

    let stats = storage.cache_stats().await.expect("cache stats");
    assert_eq!(
        stats.db_size_bytes,
        db_len + wal_len + shm_len,
        "db_size_bytes must include -wal and -shm sidecar files"
    );
    assert!(
        stats.db_size_bytes > db_len,
        "expected db_size_bytes ({}) > base db file ({db_len})",
        stats.db_size_bytes
    );
}

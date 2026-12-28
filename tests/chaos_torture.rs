use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::stream;
use llmtap::config::ServerConfig;
use llmtap::{
    spawn_mock_server, spawn_proxy_server_with_state, BackendConfig, CacheConfig, CacheMode,
    Config, MockServerConfig, RouteConfig, RouteTarget, Storage, StoredTrace, TraceQuery,
};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

fn make_config(
    backends: Vec<BackendConfig>,
    routes: Vec<RouteConfig>,
    db_path: PathBuf,
    cache_mode: CacheMode,
    max_entries: usize,
    ttl_secs: u64,
) -> Config {
    Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            allow_lan: false,
        },
        cache: CacheConfig {
            mode: cache_mode,
            db_path,
            max_entries,
            ttl_secs,
        },
        backends,
        routes,
    }
}

fn single_backend_config(
    base_url: String,
    db_path: PathBuf,
    cache_mode: CacheMode,
    max_entries: usize,
    ttl_secs: u64,
) -> Config {
    make_config(
        vec![BackendConfig {
            name: "primary".to_string(),
            base_url,
            health_path: "/health".to_string(),
            timeout_ms: 5000,
        }],
        vec![RouteConfig {
            alias: "fast".to_string(),
            primary: Some(RouteTarget {
                backend: "primary".to_string(),
                model: "mock-fast".to_string(),
            }),
            fallback: Vec::new(),
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
        db_path,
        cache_mode,
        max_entries,
        ttl_secs,
    )
}

#[tokio::test]
async fn concurrency_high_load_wal_stampede_zero_busy_zero_drops_accurate_hits() {
    // Part A: 16 independent Storage::open handles opening the SAME brand-new SQLite WAL DB
    // simultaneously and racing writes/reads — verifies PRAGMA busy_timeout ordering prevents
    // SQLITE_BUSY during concurrent initialization and I/O.
    let init_dir = tempfile::tempdir().expect("init tempdir");
    let shared_init_db = init_dir.path().join("concurrent_open.db");
    let mut open_tasks = Vec::new();
    for i in 0..16usize {
        let path = shared_init_db.clone();
        open_tasks.push(tokio::spawn(async move {
            let st = Storage::open(&path)
                .await
                .unwrap_or_else(|e| panic!("concurrent Storage::open #{i} failed: {e}"));
            let trace = StoredTrace {
                id: format!("open-trace-{i:02}"),
                ts: format!("2026-12-28T00:00:{i:02}Z"),
                backend: "primary".to_string(),
                model: "m".to_string(),
                endpoint: "/v1/chat/completions".to_string(),
                stream: i % 2 == 0,
                cache_hit: false,
                status_code: 200,
                ttft_ms: Some(10.0),
                total_ms: 20.0,
                itl_p50_ms: None,
                itl_p95_ms: None,
                prompt_tokens: 5,
                completion_tokens: 5,
                usage_estimated: true,
                tok_per_sec: Some(250.0),
                has_tool_calls: false,
                request_json: "{}".to_string(),
                response_json: None,
                assembled_text: format!("ok-{i}"),
                tool_calls_json: None,
                error_msg: None,
            };
            st.insert_trace(trace)
                .await
                .unwrap_or_else(|e| panic!("concurrent insert #{i} failed: {e}"));
            st.cache_put(
                format!("k-{i}"),
                "m".to_string(),
                false,
                "{}".to_string(),
                b"payload".to_vec(),
                64,
                3600,
            )
            .await
            .unwrap_or_else(|e| panic!("concurrent cache_put #{i} failed: {e}"));
            let _ = st
                .cache_get(&format!("k-{i}"), 3600)
                .await
                .unwrap_or_else(|e| panic!("concurrent cache_get #{i} failed: {e}"));
        }));
    }
    for task in open_tasks {
        task.await.expect("concurrent open task join");
    }
    let verify_open = Storage::open(&shared_init_db)
        .await
        .expect("reopen shared db");
    assert_eq!(
        verify_open.journal_mode().await.unwrap().to_lowercase(),
        "wal"
    );
    let open_stats = verify_open.cache_stats().await.expect("open stats");
    assert_eq!(open_stats.trace_count, 16);
    assert_eq!(open_stats.entries, 16);
    assert_eq!(open_stats.total_hits, 16);

    // Part B: Variable-latency upstream to deterministically provoke a cold-cache stampede where
    // an early miss populates cache (15ms), subsequent requests score cache HITs (at 45ms-60ms),
    // and a slower in-flight miss from t=0 (180ms) later finishes and calls cache_put for the same key.
    let stream_stampede_calls = Arc::new(AtomicUsize::new(0));
    let json_stampede_calls = Arc::new(AtomicUsize::new(0));
    let call_counter = Arc::new(AtomicUsize::new(0));
    let upstream_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stampede upstream");
    let upstream_addr = upstream_listener.local_addr().expect("upstream addr");
    let upstream_state = (
        Arc::clone(&call_counter),
        Arc::clone(&stream_stampede_calls),
        Arc::clone(&json_stampede_calls),
    );
    let upstream_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(
                |State((counter, s_calls, j_calls)): State<(
                    Arc<AtomicUsize>,
                    Arc<AtomicUsize>,
                    Arc<AtomicUsize>,
                )>,
                 Json(req): Json<Value>| async move {
                    let n = counter.fetch_add(1, Ordering::SeqCst);
                    let is_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    let prompt = req
                        .pointer("/messages/0/content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    // First in-flight miss for each stampede key finishes fast (15ms) to seed the
                    // cache; concurrent in-flight misses for the SAME key finish slow (180ms)
                    // AFTER Wave 1/2 cache HITs have already incremented `hit_count`.
                    let delay_ms = if prompt == "stampede-stream" {
                        if s_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                            15
                        } else {
                            180
                        }
                    } else if prompt == "stampede-json" {
                        if j_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                            15
                        } else {
                            180
                        }
                    } else {
                        10
                    };
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;

                    if is_stream {
                        let chunks = vec![
                            Ok::<Bytes, std::io::Error>(Bytes::from(format!(
                                "data: {}\n\n",
                                json!({
                                    "id": format!("chatcmpl-s-{n}"),
                                    "object": "chat.completion.chunk",
                                    "model": "mock-fast",
                                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}}]
                                })
                            ))),
                            Ok::<Bytes, std::io::Error>(Bytes::from(format!(
                                "data: {}\n\n",
                                json!({
                                    "id": format!("chatcmpl-s-{n}"),
                                    "object": "chat.completion.chunk",
                                    "model": "mock-fast",
                                    "choices": [{"index": 0, "delta": {"content": prompt}}],
                                    "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
                                })
                            ))),
                            Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n")),
                        ];
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                            .body(Body::from_stream(stream::iter(chunks)))
                            .expect("sse response")
                    } else {
                        Json(json!({
                            "id": format!("chatcmpl-ns-{n}"),
                            "object": "chat.completion",
                            "model": "mock-fast",
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": format!("Reply {prompt}")},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
                        }))
                        .into_response()
                    }
                },
            ),
        )
        .with_state(upstream_state);

    let (up_tx, up_rx) = oneshot::channel::<()>();
    let up_handle = tokio::spawn(async move {
        let _ = axum::serve(upstream_listener, upstream_app)
            .with_graceful_shutdown(async move {
                let _ = up_rx.await;
            })
            .await;
    });

    let dir = tempfile::tempdir().expect("proxy tempdir");
    let db_path = dir.path().join("concurrency.db");
    let (proxy, state) = spawn_proxy_server_with_state(single_backend_config(
        format!("http://{upstream_addr}"),
        db_path.clone(),
        CacheMode::Deterministic,
        256,
        3600,
    ))
    .await
    .expect("proxy starts");

    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());

    // Wave 1: Cold-cache stampede with staggered arrival (4 streaming + 4 non-streaming at t=0,
    // followed by 8 streaming + 8 non-streaming at t=45ms while slow t=0 misses are still in flight).
    let mut wave_handles = Vec::new();
    for i in 0..24usize {
        let client = client.clone();
        let url = url.clone();
        let is_stream = i % 2 == 0;
        let stagger_ms = if i < 8 { 0 } else { 45 };
        wave_handles.push(tokio::spawn(async move {
            if stagger_ms > 0 {
                tokio::time::sleep(Duration::from_millis(stagger_ms)).await;
            }
            let prompt = if is_stream {
                "stampede-stream"
            } else {
                "stampede-json"
            };
            let resp = client
                .post(&url)
                .json(&json!({
                    "model": "fast",
                    "stream": is_stream,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}]
                }))
                .send()
                .await
                .unwrap_or_else(|e| panic!("wave1 req #{i} failed: {e}"));
            assert_eq!(resp.status(), StatusCode::OK);
            let trace_id = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("trace id")
                .to_string();
            let cache_hdr = resp
                .headers()
                .get("x-llmtap-cache")
                .and_then(|v| v.to_str().ok())
                .expect("cache header")
                .to_string();
            let body = resp.text().await.expect("body text");
            if is_stream {
                assert!(body.contains("data: [DONE]"), "incomplete SSE body: {body}");
                assert!(body.contains("stampede-stream"));
            } else {
                let parsed: Value = serde_json::from_str(&body).expect("valid json");
                assert_eq!(
                    parsed
                        .pointer("/choices/0/message/content")
                        .and_then(Value::as_str),
                    Some("Reply stampede-json")
                );
            }
            (trace_id, cache_hdr == "HIT")
        }));
    }

    // Wave 2: 36 simultaneous mixed streaming & non-streaming clients (unique + repeated prompts)
    // plus concurrent external SQLite WAL readers running simultaneously.
    for i in 0..36usize {
        let client = client.clone();
        let url = url.clone();
        let is_stream = i % 2 == 0;
        let prompt = if i < 16 {
            if is_stream {
                "stampede-stream".to_string()
            } else {
                "stampede-json".to_string()
            }
        } else {
            format!("unique-concurrent-prompt-{i}")
        };
        wave_handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            let resp = client
                .post(&url)
                .json(&json!({
                    "model": "fast",
                    "stream": is_stream,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}]
                }))
                .send()
                .await
                .unwrap_or_else(|e| panic!("wave2 req #{i} failed: {e}"));
            assert_eq!(resp.status(), StatusCode::OK);
            let trace_id = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("trace id")
                .to_string();
            let cache_hdr = resp
                .headers()
                .get("x-llmtap-cache")
                .and_then(|v| v.to_str().ok())
                .expect("cache header")
                .to_string();
            let body = resp.text().await.expect("body text");
            if is_stream {
                assert!(body.contains("data: [DONE]"));
            } else {
                let _: Value = serde_json::from_str(&body).expect("valid json");
            }
            (trace_id, cache_hdr == "HIT")
        }));
    }

    // Concurrent external readers hitting the same SQLite WAL DB file while proxy writes heavily.
    let mut reader_handles = Vec::new();
    for r in 0..6usize {
        let path = db_path.clone();
        reader_handles.push(tokio::spawn(async move {
            let reader = Storage::open(&path)
                .await
                .unwrap_or_else(|e| panic!("reader {r} open failed: {e}"));
            for _ in 0..10 {
                reader
                    .cache_stats()
                    .await
                    .unwrap_or_else(|e| panic!("reader {r} stats failed: {e}"));
                reader
                    .list_traces(TraceQuery {
                        limit: 25,
                        model: None,
                        tools_only: false,
                    })
                    .await
                    .unwrap_or_else(|e| panic!("reader {r} list_traces failed: {e}"));
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }));
    }

    let mut all_trace_ids = Vec::with_capacity(60);
    let mut observed_http_hits = 0u64;
    for handle in wave_handles {
        let (tid, was_hit) = handle.await.expect("client task join");
        all_trace_ids.push(tid);
        if was_hit {
            observed_http_hits += 1;
        }
    }
    for reader in reader_handles {
        reader.await.expect("reader task join");
    }

    assert_eq!(all_trace_ids.len(), 60);
    assert!(
        observed_http_hits >= 16,
        "expected substantial cache hits under concurrent workload, got {observed_http_hits}"
    );

    // Verify ZERO dropped traces in SQLite.
    let stored = state
        .storage()
        .list_traces(TraceQuery {
            limit: 200,
            model: None,
            tools_only: false,
        })
        .await
        .expect("list all traces");
    assert_eq!(
        stored.len(),
        60,
        "expected all 60 traces persisted in SQLite with zero drops, got {}",
        stored.len()
    );
    let stored_ids: std::collections::HashSet<&str> =
        stored.iter().map(|t| t.id.as_str()).collect();
    for tid in &all_trace_ids {
        assert!(
            stored_ids.contains(tid.as_str()),
            "trace {tid} was dropped from SQLite!"
        );
    }

    // Verify exact hit counts across SQLite cache table, traces table, and runtime counter.
    let stored_hit_traces = stored.iter().filter(|t| t.cache_hit).count() as u64;
    let stats = state.storage().cache_stats().await.expect("cache stats");
    assert_eq!(stored_hit_traces, observed_http_hits);
    assert_eq!(state.runtime_cache_hits(), observed_http_hits);
    assert_eq!(
        stats.total_hits, observed_http_hits,
        "SQLite cache hit_count ({}) was clobbered or drifted from observed HTTP cache HITs ({observed_http_hits})!",
        stats.total_hits
    );

    proxy.shutdown().await.expect("proxy shutdown");
    let _ = up_tx.send(());
    let _ = up_handle.await;
}

#[tokio::test]
async fn concurrency_streaming_client_drop_after_done_under_db_contention_never_drops_traces() {
    // Reproduces client closing TCP right upon receiving `data: [DONE]\n\n` while upstream ALSO
    // closes EOF immediately AND concurrent writers contend for SQLite (forcing SseTeeStream's
    // `finalizing` future to return Poll::Pending when Hyper drops the response stream).
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fast".to_string(),
        ttft_ms: 5,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    let dir = tempfile::tempdir().expect("tempdir");
    let (proxy, state) = spawn_proxy_server_with_state(single_backend_config(
        mock.base_url(),
        dir.path().join("drop_done_contention.db"),
        CacheMode::Deterministic,
        256,
        3600,
    ))
    .await
    .expect("proxy starts");

    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());

    let mut tasks = Vec::new();
    for i in 0..24usize {
        let client = client.clone();
        let url = url.clone();
        tasks.push(tokio::spawn(async move {
            let mut resp = client
                .post(&url)
                .json(&json!({
                    "model": "fast",
                    "stream": true,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": format!("drop-after-done-{i}")}]
                }))
                .send()
                .await
                .expect("stream send");
            assert_eq!(resp.status(), StatusCode::OK);
            let tid = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("trace id")
                .to_string();
            let mut buf = Vec::new();
            while let Some(chunk) = resp.chunk().await.expect("chunk") {
                buf.extend_from_slice(&chunk);
                if buf.windows(b"[DONE]".len()).any(|w| w == b"[DONE]") {
                    break;
                }
            }
            // Immediately drop response upon seeing [DONE] without reading final HTTP EOF chunk.
            drop(resp);
            tid
        }));
    }
    // Concurrently hammer SQLite with non-streaming requests to maximize mutex contention during
    // the streaming clients' finalization window.
    for i in 0..16usize {
        let client = client.clone();
        let url = url.clone();
        tasks.push(tokio::spawn(async move {
            let resp = client
                .post(&url)
                .json(&json!({
                    "model": "fast",
                    "stream": false,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": format!("bg-write-{i}")}]
                }))
                .send()
                .await
                .expect("bg send");
            assert_eq!(resp.status(), StatusCode::OK);
            let tid = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("trace id")
                .to_string();
            let _ = resp.bytes().await.expect("bg bytes");
            tid
        }));
    }

    let mut expected_ids = Vec::with_capacity(40);
    for t in tasks {
        expected_ids.push(t.await.expect("join"));
    }

    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let count = state
                .storage()
                .cache_stats()
                .await
                .map(|s| s.trace_count)
                .unwrap_or(0);
            if count >= 40 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!("timed out waiting for all 40 traces (streaming client dropped right after [DONE]!)")
    });

    let stored = state
        .storage()
        .list_traces(TraceQuery {
            limit: 100,
            model: None,
            tools_only: false,
        })
        .await
        .expect("list traces");
    assert_eq!(stored.len(), 40);
    let stored_ids: std::collections::HashSet<&str> =
        stored.iter().map(|t| t.id.as_str()).collect();
    for id in &expected_ids {
        assert!(stored_ids.contains(id.as_str()), "missing trace {id}");
    }

    let stats = state.storage().cache_stats().await.expect("stats");
    assert_eq!(
        stats.entries, 40,
        "all 40 deterministic responses (including post-[DONE] drops) must populate cache"
    );

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
}

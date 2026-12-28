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
    format_trace_detail, format_traces_table, spawn_mock_server, spawn_proxy_server_with_state,
    AssembledToolCall, BackendConfig, CacheConfig, CacheMode, Config, HealthStatus,
    MockServerConfig, RouteConfig, RouteTarget, Storage, StoredTrace, TraceQuery,
};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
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

#[tokio::test]
async fn mid_stream_drop_never_splices_while_pre_byte_500_502_503_504_and_reset_fail_over() {
    let fallback_hits = Arc::new(AtomicUsize::new(0));
    let fb_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind fb");
    let fb_addr = fb_listener.local_addr().expect("fb addr");
    let fb_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(
                |State(hits): State<Arc<AtomicUsize>>, Json(req): Json<Value>| async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    let is_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if is_stream {
                        let chunks = vec![
                            Ok::<Bytes, std::io::Error>(Bytes::from_static(
                                b"data: {\"id\":\"fb-s\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"from-fallback-sse\"}}]}\n\n",
                            )),
                            Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n")),
                        ];
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                            .body(Body::from_stream(stream::iter(chunks)))
                            .expect("fb sse")
                    } else {
                        Json(json!({
                            "id": "fb-ns",
                            "object": "chat.completion",
                            "model": "fb-model",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-fallback-json"}, "finish_reason": "stop"}]
                        }))
                        .into_response()
                    }
                },
            ),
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

    // Part A: Mid-stream drop after 2 valid SSE chunks MUST NOT trigger failover/splicing,
    // must persist partial trace, must NOT cache, and must mark primary unhealthy so subsequent
    // requests route cleanly to healthy fallback.
    let drop_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind drop primary");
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
            let _ = socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n",
                )
                .await;
            let c1 = "data: {\"id\":\"mid-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chunk-one \"}}]}\n\n";
            let _ = socket
                .write_all(format!("{:x}\r\n{c1}\r\n", c1.len()).as_bytes())
                .await;
            let _ = socket.flush().await;
            tokio::time::sleep(Duration::from_millis(15)).await;

            let c2 = "data: {\"id\":\"mid-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chunk-two\"}}]}\n\n";
            let _ = socket
                .write_all(format!("{:x}\r\n{c2}\r\n", c2.len()).as_bytes())
                .await;
            let _ = socket.flush().await;
            tokio::time::sleep(Duration::from_millis(15)).await;

            // Abruptly drop TCP socket WITHOUT chunked terminator or [DONE].
            drop(socket);
        }
    });

    let dir_a = tempfile::tempdir().expect("dir a");
    let cfg_a = make_config(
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
                model: "m-a".to_string(),
            }),
            fallback: vec![RouteTarget {
                backend: "fallback".to_string(),
                model: "fb-model".to_string(),
            }],
            max_prompt_chars: None,
            short_target: None,
            long_target: None,
        }],
        dir_a.path().join("mid_stream.db"),
        CacheMode::Deterministic,
        64,
        3600,
    );
    let (proxy_a, state_a) = spawn_proxy_server_with_state(cfg_a)
        .await
        .expect("proxy a starts");
    let mut trace_rx = state_a.subscribe_traces();

    let client = reqwest::Client::new();
    let mut resp = client
        .post(format!("{}/v1/chat/completions", proxy_a.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "abort after 2 chunks"}]
        }))
        .send()
        .await
        .expect("headers arrive");
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("primary")
    );
    let trace_id = resp
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("trace id")
        .to_string();

    let mut received = Vec::new();
    let mut saw_err = false;
    loop {
        match resp.chunk().await {
            Ok(Some(chunk)) => received.extend_from_slice(&chunk),
            Ok(None) => break,
            Err(_) => {
                saw_err = true;
                break;
            }
        }
    }
    assert!(
        saw_err,
        "client must observe error when upstream drops mid-stream"
    );
    let received_str = String::from_utf8_lossy(&received);
    assert!(received_str.contains("chunk-one "));
    assert!(received_str.contains("chunk-two"));
    assert!(
        !received_str.contains("from-fallback"),
        "must NEVER splice fallback onto partial stream"
    );
    assert_eq!(fallback_hits.load(Ordering::SeqCst), 0);

    let committed = tokio::time::timeout(Duration::from_secs(2), trace_rx.recv())
        .await
        .expect("trace broadcast")
        .expect("trace ok");
    assert_eq!(committed.id, trace_id);
    assert_eq!(committed.assembled_text, "chunk-one chunk-two");
    assert!(!committed.saw_done);
    assert!(committed.error_msg.is_some());

    // Partial/aborted stream must NOT be cached!
    assert_eq!(
        state_a
            .storage()
            .cache_stats()
            .await
            .expect("stats")
            .entries,
        0
    );
    // Primary must be marked unhealthy after mid-stream TCP drop so the NEXT request goes
    // straight to healthy fallback.
    assert_eq!(
        state_a.router().backend_status("primary"),
        HealthStatus::Unhealthy
    );
    let followup = client
        .post(format!("{}/v1/chat/completions", proxy_a.base_url()))
        .json(&json!({
            "model": "fast",
            "stream": true,
            "messages": [{"role": "user", "content": "next request after primary crash"}]
        }))
        .send()
        .await
        .expect("followup request");
    assert_eq!(followup.status(), StatusCode::OK);
    assert_eq!(
        followup
            .headers()
            .get("x-llmtap-backend")
            .and_then(|v| v.to_str().ok()),
        Some("fallback")
    );
    let followup_text = followup.text().await.expect("followup text");
    assert!(followup_text.contains("from-fallback-sse"));

    proxy_a.shutdown().await.expect("proxy a shutdown");
    drop_task.abort();

    // Part B: Pre-byte 500, 502 (HTML), 503, 504, and immediate TCP connection reset MUST ALL
    // cleanly fail over to fallback for both non-streaming and streaming requests.
    #[derive(Clone, Copy)]
    enum FailureMode {
        Status(u16, &'static str, &'static str),
        TcpReset,
    }

    let modes = [
        (
            "http-500",
            FailureMode::Status(500, "application/json", r#"{"error":"boom"}"#),
        ),
        (
            "http-502-html",
            FailureMode::Status(
                502,
                "text/html; charset=utf-8",
                "<html><body><h1>502 Bad Gateway</h1></body></html>",
            ),
        ),
        (
            "http-503",
            FailureMode::Status(503, "application/json", r#"{"error":"overloaded"}"#),
        ),
        (
            "http-504",
            FailureMode::Status(504, "text/plain", "Gateway Timeout"),
        ),
        ("tcp-reset", FailureMode::TcpReset),
    ];

    for (label, mode) in modes {
        let bad_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind bad primary");
        let bad_addr = bad_listener.local_addr().expect("bad addr");
        let bad_task = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = bad_listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let head = String::from_utf8_lossy(&buf[..n]);
                    if head.starts_with("GET /health ") {
                        let _ = socket
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}",
                            )
                            .await;
                        return;
                    }
                    match mode {
                        FailureMode::Status(code, ct, body) => {
                            let resp = format!(
                                "HTTP/1.1 {code} Error\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = socket.write_all(resp.as_bytes()).await;
                            let _ = socket.flush().await;
                        }
                        FailureMode::TcpReset => {
                            // Close socket immediately without sending any HTTP status/bytes.
                            drop(socket);
                        }
                    }
                });
            }
        });

        let dir_b = tempfile::tempdir().expect("dir b");
        let cfg_b = make_config(
            vec![
                BackendConfig {
                    name: "primary".to_string(),
                    base_url: format!("http://{bad_addr}"),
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
                    model: "m-bad".to_string(),
                }),
                fallback: vec![RouteTarget {
                    backend: "fallback".to_string(),
                    model: "fb-model".to_string(),
                }],
                max_prompt_chars: None,
                short_target: None,
                long_target: None,
            }],
            dir_b.path().join(format!("{label}.db")),
            CacheMode::Off,
            64,
            3600,
        );

        let (proxy_b, state_b) = spawn_proxy_server_with_state(cfg_b)
            .await
            .expect("proxy b starts");

        for is_stream in [false, true] {
            let before_hits = fallback_hits.load(Ordering::SeqCst);
            let resp = client
                .post(format!("{}/v1/chat/completions", proxy_b.base_url()))
                .json(&json!({
                    "model": "fast",
                    "stream": is_stream,
                    "messages": [{"role": "user", "content": format!("failover-{label}-{is_stream}")}]
                }))
                .send()
                .await
                .unwrap_or_else(|e| panic!("failover {label} stream={is_stream} send failed: {e}"));
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "expected 200 failover for {label} stream={is_stream}"
            );
            assert_eq!(
                resp.headers()
                    .get("x-llmtap-backend")
                    .and_then(|v| v.to_str().ok()),
                Some("fallback"),
                "expected fallback backend for {label} stream={is_stream}"
            );
            assert_eq!(
                resp.headers()
                    .get("x-llmtap-model")
                    .and_then(|v| v.to_str().ok()),
                Some("fb-model")
            );
            let tid = resp
                .headers()
                .get("x-llmtap-trace-id")
                .and_then(|v| v.to_str().ok())
                .expect("tid")
                .to_string();
            let text = resp.text().await.expect("failover body");
            if is_stream {
                assert!(text.contains("from-fallback-sse"));
                assert!(text.contains("data: [DONE]"));
            } else {
                assert!(text.contains("from-fallback-json"));
            }
            assert_eq!(fallback_hits.load(Ordering::SeqCst), before_hits + 1);
            let stored = state_b
                .storage()
                .get_trace(&tid)
                .await
                .expect("db get")
                .expect("trace stored");
            assert_eq!(stored.backend, "fallback");
            assert_eq!(stored.status_code, 200);
        }

        proxy_b.shutdown().await.expect("proxy b shutdown");
        bad_task.abort();
    }

    let _ = fb_tx.send(());
    let _ = fb_handle.await;
}

#[tokio::test]
async fn malformed_inputs_invalid_json_missing_model_empty_messages_huge_prompt_502_html_and_tools()
{
    let mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fast".to_string(),
        ttft_ms: 0,
        tok_per_sec: 2000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("mock starts");

    // Raw backend returning non-JSON 502 HTML page.
    let html502_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind 502 html");
    let html502_addr = html502_listener.local_addr().expect("502 addr");
    let html_502_body =
        "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body><h1>502 Bad Gateway</h1><p>nginx/1.25</p></body></html>";
    let html502_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(move || async move {
                Response::builder()
                    .status(StatusCode::BAD_GATEWAY)
                    .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
                    .body(Body::from(html_502_body))
                    .expect("html 502 response")
            }),
        );
    let (h_tx, h_rx) = oneshot::channel::<()>();
    let h_handle = tokio::spawn(async move {
        let _ = axum::serve(html502_listener, html502_app)
            .with_graceful_shutdown(async move {
                let _ = h_rx.await;
            })
            .await;
    });

    // Backend emitting truncated/invalid tool_calls JSON + duplicate tool indices.
    let bad_tool_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind bad tool");
    let bad_tool_addr = bad_tool_listener.local_addr().expect("bad tool addr");
    let bad_tool_app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(|| async {
                let frames = vec![
                    // Tool call 1 at index 0 with INVALID / TRUNCATED JSON arguments.
                    json!({
                        "id": "tc-bad",
                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                            "index": 0,
                            "id": "call_trunc",
                            "type": "function",
                            "function": {"name": "search_docs", "arguments": "{\"query\": \"rust"}
                        }]}}]
                    }),
                    json!({
                        "id": "tc-bad",
                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                            "index": 0,
                            "function": {"arguments": "\", \"limit\": "}
                        }]}}]
                    }),
                    // Tool call 2 reusing DUPLICATE index 0 with new id and valid JSON arguments.
                    json!({
                        "id": "tc-bad",
                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                            "index": 0,
                            "id": "call_good_1",
                            "type": "function",
                            "function": {"name": "get_time", "arguments": "{\"tz\":"}
                        }]}}]
                    }),
                    json!({
                        "id": "tc-bad",
                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                            "index": 0,
                            "function": {"arguments": "\"UTC\"}"}
                        }]}}]
                    }),
                    // Tool call 3 reusing DUPLICATE index 0 WITHOUT id and with valid JSON arguments.
                    json!({
                        "id": "tc-bad",
                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                            "index": 0,
                            "type": "function",
                            "function": {"name": "ping_host", "arguments": "{\"count\": 3}"}
                        }]}}]
                    }),
                ];
                let mut chunks: Vec<std::result::Result<Bytes, std::io::Error>> = frames
                    .into_iter()
                    .map(|f| Ok(Bytes::from(format!("data: {f}\n\n"))))
                    .collect();
                chunks.push(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(stream::iter(chunks)))
                    .expect("bad tool sse")
            }),
        );
    let (bt_tx, bt_rx) = oneshot::channel::<()>();
    let bt_handle = tokio::spawn(async move {
        let _ = axum::serve(bad_tool_listener, bad_tool_app)
            .with_graceful_shutdown(async move {
                let _ = bt_rx.await;
            })
            .await;
    });

    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = make_config(
        vec![
            BackendConfig {
                name: "mock".to_string(),
                base_url: mock.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "html502".to_string(),
                base_url: format!("http://{html502_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "badtool".to_string(),
                base_url: format!("http://{bad_tool_addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ],
        vec![
            RouteConfig {
                alias: "auto".to_string(),
                primary: None,
                fallback: Vec::new(),
                max_prompt_chars: Some(1000),
                short_target: Some(RouteTarget {
                    backend: "mock".to_string(),
                    model: "small-m".to_string(),
                }),
                long_target: Some(RouteTarget {
                    backend: "mock".to_string(),
                    model: "large-m".to_string(),
                }),
            },
            RouteConfig {
                alias: "broken-502".to_string(),
                primary: Some(RouteTarget {
                    backend: "html502".to_string(),
                    model: "err-m".to_string(),
                }),
                fallback: Vec::new(),
                max_prompt_chars: None,
                short_target: None,
                long_target: None,
            },
            RouteConfig {
                alias: "bad-tools".to_string(),
                primary: Some(RouteTarget {
                    backend: "badtool".to_string(),
                    model: "tool-m".to_string(),
                }),
                fallback: Vec::new(),
                max_prompt_chars: None,
                short_target: None,
                long_target: None,
            },
        ],
        dir.path().join("malformed.db"),
        CacheMode::Deterministic,
        64,
        3600,
    );

    let (proxy, state) = spawn_proxy_server_with_state(cfg)
        .await
        .expect("proxy starts");
    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", proxy.base_url());

    // 1. Invalid JSON bodies, empty body, non-object JSON, invalid UTF-8 bytes -> HTTP 400 JSON.
    for raw in [
        b"{not valid json".as_slice(),
        b"".as_slice(),
        b"[1, 2, 3]".as_slice(),
        b"\"just a string\"".as_slice(),
        b"\xFF\xFE\x00\x01".as_slice(),
    ] {
        let resp = client
            .post(&url)
            .header(header::CONTENT_TYPE, "application/json")
            .body(raw.to_vec())
            .send()
            .await
            .expect("invalid json request");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = resp.json().await.expect("error must be valid json");
        assert_eq!(body["error"]["code"], "bad_request");
    }

    // 2. Non-string `model` must return HTTP 400 bad_request instead of silently succeeding.
    for bad_model in [json!(12345), json!(true), json!(["a"]), json!({"id": "x"})] {
        let resp = client
            .post(&url)
            .json(&json!({"model": bad_model, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .expect("non-string model");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "non-string model={bad_model} must be rejected with HTTP 400"
        );
        let body: Value = resp.json().await.expect("error json");
        assert_eq!(body["error"]["code"], "bad_request");
    }

    // 3. Missing `model`, null `model`, and blank `model` resolve cleanly to `"default"`.
    for body_req in [
        json!({"messages": [{"role": "user", "content": "missing model"}]}),
        json!({"model": Value::Null, "messages": [{"role": "user", "content": "null model"}]}),
        json!({"model": "", "messages": [{"role": "user", "content": "empty model"}]}),
        json!({"model": "   ", "messages": [{"role": "user", "content": "blank model"}]}),
    ] {
        let resp = client
            .post(&url)
            .json(&body_req)
            .send()
            .await
            .expect("missing/empty model req");
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-llmtap-model")
                .and_then(|v| v.to_str().ok()),
            Some("default"),
            "missing/empty model must normalize to 'default', request={body_req}"
        );
        let tid = resp
            .headers()
            .get("x-llmtap-trace-id")
            .and_then(|v| v.to_str().ok())
            .expect("tid")
            .to_string();
        let _: Value = resp.json().await.expect("valid json");
        let stored = state
            .storage()
            .get_trace(&tid)
            .await
            .expect("db")
            .expect("stored");
        assert_eq!(stored.model, "default");
    }

    // 4. Empty `messages` array (streaming + non-streaming).
    for is_stream in [false, true] {
        let resp = client
            .post(&url)
            .json(&json!({
                "model": "mock-fast",
                "stream": is_stream,
                "messages": []
            }))
            .send()
            .await
            .expect("empty messages req");
        assert_eq!(resp.status(), StatusCode::OK);
        let tid = resp
            .headers()
            .get("x-llmtap-trace-id")
            .and_then(|v| v.to_str().ok())
            .expect("tid")
            .to_string();
        let text = resp.text().await.expect("body");
        assert!(!text.is_empty());
        let stored = state
            .storage()
            .get_trace(&tid)
            .await
            .expect("db")
            .expect("stored");
        assert_eq!(stored.prompt_tokens, 0);
        let _ = format_trace_detail(&stored);
    }

    // 5. Huge prompt (> 100 KB, ~150 KB with multibyte UTF-8 characters): routes to `long_target`,
    // caches deterministically, persists to SQLite, and formats without panicking.
    let huge_chunk = "Hello مرحبا 日本語 🚀 ";
    let huge_prompt = huge_chunk.repeat(6000);
    assert!(huge_prompt.len() > 120_000);
    let huge_req = json!({
        "model": "auto",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": huge_prompt}]
    });
    let r_huge_1 = client
        .post(&url)
        .json(&huge_req)
        .send()
        .await
        .expect("huge prompt miss");
    assert_eq!(r_huge_1.status(), StatusCode::OK);
    assert_eq!(
        r_huge_1
            .headers()
            .get("x-llmtap-model")
            .and_then(|v| v.to_str().ok()),
        Some("large-m")
    );
    assert_eq!(
        r_huge_1
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let huge_tid = r_huge_1
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("tid")
        .to_string();
    let huge_body_1 = r_huge_1.text().await.expect("huge body 1");

    let r_huge_2 = client
        .post(&url)
        .json(&huge_req)
        .send()
        .await
        .expect("huge prompt hit");
    assert_eq!(r_huge_2.status(), StatusCode::OK);
    assert_eq!(
        r_huge_2
            .headers()
            .get("x-llmtap-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    assert_eq!(r_huge_2.text().await.expect("huge body 2"), huge_body_1);
    let huge_trace = state
        .storage()
        .get_trace(&huge_tid)
        .await
        .expect("db")
        .expect("stored");
    assert!(huge_trace.prompt_tokens > 25_000);
    let _ = format_trace_detail(&huge_trace);

    // 6. Upstream returning non-JSON 502 HTML error pages (both non-streaming & streaming).
    for is_stream in [false, true] {
        let resp = client
            .post(&url)
            .json(&json!({
                "model": "broken-502",
                "stream": is_stream,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": format!("trigger-502-html-{is_stream}")}]
            }))
            .send()
            .await
            .expect("502 html req");
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        assert!(resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("text/html")));
        assert!(resp.headers().get("x-llmtap-ttft-ms").is_none());
        let tid = resp
            .headers()
            .get("x-llmtap-trace-id")
            .and_then(|v| v.to_str().ok())
            .expect("tid")
            .to_string();
        let body = resp.text().await.expect("html body");
        assert_eq!(body, html_502_body);

        let stored = state
            .storage()
            .get_trace(&tid)
            .await
            .expect("db")
            .expect("502 trace stored");
        assert_eq!(stored.status_code, 502);
        assert_eq!(stored.response_json.as_deref(), Some(html_502_body));
        assert!(stored
            .error_msg
            .as_deref()
            .is_some_and(|m| m.contains("502")));
        let detail = format_trace_detail(&stored);
        assert!(detail.contains("502 Bad Gateway"));
    }

    // 7. Invalid/truncated JSON inside delta.tool_calls.function.arguments + duplicate tool indices.
    let resp_tc = client
        .post(&url)
        .json(&json!({
            "model": "bad-tools",
            "stream": true,
            "messages": [{"role": "user", "content": "emit bad and duplicate tool calls"}]
        }))
        .send()
        .await
        .expect("bad tool req");
    assert_eq!(resp_tc.status(), StatusCode::OK);
    let tc_tid = resp_tc
        .headers()
        .get("x-llmtap-trace-id")
        .and_then(|v| v.to_str().ok())
        .expect("tid")
        .to_string();
    let tc_raw = resp_tc.text().await.expect("tc body");
    assert!(tc_raw.contains("data: [DONE]"));

    let stored_tc = state
        .storage()
        .get_trace(&tc_tid)
        .await
        .expect("db")
        .expect("tc stored");
    assert!(stored_tc.has_tool_calls);
    let parsed_calls: Vec<AssembledToolCall> = serde_json::from_str(
        stored_tc
            .tool_calls_json
            .as_deref()
            .expect("tool_calls_json"),
    )
    .expect("valid tool_calls_json");
    assert_eq!(
        parsed_calls.len(),
        3,
        "all 3 duplicate-index tool calls must be preserved: {parsed_calls:?}"
    );
    assert_eq!(parsed_calls[0].id, "call_trunc");
    assert_eq!(parsed_calls[0].function.name, "search_docs");
    assert!(!parsed_calls[0].arguments_valid_json);
    assert_eq!(parsed_calls[0].function.parsed_arguments, None);
    assert_eq!(
        parsed_calls[0].function.arguments,
        "{\"query\": \"rust\", \"limit\": "
    );

    assert_eq!(parsed_calls[1].id, "call_good_1");
    assert_eq!(parsed_calls[1].function.name, "get_time");
    assert!(parsed_calls[1].arguments_valid_json);
    assert_eq!(
        parsed_calls[1].function.parsed_arguments,
        Some(json!({"tz": "UTC"}))
    );

    assert_eq!(parsed_calls[2].function.name, "ping_host");
    assert!(parsed_calls[2].arguments_valid_json);
    assert_eq!(
        parsed_calls[2].function.parsed_arguments,
        Some(json!({"count": 3}))
    );

    let tc_detail = format_trace_detail(&stored_tc);
    assert!(tc_detail.contains("[INVALID JSON]"));
    assert!(tc_detail.contains("[valid JSON]"));
    let all_traces = state
        .storage()
        .list_traces(TraceQuery {
            limit: 50,
            model: None,
            tools_only: false,
        })
        .await
        .expect("list");
    let _ = format_traces_table(&all_traces);

    proxy.shutdown().await.expect("proxy shutdown");
    mock.shutdown().await.expect("mock shutdown");
    let _ = h_tx.send(());
    let _ = h_handle.await;
    let _ = bt_tx.send(());
    let _ = bt_handle.await;
}

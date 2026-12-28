use assert_cmd::Command;
use llmtap::{
    execute_benchmark, parse_prompts_jsonl, spawn_mock_server, BenchReport, BenchTarget,
    MockServerConfig,
};
use predicates::prelude::*;

#[tokio::test]
async fn bench_e2e_against_two_mock_servers_verifies_markdown_and_json_reports() {
    // SPEC Section 8: two mock backends with differing TTFT/speeds (50 ms vs 150 ms)
    let fast_mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-fast".to_string(),
        ttft_ms: 50,
        tok_per_sec: 80,
        fail_every: 0,
        emit_tool_call: true,
        allow_lan: false,
    })
    .await
    .expect("fast mock starts");
    let slow_mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "mock-slow".to_string(),
        ttft_ms: 150,
        tok_per_sec: 30,
        fail_every: 0,
        emit_tool_call: true,
        allow_lan: false,
    })
    .await
    .expect("slow mock starts");

    let dir = tempfile::tempdir().expect("tempdir");
    let out_md = dir.path().join("ab-report.md");
    let out_json = dir.path().join("ab-results.json");
    let prompts_path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/prompts.jsonl");
    let bin = env!("CARGO_BIN_EXE_llmtap");

    let fast_spec = format!("fast={},mock-fast", fast_mock.base_url());
    let slow_spec = format!("slow={},mock-slow", slow_mock.base_url());

    // Run compiled binary CLI in a blocking task so the in-process mock servers keep serving.
    let md_arg = out_md.clone();
    let json_arg = out_json.clone();
    tokio::task::spawn_blocking(move || {
        Command::new(bin)
            .args([
                "bench",
                "--prompts",
                prompts_path,
                "--target",
                &fast_spec,
                "--target",
                &slow_spec,
                "--warmup",
                "1",
                "--runs",
                "2",
                "--out-md",
                md_arg.to_str().expect("utf8 md path"),
                "--out-json",
                json_arg.to_str().expect("utf8 json path"),
            ])
            .assert()
            .success()
            .stdout(predicate::str::contains("fast"))
            .stdout(predicate::str::contains("slow"))
            .stdout(predicate::str::contains("mock-fast"))
            .stdout(predicate::str::contains("mock-slow"))
            .stdout(predicate::str::contains("100.0% (4/4)"));
    })
    .await
    .expect("cli bench task joins");

    // Verify JSON report structure & accurate relative speed/TTFT/pass rates.
    let json_raw = std::fs::read_to_string(&out_json).expect("read ab-results.json");
    let report: BenchReport = serde_json::from_str(&json_raw).expect("parse BenchReport JSON");
    assert_eq!(report.warmup, 1);
    assert_eq!(report.runs_per_prompt, 2);
    assert_eq!(report.targets.len(), 2);
    assert_eq!(report.prompts.len(), 6);

    let fast = &report.targets[0];
    let slow = &report.targets[1];
    assert_eq!(fast.name, "fast");
    assert_eq!(slow.name, "slow");
    assert_eq!(fast.failed_runs, 0);
    assert_eq!(slow.failed_runs, 0);
    assert_eq!(fast.successful_runs, 12);
    assert_eq!(slow.successful_runs, 12);

    let fast_ttft = fast.median_ttft_ms.expect("fast ttft");
    let slow_ttft = slow.median_ttft_ms.expect("slow ttft");
    let fast_p95 = fast.p95_ttft_ms.expect("fast p95");
    let slow_p95 = slow.p95_ttft_ms.expect("slow p95");
    assert!(
        fast_ttft >= 40.0,
        "expected fast ttft >= 40, got {fast_ttft}"
    );
    assert!(
        slow_ttft >= 135.0,
        "expected slow ttft >= 135, got {slow_ttft}"
    );
    assert!(
        fast_ttft < slow_ttft,
        "expected fast ({fast_ttft}ms) < slow ({slow_ttft}ms)"
    );
    assert!(fast_p95 >= fast_ttft);
    assert!(slow_p95 >= slow_ttft);

    let fast_tps = fast.median_tok_per_sec.expect("fast tps");
    let slow_tps = slow.median_tok_per_sec.expect("slow tps");
    assert!(
        fast_tps > slow_tps,
        "expected fast tok/s ({fast_tps}) > slow tok/s ({slow_tps})"
    );

    assert_eq!(fast.json_checks_passed, 4);
    assert_eq!(fast.json_checks_total, 4);
    assert_eq!(fast.json_pass_rate, Some(1.0));
    assert_eq!(slow.json_pass_rate, Some(1.0));
    assert_eq!(fast.tool_checks_passed, 4);
    assert_eq!(fast.tool_checks_total, 4);
    assert_eq!(fast.tool_pass_rate, Some(1.0));
    assert_eq!(slow.tool_pass_rate, Some(1.0));

    // Verify Markdown report captures faster backend, pass rates, prompt IDs, and side-by-side outputs.
    let md = std::fs::read_to_string(&out_md).expect("read ab-report.md");
    assert!(md.contains("# llmtap A/B Benchmark Report"));
    assert!(md.contains("## Summary Comparison"));
    assert!(md.contains("## Side-by-Side Prompt Outputs"));
    assert!(md.contains("`mock-fast`"));
    assert!(md.contains("`mock-slow`"));
    assert!(md.contains("100.0% (4/4)"));
    for prompt_id in [
        "summarize_panic",
        "json_extract",
        "tool_weather",
        "tool_calc",
        "json_status",
        "short_code",
    ] {
        assert!(
            md.contains(prompt_id),
            "missing prompt id {prompt_id} in report"
        );
    }
    assert!(md.contains("Ada"));
    assert!(md.contains("get_weather"));
    assert!(md.contains("Tunis"));
    assert!(md.contains("calculate"));
    assert!(md.contains("sum"));

    fast_mock.shutdown().await.expect("fast mock shutdown");
    slow_mock.shutdown().await.expect("slow mock shutdown");
}

#[tokio::test]
async fn bench_distinguishes_tool_call_pass_rates_across_targets() {
    let tool_mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "with-tools".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: true,
        allow_lan: false,
    })
    .await
    .expect("tool mock starts");
    let text_mock = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "no-tools".to_string(),
        ttft_ms: 0,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("text mock starts");

    let prompts = parse_prompts_jsonl(include_str!("../examples/prompts.jsonl"))
        .expect("example prompts parse");
    let targets = vec![
        BenchTarget {
            name: "tool_ok".to_string(),
            base_url: tool_mock.base_url(),
            model: "with-tools".to_string(),
        },
        BenchTarget {
            name: "no_tool".to_string(),
            base_url: text_mock.base_url(),
            model: "no-tools".to_string(),
        },
    ];

    let report = execute_benchmark(&prompts, &targets, 0, 1, "prompts.jsonl".to_string())
        .await
        .expect("benchmark executes");
    assert_eq!(report.targets[0].tool_pass_rate, Some(1.0));
    assert_eq!(report.targets[1].tool_pass_rate, Some(0.0));
    assert_eq!(report.targets[0].json_pass_rate, Some(1.0));
    assert_eq!(report.targets[1].json_pass_rate, Some(1.0));

    tool_mock.shutdown().await.expect("tool mock shutdown");
    text_mock.shutdown().await.expect("text mock shutdown");
}

#[test]
fn bench_cli_rejects_invalid_target_specs_single_target_and_zero_runs() {
    let bin = env!("CARGO_BIN_EXE_llmtap");
    let prompts_path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/prompts.jsonl");

    Command::new(bin)
        .args([
            "bench",
            "--prompts",
            prompts_path,
            "--target",
            "only=http://127.0.0.1:11434,m1",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("at least 2"));

    Command::new(bin)
        .args([
            "bench",
            "--prompts",
            prompts_path,
            "--target",
            "bad-spec",
            "--target",
            "b=http://127.0.0.1:11435,m2",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("name=base_url,model"));

    Command::new(bin)
        .args([
            "bench",
            "--prompts",
            prompts_path,
            "--target",
            "a=http://127.0.0.1:11434,m1",
            "--target",
            "b=http://127.0.0.1:11435,m2",
            "--runs",
            "0",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--runs must be at least 1"));
}

#[tokio::test]
async fn bench_handles_upstream_post_done_eof_hang_cleanly() {
    use std::time::{Duration, Instant};

    use axum::body::Body;
    use axum::http::{header, StatusCode};
    use axum::response::Response;
    use axum::routing::post;
    use axum::Router;
    use bytes::Bytes;
    use futures_util::{stream, StreamExt};
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;

    let normal = spawn_mock_server(MockServerConfig {
        bind: "127.0.0.1:0".to_string(),
        model: "normal-model".to_string(),
        ttft_ms: 10,
        tok_per_sec: 1000,
        fail_every: 0,
        emit_tool_call: false,
        allow_lan: false,
    })
    .await
    .expect("normal mock starts");

    let hang_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind hang");
    let hang_addr = hang_listener.local_addr().expect("hang addr");
    let hang_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let initial = stream::iter(vec![
                Ok::<Bytes, std::io::Error>(Bytes::from_static(
                    b"data: {\"id\":\"hang-1\",\"model\":\"hang-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done-payload\"}}]}\n\n",
                )),
                Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n")),
            ]);
            let trailing = stream::once(async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok::<Bytes, std::io::Error>(Bytes::new())
            });
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .body(Body::from_stream(initial.chain(trailing)))
                .expect("sse response")
        }),
    );
    let (h_tx, h_rx) = oneshot::channel::<()>();
    let h_handle = tokio::spawn(async move {
        let _ = axum::serve(hang_listener, hang_app)
            .with_graceful_shutdown(async move {
                let _ = h_rx.await;
            })
            .await;
    });

    let prompts = parse_prompts_jsonl(r#"{"id":"p1","prompt":"hello"}"#).expect("prompt parses");
    let targets = vec![
        BenchTarget {
            name: "normal".to_string(),
            base_url: normal.base_url(),
            model: "normal-model".to_string(),
        },
        BenchTarget {
            name: "hanging".to_string(),
            base_url: format!("http://{hang_addr}"),
            model: "hang-model".to_string(),
        },
    ];

    let start = Instant::now();
    let report = tokio::time::timeout(
        Duration::from_secs(4),
        execute_benchmark(&prompts, &targets, 0, 1, "inline".to_string()),
    )
    .await
    .expect("benchmark must finish promptly even when upstream hangs after [DONE]")
    .expect("benchmark succeeds");
    let elapsed = start.elapsed();

    assert!(
        elapsed < Duration::from_secs(2),
        "expected post-[DONE] grace to finish in <2s, took {elapsed:?}"
    );
    assert_eq!(report.targets[0].failed_runs, 0);
    assert_eq!(report.targets[1].failed_runs, 0);
    assert!(report.targets[1].median_ttft_ms.is_some());
    assert_eq!(report.prompts[0].results[1].sample_output, "done-payload");

    normal.shutdown().await.expect("normal shutdown");
    let _ = h_tx.send(());
    let _ = h_handle.await;
}

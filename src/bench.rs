use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

use chrono::Utc;
use reqwest::header;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::cli::BenchArgs;
use crate::error::{LlmtapError, Result};
use crate::router::{compute_prompt_bytes, join_url};
use crate::sse::{
    compute_percentile, estimate_tokens_from_bytes, extract_non_streaming_tool_calls,
    select_primary_choice, AssembledToolCall, SseCollector,
};
use crate::storage::HEADER_CACHE_BYPASS;

const BENCH_HEADER_TIMEOUT: Duration = Duration::from_secs(60);
const BENCH_CHUNK_TIMEOUT: Duration = Duration::from_secs(60);
const BENCH_POST_DONE_EOF_GRACE: Duration = Duration::from_millis(250);
const BENCH_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const BENCH_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_BENCH_ERROR_BYTES: usize = 64 * 1024;
const MAX_BENCH_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// Single benchmark case loaded from a JSONL prompt suite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchPrompt {
    pub id: String,
    #[serde(default)]
    pub messages: Option<Vec<Value>>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub expect_json: bool,
    #[serde(default)]
    pub expect_tool: Option<String>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
}

impl BenchPrompt {
    /// Returns a human-readable prompt summary for reports.
    pub fn display_prompt(&self) -> String {
        if let Some(ref p) = self.prompt {
            return p.clone();
        }
        if let Some(ref messages) = self.messages {
            if let Some(user_content) = messages.iter().rev().find_map(|m| {
                if m.get("role").and_then(Value::as_str) == Some("user") {
                    m.get("content").and_then(Value::as_str)
                } else {
                    None
                }
            }) {
                return user_content.to_string();
            }
            return messages
                .iter()
                .filter_map(|m| m.get("content").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(" ");
        }
        String::new()
    }

    /// Synthesizes OpenAI `messages` array from either `messages` or legacy `prompt`.
    pub fn build_chat_messages(&self) -> Vec<Value> {
        if let Some(ref messages) = self.messages {
            return messages.clone();
        }
        let content = self.prompt.as_deref().unwrap_or("");
        vec![json!({
            "role": "user",
            "content": content
        })]
    }
}

/// Parsed `--target <name=base_url,model>` benchmark specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchTarget {
    pub name: String,
    pub base_url: String,
    pub model: String,
}

/// Parses a JSONL string into validated [`BenchPrompt`] entries.
pub fn parse_prompts_jsonl(raw: &str) -> Result<Vec<BenchPrompt>> {
    let mut prompts = Vec::new();
    let mut seen_ids = HashSet::new();

    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        let prompt: BenchPrompt = serde_json::from_str(trimmed).map_err(|err| {
            LlmtapError::BadRequest(format!("invalid JSONL on line {line_no}: {err}"))
        })?;

        if prompt.id.trim().is_empty() {
            return Err(LlmtapError::BadRequest(format!(
                "prompt on line {line_no} has an empty 'id'"
            )));
        }
        if !seen_ids.insert(prompt.id.clone()) {
            return Err(LlmtapError::BadRequest(format!(
                "duplicate prompt id '{}' on line {line_no}",
                prompt.id
            )));
        }

        let has_messages = prompt.messages.as_ref().is_some_and(|m| !m.is_empty());
        let has_prompt = prompt.prompt.as_ref().is_some_and(|p| !p.trim().is_empty());
        if !has_messages && !has_prompt {
            return Err(LlmtapError::BadRequest(format!(
                "prompt '{}' (line {line_no}) must define non-empty 'messages' or 'prompt'",
                prompt.id
            )));
        }

        prompts.push(prompt);
    }

    if prompts.is_empty() {
        return Err(LlmtapError::BadRequest(
            "prompts JSONL suite is empty".to_string(),
        ));
    }

    Ok(prompts)
}

/// Loads and validates a JSONL prompt suite from disk.
pub fn load_prompts_jsonl(path: &Path) -> Result<Vec<BenchPrompt>> {
    let raw = std::fs::read_to_string(path).map_err(|err| {
        LlmtapError::BadRequest(format!(
            "failed to read prompts file '{}': {err}",
            path.display()
        ))
    })?;
    parse_prompts_jsonl(&raw)
}

/// Parses a single `--target <name=base_url,model>` specification.
pub fn parse_target_spec(spec: &str) -> Result<BenchTarget> {
    let expected = "expected format: name=base_url,model";
    let (name_raw, rest) = spec.split_once('=').ok_or_else(|| {
        LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (missing '='; {expected})"
        ))
    })?;
    let (url_raw, model_raw) = rest.split_once(',').ok_or_else(|| {
        LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (missing ','; {expected})"
        ))
    })?;

    let name = name_raw.trim();
    let base_url = url_raw.trim();
    let model = model_raw.trim();

    if name.is_empty() {
        return Err(LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (empty target name; {expected})"
        )));
    }
    let host_part = base_url
        .strip_prefix("http://")
        .or_else(|| base_url.strip_prefix("https://"));
    if !host_part.is_some_and(|h| !h.trim().is_empty()) {
        return Err(LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (base_url '{base_url}' must start with http:// or https:// with a host; {expected})"
        )));
    }
    if model.is_empty() {
        return Err(LlmtapError::BadRequest(format!(
            "invalid --target '{spec}' (empty model name; {expected})"
        )));
    }

    Ok(BenchTarget {
        name: name.to_string(),
        base_url: base_url.trim_end_matches('/').to_string(),
        model: model.to_string(),
    })
}

/// Parses all `--target` arguments, requiring at least 2 distinct targets.
pub fn parse_targets(specs: &[String]) -> Result<Vec<BenchTarget>> {
    if specs.len() < 2 {
        return Err(LlmtapError::BadRequest(format!(
            "benchmark requires at least 2 --target specs (got {})",
            specs.len()
        )));
    }

    let mut targets = Vec::with_capacity(specs.len());
    let mut seen_names = HashSet::new();
    for spec in specs {
        let target = parse_target_spec(spec)?;
        if !seen_names.insert(target.name.clone()) {
            return Err(LlmtapError::BadRequest(format!(
                "duplicate --target name '{}'",
                target.name
            )));
        }
        targets.push(target);
    }

    Ok(targets)
}

/// Validates that `text` is valid JSON, optionally wrapped in a single Markdown code fence.
pub fn validate_json_output(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if serde_json::from_str::<Value>(trimmed).is_ok() {
        return true;
    }
    if let Some(inner) = strip_markdown_code_fence(trimmed) {
        return serde_json::from_str::<Value>(inner).is_ok();
    }
    false
}

fn strip_markdown_code_fence(text: &str) -> Option<&str> {
    let without_open = text.strip_prefix("```")?;
    let after_lang = without_open.find('\n')?;
    let lang = without_open[..after_lang].trim();
    if !lang.is_empty() && !lang.eq_ignore_ascii_case("json") {
        return None;
    }
    let body = &without_open[after_lang + 1..];
    let inner = body.strip_suffix("```")?.trim();
    (!inner.is_empty()).then_some(inner)
}

/// Returns `true` iff at least one reassembled tool call matches `expected_tool` with valid JSON
/// arguments.
pub fn validate_tool_call(tool_calls: &[AssembledToolCall], expected_tool: &str) -> bool {
    tool_calls
        .iter()
        .any(|tc| tc.function.name == expected_tool && tc.arguments_valid_json)
}

/// Measurements captured for a single benchmark iteration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchRunResult {
    pub run_index: usize,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub tok_per_sec: Option<f64>,
    pub completion_chars: usize,
    pub completion_tokens: u64,
    pub assembled_text: String,
    pub tool_calls: Vec<AssembledToolCall>,
    pub json_valid: Option<bool>,
    pub tool_matched: Option<bool>,
    pub error: Option<String>,
}

/// Aggregated metrics and representative output for one `(prompt, target)` pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptTargetResult {
    pub target_name: String,
    pub model: String,
    pub median_ttft_ms: Option<f64>,
    pub p95_ttft_ms: Option<f64>,
    pub median_tok_per_sec: Option<f64>,
    pub median_total_ms: Option<f64>,
    pub avg_completion_chars: f64,
    pub avg_completion_tokens: f64,
    pub json_pass_rate: Option<f64>,
    pub tool_pass_rate: Option<f64>,
    pub sample_output: String,
    pub sample_tool_calls: Vec<AssembledToolCall>,
    pub runs: Vec<BenchRunResult>,
}

/// Side-by-side results for a single prompt across all benchmark targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptComparison {
    pub prompt_id: String,
    pub prompt_preview: String,
    pub expect_json: bool,
    pub expect_tool: Option<String>,
    pub results: Vec<PromptTargetResult>,
}

/// Aggregate benchmark metrics across all prompts and runs for a single target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetSummary {
    pub name: String,
    pub base_url: String,
    pub model: String,
    pub total_runs: usize,
    pub successful_runs: usize,
    pub failed_runs: usize,
    pub median_ttft_ms: Option<f64>,
    pub p95_ttft_ms: Option<f64>,
    pub median_tok_per_sec: Option<f64>,
    pub median_total_ms: Option<f64>,
    pub avg_completion_chars: f64,
    pub avg_completion_tokens: f64,
    pub json_checks_passed: usize,
    pub json_checks_total: usize,
    pub json_pass_rate: Option<f64>,
    pub tool_checks_passed: usize,
    pub tool_checks_total: usize,
    pub tool_pass_rate: Option<f64>,
}

/// Complete A/B benchmark report serialized to `--out-json` and rendered to `--out-md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    pub generated_at: String,
    pub prompts_source: String,
    pub warmup: usize,
    pub runs_per_prompt: usize,
    pub targets: Vec<TargetSummary>,
    pub prompts: Vec<PromptComparison>,
}

fn build_request_payload(prompt: &BenchPrompt, model: &str) -> Value {
    let mut obj = Map::new();
    obj.insert("model".to_string(), Value::String(model.to_string()));
    obj.insert(
        "messages".to_string(),
        Value::Array(prompt.build_chat_messages()),
    );
    obj.insert("stream".to_string(), Value::Bool(true));
    obj.insert(
        "stream_options".to_string(),
        json!({ "include_usage": true }),
    );
    if let Some(ref tools) = prompt.tools {
        obj.insert("tools".to_string(), Value::Array(tools.clone()));
    }
    if let Some(temp) = prompt.temperature {
        if let Some(num) = serde_json::Number::from_f64(temp) {
            obj.insert("temperature".to_string(), Value::Number(num));
        }
    }
    if let Some(max_tokens) = prompt.max_tokens {
        obj.insert("max_tokens".to_string(), Value::from(max_tokens));
    }
    Value::Object(obj)
}

async fn read_bounded_error_body(
    mut resp: reqwest::Response,
    max_bytes: usize,
    timeout: Duration,
) -> (String, bool) {
    let mut buf = Vec::new();
    let timed_out = tokio::time::timeout(timeout, async {
        while let Ok(Some(chunk)) = resp.chunk().await {
            let remaining = max_bytes.saturating_sub(buf.len());
            if remaining == 0 {
                break;
            }
            let to_copy = chunk.len().min(remaining);
            buf.extend_from_slice(&chunk[..to_copy]);
            if buf.len() >= max_bytes {
                break;
            }
        }
    })
    .await
    .is_err();

    (String::from_utf8_lossy(&buf).into_owned(), timed_out)
}

async fn read_bounded_json_body(
    mut resp: reqwest::Response,
    max_bytes: usize,
    timeout: Duration,
) -> std::result::Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let res = tokio::time::timeout(timeout, async {
        loop {
            match resp.chunk().await {
                Ok(Some(chunk)) => {
                    if buf.len().saturating_add(chunk.len()) > max_bytes {
                        return Err(format!("body exceeded {max_bytes} byte limit"));
                    }
                    buf.extend_from_slice(&chunk);
                }
                Ok(None) => return Ok(()),
                Err(err) => return Err(format!("body read error: {err}")),
            }
        }
    })
    .await;

    match res {
        Ok(Ok(())) => Ok(buf),
        Ok(Err(msg)) => Err(msg),
        Err(_) => Err("body read timeout".to_string()),
    }
}

async fn run_single_iteration(
    client: &reqwest::Client,
    target: &BenchTarget,
    prompt: &BenchPrompt,
    run_index: usize,
) -> BenchRunResult {
    run_single_iteration_with_timeouts(
        client,
        target,
        prompt,
        run_index,
        BENCH_HEADER_TIMEOUT,
        BENCH_CHUNK_TIMEOUT,
    )
    .await
}

async fn run_single_iteration_with_timeouts(
    client: &reqwest::Client,
    target: &BenchTarget,
    prompt: &BenchPrompt,
    run_index: usize,
    header_timeout: Duration,
    chunk_timeout: Duration,
) -> BenchRunResult {
    let url = join_url(&target.base_url, "/v1/chat/completions");
    let payload = build_request_payload(prompt, &target.model);
    let prompt_bytes = compute_prompt_bytes(&payload);
    let req_start = Instant::now();

    let send_res = tokio::time::timeout(
        header_timeout,
        client
            .post(&url)
            .header(HEADER_CACHE_BYPASS, "1")
            .json(&payload)
            .send(),
    )
    .await;

    let mut resp = match send_res {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => {
            return failed_run(
                run_index,
                req_start.elapsed().as_secs_f64() * 1000.0,
                prompt,
                format!("request failed: {err}"),
            );
        }
        Err(_) => {
            return failed_run(
                run_index,
                req_start.elapsed().as_secs_f64() * 1000.0,
                prompt,
                "timed out waiting for response headers".to_string(),
            );
        }
    };

    let status = resp.status();
    if !status.is_success() {
        let (body, timed_out) =
            read_bounded_error_body(resp, MAX_BENCH_ERROR_BYTES, chunk_timeout).await;
        let trimmed = body.trim();
        let detail = if timed_out {
            if trimmed.is_empty() {
                "(error body timed out)".to_string()
            } else {
                format!("{trimmed} (error body timed out)")
            }
        } else {
            trimmed.to_string()
        };
        return failed_run(
            run_index,
            req_start.elapsed().as_secs_f64() * 1000.0,
            prompt,
            format!("HTTP {}: {}", status.as_u16(), detail),
        );
    }

    let is_json = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("json"));

    let (ttft_ms, total_ms, tok_per_sec, completion_tokens, assembled_text, tool_calls) = if is_json
    {
        let bytes =
            match read_bounded_json_body(resp, MAX_BENCH_RESPONSE_BYTES, chunk_timeout).await {
                Ok(b) => b,
                Err(msg) => {
                    return failed_run(
                        run_index,
                        req_start.elapsed().as_secs_f64() * 1000.0,
                        prompt,
                        msg,
                    );
                }
            };
        let elapsed_ms = req_start.elapsed().as_secs_f64() * 1000.0;
        let parsed: Value = match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(err) => {
                return failed_run(
                    run_index,
                    elapsed_ms,
                    prompt,
                    format!("invalid JSON response: {err}"),
                );
            }
        };
        let choice = select_primary_choice(&parsed);
        let text = choice
            .and_then(|c| {
                c.pointer("/message/content")
                    .and_then(Value::as_str)
                    .or_else(|| c.get("text").and_then(Value::as_str))
            })
            .unwrap_or("")
            .to_string();
        let tcs = extract_non_streaming_tool_calls(&parsed);
        let tc_bytes: usize = tcs
            .iter()
            .map(|tc| tc.function.name.len() + tc.function.arguments.len())
            .sum();
        let completion_tokens = parsed
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| estimate_tokens_from_bytes(text.len() + tc_bytes));
        let tps = if completion_tokens > 0 && elapsed_ms > 0.0 {
            let rate = completion_tokens as f64 / (elapsed_ms / 1000.0);
            rate.is_finite().then_some(rate)
        } else {
            None
        };
        (
            Some(elapsed_ms),
            elapsed_ms,
            tps,
            completion_tokens,
            text,
            tcs,
        )
    } else {
        let mut collector = SseCollector::new(req_start, prompt_bytes);
        let mut timed_out = false;
        loop {
            let wait = if collector.is_done() {
                chunk_timeout.min(BENCH_POST_DONE_EOF_GRACE)
            } else {
                chunk_timeout
            };
            match tokio::time::timeout(wait, resp.chunk()).await {
                Ok(Ok(Some(chunk))) => {
                    if !chunk.is_empty() {
                        collector.push_chunk(&chunk);
                    }
                }
                Ok(Ok(None)) => break,
                Ok(Err(err)) => {
                    return failed_run(
                        run_index,
                        req_start.elapsed().as_secs_f64() * 1000.0,
                        prompt,
                        format!("stream read error: {err}"),
                    );
                }
                Err(_) => {
                    timed_out = true;
                    break;
                }
            }
        }
        let summary = collector.finish();
        if timed_out && !summary.saw_done {
            return failed_run(
                run_index,
                summary.total_ms,
                prompt,
                "stream chunk timeout".to_string(),
            );
        }
        (
            summary.ttft_ms,
            summary.total_ms,
            summary.tok_per_sec,
            summary.completion_tokens,
            summary.assembled_text,
            summary.tool_calls,
        )
    };

    let completion_chars = if !assembled_text.is_empty() {
        assembled_text.chars().count()
    } else {
        tool_calls
            .iter()
            .map(|tc| tc.function.name.chars().count() + tc.function.arguments.chars().count())
            .sum()
    };

    let json_valid = prompt
        .expect_json
        .then(|| validate_json_output(&assembled_text));
    let tool_matched = prompt
        .expect_tool
        .as_deref()
        .map(|expected| validate_tool_call(&tool_calls, expected));

    BenchRunResult {
        run_index,
        ttft_ms,
        total_ms,
        tok_per_sec,
        completion_chars,
        completion_tokens,
        assembled_text,
        tool_calls,
        json_valid,
        tool_matched,
        error: None,
    }
}

fn failed_run(
    run_index: usize,
    total_ms: f64,
    prompt: &BenchPrompt,
    error: String,
) -> BenchRunResult {
    BenchRunResult {
        run_index,
        ttft_ms: None,
        total_ms,
        tok_per_sec: None,
        completion_chars: 0,
        completion_tokens: 0,
        assembled_text: String::new(),
        tool_calls: Vec::new(),
        json_valid: prompt.expect_json.then_some(false),
        tool_matched: prompt.expect_tool.as_ref().map(|_| false),
        error: Some(error),
    }
}

fn pass_rate(checks: &[bool]) -> Option<f64> {
    if checks.is_empty() {
        None
    } else {
        let passed = checks.iter().filter(|&&ok| ok).count();
        Some(passed as f64 / checks.len() as f64)
    }
}

fn aggregate_prompt_target(target: &BenchTarget, runs: Vec<BenchRunResult>) -> PromptTargetResult {
    let ok_runs: Vec<&BenchRunResult> = runs.iter().filter(|r| r.error.is_none()).collect();
    let ttfts: Vec<f64> = ok_runs.iter().filter_map(|r| r.ttft_ms).collect();
    let tps: Vec<f64> = ok_runs.iter().filter_map(|r| r.tok_per_sec).collect();
    let totals: Vec<f64> = ok_runs.iter().map(|r| r.total_ms).collect();

    let avg_completion_chars = if ok_runs.is_empty() {
        0.0
    } else {
        ok_runs
            .iter()
            .map(|r| r.completion_chars as f64)
            .sum::<f64>()
            / ok_runs.len() as f64
    };
    let avg_completion_tokens = if ok_runs.is_empty() {
        0.0
    } else {
        ok_runs
            .iter()
            .map(|r| r.completion_tokens as f64)
            .sum::<f64>()
            / ok_runs.len() as f64
    };

    let json_checks: Vec<bool> = runs.iter().filter_map(|r| r.json_valid).collect();
    let tool_checks: Vec<bool> = runs.iter().filter_map(|r| r.tool_matched).collect();

    let sample = ok_runs.first().copied().or_else(|| runs.first());
    let sample_output = match sample {
        Some(r) if r.error.is_none() => r.assembled_text.clone(),
        Some(r) => format!("ERROR: {}", r.error.as_deref().unwrap_or("unknown")),
        None => String::new(),
    };
    let sample_tool_calls = sample.map(|r| r.tool_calls.clone()).unwrap_or_default();

    PromptTargetResult {
        target_name: target.name.clone(),
        model: target.model.clone(),
        median_ttft_ms: compute_percentile(&ttfts, 0.50),
        p95_ttft_ms: compute_percentile(&ttfts, 0.95),
        median_tok_per_sec: compute_percentile(&tps, 0.50),
        median_total_ms: compute_percentile(&totals, 0.50),
        avg_completion_chars,
        avg_completion_tokens,
        json_pass_rate: pass_rate(&json_checks),
        tool_pass_rate: pass_rate(&tool_checks),
        sample_output,
        sample_tool_calls,
        runs,
    }
}

fn aggregate_target_summary(target: &BenchTarget, all_runs: &[&BenchRunResult]) -> TargetSummary {
    let ok_runs: Vec<&BenchRunResult> = all_runs
        .iter()
        .copied()
        .filter(|r| r.error.is_none())
        .collect();
    let ttfts: Vec<f64> = ok_runs.iter().filter_map(|r| r.ttft_ms).collect();
    let tps: Vec<f64> = ok_runs.iter().filter_map(|r| r.tok_per_sec).collect();
    let totals: Vec<f64> = ok_runs.iter().map(|r| r.total_ms).collect();

    let avg_completion_chars = if ok_runs.is_empty() {
        0.0
    } else {
        ok_runs
            .iter()
            .map(|r| r.completion_chars as f64)
            .sum::<f64>()
            / ok_runs.len() as f64
    };
    let avg_completion_tokens = if ok_runs.is_empty() {
        0.0
    } else {
        ok_runs
            .iter()
            .map(|r| r.completion_tokens as f64)
            .sum::<f64>()
            / ok_runs.len() as f64
    };

    let json_checks: Vec<bool> = all_runs.iter().filter_map(|r| r.json_valid).collect();
    let json_checks_passed = json_checks.iter().filter(|&&ok| ok).count();
    let tool_checks: Vec<bool> = all_runs.iter().filter_map(|r| r.tool_matched).collect();
    let tool_checks_passed = tool_checks.iter().filter(|&&ok| ok).count();

    TargetSummary {
        name: target.name.clone(),
        base_url: target.base_url.clone(),
        model: target.model.clone(),
        total_runs: all_runs.len(),
        successful_runs: ok_runs.len(),
        failed_runs: all_runs.len().saturating_sub(ok_runs.len()),
        median_ttft_ms: compute_percentile(&ttfts, 0.50),
        p95_ttft_ms: compute_percentile(&ttfts, 0.95),
        median_tok_per_sec: compute_percentile(&tps, 0.50),
        median_total_ms: compute_percentile(&totals, 0.50),
        avg_completion_chars,
        avg_completion_tokens,
        json_checks_passed,
        json_checks_total: json_checks.len(),
        json_pass_rate: pass_rate(&json_checks),
        tool_checks_passed,
        tool_checks_total: tool_checks.len(),
        tool_pass_rate: pass_rate(&tool_checks),
    }
}

/// Runs warmup and measured streaming benchmark iterations across all targets and prompts.
pub async fn execute_benchmark(
    prompts: &[BenchPrompt],
    targets: &[BenchTarget],
    warmup: usize,
    runs: usize,
    prompts_source: String,
) -> Result<BenchReport> {
    if runs == 0 {
        return Err(LlmtapError::BadRequest(
            "--runs must be at least 1".to_string(),
        ));
    }
    if targets.len() < 2 {
        return Err(LlmtapError::BadRequest(
            "benchmark requires at least 2 targets".to_string(),
        ));
    }
    if prompts.is_empty() {
        return Err(LlmtapError::BadRequest(
            "prompts suite must not be empty".to_string(),
        ));
    }

    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .connect_timeout(BENCH_CONNECT_TIMEOUT)
        .pool_idle_timeout(BENCH_POOL_IDLE_TIMEOUT)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let mut matrix: Vec<Vec<PromptTargetResult>> = prompts
        .iter()
        .map(|_| Vec::with_capacity(targets.len()))
        .collect();

    for target in targets {
        for (p_idx, prompt) in prompts.iter().enumerate() {
            for _ in 0..warmup {
                let _ = run_single_iteration(&client, target, prompt, 0).await;
            }
            let mut prompt_runs = Vec::with_capacity(runs);
            for run_idx in 1..=runs {
                prompt_runs.push(run_single_iteration(&client, target, prompt, run_idx).await);
            }
            matrix[p_idx].push(aggregate_prompt_target(target, prompt_runs));
        }
    }

    let mut summaries = Vec::with_capacity(targets.len());
    for (t_idx, target) in targets.iter().enumerate() {
        let mut all_runs = Vec::new();
        for prompt_results in &matrix {
            if let Some(res) = prompt_results.get(t_idx) {
                for run in &res.runs {
                    all_runs.push(run);
                }
            }
        }
        summaries.push(aggregate_target_summary(target, &all_runs));
    }

    let comparisons: Vec<PromptComparison> = prompts
        .iter()
        .zip(matrix)
        .map(|(prompt, results)| PromptComparison {
            prompt_id: prompt.id.clone(),
            prompt_preview: prompt.display_prompt(),
            expect_json: prompt.expect_json,
            expect_tool: prompt.expect_tool.clone(),
            results,
        })
        .collect();

    Ok(BenchReport {
        generated_at: Utc::now().to_rfc3339(),
        prompts_source,
        warmup,
        runs_per_prompt: runs,
        targets: summaries,
        prompts: comparisons,
    })
}

fn fmt_opt_ms(v: Option<f64>) -> String {
    v.map(|ms| format!("{ms:.1}ms"))
        .unwrap_or_else(|| "n/a".to_string())
}

fn fmt_opt_tps(v: Option<f64>) -> String {
    v.map(|tps| format!("{tps:.1}"))
        .unwrap_or_else(|| "n/a".to_string())
}

fn fmt_opt_rate(rate: Option<f64>, passed: Option<usize>, total: Option<usize>) -> String {
    match (rate, passed, total) {
        (Some(r), Some(p), Some(t)) => format!("{:.1}% ({p}/{t})", r * 100.0),
        (Some(r), _, _) => format!("{:.1}%", r * 100.0),
        _ => "n/a".to_string(),
    }
}

fn format_sample_output(text: &str, tool_calls: &[AssembledToolCall]) -> String {
    let mut parts = Vec::new();
    if !text.trim().is_empty() {
        parts.push(text.trim().to_string());
    }
    for tc in tool_calls {
        let status = if tc.arguments_valid_json {
            ""
        } else {
            " [invalid JSON]"
        };
        parts.push(format!(
            "tool_call {}({}){}",
            tc.function.name, tc.function.arguments, status
        ));
    }
    if parts.is_empty() {
        "(empty)".to_string()
    } else {
        parts.join("\n")
    }
}

fn escape_md_cell(raw: &str) -> String {
    raw.replace('\r', "")
        .replace('|', "\\|")
        .replace('\n', "<br>")
}

fn escape_md_code(raw: &str) -> String {
    raw.replace('\r', "")
        .replace('\n', " ")
        .replace('|', "\\|")
        .replace('`', "\\`")
}

/// Formats a crisp aligned terminal summary table across all benchmark targets.
pub fn format_terminal_summary(report: &BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "llmtap A/B Benchmark Summary ({} prompt(s), warmup={}, runs={})",
        report.prompts.len(),
        report.warmup,
        report.runs_per_prompt
    );
    let _ = writeln!(
        out,
        "{:<14} {:<18} {:>9} {:>9} {:>9} {:>10} {:>13} {:>14} {:>14} {:>7}",
        "Target",
        "Model",
        "TTFT p50",
        "TTFT p95",
        "Tok/s",
        "Total p50",
        "Avg Len",
        "JSON Pass",
        "Tool Pass",
        "OK"
    );
    let _ = writeln!(out, "{}", "-".repeat(126));

    for target in &report.targets {
        let avg_len = format!(
            "{:.0}c/{:.0}t",
            target.avg_completion_chars, target.avg_completion_tokens
        );
        let json_pass = fmt_opt_rate(
            target.json_pass_rate,
            Some(target.json_checks_passed),
            Some(target.json_checks_total),
        );
        let tool_pass = fmt_opt_rate(
            target.tool_pass_rate,
            Some(target.tool_checks_passed),
            Some(target.tool_checks_total),
        );
        let ok = format!("{}/{}", target.successful_runs, target.total_runs);

        let _ = writeln!(
            out,
            "{:<14} {:<18} {:>9} {:>9} {:>9} {:>10} {:>13} {:>14} {:>14} {:>7}",
            target.name,
            target.model,
            fmt_opt_ms(target.median_ttft_ms),
            fmt_opt_ms(target.p95_ttft_ms),
            fmt_opt_tps(target.median_tok_per_sec),
            fmt_opt_ms(target.median_total_ms),
            avg_len,
            json_pass,
            tool_pass,
            ok,
        );
    }

    out
}

/// Renders a Markdown comparison report including summary metrics and side-by-side prompt outputs.
pub fn render_markdown_report(report: &BenchReport) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# llmtap A/B Benchmark Report\n");
    let _ = writeln!(md, "- **Generated at**: `{}`", report.generated_at);
    let _ = writeln!(md, "- **Prompts suite**: `{}`", report.prompts_source);
    let _ = writeln!(
        md,
        "- **Warmup / Measured runs**: `{} / {}`\n",
        report.warmup, report.runs_per_prompt
    );

    let _ = writeln!(md, "## Summary Comparison\n");
    let _ = writeln!(
        md,
        "| Target | Model | Median TTFT | p95 TTFT | Median tok/s | Median Total | Avg Length (chars / tok) | JSON Pass Rate | Tool Pass Rate | Runs OK |"
    );
    let _ = writeln!(
        md,
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for t in &report.targets {
        let json_pass = fmt_opt_rate(
            t.json_pass_rate,
            Some(t.json_checks_passed),
            Some(t.json_checks_total),
        );
        let tool_pass = fmt_opt_rate(
            t.tool_pass_rate,
            Some(t.tool_checks_passed),
            Some(t.tool_checks_total),
        );
        let _ = writeln!(
            md,
            "| {} | `{}` | {} | {} | {} | {} | {:.1} / {:.1} | {} | {} | {}/{} |",
            escape_md_cell(&t.name),
            escape_md_code(&t.model),
            fmt_opt_ms(t.median_ttft_ms),
            fmt_opt_ms(t.p95_ttft_ms),
            fmt_opt_tps(t.median_tok_per_sec),
            fmt_opt_ms(t.median_total_ms),
            t.avg_completion_chars,
            t.avg_completion_tokens,
            json_pass,
            tool_pass,
            t.successful_runs,
            t.total_runs,
        );
    }

    let _ = writeln!(md, "\n## Side-by-Side Prompt Outputs\n");
    for prompt in &report.prompts {
        let _ = writeln!(md, "### `{}`\n", prompt.prompt_id);
        let _ = writeln!(md, "> {}\n", prompt.prompt_preview.replace('\n', " "));
        let mut checks = Vec::new();
        if prompt.expect_json {
            checks.push("`expect_json: true`".to_string());
        }
        if let Some(ref tool) = prompt.expect_tool {
            checks.push(format!("`expect_tool: {tool}`"));
        }
        if !checks.is_empty() {
            let _ = writeln!(md, "Checks: {}\n", checks.join(", "));
        }

        // Per-prompt metrics table
        let _ = writeln!(
            md,
            "| Target | Model | Median TTFT | p95 TTFT | Median tok/s | Median Total | JSON Pass | Tool Pass |"
        );
        let _ = writeln!(
            md,
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for res in &prompt.results {
            let _ = writeln!(
                md,
                "| {} | `{}` | {} | {} | {} | {} | {} | {} |",
                escape_md_cell(&res.target_name),
                escape_md_code(&res.model),
                fmt_opt_ms(res.median_ttft_ms),
                fmt_opt_ms(res.p95_ttft_ms),
                fmt_opt_tps(res.median_tok_per_sec),
                fmt_opt_ms(res.median_total_ms),
                fmt_opt_rate(res.json_pass_rate, None, None),
                fmt_opt_rate(res.tool_pass_rate, None, None),
            );
        }

        // Side-by-side outputs table
        let _ = writeln!(md);
        let headers: Vec<String> = prompt
            .results
            .iter()
            .map(|r| {
                format!(
                    "{} (`{}`)",
                    escape_md_cell(&r.target_name),
                    escape_md_code(&r.model)
                )
            })
            .collect();
        let sep: Vec<&str> = prompt.results.iter().map(|_| "---").collect();
        let outputs: Vec<String> = prompt
            .results
            .iter()
            .map(|r| {
                escape_md_cell(&format_sample_output(
                    &r.sample_output,
                    &r.sample_tool_calls,
                ))
            })
            .collect();

        let _ = writeln!(md, "| {} |", headers.join(" | "));
        let _ = writeln!(md, "| {} |", sep.join(" | "));
        let _ = writeln!(md, "| {} |\n", outputs.join(" | "));
    }

    md
}

/// Writes optional Markdown and JSON benchmark reports to disk, creating parent directories if
/// needed.
pub fn write_reports(
    report: &BenchReport,
    out_md: Option<&Path>,
    out_json: Option<&Path>,
) -> Result<()> {
    if let Some(path) = out_md {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, render_markdown_report(report))?;
    }

    if let Some(path) = out_json {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(report)?;
        std::fs::write(path, json)?;
    }

    Ok(())
}

/// CLI entrypoint for `llmtap bench`.
pub async fn run_bench(args: BenchArgs) -> Result<BenchReport> {
    let prompts_path = args.prompts.clone();
    let prompts = tokio::task::spawn_blocking(move || load_prompts_jsonl(&prompts_path))
        .await
        .map_err(|err| LlmtapError::Internal(format!("prompt load task failed: {err}")))??;
    let targets = parse_targets(&args.target)?;
    let source = args.prompts.display().to_string();

    let report = execute_benchmark(&prompts, &targets, args.warmup, args.runs, source).await?;
    print!("{}", format_terminal_summary(&report));

    if args.out_md.is_some() || args.out_json.is_some() {
        let report_for_write = report.clone();
        let out_md = args.out_md.clone();
        let out_json = args.out_json.clone();
        tokio::task::spawn_blocking(move || {
            write_reports(&report_for_write, out_md.as_deref(), out_json.as_deref())
        })
        .await
        .map_err(|err| LlmtapError::Internal(format!("report write task failed: {err}")))??;
    }
    if let Some(ref md_path) = args.out_md {
        println!("Saved Markdown report: {}", md_path.display());
    }
    if let Some(ref json_path) = args.out_json {
        println!("Saved JSON report:     {}", json_path.display());
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_prompts_jsonl_verbatim() {
        let raw = include_str!("../examples/prompts.jsonl");
        let prompts = parse_prompts_jsonl(raw).expect("example prompts parse");
        assert_eq!(prompts.len(), 6);
        assert_eq!(prompts.iter().filter(|p| p.expect_json).count(), 2);
        assert_eq!(
            prompts.iter().filter(|p| p.expect_tool.is_some()).count(),
            2
        );
        let short_code = prompts
            .iter()
            .find(|p| p.id == "short_code")
            .expect("short_code");
        assert!(short_code.messages.is_none());
        assert_eq!(short_code.build_chat_messages().len(), 1);
        assert!(short_code.display_prompt().contains("Vec<i32>"));
    }

    #[test]
    fn rejects_malformed_duplicate_and_empty_prompts() {
        assert!(parse_prompts_jsonl("   \n\n").is_err());
        let bad_json = parse_prompts_jsonl("{not-json}").expect_err("bad json");
        assert!(bad_json.to_string().contains("line 1"));

        let dup = concat!(
            r#"{"id":"p1","prompt":"hello"}"#,
            "\n",
            r#"{"id":"p1","prompt":"world"}"#
        );
        assert!(parse_prompts_jsonl(dup)
            .expect_err("dup")
            .to_string()
            .contains("duplicate prompt id 'p1'"));

        let missing_body = r#"{"id":"empty_p"}"#;
        assert!(parse_prompts_jsonl(missing_body)
            .expect_err("missing")
            .to_string()
            .contains("messages"));
    }

    #[test]
    fn parses_valid_targets_and_rejects_bad_specs() {
        let specs = vec![
            "a=http://127.0.0.1:11434/,qwen2.5:1.5b".to_string(),
            "b=https://localhost:8081,org/model:q4_k_m".to_string(),
        ];
        let targets = parse_targets(&specs).expect("valid targets");
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].name, "a");
        assert_eq!(targets[0].base_url, "http://127.0.0.1:11434");
        assert_eq!(targets[0].model, "qwen2.5:1.5b");
        assert_eq!(targets[1].model, "org/model:q4_k_m");

        assert!(parse_targets(&[specs[0].clone()])
            .expect_err("single target")
            .to_string()
            .contains("at least 2"));
        assert!(parse_target_spec("missing_eq").is_err());
        assert!(parse_target_spec("a=http://127.0.0.1:11434").is_err());
        assert!(parse_target_spec("=http://127.0.0.1:11434,m").is_err());
        assert!(parse_target_spec("a=ftp://127.0.0.1:11434,m").is_err());
        assert!(parse_target_spec("a=http://,m").is_err());
        assert!(parse_target_spec("a=http://127.0.0.1:11434,").is_err());

        let dup = vec![
            "same=http://127.0.0.1:11434,m1".to_string(),
            "same=http://127.0.0.1:11435,m2".to_string(),
        ];
        assert!(parse_targets(&dup)
            .expect_err("dup name")
            .to_string()
            .contains("duplicate"));
    }

    #[test]
    fn validates_json_and_tool_call_outputs() {
        assert!(validate_json_output(r#"{"name":"Ada","age":36}"#));
        assert!(validate_json_output("```json\n{\"ok\":true}\n```"));
        assert!(validate_json_output("```\n[1,2,3]\n```"));
        assert!(!validate_json_output(""));
        assert!(!validate_json_output("Sure, here is plain prose."));
        assert!(!validate_json_output("```python\n{\"ok\":true}\n```"));

        let valid_tc = AssembledToolCall::from_parts(
            0,
            "c1".to_string(),
            "function".to_string(),
            "get_weather".to_string(),
            r#"{"city":"Tunis"}"#.to_string(),
        );
        let invalid_args_tc = AssembledToolCall::from_parts(
            0,
            "c2".to_string(),
            "function".to_string(),
            "get_weather".to_string(),
            "{broken".to_string(),
        );

        assert!(validate_tool_call(
            std::slice::from_ref(&valid_tc),
            "get_weather"
        ));
        assert!(!validate_tool_call(&[valid_tc], "calculate"));
        assert!(!validate_tool_call(&[invalid_args_tc], "get_weather"));
    }

    #[test]
    fn aggregates_percentiles_and_pass_rates_accurately() {
        let target = BenchTarget {
            name: "fast".to_string(),
            base_url: "http://127.0.0.1:11435".to_string(),
            model: "mock-fast".to_string(),
        };
        let runs = [
            BenchRunResult {
                run_index: 1,
                ttft_ms: Some(50.0),
                total_ms: 200.0,
                tok_per_sec: Some(60.0),
                completion_chars: 40,
                completion_tokens: 10,
                assembled_text: r#"{"ok":true}"#.to_string(),
                tool_calls: Vec::new(),
                json_valid: Some(true),
                tool_matched: None,
                error: None,
            },
            BenchRunResult {
                run_index: 2,
                ttft_ms: Some(100.0),
                total_ms: 300.0,
                tok_per_sec: Some(40.0),
                completion_chars: 60,
                completion_tokens: 20,
                assembled_text: "not json".to_string(),
                tool_calls: Vec::new(),
                json_valid: Some(false),
                tool_matched: None,
                error: None,
            },
        ];

        let refs: Vec<&BenchRunResult> = runs.iter().collect();
        let summary = aggregate_target_summary(&target, &refs);
        assert_eq!(summary.total_runs, 2);
        assert_eq!(summary.successful_runs, 2);
        assert_eq!(summary.failed_runs, 0);
        assert!((summary.median_ttft_ms.expect("p50") - 75.0).abs() < 1e-6);
        assert!((summary.p95_ttft_ms.expect("p95") - 97.5).abs() < 1e-6);
        assert!((summary.median_tok_per_sec.expect("tps") - 50.0).abs() < 1e-6);
        assert!((summary.median_total_ms.expect("total") - 250.0).abs() < 1e-6);
        assert!((summary.avg_completion_chars - 50.0).abs() < 1e-6);
        assert!((summary.avg_completion_tokens - 15.0).abs() < 1e-6);
        assert_eq!(summary.json_checks_passed, 1);
        assert_eq!(summary.json_checks_total, 2);
        assert_eq!(summary.json_pass_rate, Some(0.5));
        assert_eq!(summary.tool_pass_rate, None);
    }

    #[test]
    fn renders_terminal_summary_and_markdown_with_side_by_side_escaping() {
        let report = BenchReport {
            generated_at: "2026-12-28T00:00:00Z".to_string(),
            prompts_source: "examples/prompts.jsonl".to_string(),
            warmup: 1,
            runs_per_prompt: 2,
            targets: vec![
                TargetSummary {
                    name: "fast".to_string(),
                    base_url: "http://127.0.0.1:11435".to_string(),
                    model: "mock-fast".to_string(),
                    total_runs: 2,
                    successful_runs: 2,
                    failed_runs: 0,
                    median_ttft_ms: Some(52.3),
                    p95_ttft_ms: Some(58.0),
                    median_tok_per_sec: Some(75.2),
                    median_total_ms: Some(180.4),
                    avg_completion_chars: 42.0,
                    avg_completion_tokens: 11.0,
                    json_checks_passed: 2,
                    json_checks_total: 2,
                    json_pass_rate: Some(1.0),
                    tool_checks_passed: 0,
                    tool_checks_total: 0,
                    tool_pass_rate: None,
                },
                TargetSummary {
                    name: "slow".to_string(),
                    base_url: "http://127.0.0.1:11436".to_string(),
                    model: "mock-slow".to_string(),
                    total_runs: 2,
                    successful_runs: 2,
                    failed_runs: 0,
                    median_ttft_ms: Some(154.0),
                    p95_ttft_ms: Some(160.0),
                    median_tok_per_sec: Some(30.1),
                    median_total_ms: Some(410.0),
                    avg_completion_chars: 42.0,
                    avg_completion_tokens: 11.0,
                    json_checks_passed: 1,
                    json_checks_total: 2,
                    json_pass_rate: Some(0.5),
                    tool_checks_passed: 0,
                    tool_checks_total: 0,
                    tool_pass_rate: None,
                },
            ],
            prompts: vec![PromptComparison {
                prompt_id: "pipe_test".to_string(),
                prompt_preview: "Return a | b across two lines".to_string(),
                expect_json: true,
                expect_tool: None,
                results: vec![
                    PromptTargetResult {
                        target_name: "fast".to_string(),
                        model: "mock-fast".to_string(),
                        median_ttft_ms: Some(52.3),
                        p95_ttft_ms: Some(58.0),
                        median_tok_per_sec: Some(75.2),
                        median_total_ms: Some(180.4),
                        avg_completion_chars: 12.0,
                        avg_completion_tokens: 3.0,
                        json_pass_rate: Some(1.0),
                        tool_pass_rate: None,
                        sample_output: "line1 | col2\nline2".to_string(),
                        sample_tool_calls: Vec::new(),
                        runs: Vec::new(),
                    },
                    PromptTargetResult {
                        target_name: "slow".to_string(),
                        model: "mock-slow".to_string(),
                        median_ttft_ms: Some(154.0),
                        p95_ttft_ms: Some(160.0),
                        median_tok_per_sec: Some(30.1),
                        median_total_ms: Some(410.0),
                        avg_completion_chars: 12.0,
                        avg_completion_tokens: 3.0,
                        json_pass_rate: Some(0.5),
                        tool_pass_rate: None,
                        sample_output: "slow output".to_string(),
                        sample_tool_calls: Vec::new(),
                        runs: Vec::new(),
                    },
                ],
            }],
        };

        let term = format_terminal_summary(&report);
        assert!(term.contains("fast"));
        assert!(term.contains("mock-fast"));
        assert!(term.contains("100.0% (2/2)"));
        assert!(term.contains("50.0% (1/2)"));

        let md = render_markdown_report(&report);
        assert!(md.contains("# llmtap A/B Benchmark Report"));
        assert!(md.contains("## Summary Comparison"));
        assert!(md.contains("## Side-by-Side Prompt Outputs"));
        assert!(md.contains("line1 \\| col2<br>line2"));
        assert!(md.contains("slow output"));
    }

    #[test]
    fn renders_markdown_escaping_pipe_and_backtick_in_model_names() {
        let mut report = BenchReport {
            generated_at: "2026-12-28T00:00:00Z".to_string(),
            prompts_source: "examples/prompts.jsonl".to_string(),
            warmup: 0,
            runs_per_prompt: 1,
            targets: vec![TargetSummary {
                name: "a".to_string(),
                base_url: "http://127.0.0.1:11435".to_string(),
                model: "org|a`b".to_string(),
                total_runs: 1,
                successful_runs: 1,
                failed_runs: 0,
                median_ttft_ms: Some(10.0),
                p95_ttft_ms: Some(10.0),
                median_tok_per_sec: Some(50.0),
                median_total_ms: Some(20.0),
                avg_completion_chars: 5.0,
                avg_completion_tokens: 2.0,
                json_checks_passed: 0,
                json_checks_total: 0,
                json_pass_rate: None,
                tool_checks_passed: 0,
                tool_checks_total: 0,
                tool_pass_rate: None,
            }],
            prompts: vec![PromptComparison {
                prompt_id: "p1".to_string(),
                prompt_preview: "hi".to_string(),
                expect_json: false,
                expect_tool: None,
                results: vec![PromptTargetResult {
                    target_name: "a".to_string(),
                    model: "org|a`b".to_string(),
                    median_ttft_ms: Some(10.0),
                    p95_ttft_ms: Some(10.0),
                    median_tok_per_sec: Some(50.0),
                    median_total_ms: Some(20.0),
                    avg_completion_chars: 5.0,
                    avg_completion_tokens: 2.0,
                    json_pass_rate: None,
                    tool_pass_rate: None,
                    sample_output: "ok".to_string(),
                    sample_tool_calls: Vec::new(),
                    runs: Vec::new(),
                }],
            }],
        };

        let md = render_markdown_report(&report);
        assert!(
            !md.contains("`org|a`b`"),
            "unescaped model name leaked into Markdown:\n{md}"
        );
        let occurrences = md.matches("`org\\|a\\`b`").count();
        assert_eq!(
            occurrences, 3,
            "expected escaped model name in summary table, per-prompt table, and side-by-side header:\n{md}"
        );

        report.targets[0].model = "a\nb|c`d".to_string();
        report.prompts[0].results[0].model = "a\nb|c`d".to_string();
        let md_nl = render_markdown_report(&report);
        assert_eq!(md_nl.matches("`a b\\|c\\`d`").count(), 3);
    }

    #[tokio::test]
    async fn error_body_stalled_http_500_times_out_cleanly() {
        use axum::body::Body;
        use axum::http::StatusCode;
        use axum::response::Response;
        use axum::routing::post;
        use axum::Router;
        use bytes::Bytes;
        use futures_util::stream;
        use tokio::net::TcpListener;
        use tokio::sync::oneshot;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let stalled = stream::once(async {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    Ok::<Bytes, std::io::Error>(Bytes::from_static(b"late error"))
                });
                Response::builder()
                    .status(StatusCode::INTERNAL_SERVER_ERROR)
                    .body(Body::from_stream(stalled))
                    .expect("500 response")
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

        let client = reqwest::Client::builder()
            .connect_timeout(BENCH_CONNECT_TIMEOUT)
            .build()
            .expect("client");
        let target = BenchTarget {
            name: "stalled".to_string(),
            base_url: format!("http://{addr}"),
            model: "m1".to_string(),
        };
        let prompt = BenchPrompt {
            id: "p1".to_string(),
            messages: None,
            prompt: Some("hello".to_string()),
            tools: None,
            expect_json: false,
            expect_tool: None,
            temperature: None,
            max_tokens: None,
        };

        let start = Instant::now();
        let res = run_single_iteration_with_timeouts(
            &client,
            &target,
            &prompt,
            1,
            Duration::from_secs(2),
            Duration::from_millis(120),
        )
        .await;
        let elapsed = start.elapsed();

        assert!(
            elapsed < Duration::from_secs(2),
            "stalled 500 error body should time out promptly, took {elapsed:?}"
        );
        let err = res.error.expect("run must fail on HTTP 500");
        assert!(err.starts_with("HTTP 500:"), "got: {err}");
        assert!(err.contains("timed out"), "got: {err}");

        let _ = tx.send(());
        handle.abort();
    }

    #[tokio::test]
    async fn error_body_oversized_http_500_is_bounded_to_64_kib() {
        use axum::body::Body;
        use axum::http::StatusCode;
        use axum::response::Response;
        use axum::routing::post;
        use axum::Router;
        use tokio::net::TcpListener;
        use tokio::sync::oneshot;

        let giant_len = 256 * 1024;
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || async move {
                let payload = "E".repeat(giant_len);
                Response::builder()
                    .status(StatusCode::INTERNAL_SERVER_ERROR)
                    .body(Body::from(payload))
                    .expect("500 response")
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

        let client = reqwest::Client::builder()
            .connect_timeout(BENCH_CONNECT_TIMEOUT)
            .build()
            .expect("client");
        let target = BenchTarget {
            name: "giant".to_string(),
            base_url: format!("http://{addr}"),
            model: "m1".to_string(),
        };
        let prompt = BenchPrompt {
            id: "p1".to_string(),
            messages: None,
            prompt: Some("hello".to_string()),
            tools: None,
            expect_json: false,
            expect_tool: None,
            temperature: None,
            max_tokens: None,
        };

        let res = run_single_iteration_with_timeouts(
            &client,
            &target,
            &prompt,
            1,
            Duration::from_secs(2),
            Duration::from_secs(2),
        )
        .await;

        let err = res.error.expect("run must fail on HTTP 500");
        assert!(err.starts_with("HTTP 500: "), "got prefix: {}", &err[..32]);
        let body_part = err.strip_prefix("HTTP 500: ").expect("prefix");
        assert_eq!(
            body_part.len(),
            MAX_BENCH_ERROR_BYTES,
            "error body snippet must be capped at 64 KiB"
        );

        let _ = tx.send(());
        let _ = handle.await;
    }
}

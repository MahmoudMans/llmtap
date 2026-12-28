use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum buffered length for a single unterminated SSE line (4 MiB).
pub const DEFAULT_MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum buffered length for a multi-line SSE `data:` event (4 MiB).
pub const DEFAULT_MAX_SSE_EVENT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum number of distinct tool-call slots tracked per stream to bound memory usage.
pub const DEFAULT_MAX_TOOL_CALLS: usize = 1024;
/// Maximum assembled text retained per stream in [`SseCollector`] (16 MiB).
pub const MAX_ASSEMBLED_TEXT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum cumulative tool-call `function.arguments` retained per stream in [`SseCollector`] (16 MiB).
pub const MAX_TOOL_ARGS_BYTES: usize = 16 * 1024 * 1024;
/// Maximum byte length for each tool-call metadata field (`id`, `type`, `function.name`) (64 KiB).
pub const MAX_TOOL_METADATA_BYTES: usize = 64 * 1024;
/// Maximum ITL samples retained in [`SseCollector`] via deterministic reservoir sampling.
pub const MAX_ITL_SAMPLES: usize = 16_384;
/// Upper bound for placing an upstream `delta.tool_calls[*].index` directly into the slot map;
/// larger sparse indices are remapped into dense sequential slots for deterministic ordering.
const MAX_DIRECT_TOOL_INDEX: u64 = 1024;

/// Single incremental event parsed from an OpenAI-compatible Server-Sent Events stream.
#[derive(Debug, Clone, PartialEq)]
pub enum SseEvent {
    /// Successfully parsed JSON payload from a `data:` frame.
    Json(Value),
    /// Terminal `data: [DONE]` sentinel.
    Done,
    /// Unparseable `data:` payload preserved without aborting subsequent events.
    Malformed(String),
}

#[derive(Debug)]
struct SseLineState {
    data_buf: String,
    has_data: bool,
    discarding_event: bool,
    max_event_bytes: usize,
    first_line: bool,
    done: bool,
    malformed_count: usize,
}

impl SseLineState {
    fn with_max_event_bytes(max_event_bytes: usize) -> Self {
        Self {
            data_buf: String::new(),
            has_data: false,
            discarding_event: false,
            max_event_bytes: max_event_bytes.max(1),
            first_line: true,
            done: false,
            malformed_count: 0,
        }
    }

    fn record_oversized_line(&mut self, events: &mut Vec<SseEvent>) {
        if self.done {
            return;
        }
        self.first_line = false;
        if self.has_data {
            self.data_buf.clear();
            self.has_data = false;
            self.discarding_event = true;
        }
        self.malformed_count += 1;
        events.push(SseEvent::Malformed(
            "SSE line exceeded maximum buffer size".to_string(),
        ));
    }

    fn process_line(&mut self, raw_line: &[u8], events: &mut Vec<SseEvent>) {
        if self.done {
            return;
        }

        let decoded = String::from_utf8_lossy(raw_line);
        let mut line = decoded.as_ref();
        if self.first_line {
            self.first_line = false;
            line = line.strip_prefix('\u{FEFF}').unwrap_or(line);
        }

        if line.is_empty() {
            if self.discarding_event {
                self.discarding_event = false;
                return;
            }
            self.flush_data_buf(events);
            return;
        }

        // SSE comment / keepalive line (e.g. `: keep-alive`)
        if line.starts_with(':') {
            return;
        }

        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };

        if field != "data" {
            // Ignore `event:`, `id:`, `retry:`, and unknown metadata fields.
            return;
        }

        let trimmed = value.trim();
        if trimmed == "[DONE]" {
            self.discarding_event = false;
            self.flush_data_buf(events);
            self.done = true;
            events.push(SseEvent::Done);
            return;
        }

        if self.discarding_event {
            return;
        }

        if !self.has_data {
            // Empty `data:` keepalive lines carry no JSON payload and must not poison
            // subsequent standalone `data: {...}` lines if no blank separator follows.
            if trimmed.is_empty() {
                return;
            }
            if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                events.push(SseEvent::Json(parsed));
                return;
            }
            if value.len() > self.max_event_bytes {
                self.discarding_event = true;
                self.malformed_count += 1;
                events.push(SseEvent::Malformed(
                    "SSE event exceeded maximum buffer size".to_string(),
                ));
                return;
            }
            self.data_buf.clear();
            self.data_buf.push_str(value);
            self.has_data = true;
        } else {
            let needed = self
                .data_buf
                .len()
                .saturating_add(1)
                .saturating_add(value.len());
            if needed > self.max_event_bytes {
                self.data_buf.clear();
                self.has_data = false;
                self.discarding_event = true;
                self.malformed_count += 1;
                events.push(SseEvent::Malformed(
                    "SSE event exceeded maximum buffer size".to_string(),
                ));
                return;
            }
            self.data_buf.push('\n');
            self.data_buf.push_str(value);
        }
    }

    fn flush_data_buf(&mut self, events: &mut Vec<SseEvent>) {
        if !self.has_data {
            return;
        }
        self.has_data = false;
        let payload = std::mem::take(&mut self.data_buf);
        let trimmed = payload.trim();
        if trimmed.is_empty() {
            return;
        }
        if trimmed == "[DONE]" {
            self.done = true;
            events.push(SseEvent::Done);
            return;
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(parsed) => events.push(SseEvent::Json(parsed)),
            Err(_) => {
                self.malformed_count += 1;
                events.push(SseEvent::Malformed(payload));
            }
        }
    }
}

/// Incremental byte- and line-buffered SSE parser resilient to arbitrary TCP chunk boundaries.
///
/// Buffers raw bytes until an ASCII line terminator (`\r\n`, `\n`, or bare `\r`) so multi-byte
/// UTF-8 sequences split across chunks are never corrupted, with hard memory bounds on
/// unterminated lines and multi-line events.
#[derive(Debug)]
pub struct SseParser {
    pending: Vec<u8>,
    max_line_bytes: usize,
    discarding_line: bool,
    skip_next_lf: bool,
    state: SseLineState,
}

impl Default for SseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl SseParser {
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_MAX_SSE_LINE_BYTES, DEFAULT_MAX_SSE_EVENT_BYTES)
    }

    /// Creates a parser with explicit maximum line and multi-line event buffer sizes (in bytes).
    pub fn with_limits(max_line_bytes: usize, max_event_bytes: usize) -> Self {
        Self {
            pending: Vec::new(),
            max_line_bytes: max_line_bytes.max(1),
            discarding_line: false,
            skip_next_lf: false,
            state: SseLineState::with_max_event_bytes(max_event_bytes),
        }
    }

    /// Returns `true` once a `data: [DONE]` sentinel has been observed.
    pub fn is_done(&self) -> bool {
        self.state.done
    }

    /// Number of malformed `data:` payloads encountered so far.
    pub fn malformed_count(&self) -> usize {
        self.state.malformed_count
    }

    /// Feeds the next raw byte slice from the upstream TCP/HTTP stream and returns any complete
    /// SSE events decoded so far.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        let mut events = Vec::new();
        if self.state.done || chunk.is_empty() {
            return events;
        }

        let mut rest = chunk;
        if self.skip_next_lf {
            self.skip_next_lf = false;
            if rest.first() == Some(&b'\n') {
                rest = &rest[1..];
            }
        }

        while !rest.is_empty() && !self.state.done {
            if self.discarding_line {
                match rest.iter().position(|&b| b == b'\n' || b == b'\r') {
                    None => return events,
                    Some(pos) => {
                        self.discarding_line = false;
                        rest = self.advance_past_newline(rest, pos);
                    }
                }
                continue;
            }

            match rest.iter().position(|&b| b == b'\n' || b == b'\r') {
                Some(pos) => {
                    let total_len = self.pending.len().saturating_add(pos);
                    if total_len > self.max_line_bytes {
                        self.pending.clear();
                        self.state.record_oversized_line(&mut events);
                    } else if self.pending.is_empty() {
                        self.state.process_line(&rest[..pos], &mut events);
                    } else {
                        self.pending.extend_from_slice(&rest[..pos]);
                        let line = std::mem::take(&mut self.pending);
                        self.state.process_line(&line, &mut events);
                    }
                    rest = self.advance_past_newline(rest, pos);
                }
                None => {
                    let total_len = self.pending.len().saturating_add(rest.len());
                    if total_len > self.max_line_bytes {
                        self.pending.clear();
                        self.discarding_line = true;
                        self.state.record_oversized_line(&mut events);
                    } else {
                        self.pending.extend_from_slice(rest);
                    }
                    break;
                }
            }
        }

        if self.state.done {
            self.pending.clear();
            self.discarding_line = false;
            self.skip_next_lf = false;
        }

        events
    }

    fn advance_past_newline<'a>(&mut self, rest: &'a [u8], pos: usize) -> &'a [u8] {
        if rest[pos] == b'\r' {
            if pos + 1 < rest.len() {
                if rest[pos + 1] == b'\n' {
                    &rest[pos + 2..]
                } else {
                    &rest[pos + 1..]
                }
            } else {
                // Trailing CR at chunk boundary: swallow a leading LF on the next chunk so CRLF
                // is never misread as two line breaks.
                self.skip_next_lf = true;
                &[]
            }
        } else {
            &rest[pos + 1..]
        }
    }

    /// Flushes any trailing line or buffered multi-line event at stream EOF. Idempotent.
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut events = Vec::new();
        self.skip_next_lf = false;
        if self.state.done {
            self.pending.clear();
            self.discarding_line = false;
            return events;
        }

        if self.discarding_line {
            self.discarding_line = false;
            self.pending.clear();
        } else if !self.pending.is_empty() {
            let trailing = std::mem::take(&mut self.pending);
            self.state.process_line(&trailing, &mut events);
        }

        if !self.state.done {
            if self.state.discarding_event {
                self.state.discarding_event = false;
            } else {
                self.state.flush_data_buf(&mut events);
            }
        }

        events
    }
}

/// Function details inside a reassembled OpenAI tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledToolFunction {
    pub name: String,
    /// Raw concatenated argument string emitted by the model.
    pub arguments: String,
    /// Parsed JSON value when `arguments` is valid JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parsed_arguments: Option<Value>,
}

/// Complete tool call reassembled from fragmented streaming `delta.tool_calls` (or extracted from
/// a non-streaming response).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledToolCall {
    pub index: usize,
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: AssembledToolFunction,
    /// Indicates whether `function.arguments` parses as valid JSON.
    pub arguments_valid_json: bool,
}

impl AssembledToolCall {
    pub fn from_parts(
        index: usize,
        id: String,
        call_type: String,
        name: String,
        arguments: String,
    ) -> Self {
        let parsed_arguments = serde_json::from_str::<Value>(&arguments).ok();
        let arguments_valid_json = parsed_arguments.is_some();
        let resolved_type = if call_type.is_empty() {
            "function".to_string()
        } else {
            call_type
        };

        Self {
            index,
            id,
            call_type: resolved_type,
            function: AssembledToolFunction {
                name,
                arguments,
                parsed_arguments,
            },
            arguments_valid_json,
        }
    }

    /// Pretty-prints valid JSON arguments for inspection, falling back to raw arguments if invalid.
    pub fn pretty_arguments(&self) -> String {
        match &self.function.parsed_arguments {
            Some(val) => serde_json::to_string_pretty(val)
                .unwrap_or_else(|_| self.function.arguments.clone()),
            None => self.function.arguments.clone(),
        }
    }
}

/// Selects the primary choice (`index == 0`, or the first unindexed choice) from an OpenAI
/// response/chunk payload so multi-choice streams (`n > 1`) never splice secondary choices into
/// choice 0's text, tool calls, or latency samples.
pub(crate) fn select_primary_choice(val: &Value) -> Option<&Value> {
    let choices = val.get("choices")?.as_array()?;
    choices
        .iter()
        .find(|choice| choice.get("index").and_then(Value::as_u64) == Some(0))
        .or_else(|| {
            choices
                .iter()
                .find(|choice| choice.get("index").is_none_or(Value::is_null))
        })
}

/// Extracts complete tool calls from a non-streaming OpenAI chat completion JSON payload.
pub fn extract_non_streaming_tool_calls(response: &Value) -> Vec<AssembledToolCall> {
    let Some(items) = select_primary_choice(response)
        .and_then(|choice| choice.pointer("/message/tool_calls"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };

    items
        .iter()
        .enumerate()
        .filter_map(|(pos, item)| {
            let obj = item.as_object()?;
            let index = obj
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(pos);
            let id = obj
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let call_type = obj
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("function")
                .to_string();
            let func = obj.get("function").and_then(Value::as_object);
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let arguments = match func.and_then(|f| f.get("arguments")) {
                Some(Value::String(s)) => s.clone(),
                Some(other) if !other.is_null() => serde_json::to_string(other).unwrap_or_default(),
                _ => String::new(),
            };
            Some(AssembledToolCall::from_parts(
                index, id, call_type, name, arguments,
            ))
        })
        .collect()
}

/// Estimates token count from UTF-8 byte length (~4 bytes per token).
pub fn estimate_tokens_from_bytes(byte_len: usize) -> u64 {
    if byte_len == 0 {
        0
    } else {
        (byte_len as u64).div_ceil(4).max(1)
    }
}

/// Computes a linear-interpolated (R-7) percentile for `p` in `[0.0, 1.0]` over finite samples.
pub fn compute_percentile(samples: &[f64], p: f64) -> Option<f64> {
    if !p.is_finite() {
        return None;
    }
    let mut finite: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(f64::total_cmp);
    let clamped = p.clamp(0.0, 1.0);
    let idx = clamped * (finite.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    Some(finite[lo] + frac * (finite[hi] - finite[lo]))
}

fn truncate_str_to_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn push_str_with_budget(dst: &mut String, src: &str, max_additional_bytes: usize) -> usize {
    if max_additional_bytes == 0 || src.is_empty() {
        return 0;
    }
    let slice = truncate_str_to_utf8_bytes(src, max_additional_bytes);
    dst.push_str(slice);
    slice.len()
}

fn push_str_capped(dst: &mut String, src: &str, max_total_bytes: usize) -> usize {
    let remaining = max_total_bytes.saturating_sub(dst.len());
    push_str_with_budget(dst, src, remaining)
}

#[derive(Debug, Default)]
struct ToolCallBuilder {
    id: String,
    call_type: String,
    function_name: String,
    function_arguments: String,
    origin_index: Option<u64>,
    /// True when `function_arguments` currently holds `"{}"` synthesized solely from an empty
    /// JSON-object `arguments: {}` metadata placeholder (which may be replaced if string fragments
    /// arrive on later chunks, or preserved as `"{}"` for genuine zero-arg tool calls).
    args_from_empty_object_placeholder: bool,
}

impl ToolCallBuilder {
    fn has_complete_json_object_args(&self) -> bool {
        !self.args_from_empty_object_placeholder
            && !self.function_arguments.is_empty()
            && matches!(
                serde_json::from_str::<Value>(&self.function_arguments),
                Ok(Value::Object(_))
            )
    }
}

enum IncomingToolArgs {
    None,
    Fragment(String),
    Structured { json: String, is_empty_object: bool },
}

struct ToolDeltaContext<'a> {
    requested_index: Option<u64>,
    id: &'a str,
    call_type: &'a str,
    func_name: &'a str,
    args: &'a IncomingToolArgs,
}

/// Completed telemetry and reassembled output produced by [`SseCollector`] on stream end.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SseSummary {
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub usage_estimated: bool,
    pub tok_per_sec: Option<f64>,
    pub assembled_text: String,
    pub tool_calls: Vec<AssembledToolCall>,
    pub tool_calls_json: Option<String>,
    pub has_tool_calls: bool,
    pub finish_reason: Option<String>,
    pub response_id: Option<String>,
    pub response_model: Option<String>,
    pub token_chunk_count: usize,
    pub event_count: usize,
    pub malformed_chunks: usize,
    pub saw_done: bool,
}

/// Streaming telemetry collector combining [`SseParser`], exact TTFT/ITL timing, token accounting,
/// and fragmented `delta.tool_calls` reassembly.
#[derive(Debug)]
pub struct SseCollector {
    parser: SseParser,
    req_start: Instant,
    prompt_bytes: usize,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    itl_samples_ms: Vec<f64>,
    itl_total_samples: u64,
    itl_rng_state: u64,
    assembled_text: String,
    observed_text_bytes: usize,
    total_tool_args_bytes: usize,
    observed_tool_args_bytes: usize,
    tool_call_builders: BTreeMap<usize, ToolCallBuilder>,
    /// O(1) index from non-empty tool-call `id` to its builder slot in `tool_call_builders`.
    tool_slots_by_id: HashMap<String, usize>,
    /// Maps an upstream `delta.tool_calls[*].index` to its currently active builder slot so
    /// continuation chunks omitting `id` keep appending to the remapped slot when a backend
    /// reuses `index: 0` across distinct tool calls.
    active_tool_slots: BTreeMap<u64, usize>,
    /// Most recently updated slot in `tool_call_builders` (used when both `index` and `id`
    /// are omitted).
    last_tool_slot: Option<usize>,
    max_tool_calls: usize,
    upstream_prompt_tokens: Option<u64>,
    upstream_completion_tokens: Option<u64>,
    finish_reason: Option<String>,
    response_id: Option<String>,
    response_model: Option<String>,
    token_chunk_count: usize,
    event_count: usize,
}

impl SseCollector {
    pub fn new(req_start: Instant, prompt_bytes: usize) -> Self {
        Self::with_max_tool_calls(req_start, prompt_bytes, DEFAULT_MAX_TOOL_CALLS)
    }

    /// Creates a collector with an explicit upper bound on distinct tool-call slots tracked.
    pub fn with_max_tool_calls(
        req_start: Instant,
        prompt_bytes: usize,
        max_tool_calls: usize,
    ) -> Self {
        Self {
            parser: SseParser::new(),
            req_start,
            prompt_bytes,
            first_token_at: None,
            last_token_at: None,
            itl_samples_ms: Vec::new(),
            itl_total_samples: 0,
            itl_rng_state: 0x9E37_79B9_7F4A_7C15,
            assembled_text: String::new(),
            observed_text_bytes: 0,
            total_tool_args_bytes: 0,
            observed_tool_args_bytes: 0,
            tool_call_builders: BTreeMap::new(),
            tool_slots_by_id: HashMap::new(),
            active_tool_slots: BTreeMap::new(),
            last_tool_slot: None,
            max_tool_calls: max_tool_calls.max(1),
            upstream_prompt_tokens: None,
            upstream_completion_tokens: None,
            finish_reason: None,
            response_id: None,
            response_model: None,
            token_chunk_count: 0,
            event_count: 0,
        }
    }

    pub fn is_done(&self) -> bool {
        self.parser.is_done()
    }

    /// Returns TTFT in milliseconds once the first token-bearing chunk has been observed.
    pub fn ttft_ms(&self) -> Option<f64> {
        self.first_token_at
            .map(|t| t.saturating_duration_since(self.req_start).as_secs_f64() * 1000.0)
    }

    /// Feeds a raw byte chunk stamped with `Instant::now()`.
    pub fn push_chunk(&mut self, chunk: &[u8]) {
        self.push_chunk_at(chunk, Instant::now());
    }

    /// Feeds a raw byte chunk stamped with an explicit `Instant` (deterministic for tests).
    pub fn push_chunk_at(&mut self, chunk: &[u8], now: Instant) {
        let events = self.parser.push_chunk(chunk);
        for event in events {
            self.handle_event(event, now);
        }
    }

    /// Finalizes the stream using `Instant::now()` and returns the completed summary.
    pub fn finish(self) -> SseSummary {
        self.finish_at(Instant::now())
    }

    /// Finalizes the stream using an explicit completion timestamp.
    pub fn finish_at(mut self, finished_at: Instant) -> SseSummary {
        let trailing = self.parser.finish();
        for event in trailing {
            self.handle_event(event, finished_at);
        }

        let ttft_ms = self.ttft_ms();
        let total_ms = finished_at
            .saturating_duration_since(self.req_start)
            .as_secs_f64()
            * 1000.0;
        let itl_p50_ms = compute_percentile(&self.itl_samples_ms, 0.50);
        let itl_p95_ms = compute_percentile(&self.itl_samples_ms, 0.95);

        let tool_calls: Vec<AssembledToolCall> = self
            .tool_call_builders
            .into_iter()
            .map(|(index, b)| {
                AssembledToolCall::from_parts(
                    index,
                    b.id,
                    b.call_type,
                    b.function_name,
                    b.function_arguments,
                )
            })
            .collect();
        let has_tool_calls = !tool_calls.is_empty();
        let tool_calls_json = if has_tool_calls {
            serde_json::to_string(&tool_calls).ok()
        } else {
            None
        };

        let tool_name_bytes: usize = tool_calls.iter().map(|tc| tc.function.name.len()).sum();
        let tool_output_bytes = tool_name_bytes.saturating_add(self.observed_tool_args_bytes);
        let output_bytes = self.observed_text_bytes.saturating_add(tool_output_bytes);
        let est_prompt = estimate_tokens_from_bytes(self.prompt_bytes);
        let est_completion = if output_bytes > 0 {
            estimate_tokens_from_bytes(output_bytes)
        } else {
            self.token_chunk_count as u64
        };

        let (prompt_tokens, completion_tokens, usage_estimated) =
            match (self.upstream_prompt_tokens, self.upstream_completion_tokens) {
                (Some(pt), Some(ct)) => (pt, ct, false),
                (Some(pt), None) => (pt, est_completion, true),
                (None, Some(ct)) => (est_prompt, ct, true),
                (None, None) => (est_prompt, est_completion, true),
            };

        let tok_per_sec = if completion_tokens > 0 {
            let gen_secs = self
                .first_token_at
                .and_then(|first| {
                    let end = self.last_token_at.unwrap_or(finished_at);
                    let span = end.saturating_duration_since(first).as_secs_f64();
                    if span > 0.001 {
                        Some(span)
                    } else {
                        let tail = finished_at.saturating_duration_since(first).as_secs_f64();
                        (tail > 0.001).then_some(tail)
                    }
                })
                .unwrap_or_else(|| {
                    finished_at
                        .saturating_duration_since(self.req_start)
                        .as_secs_f64()
                });
            if gen_secs > 0.0 {
                let rate = completion_tokens as f64 / gen_secs;
                rate.is_finite().then_some(rate)
            } else {
                None
            }
        } else {
            None
        };

        SseSummary {
            ttft_ms,
            total_ms,
            itl_p50_ms,
            itl_p95_ms,
            prompt_tokens,
            completion_tokens,
            usage_estimated,
            tok_per_sec,
            assembled_text: self.assembled_text,
            tool_calls,
            tool_calls_json,
            has_tool_calls,
            finish_reason: self.finish_reason,
            response_id: self.response_id,
            response_model: self.response_model,
            token_chunk_count: self.token_chunk_count,
            event_count: self.event_count,
            malformed_chunks: self.parser.malformed_count(),
            saw_done: self.parser.is_done(),
        }
    }

    fn handle_event(&mut self, event: SseEvent, now: Instant) {
        if let SseEvent::Json(val) = event {
            self.handle_json_value(&val, now);
        }
    }

    fn handle_json_value(&mut self, val: &Value, now: Instant) {
        self.event_count += 1;

        if self.response_id.is_none() {
            if let Some(id) = val.get("id").and_then(Value::as_str) {
                if !id.is_empty() {
                    self.response_id = Some(id.to_string());
                }
            }
        }
        if self.response_model.is_none() {
            if let Some(model) = val.get("model").and_then(Value::as_str) {
                if !model.is_empty() {
                    self.response_model = Some(model.to_string());
                }
            }
        }

        // Parse top-level `usage` even when `choices` is empty (OpenAI `include_usage: true`).
        if let Some(usage) = val.get("usage").and_then(Value::as_object) {
            if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                self.upstream_prompt_tokens = Some(pt);
            }
            if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_u64) {
                self.upstream_completion_tokens = Some(ct);
            }
        }

        let mut emitted_token = false;

        if let Some(choice) = select_primary_choice(val) {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                if !fr.is_empty() {
                    self.finish_reason = Some(fr.to_string());
                }
            }

            if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
                if let Some(content) = delta.get("content").and_then(Value::as_str) {
                    if !content.is_empty() {
                        self.observed_text_bytes =
                            self.observed_text_bytes.saturating_add(content.len());
                        push_str_capped(
                            &mut self.assembled_text,
                            content,
                            MAX_ASSEMBLED_TEXT_BYTES,
                        );
                        emitted_token = true;
                    }
                }

                if let Some(tc_deltas) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tc_deltas {
                        if self.merge_tool_call_delta(tc) {
                            emitted_token = true;
                        }
                    }
                }
            } else if let Some(text) = choice.get("text").and_then(Value::as_str) {
                // Legacy `/v1/completions` SSE chunk
                if !text.is_empty() {
                    self.observed_text_bytes = self.observed_text_bytes.saturating_add(text.len());
                    push_str_capped(&mut self.assembled_text, text, MAX_ASSEMBLED_TEXT_BYTES);
                    emitted_token = true;
                }
            }
        }

        if emitted_token {
            if self.first_token_at.is_none() {
                self.first_token_at = Some(now);
            }
            if let Some(prev) = self.last_token_at {
                let sample = now.saturating_duration_since(prev).as_secs_f64() * 1000.0;
                self.record_itl_sample(sample);
            }
            self.last_token_at = Some(now);
            self.token_chunk_count += 1;
        }
    }

    fn record_itl_sample(&mut self, sample_ms: f64) {
        self.itl_total_samples = self.itl_total_samples.saturating_add(1);
        if self.itl_samples_ms.len() < MAX_ITL_SAMPLES {
            self.itl_samples_ms.push(sample_ms);
        } else {
            self.itl_rng_state = self
                .itl_rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let slot = self.itl_rng_state % self.itl_total_samples;
            if slot < MAX_ITL_SAMPLES as u64 {
                self.itl_samples_ms[slot as usize] = sample_ms;
            }
        }
    }

    fn next_free_tool_slot(&self) -> Option<usize> {
        if self.tool_call_builders.len() >= self.max_tool_calls {
            return None;
        }
        match self.tool_call_builders.keys().next_back().copied() {
            None => Some(0),
            Some(last) if last < usize::MAX => Some(last + 1),
            Some(_) => (0usize..).find(|k| !self.tool_call_builders.contains_key(k)),
        }
    }

    fn slot_conflicts(&self, slot: usize, ctx: &ToolDeltaContext<'_>) -> bool {
        let Some(existing) = self.tool_call_builders.get(&slot) else {
            return false;
        };

        if !ctx.id.is_empty() && !existing.id.is_empty() && existing.id != ctx.id {
            return true;
        }

        if let (Some(requested), Some(origin)) = (ctx.requested_index, existing.origin_index) {
            if origin != requested {
                return true;
            }
        }

        if !ctx.func_name.is_empty()
            && !existing.function_name.is_empty()
            && existing.function_name != ctx.func_name
            && !existing.function_arguments.is_empty()
            && (!existing.args_from_empty_object_placeholder
                || matches!(ctx.args, IncomingToolArgs::Structured { .. }))
        {
            return true;
        }

        let has_call_header =
            !ctx.id.is_empty() || !ctx.call_type.is_empty() || !ctx.func_name.is_empty();
        let incoming_has_new_args = match ctx.args {
            IncomingToolArgs::None => false,
            IncomingToolArgs::Fragment(s) => !s.trim().is_empty(),
            IncomingToolArgs::Structured {
                json,
                is_empty_object,
            } => !*is_empty_object && existing.function_arguments != *json,
        };
        has_call_header && incoming_has_new_args && existing.has_complete_json_object_args()
    }

    /// Resolves the target builder slot without mutating `active_tool_slots` or `last_tool_slot`
    /// so no-op duplicate metadata flushes can never hijack an active remapped index.
    fn resolve_tool_call_slot(&self, ctx: &ToolDeltaContext<'_>) -> Option<usize> {
        if !ctx.id.is_empty() {
            if let Some(&existing_slot) = self.tool_slots_by_id.get(ctx.id) {
                return Some(existing_slot);
            }
        }

        if let Some(requested) = ctx.requested_index {
            if let Some(&mapped_slot) = self.active_tool_slots.get(&requested) {
                if !self.slot_conflicts(mapped_slot, ctx) {
                    return Some(mapped_slot);
                }
                return self.next_free_tool_slot();
            }

            if requested <= MAX_DIRECT_TOOL_INDEX {
                if let Ok(direct) = usize::try_from(requested) {
                    if !self.slot_conflicts(direct, ctx) {
                        if self.tool_call_builders.contains_key(&direct)
                            || self.tool_call_builders.len() < self.max_tool_calls
                        {
                            return Some(direct);
                        }
                        return None;
                    }
                }
            }

            return self.next_free_tool_slot();
        }

        if !ctx.id.is_empty() {
            return self.next_free_tool_slot();
        }

        if let Some(last) = self.last_tool_slot {
            if !self.slot_conflicts(last, ctx) {
                return Some(last);
            }
            return self.next_free_tool_slot();
        }

        self.next_free_tool_slot()
    }

    fn merge_tool_call_delta(&mut self, tc: &Value) -> bool {
        let Some(obj) = tc.as_object() else {
            return false;
        };

        let raw_id = obj.get("id").and_then(Value::as_str).unwrap_or("");
        let id = truncate_str_to_utf8_bytes(raw_id, MAX_TOOL_METADATA_BYTES);
        let raw_call_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
        let call_type = truncate_str_to_utf8_bytes(raw_call_type, MAX_TOOL_METADATA_BYTES);
        let func_obj = obj.get("function").and_then(Value::as_object);
        let raw_func_name = func_obj
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let func_name = truncate_str_to_utf8_bytes(raw_func_name, MAX_TOOL_METADATA_BYTES);
        let incoming_args = match func_obj.and_then(|f| f.get("arguments")) {
            Some(Value::String(s)) if !s.is_empty() => IncomingToolArgs::Fragment(s.clone()),
            Some(other) if !other.is_null() && !other.is_string() => {
                match serde_json::to_string(other) {
                    Ok(json) => IncomingToolArgs::Structured {
                        is_empty_object: other.as_object().is_some_and(|m| m.is_empty()),
                        json,
                    },
                    Err(_) => IncomingToolArgs::None,
                }
            }
            _ => IncomingToolArgs::None,
        };

        let has_signal = !id.is_empty()
            || !call_type.is_empty()
            || !func_name.is_empty()
            || !matches!(incoming_args, IncomingToolArgs::None);
        if !has_signal {
            return false;
        }

        let requested_index = obj.get("index").and_then(Value::as_u64);
        let ctx = ToolDeltaContext {
            requested_index,
            id,
            call_type,
            func_name,
            args: &incoming_args,
        };
        let Some(index) = self.resolve_tool_call_slot(&ctx) else {
            return false;
        };

        let is_new = !self.tool_call_builders.contains_key(&index);
        let entry = self.tool_call_builders.entry(index).or_default();
        if entry.origin_index.is_none() {
            entry.origin_index = requested_index;
        }
        let mut changed = false;
        let mut registered_new_id = false;
        if !id.is_empty() && entry.id.is_empty() {
            entry.id.push_str(id);
            registered_new_id = true;
            changed = true;
        }
        if !call_type.is_empty() && entry.call_type.is_empty() {
            entry.call_type.push_str(call_type);
            changed = true;
        }
        if !func_name.is_empty() && entry.function_name != func_name {
            if entry.function_arguments.is_empty() || entry.args_from_empty_object_placeholder {
                // Allow fragmented function names (e.g. "get_" + "weather") or cumulative prefixes
                // before arguments begin, while ignoring backends that repeat the full name on
                // every subsequent argument chunk.
                if !entry.function_name.is_empty() && func_name.starts_with(&entry.function_name) {
                    entry.function_name.clear();
                    if push_str_capped(&mut entry.function_name, func_name, MAX_TOOL_METADATA_BYTES)
                        > 0
                    {
                        changed = true;
                    }
                } else if push_str_capped(
                    &mut entry.function_name,
                    func_name,
                    MAX_TOOL_METADATA_BYTES,
                ) > 0
                {
                    changed = true;
                }
            } else if entry.function_name.is_empty()
                && push_str_capped(&mut entry.function_name, func_name, MAX_TOOL_METADATA_BYTES) > 0
            {
                changed = true;
            }
        }
        match incoming_args {
            IncomingToolArgs::None => {}
            IncomingToolArgs::Fragment(frag) => {
                if entry.args_from_empty_object_placeholder {
                    if !frag.trim().is_empty() {
                        if frag.trim_start().starts_with('{') {
                            let old_len = entry.function_arguments.len();
                            self.total_tool_args_bytes =
                                self.total_tool_args_bytes.saturating_sub(old_len);
                            self.observed_tool_args_bytes =
                                self.observed_tool_args_bytes.saturating_sub(old_len);
                            entry.function_arguments.clear();
                        }
                        self.observed_tool_args_bytes =
                            self.observed_tool_args_bytes.saturating_add(frag.len());
                        let remaining =
                            MAX_TOOL_ARGS_BYTES.saturating_sub(self.total_tool_args_bytes);
                        let added =
                            push_str_with_budget(&mut entry.function_arguments, &frag, remaining);
                        self.total_tool_args_bytes =
                            self.total_tool_args_bytes.saturating_add(added);
                        entry.args_from_empty_object_placeholder = false;
                        changed = true;
                    }
                } else {
                    self.observed_tool_args_bytes =
                        self.observed_tool_args_bytes.saturating_add(frag.len());
                    let remaining = MAX_TOOL_ARGS_BYTES.saturating_sub(self.total_tool_args_bytes);
                    let added =
                        push_str_with_budget(&mut entry.function_arguments, &frag, remaining);
                    self.total_tool_args_bytes = self.total_tool_args_bytes.saturating_add(added);
                    changed = true;
                }
            }
            IncomingToolArgs::Structured {
                json,
                is_empty_object,
            } => {
                if entry.function_arguments.is_empty() {
                    self.observed_tool_args_bytes =
                        self.observed_tool_args_bytes.saturating_add(json.len());
                    let remaining = MAX_TOOL_ARGS_BYTES.saturating_sub(self.total_tool_args_bytes);
                    let added =
                        push_str_with_budget(&mut entry.function_arguments, &json, remaining);
                    self.total_tool_args_bytes = self.total_tool_args_bytes.saturating_add(added);
                    entry.args_from_empty_object_placeholder =
                        is_empty_object && added == json.len();
                    changed = true;
                } else if entry.args_from_empty_object_placeholder && !is_empty_object {
                    let old_len = entry.function_arguments.len();
                    self.total_tool_args_bytes = self.total_tool_args_bytes.saturating_sub(old_len);
                    self.observed_tool_args_bytes = self
                        .observed_tool_args_bytes
                        .saturating_sub(old_len)
                        .saturating_add(json.len());
                    entry.function_arguments.clear();
                    let remaining = MAX_TOOL_ARGS_BYTES.saturating_sub(self.total_tool_args_bytes);
                    let added =
                        push_str_with_budget(&mut entry.function_arguments, &json, remaining);
                    self.total_tool_args_bytes = self.total_tool_args_bytes.saturating_add(added);
                    entry.args_from_empty_object_placeholder = false;
                    changed = true;
                } else if !is_empty_object && entry.function_arguments != json {
                    self.observed_tool_args_bytes =
                        self.observed_tool_args_bytes.saturating_add(json.len());
                    let remaining = MAX_TOOL_ARGS_BYTES.saturating_sub(self.total_tool_args_bytes);
                    let added =
                        push_str_with_budget(&mut entry.function_arguments, &json, remaining);
                    self.total_tool_args_bytes = self.total_tool_args_bytes.saturating_add(added);
                    changed = true;
                }
            }
        }

        if registered_new_id {
            self.tool_slots_by_id.insert(id.to_string(), index);
        }

        if is_new || changed {
            self.last_tool_slot = Some(index);
            if let Some(requested) = requested_index {
                if self.active_tool_slots.contains_key(&requested)
                    || self.active_tool_slots.len() < self.max_tool_calls
                {
                    self.active_tool_slots.insert(requested, index);
                }
            }
        }

        changed
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use serde_json::json;

    #[test]
    fn parses_standard_multi_event_stream_in_one_chunk() {
        let mut parser = SseParser::new();
        let raw = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
            "data: [DONE]\n\n",
        );

        let events = parser.push_chunk(raw.as_bytes());
        assert_eq!(
            events,
            vec![
                SseEvent::Json(json!({"choices":[{"delta":{"content":"Hello"}}]})),
                SseEvent::Json(json!({"choices":[{"delta":{"content":" world"}}]})),
                SseEvent::Done,
            ]
        );
        assert!(parser.is_done());
        assert_eq!(parser.malformed_count(), 0);
        assert!(parser.finish().is_empty());
    }

    #[test]
    fn handles_byte_by_byte_splits_crlf_and_multibyte_utf8() {
        let raw = concat!(
            "\u{FEFF}",
            ": keep-alive ping\r\n",
            "\r\n",
            "event: message\r\n",
            "id: 1\r\n",
            "data: {\"text\":\"Tunis 🌍 مرحبا 日本語\"}\r\n\r\n",
            "data:{\"compact\":true}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
        );

        for chunk_size in [1usize, 2, 3, 5, 7, 13] {
            let mut parser = SseParser::new();
            let mut collected = Vec::new();
            for piece in raw.as_bytes().chunks(chunk_size) {
                collected.extend(parser.push_chunk(piece));
            }
            collected.extend(parser.finish());

            assert_eq!(
                collected,
                vec![
                    SseEvent::Json(json!({"text": "Tunis 🌍 مرحبا 日本語"})),
                    SseEvent::Json(json!({"compact": true})),
                    SseEvent::Done,
                ],
                "failed for chunk_size={chunk_size}"
            );
            assert!(parser.is_done());
            assert_eq!(parser.malformed_count(), 0);
        }
    }

    #[test]
    fn handles_multiline_data_events_and_empty_keepalives() {
        let raw = concat!(
            "\n\n",
            ": heartbeat\n\n",
            "data:\n\n",
            "data:   \n\n",
            "data: {\n",
            "data:   \"choices\": [\n",
            "data:     {\"delta\": {\"content\": \"multiline\"}}\n",
            "data:   ]\n",
            "data: }\n\n",
            "data: [DONE]\n\n",
        );

        let mut parser = SseParser::new();
        let mut events = parser.push_chunk(raw.as_bytes());
        events.extend(parser.finish());

        assert_eq!(
            events,
            vec![
                SseEvent::Json(json!({"choices": [{"delta": {"content": "multiline"}}]})),
                SseEvent::Done,
            ]
        );
        assert_eq!(parser.malformed_count(), 0);
    }

    #[test]
    fn recovers_gracefully_from_malformed_json_and_invalid_utf8() {
        let mut parser = SseParser::new();
        let mut events = Vec::new();

        events.extend(parser.push_chunk(b"data: {\"step\":1}\n\n"));
        events.extend(parser.push_chunk(b"data: {broken json\n\n"));
        events.extend(parser.push_chunk(b"data: \xFF\xFEnot-utf8\n\n"));
        events.extend(parser.push_chunk(b"data: {\"step\":2}\n\n"));
        events.extend(parser.push_chunk(b"data: [DONE]\n\n"));
        // Trailing bytes after [DONE] are ignored
        events.extend(parser.push_chunk(b"data: {\"step\":3}\n\n"));
        events.extend(parser.finish());

        assert_eq!(events.len(), 5);
        assert_eq!(events[0], SseEvent::Json(json!({"step": 1})));
        assert!(matches!(events[1], SseEvent::Malformed(_)));
        assert!(matches!(events[2], SseEvent::Malformed(_)));
        assert_eq!(events[3], SseEvent::Json(json!({"step": 2})));
        assert_eq!(events[4], SseEvent::Done);
        assert_eq!(parser.malformed_count(), 2);
        assert!(parser.is_done());
    }

    #[test]
    fn handles_bare_cr_and_eof_without_trailing_newline_or_done() {
        let mut parser = SseParser::new();
        let mut events = parser.push_chunk(b"data: {\"a\":1}\rdata: {\"b\":2}");
        events.extend(parser.finish());
        // Calling finish twice is idempotent
        events.extend(parser.finish());

        assert_eq!(
            events,
            vec![
                SseEvent::Json(json!({"a": 1})),
                SseEvent::Json(json!({"b": 2})),
            ]
        );
        assert!(!parser.is_done());
    }

    #[test]
    fn handles_done_at_eof_without_newline_and_flushes_preceding_malformed_data() {
        let mut parser = SseParser::new();
        let mut events = parser.push_chunk(b"data: {unclosed\ndata: [DONE]");
        events.extend(parser.finish());

        assert_eq!(events.len(), 2);
        assert!(matches!(events[0], SseEvent::Malformed(_)));
        assert_eq!(events[1], SseEvent::Done);
        assert!(parser.is_done());
        assert_eq!(parser.malformed_count(), 1);
    }

    #[test]
    fn compute_percentile_handles_empty_single_and_interpolated_sets() {
        assert_eq!(compute_percentile(&[], 0.50), None);
        assert_eq!(compute_percentile(&[f64::NAN, f64::INFINITY], 0.50), None);
        assert_eq!(compute_percentile(&[42.0], 0.50), Some(42.0));
        assert_eq!(compute_percentile(&[42.0], 0.95), Some(42.0));

        let samples = [50.0, 10.0, 40.0, 20.0, 30.0];
        assert!((compute_percentile(&samples, 0.50).unwrap() - 30.0).abs() < 1e-9);
        assert!((compute_percentile(&samples, 0.95).unwrap() - 48.0).abs() < 1e-9);

        let even = [10.0, 20.0, 30.0, 40.0];
        assert!((compute_percentile(&even, 0.50).unwrap() - 25.0).abs() < 1e-9);
    }

    #[test]
    fn collector_measures_exact_ttft_itl_and_prefers_upstream_usage() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 40);

        // Keepalive and role-only empty content MUST NOT trigger TTFT.
        collector.push_chunk_at(b": keepalive\n\n", start + Duration::from_millis(10));
        collector.push_chunk_at(
            br#"data: {"id":"chatcmpl-1","model":"qwen","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}],"usage":null}"#,
            start + Duration::from_millis(20),
        );
        collector.push_chunk_at(b"\n\n", start + Duration::from_millis(20));
        assert_eq!(collector.ttft_ms(), None);

        // First real content token at +80ms, then +100ms, +120ms, +150ms, +250ms
        // ITL samples: [20, 20, 30, 100] -> p50 = 25.0, p95 = 30 + 0.85*(70) = 89.5
        let timestamps = [80u64, 100, 120, 150, 250];
        let words = ["Hello", " from", " local", " llmtap", "!"];
        for (ms, word) in timestamps.into_iter().zip(words) {
            let frame = format!(
                "data: {}\n\n",
                json!({
                    "id": "chatcmpl-1",
                    "model": "qwen",
                    "choices": [{
                        "index": 0,
                        "delta": { "content": word },
                        "finish_reason": Value::Null
                    }],
                    "usage": Value::Null
                })
            );
            collector.push_chunk_at(frame.as_bytes(), start + Duration::from_millis(ms));
        }

        // Final stop chunk (empty delta) + separate OpenAI-style empty-choices usage chunk
        collector.push_chunk_at(
            br#"data: {"id":"chatcmpl-1","model":"qwen","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            start + Duration::from_millis(255),
        );
        collector.push_chunk_at(b"\n\n", start + Duration::from_millis(255));
        collector.push_chunk_at(
            br#"data: {"id":"chatcmpl-1","model":"qwen","choices":[],"usage":{"prompt_tokens":18,"completion_tokens":5,"total_tokens":23}}"#,
            start + Duration::from_millis(260),
        );
        collector.push_chunk_at(b"\n\ndata: [DONE]\n\n", start + Duration::from_millis(260));

        let summary = collector.finish_at(start + Duration::from_millis(260));
        assert!((summary.ttft_ms.expect("ttft") - 80.0).abs() < 1e-6);
        assert!((summary.total_ms - 260.0).abs() < 1e-6);
        assert!((summary.itl_p50_ms.expect("itl p50") - 25.0).abs() < 1e-6);
        assert!((summary.itl_p95_ms.expect("itl p95") - 89.5).abs() < 1e-6);
        assert_eq!(summary.prompt_tokens, 18);
        assert_eq!(summary.completion_tokens, 5);
        assert!(!summary.usage_estimated);
        assert_eq!(summary.assembled_text, "Hello from local llmtap!");
        assert_eq!(summary.finish_reason.as_deref(), Some("stop"));
        assert_eq!(summary.response_id.as_deref(), Some("chatcmpl-1"));
        assert_eq!(summary.response_model.as_deref(), Some("qwen"));
        assert_eq!(summary.token_chunk_count, 5);
        assert!(summary.saw_done);
        assert!(!summary.has_tool_calls);
        assert!(summary.tool_calls_json.is_none());
        assert!(summary.tok_per_sec.expect("tok/s") > 20.0);
    }

    #[test]
    fn collector_estimates_tokens_when_usage_omitted_and_supports_legacy_completions() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 20); // 20 bytes -> 5 prompt tokens

        // Empty text chunk must not trigger TTFT
        collector.push_chunk_at(
            br#"data: {"id":"cmpl-1","choices":[{"text":"","index":0,"finish_reason":null}]}"#,
            start + Duration::from_millis(15),
        );
        collector.push_chunk_at(b"\n\n", start + Duration::from_millis(15));
        assert_eq!(collector.ttft_ms(), None);

        collector.push_chunk_at(
            br#"data: {"id":"cmpl-1","choices":[{"text":"let sum","index":0,"finish_reason":null}]}"#,
            start + Duration::from_millis(90),
        );
        collector.push_chunk_at(b"\n\n", start + Duration::from_millis(90));
        collector.push_chunk_at(
            br#"data: {"id":"cmpl-1","choices":[{"text":": i32 = nums.iter().sum();","index":0,"finish_reason":null}]}"#,
            start + Duration::from_millis(130),
        );
        collector.push_chunk_at(b"\n\n", start + Duration::from_millis(130));
        collector.push_chunk_at(
            br#"data: {"id":"cmpl-1","choices":[{"text":"","index":0,"finish_reason":"stop"}]}"#,
            start + Duration::from_millis(135),
        );
        collector.push_chunk_at(b"\n\ndata: [DONE]\n\n", start + Duration::from_millis(135));

        let summary = collector.finish_at(start + Duration::from_millis(135));
        assert!((summary.ttft_ms.expect("ttft") - 90.0).abs() < 1e-6);
        assert!((summary.itl_p50_ms.expect("p50") - 40.0).abs() < 1e-6);
        assert!((summary.itl_p95_ms.expect("p95") - 40.0).abs() < 1e-6);
        assert_eq!(summary.assembled_text, "let sum: i32 = nums.iter().sum();");
        assert!(summary.usage_estimated);
        assert_eq!(summary.prompt_tokens, 5);
        assert_eq!(
            summary.completion_tokens,
            estimate_tokens_from_bytes(summary.assembled_text.len())
        );
    }

    #[test]
    fn collector_reassembles_interleaved_fragmented_tool_calls_and_flags_invalid_json() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 64);

        let frames = [
            (
                85u64,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_0",
                                "type": "function",
                                "function": { "name": "get_", "arguments": "" }
                            }]
                        }
                    }]
                }),
            ),
            (
                110,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "type": "function",
                                    "function": { "name": "weather", "arguments": "{\"city\":" }
                                },
                                {
                                    "index": 1,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": { "name": "calc", "arguments": "{\"expr\":1+" }
                                }
                            ]
                        }
                    }]
                }),
            ),
            (
                135,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "arguments": "\"Tunis 🌍\",\"unit\":\"celsius\"}" }
                            }]
                        }
                    }]
                }),
            ),
            (
                140,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "tool_calls"
                    }]
                }),
            ),
        ];

        for (ms, payload) in frames {
            let raw = format!("data: {payload}\n\n");
            collector.push_chunk_at(raw.as_bytes(), start + Duration::from_millis(ms));
        }
        collector.push_chunk_at(b"data: [DONE]\n\n", start + Duration::from_millis(140));

        let summary = collector.finish_at(start + Duration::from_millis(140));
        assert!((summary.ttft_ms.expect("ttft") - 85.0).abs() < 1e-6);
        assert!(summary.has_tool_calls);
        assert_eq!(summary.tool_calls.len(), 2);
        assert!(summary.usage_estimated);
        assert!(
            summary.completion_tokens > 0,
            "tool-call-only responses must still estimate completion tokens"
        );

        let tc0 = &summary.tool_calls[0];
        assert_eq!(tc0.index, 0);
        assert_eq!(tc0.id, "call_0");
        assert_eq!(tc0.call_type, "function");
        assert_eq!(tc0.function.name, "get_weather");
        assert!(tc0.arguments_valid_json);
        assert_eq!(
            tc0.function.parsed_arguments,
            Some(json!({"city": "Tunis 🌍", "unit": "celsius"}))
        );
        assert!(tc0.pretty_arguments().contains('\n'));

        let tc1 = &summary.tool_calls[1];
        assert_eq!(tc1.index, 1);
        assert_eq!(tc1.id, "call_1");
        assert_eq!(tc1.function.name, "calc");
        assert_eq!(tc1.function.arguments, "{\"expr\":1+");
        assert!(!tc1.arguments_valid_json);
        assert!(tc1.function.parsed_arguments.is_none());
        assert_eq!(tc1.pretty_arguments(), "{\"expr\":1+");

        let json_str = summary.tool_calls_json.as_deref().expect("tool_calls_json");
        let parsed: Value = serde_json::from_str(json_str).expect("valid tool_calls_json");
        assert_eq!(
            parsed[0]["function"]["parsed_arguments"]["city"],
            "Tunis 🌍"
        );
        assert_eq!(parsed[1]["arguments_valid_json"], false);
    }

    #[test]
    fn collector_handles_empty_stream_without_tokens_safely() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 0);
        collector.push_chunk_at(
            br#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            start + Duration::from_millis(10),
        );
        collector.push_chunk_at(b"\n\ndata: [DONE]\n\n", start + Duration::from_millis(10));

        let summary = collector.finish_at(start + Duration::from_millis(10));
        assert_eq!(summary.ttft_ms, None);
        assert_eq!(summary.itl_p50_ms, None);
        assert_eq!(summary.itl_p95_ms, None);
        assert_eq!(summary.completion_tokens, 0);
        assert_eq!(summary.tok_per_sec, None);
        assert!(summary.saw_done);
    }

    #[test]
    fn extracts_non_streaming_tool_calls() {
        let resp = json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": Value::Null,
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Tunis\"}"
                        }
                    }]
                }
            }]
        });

        let calls = extract_non_streaming_tool_calls(&resp);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_abc");
        assert_eq!(calls[0].function.name, "get_weather");
        assert!(calls[0].arguments_valid_json);
        assert_eq!(
            calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );
    }

    #[test]
    fn collector_handles_omitted_tool_index_object_arguments_and_trailing_eof_lag() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 32);

        // Backend omits `index` and emits JSON-object `arguments` (Ollama quirk)
        let chunk1 = format!(
            "data: {}\n\n",
            json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "id": "call_no_idx_1",
                            "function": {
                                "name": "get_weather",
                                "arguments": { "city": "Tunis" }
                            }
                        }]
                    }
                }]
            })
        );
        let chunk2 = format!(
            "data: {}\n\n",
            json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "id": "call_no_idx_2",
                            "function": {
                                "name": "ping",
                                "arguments": "{\"ok\":true}"
                            }
                        }]
                    }
                }]
            })
        );

        collector.push_chunk_at(chunk1.as_bytes(), start + Duration::from_millis(50));
        collector.push_chunk_at(chunk2.as_bytes(), start + Duration::from_millis(150));
        // Simulate a 2-second lag before upstream TCP EOF after last token
        let summary = collector.finish_at(start + Duration::from_millis(2150));

        assert_eq!(summary.tool_calls.len(), 2);
        assert_eq!(summary.tool_calls[0].index, 0);
        assert_eq!(summary.tool_calls[0].call_type, "function");
        assert!(summary.tool_calls[0].arguments_valid_json);
        assert_eq!(
            summary.tool_calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );
        assert_eq!(summary.tool_calls[1].index, 1);
        assert_eq!(summary.tool_calls[1].function.name, "ping");
        assert!(summary.tool_calls[1].arguments_valid_json);

        // Generation span is 100ms (50ms -> 150ms), NOT 2100ms; tok/s must reflect ~100ms span.
        let tps = summary.tok_per_sec.expect("tok/s");
        let expected_tps = summary.completion_tokens as f64 / 0.100;
        assert!(
            (tps - expected_tps).abs() < 1e-6,
            "expected tok/s={expected_tps}, got {tps}"
        );
    }

    #[test]
    fn empty_data_keepalive_without_blank_line_does_not_corrupt_following_json_frames() {
        let raw = concat!(
            "data:\n",
            "data:   \n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n",
            "data: [DONE]\n\n",
        );

        let mut parser = SseParser::new();
        let mut events = parser.push_chunk(raw.as_bytes());
        events.extend(parser.finish());

        assert_eq!(
            events,
            vec![
                SseEvent::Json(json!({"choices": [{"delta": {"content": "hello"}}]})),
                SseEvent::Json(json!({"choices": [{"delta": {"content": " world"}}]})),
                SseEvent::Done,
            ]
        );
        assert_eq!(parser.malformed_count(), 0);
        assert!(parser.is_done());
    }

    #[test]
    fn parser_bounds_oversized_lines_and_multiline_events_and_recovers() {
        // 1. Oversized single unterminated line split across chunks ending with CRLF split.
        let mut parser = SseParser::with_limits(32, 64);
        let mut events = Vec::new();
        events.extend(parser.push_chunk(b"data: 01234567890123456789012345"));
        events.extend(parser.push_chunk(b"678901234567890123456789\r"));
        // Leading LF belongs to the discarded line's CRLF terminator; next frame must parse cleanly.
        events.extend(parser.push_chunk(b"\ndata: {\"recovered\":1}\r\n\r\n"));
        // 2. Oversized multi-line event exceeding max_event_bytes (64).
        events.extend(parser.push_chunk(b"data: {\"big\":\"aaaaaaaaaaaaaaa\n"));
        events.extend(parser.push_chunk(b"data: bbbbbbbbbbbbbbbbbbbbbbbb\n"));
        events.extend(parser.push_chunk(b"data: cccccccccccccccccccccccc\n"));
        events.extend(parser.push_chunk(b"data: dddddddddddddddddddddddd\n"));
        events.extend(parser.push_chunk(b"\n"));
        // 3. Valid event after blank separator must parse cleanly.
        events.extend(parser.push_chunk(b"data: {\"recovered\":2}\n\ndata: [DONE]\n\n"));
        events.extend(parser.finish());

        assert_eq!(parser.malformed_count(), 2);
        assert!(parser.is_done());
        assert_eq!(events.len(), 5);
        assert!(matches!(events[0], SseEvent::Malformed(_)));
        assert_eq!(events[1], SseEvent::Json(json!({"recovered": 1})));
        assert!(matches!(events[2], SseEvent::Malformed(_)));
        assert_eq!(events[3], SseEvent::Json(json!({"recovered": 2})));
        assert_eq!(events[4], SseEvent::Done);
    }

    #[test]
    fn collector_deduplicates_repeated_tool_name_and_separates_reused_zero_index_by_id() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 48);

        let frames = [
            // First tool call repeats full name on every continuation chunk.
            (
                80u64,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_weather",
                                "type": "function",
                                "function": { "name": "get_weather", "arguments": "{\"city\":" }
                            }]
                        }
                    }]
                }),
            ),
            (
                105,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_weather",
                                "type": "function",
                                "function": { "name": "get_weather", "arguments": "\"Tunis\"}" }
                            }]
                        }
                    }]
                }),
            ),
            // Duplicate metadata-only flush chunk must NOT corrupt name or inject bogus ITL sample.
            (
                106,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_weather",
                                "type": "function",
                                "function": { "name": "get_weather", "arguments": "" }
                            }]
                        }
                    }]
                }),
            ),
            // Second distinct tool call mistakenly reusing `index: 0` (Ollama quirk).
            (
                130,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_time",
                                "type": "function",
                                "function": { "name": "get_time", "arguments": "{\"tz\":\"UTC\"}" }
                            }]
                        }
                    }]
                }),
            ),
        ];

        for (ms, payload) in frames {
            let raw = format!("data: {payload}\n\n");
            collector.push_chunk_at(raw.as_bytes(), start + Duration::from_millis(ms));
        }
        collector.push_chunk_at(b"data: [DONE]\n\n", start + Duration::from_millis(135));

        let summary = collector.finish_at(start + Duration::from_millis(135));
        assert_eq!(summary.tool_calls.len(), 2);
        // Only 3 real token-bearing chunks (80ms, 105ms, 130ms) => 2 ITL samples of 25ms each.
        assert_eq!(summary.token_chunk_count, 3);
        assert!((summary.itl_p50_ms.expect("p50") - 25.0).abs() < 1e-6);
        assert!((summary.itl_p95_ms.expect("p95") - 25.0).abs() < 1e-6);

        let tc0 = &summary.tool_calls[0];
        assert_eq!(tc0.id, "call_weather");
        assert_eq!(tc0.function.name, "get_weather");
        assert!(tc0.arguments_valid_json);
        assert_eq!(
            tc0.function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );

        let tc1 = &summary.tool_calls[1];
        assert_eq!(tc1.index, 1);
        assert_eq!(tc1.id, "call_time");
        assert_eq!(tc1.function.name, "get_time");
        assert!(tc1.arguments_valid_json);
        assert_eq!(tc1.function.parsed_arguments, Some(json!({"tz": "UTC"})));
    }

    #[test]
    fn collector_routes_idless_continuation_chunks_to_remapped_reused_index_slot() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 64);

        let frames = [
            // First tool call at index 0 with standard id-less continuation chunks.
            (
                80u64,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": { "name": "get_weather", "arguments": "" }
                            }]
                        }
                    }]
                }),
            ),
            (
                100,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "arguments": "{\"city\":" }
                            }]
                        }
                    }]
                }),
            ),
            (
                120,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "arguments": "\"Tunis\"}" }
                            }]
                        }
                    }]
                }),
            ),
            // Second tool call reusing index 0 with new id "call_b", followed by multiple
            // continuation chunks omitting id (and one with empty id "").
            (
                140,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_b",
                                "type": "function",
                                "function": { "name": "get_", "arguments": "" }
                            }]
                        }
                    }]
                }),
            ),
            (
                160,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "name": "time", "arguments": "{\"tz\":" }
                            }]
                        }
                    }]
                }),
            ),
            (
                180,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "",
                                "function": { "arguments": "\"Africa/" }
                            }]
                        }
                    }]
                }),
            ),
            (
                200,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "arguments": "Tunis\"}" }
                            }]
                        }
                    }]
                }),
            ),
            // Third tool call reusing index 0 again, with id-less continuation chunk.
            (
                220,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_c",
                                "type": "function",
                                "function": { "name": "convert_temp", "arguments": "{\"value\":" }
                            }]
                        }
                    }]
                }),
            ),
            (
                240,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "arguments": "24,\"unit\":\"C\"}" }
                            }]
                        }
                    }]
                }),
            ),
            // Fourth tool call using explicit index 1 (which collides with slot 1 owned by call_b),
            // followed by an id-less continuation chunk carrying index 1.
            (
                260,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 1,
                                "id": "call_d",
                                "type": "function",
                                "function": { "name": "notify", "arguments": "{\"ok\":" }
                            }]
                        }
                    }]
                }),
            ),
            (
                280,
                json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 1,
                                "function": { "arguments": "true}" }
                            }]
                        }
                    }]
                }),
            ),
        ];

        for (ms, payload) in frames {
            let raw = format!("data: {payload}\n\n");
            collector.push_chunk_at(raw.as_bytes(), start + Duration::from_millis(ms));
        }
        collector.push_chunk_at(b"data: [DONE]\n\n", start + Duration::from_millis(290));

        let summary = collector.finish_at(start + Duration::from_millis(290));
        assert_eq!(summary.tool_calls.len(), 4);

        let tc0 = &summary.tool_calls[0];
        assert_eq!(tc0.index, 0);
        assert_eq!(tc0.id, "call_a");
        assert_eq!(tc0.function.name, "get_weather");
        assert!(tc0.arguments_valid_json);
        assert_eq!(
            tc0.function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );

        let tc1 = &summary.tool_calls[1];
        assert_eq!(tc1.index, 1);
        assert_eq!(tc1.id, "call_b");
        assert_eq!(tc1.function.name, "get_time");
        assert!(tc1.arguments_valid_json);
        assert_eq!(
            tc1.function.parsed_arguments,
            Some(json!({"tz": "Africa/Tunis"}))
        );

        let tc2 = &summary.tool_calls[2];
        assert_eq!(tc2.index, 2);
        assert_eq!(tc2.id, "call_c");
        assert_eq!(tc2.function.name, "convert_temp");
        assert!(tc2.arguments_valid_json);
        assert_eq!(
            tc2.function.parsed_arguments,
            Some(json!({"value": 24, "unit": "C"}))
        );

        let tc3 = &summary.tool_calls[3];
        assert_eq!(tc3.index, 3);
        assert_eq!(tc3.id, "call_d");
        assert_eq!(tc3.function.name, "notify");
        assert!(tc3.arguments_valid_json);
        assert_eq!(tc3.function.parsed_arguments, Some(json!({"ok": true})));
    }

    #[test]
    fn collector_handles_reused_index_switchback_idless_collision_and_u64_max_index() {
        // 1. Switching back to an earlier tool call on a reused index by repeating its id
        //    updates the active remapping so subsequent id-less chunks follow it, and a new
        //    id-less index 1 call does not clobber slot 1 owned by remapped index 0.
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 32);
        let frames = [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"fn_a","arguments":"{\"a\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_b","type":"function","function":{"name":"fn_b","arguments":"{\"b\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"2}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"arguments":"1"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}}]}),
            // New tool call with index 1 and no id must not clobber slot 1 (owned by call_b from index 0).
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"type":"function","function":{"name":"fn_c","arguments":"{\"c\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"3}"}}]}}]}),
        ];
        for (i, payload) in frames.into_iter().enumerate() {
            let raw = format!("data: {payload}\n\n");
            collector.push_chunk_at(
                raw.as_bytes(),
                start + Duration::from_millis(50 + i as u64 * 10),
            );
        }
        let summary = collector.finish_at(start + Duration::from_millis(150));
        assert_eq!(summary.tool_calls.len(), 3);
        assert_eq!(summary.tool_calls[0].id, "call_a");
        assert_eq!(
            summary.tool_calls[0].function.parsed_arguments,
            Some(json!({"a": 1}))
        );
        assert_eq!(summary.tool_calls[1].id, "call_b");
        assert_eq!(
            summary.tool_calls[1].function.parsed_arguments,
            Some(json!({"b": 2}))
        );
        assert_eq!(summary.tool_calls[2].function.name, "fn_c");
        assert_eq!(
            summary.tool_calls[2].function.parsed_arguments,
            Some(json!({"c": 3}))
        );

        // 2. Reused u64::MAX index must never overflow usize, must preserve chronological order
        //    deterministically across 32-bit/64-bit, and must not collide with a subsequent index 0.
        let mut max_collector = SseCollector::new(start, 16);
        let max_idx = u64::MAX;
        let max_frames = [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":max_idx,"id":"max_1","type":"function","function":{"name":"f1","arguments":"{\"k\":1}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":max_idx,"id":"max_2","type":"function","function":{"name":"f2","arguments":"{\"k\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":max_idx,"function":{"arguments":"2}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"norm_0","type":"function","function":{"name":"f0","arguments":"{\"k\":0}"}}]}}]}),
        ];
        for payload in max_frames {
            let raw = format!("data: {payload}\n\n");
            max_collector.push_chunk_at(raw.as_bytes(), start + Duration::from_millis(10));
        }
        let max_summary = max_collector.finish_at(start + Duration::from_millis(20));
        assert_eq!(max_summary.tool_calls.len(), 3);
        assert_eq!(max_summary.tool_calls[0].index, 0);
        assert_eq!(max_summary.tool_calls[0].id, "max_1");
        assert_eq!(
            max_summary.tool_calls[0].function.parsed_arguments,
            Some(json!({"k": 1}))
        );
        assert_eq!(max_summary.tool_calls[1].index, 1);
        assert_eq!(max_summary.tool_calls[1].id, "max_2");
        assert_eq!(
            max_summary.tool_calls[1].function.parsed_arguments,
            Some(json!({"k": 2}))
        );
        assert_eq!(max_summary.tool_calls[2].index, 2);
        assert_eq!(max_summary.tool_calls[2].id, "norm_0");
        assert_eq!(
            max_summary.tool_calls[2].function.parsed_arguments,
            Some(json!({"k": 0}))
        );
    }

    #[test]
    fn collector_ignores_noop_metadata_flush_hijacking_remapped_index() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 32);
        let frames = [
            (
                50u64,
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tunis\"}"}}]}}]}),
            ),
            (
                70,
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_b","type":"function","function":{"name":"get_time","arguments":"{\"tz\":"}}]}}]}),
            ),
            // Redundant no-op metadata echo for call_a must NOT hijack active_tool_slots[0] or inject ITL.
            (
                71,
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}),
            ),
            // Id-less continuation for call_b must still route to call_b (slot 1).
            (
                90,
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Africa/Tunis\"}"}}]}}]}),
            ),
        ];

        for (ms, payload) in frames {
            let raw = format!("data: {payload}\n\n");
            collector.push_chunk_at(raw.as_bytes(), start + Duration::from_millis(ms));
        }
        let summary = collector.finish_at(start + Duration::from_millis(100));

        assert_eq!(summary.tool_calls.len(), 2);
        assert_eq!(summary.token_chunk_count, 3);
        assert!((summary.itl_p50_ms.expect("p50") - 20.0).abs() < 1e-6);

        assert_eq!(summary.tool_calls[0].id, "call_a");
        assert!(summary.tool_calls[0].arguments_valid_json);
        assert_eq!(
            summary.tool_calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );

        assert_eq!(summary.tool_calls[1].id, "call_b");
        assert!(summary.tool_calls[1].arguments_valid_json);
        assert_eq!(
            summary.tool_calls[1].function.parsed_arguments,
            Some(json!({"tz": "Africa/Tunis"}))
        );
    }

    #[test]
    fn collector_separates_idless_and_indexless_reused_slots_while_preserving_late_id() {
        let start = Instant::now();

        // A: Id-less first call on index 0, followed by call_b on index 0 + id-less continuation.
        let mut c1 = SseCollector::new(start, 16);
        for payload in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tunis\"}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_b","type":"function","function":{"name":"get_time","arguments":"{\"tz\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"UTC\"}"}}]}}]}),
        ] {
            c1.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }
        let s1 = c1.finish_at(start + Duration::from_millis(10));
        assert_eq!(s1.tool_calls.len(), 2);
        assert_eq!(s1.tool_calls[0].function.name, "get_weather");
        assert_eq!(
            s1.tool_calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );
        assert_eq!(s1.tool_calls[1].id, "call_b");
        assert_eq!(s1.tool_calls[1].function.name, "get_time");
        assert_eq!(
            s1.tool_calls[1].function.parsed_arguments,
            Some(json!({"tz": "UTC"}))
        );

        // B: Two calls reusing index 0 with the SAME function name (first id-less, second with id).
        let mut c2 = SseCollector::new(start, 16);
        for payload in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tunis\"}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}}]}),
        ] {
            c2.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }
        let s2 = c2.finish_at(start + Duration::from_millis(10));
        assert_eq!(s2.tool_calls.len(), 2);
        assert_eq!(
            s2.tool_calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );
        assert_eq!(s2.tool_calls[1].id, "call_2");
        assert_eq!(
            s2.tool_calls[1].function.parsed_arguments,
            Some(json!({"city": "Paris"}))
        );

        // C: Two completely id-less calls reusing index 0 with distinct names + continuation.
        let mut c3 = SseCollector::new(start, 16);
        for payload in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tunis\"}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"get_time","arguments":"{\"tz\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"UTC\"}"}}]}}]}),
        ] {
            c3.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }
        let s3 = c3.finish_at(start + Duration::from_millis(10));
        assert_eq!(s3.tool_calls.len(), 2);
        assert_eq!(s3.tool_calls[0].function.name, "get_weather");
        assert_eq!(
            s3.tool_calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );
        assert_eq!(s3.tool_calls[1].function.name, "get_time");
        assert_eq!(
            s3.tool_calls[1].function.parsed_arguments,
            Some(json!({"tz": "UTC"}))
        );

        // D: Index-less first call followed by explicit index 0 id-less second call.
        let mut c4 = SseCollector::new(start, 16);
        for payload in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_a","type":"function","function":{"name":"fn_a","arguments":"{\"a\":1}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"fn_b","arguments":"{\"b\":2}"}}]}}]}),
        ] {
            c4.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }
        let s4 = c4.finish_at(start + Duration::from_millis(10));
        assert_eq!(s4.tool_calls.len(), 2);
        assert_eq!(s4.tool_calls[0].id, "call_a");
        assert_eq!(
            s4.tool_calls[0].function.parsed_arguments,
            Some(json!({"a": 1}))
        );
        assert_eq!(s4.tool_calls[1].function.name, "fn_b");
        assert_eq!(
            s4.tool_calls[1].function.parsed_arguments,
            Some(json!({"b": 2}))
        );

        // E: Late-arriving id on an incomplete first call must still merge into slot 0.
        let mut c5 = SseCollector::new(start, 16);
        for payload in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"get_weather","arguments":"{\"city\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_late","function":{"arguments":"\"Tunis\"}"}}]}}]}),
        ] {
            c5.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }
        let s5 = c5.finish_at(start + Duration::from_millis(10));
        assert_eq!(s5.tool_calls.len(), 1);
        assert_eq!(s5.tool_calls[0].id, "call_late");
        assert_eq!(
            s5.tool_calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );

        // F: Late-arriving id-only chunk after complete JSON attaches to slot 0 without splitting.
        let mut c6 = SseCollector::new(start, 16);
        for payload in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"ping","arguments":"{\"ok\":true}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_only_id"}]}}]}),
        ] {
            c6.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }
        let s6 = c6.finish_at(start + Duration::from_millis(10));
        assert_eq!(s6.tool_calls.len(), 1);
        assert_eq!(s6.tool_calls[0].id, "call_only_id");
        assert_eq!(
            s6.tool_calls[0].function.parsed_arguments,
            Some(json!({"ok": true}))
        );
    }

    #[test]
    fn collector_handles_structured_object_placeholders_duplicates_and_zero_arg_calls() {
        let start = Instant::now();

        // A: Empty JSON object `{}` placeholder followed by string fragments.
        let mut c1 = SseCollector::new(start, 16);
        for payload in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_p","type":"function","function":{"name":"get_weather","arguments":{}}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Tunis\"}"}}]}}]}),
        ] {
            c1.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }
        let s1 = c1.finish_at(start + Duration::from_millis(10));
        assert_eq!(s1.tool_calls.len(), 1);
        assert!(s1.tool_calls[0].arguments_valid_json);
        assert_eq!(
            s1.tool_calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );

        // B: Duplicate structured object flush & empty object flush must not corrupt or add ITL.
        let mut c2 = SseCollector::new(start, 16);
        c2.push_chunk_at(
            format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_obj","type":"function","function":{"name":"get_weather","arguments":{"city":"Tunis"}}}]}}]})
            )
            .as_bytes(),
            start + Duration::from_millis(40),
        );
        c2.push_chunk_at(
            format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_obj","type":"function","function":{"name":"get_weather","arguments":{"city":"Tunis"}}}]}}]})
            )
            .as_bytes(),
            start + Duration::from_millis(45),
        );
        c2.push_chunk_at(
            format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_obj","function":{"arguments":{}}}]}}]})
            )
            .as_bytes(),
            start + Duration::from_millis(50),
        );
        let s2 = c2.finish_at(start + Duration::from_millis(60));
        assert_eq!(s2.tool_calls.len(), 1);
        assert_eq!(s2.token_chunk_count, 1);
        assert_eq!(s2.itl_p50_ms, None);
        assert!(s2.tool_calls[0].arguments_valid_json);
        assert_eq!(
            s2.tool_calls[0].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );

        // C: Standalone zero-argument tool call with `{}` followed by another structured call.
        let mut c3 = SseCollector::new(start, 16);
        for payload in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"get_time","arguments":{}}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"get_weather","arguments":{"city":"Tunis"}}}]}}]}),
        ] {
            c3.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }
        let s3 = c3.finish_at(start + Duration::from_millis(10));
        assert_eq!(s3.tool_calls.len(), 2);
        assert_eq!(s3.tool_calls[0].function.name, "get_time");
        assert!(s3.tool_calls[0].arguments_valid_json);
        assert_eq!(s3.tool_calls[0].function.parsed_arguments, Some(json!({})));
        assert_eq!(s3.tool_calls[1].function.name, "get_weather");
        assert!(s3.tool_calls[1].arguments_valid_json);
        assert_eq!(
            s3.tool_calls[1].function.parsed_arguments,
            Some(json!({"city": "Tunis"}))
        );
    }

    #[test]
    fn collector_isolates_primary_choice_in_multi_choice_streams() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 16);
        let frames = [
            (
                30u64,
                json!({"choices":[{"index":1,"delta":{"content":"ALT-0"}}]}),
            ),
            (
                50,
                json!({"choices":[{"index":0,"delta":{"content":"Hello"}}]}),
            ),
            (
                60,
                json!({"choices":[{"index":1,"delta":{"content":"ALT-1","tool_calls":[{"index":0,"id":"call_alt","type":"function","function":{"name":"wrong","arguments":"{}"}}]}}]}),
            ),
            (
                80,
                json!({"choices":[{"index":1,"delta":{"content":"ALT-2"}},{"index":0,"delta":{"content":" world"}}]}),
            ),
            (
                90,
                json!({"choices":[{"index":1,"delta":{},"finish_reason":"length"},{"index":0,"delta":{},"finish_reason":"stop"}]}),
            ),
        ];

        for (ms, payload) in frames {
            collector.push_chunk_at(
                format!("data: {payload}\n\n").as_bytes(),
                start + Duration::from_millis(ms),
            );
        }
        collector.push_chunk_at(b"data: [DONE]\n\n", start + Duration::from_millis(95));
        let summary = collector.finish_at(start + Duration::from_millis(95));

        assert_eq!(summary.assembled_text, "Hello world");
        assert!(!summary.has_tool_calls);
        assert_eq!(summary.finish_reason.as_deref(), Some("stop"));
        assert!((summary.ttft_ms.expect("ttft") - 50.0).abs() < 1e-6);
        assert_eq!(summary.token_chunk_count, 2);
        assert!((summary.itl_p50_ms.expect("p50") - 30.0).abs() < 1e-6);

        // Non-streaming multi-choice extraction also selects choice index 0 even when out of order.
        let non_stream = json!({
            "choices": [
                {
                    "index": 1,
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{"id": "alt", "type": "function", "function": {"name": "wrong", "arguments": "{}"}}]
                    }
                },
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{"id": "primary", "type": "function", "function": {"name": "right", "arguments": "{\"ok\":true}"}}]
                    }
                }
            ]
        });
        let extracted = extract_non_streaming_tool_calls(&non_stream);
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].id, "primary");
        assert_eq!(extracted[0].function.name, "right");
    }

    #[test]
    fn collector_bounds_max_tool_calls_and_active_slot_maps() {
        let start = Instant::now();
        let mut collector = SseCollector::with_max_tool_calls(start, 16, 4);

        for i in 0..50u64 {
            let payload = json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": i,
                            "id": format!("call_{i}"),
                            "type": "function",
                            "function": {
                                "name": format!("fn_{i}"),
                                "arguments": "{\"n\":"
                            }
                        }]
                    }
                }]
            });
            collector.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }

        // Continuations for already-accepted slots must still finish cleanly after cap is reached.
        for i in 0..4u64 {
            let payload = json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": i,
                            "function": { "arguments": format!("{i}}}") }
                        }]
                    }
                }]
            });
            collector.push_chunk_at(format!("data: {payload}\n\n").as_bytes(), start);
        }

        assert!(collector.active_tool_slots.len() <= 4);
        assert!(collector.tool_slots_by_id.len() <= 4);
        let summary = collector.finish_at(start + Duration::from_millis(10));
        assert_eq!(summary.tool_calls.len(), 4);
        for (i, tc) in summary.tool_calls.iter().enumerate() {
            assert_eq!(tc.id, format!("call_{i}"));
            assert!(tc.arguments_valid_json);
            assert_eq!(tc.function.parsed_arguments, Some(json!({"n": i})));
        }
    }

    #[test]
    fn compute_percentile_returns_none_for_non_finite_p() {
        let samples = [10.0, 20.0, 30.0];
        assert_eq!(compute_percentile(&samples, f64::NAN), None);
        assert_eq!(compute_percentile(&samples, f64::INFINITY), None);
        assert_eq!(compute_percentile(&samples, f64::NEG_INFINITY), None);
    }

    #[test]
    fn collector_caps_assembled_text_preserving_utf8_and_token_estimate() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 16);

        // Push 16 MiB - 2 bytes of ASCII, then a 4-byte emoji so the boundary splits mid-char,
        // followed by extra ASCII bytes beyond the cap.
        let one_mib = "a".repeat(1024 * 1024);
        for i in 0..15u64 {
            let payload = json!({
                "choices": [{"index": 0, "delta": {"content": one_mib}}]
            });
            collector.push_chunk_at(
                format!("data: {payload}\n\n").as_bytes(),
                start + Duration::from_millis(10 + i),
            );
        }
        let almost_one_mib = "a".repeat(1024 * 1024 - 2);
        let boundary_payload = json!({
            "choices": [{"index": 0, "delta": {"content": almost_one_mib}}]
        });
        collector.push_chunk_at(
            format!("data: {boundary_payload}\n\n").as_bytes(),
            start + Duration::from_millis(30),
        );

        let extra = format!("🌍{}", "b".repeat(4096));
        let extra_payload = json!({
            "choices": [{"index": 0, "delta": {"content": extra}}]
        });
        collector.push_chunk_at(
            format!("data: {extra_payload}\n\n").as_bytes(),
            start + Duration::from_millis(40),
        );
        collector.push_chunk_at(b"data: [DONE]\n\n", start + Duration::from_millis(45));

        let summary = collector.finish_at(start + Duration::from_millis(45));
        assert!(summary.assembled_text.len() <= MAX_ASSEMBLED_TEXT_BYTES);
        assert_eq!(summary.assembled_text.len(), MAX_ASSEMBLED_TEXT_BYTES - 2);
        let expected_observed = 15 * 1024 * 1024 + (1024 * 1024 - 2) + extra.len();
        assert_eq!(
            summary.completion_tokens,
            estimate_tokens_from_bytes(expected_observed)
        );
    }

    #[test]
    fn collector_caps_tool_metadata_tool_args_and_itl_samples() {
        let start = Instant::now();
        let mut collector = SseCollector::new(start, 32);

        let huge_id = format!("{}🌍", "i".repeat(MAX_TOOL_METADATA_BYTES + 128));
        let huge_type = format!("{}🌍", "t".repeat(MAX_TOOL_METADATA_BYTES + 128));
        let huge_name = format!("{}🌍", "n".repeat(MAX_TOOL_METADATA_BYTES + 128));
        let first = json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": huge_id,
                        "type": huge_type,
                        "function": {
                            "name": huge_name,
                            "arguments": "{\"k\":\""
                        }
                    }]
                }
            }]
        });
        collector.push_chunk_at(format!("data: {first}\n\n").as_bytes(), start);

        // Exceed MAX_TOOL_ARGS_BYTES across two tool calls using valid 1 MiB fragments.
        let one_mib_frag = "x".repeat(1024 * 1024);
        for i in 0..17u64 {
            let payload = json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": huge_id,
                            "function": { "arguments": one_mib_frag }
                        }]
                    }
                }]
            });
            collector.push_chunk_at(
                format!("data: {payload}\n\n").as_bytes(),
                start + Duration::from_millis(1 + i),
            );
        }

        // Second tool call after arg budget is exhausted should keep args empty and stay valid/safe.
        let second = json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 1,
                        "id": "call_second",
                        "type": "function",
                        "function": {
                            "name": "ping",
                            "arguments": "{\"ok\":true}"
                        }
                    }]
                }
            }]
        });
        collector.push_chunk_at(
            format!("data: {second}\n\n").as_bytes(),
            start + Duration::from_millis(30),
        );

        // Push > MAX_ITL_SAMPLES small content tokens to exercise deterministic reservoir cap.
        for i in 0..(MAX_ITL_SAMPLES + 512) {
            let payload = json!({
                "choices": [{"index": 0, "delta": {"content": "x"}}]
            });
            collector.push_chunk_at(
                format!("data: {payload}\n\n").as_bytes(),
                start + Duration::from_millis(50 + i as u64),
            );
        }

        assert_eq!(collector.itl_samples_ms.len(), MAX_ITL_SAMPLES);
        assert_eq!(
            collector.itl_total_samples,
            (MAX_ITL_SAMPLES + 512 + 18) as u64
        );

        let summary = collector.finish_at(start + Duration::from_millis(20_000));
        assert_eq!(summary.tool_calls.len(), 2);
        let tc0 = &summary.tool_calls[0];
        assert!(tc0.id.len() <= MAX_TOOL_METADATA_BYTES);
        assert!(tc0.call_type.len() <= MAX_TOOL_METADATA_BYTES);
        assert!(tc0.function.name.len() <= MAX_TOOL_METADATA_BYTES);
        assert!(!tc0.arguments_valid_json);
        assert_eq!(
            tc0.function.arguments.len() + summary.tool_calls[1].function.arguments.len(),
            MAX_TOOL_ARGS_BYTES
        );
        assert!(summary.itl_p50_ms.is_some());
        assert!(summary.itl_p95_ms.is_some());
    }
}

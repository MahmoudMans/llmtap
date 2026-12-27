use serde_json::Value;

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

#[derive(Debug, Default)]
struct SseLineState {
    data_buf: String,
    has_data: bool,
    first_line: bool,
    done: bool,
    malformed_count: usize,
}

impl SseLineState {
    fn new() -> Self {
        Self {
            data_buf: String::new(),
            has_data: false,
            first_line: true,
            done: false,
            malformed_count: 0,
        }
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
            self.flush_data_buf(events);
            self.done = true;
            events.push(SseEvent::Done);
            return;
        }

        if !self.has_data {
            if !trimmed.is_empty() {
                if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                    events.push(SseEvent::Json(parsed));
                    return;
                }
            }
            self.data_buf.clear();
            self.data_buf.push_str(value);
            self.has_data = true;
        } else {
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
/// UTF-8 sequences split across chunks are never corrupted.
#[derive(Debug)]
pub struct SseParser {
    pending: Vec<u8>,
    state: SseLineState,
}

impl Default for SseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl SseParser {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
            state: SseLineState::new(),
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

        self.pending.extend_from_slice(chunk);

        let mut cursor = 0usize;
        while cursor < self.pending.len() {
            let slice = &self.pending[cursor..];
            let Some(rel_pos) = slice.iter().position(|&b| b == b'\n' || b == b'\r') else {
                break;
            };
            let abs_pos = cursor + rel_pos;
            if self.pending[abs_pos] == b'\r' {
                if abs_pos + 1 >= self.pending.len() {
                    // Trailing CR at chunk boundary: defer until next byte arrives so CRLF is
                    // never misread as two line breaks.
                    break;
                }
                let next_cursor = if self.pending[abs_pos + 1] == b'\n' {
                    abs_pos + 2
                } else {
                    abs_pos + 1
                };
                self.state
                    .process_line(&self.pending[cursor..abs_pos], &mut events);
                cursor = next_cursor;
            } else {
                self.state
                    .process_line(&self.pending[cursor..abs_pos], &mut events);
                cursor = abs_pos + 1;
            }

            if self.state.done {
                self.pending.clear();
                return events;
            }
        }

        if cursor > 0 {
            if cursor >= self.pending.len() {
                self.pending.clear();
            } else {
                self.pending.drain(..cursor);
            }
        }

        events
    }

    /// Flushes any trailing line or buffered multi-line event at stream EOF. Idempotent.
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut events = Vec::new();
        if self.state.done {
            self.pending.clear();
            return events;
        }

        if !self.pending.is_empty() {
            let mut trailing = std::mem::take(&mut self.pending);
            if trailing.last() == Some(&b'\r') {
                trailing.pop();
            }
            self.state.process_line(&trailing, &mut events);
        }

        if !self.state.done {
            self.state.flush_data_buf(&mut events);
        }

        events
    }
}

#[cfg(test)]
mod tests {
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
}

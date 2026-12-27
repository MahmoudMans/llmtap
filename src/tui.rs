use std::collections::{HashSet, VecDeque};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use chrono::DateTime;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Sparkline, Wrap};
use ratatui::Frame;
use serde_json::Value;

use crate::config::CacheMode;
use crate::metrics::MetricsTracker;
use crate::proxy::CompletedTrace;
use crate::router::{BackendHealth, HealthStatus};
use crate::sse::AssembledToolCall;

/// Maximum number of traces retained in the TUI scrolling list.
pub const MAX_TUI_TRACES: usize = 500;

/// Duration a footer status toast remains visible before auto-clearing.
const STATUS_TOAST_TTL: Duration = Duration::from_secs(5);

/// Active tab inside the right-hand inspector detail pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DetailTab {
    #[default]
    Conversation,
    Tools,
    Raw,
    Metrics,
}

impl DetailTab {
    pub const ALL: [DetailTab; 4] = [
        DetailTab::Conversation,
        DetailTab::Tools,
        DetailTab::Raw,
        DetailTab::Metrics,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::Conversation => 0,
            Self::Tools => 1,
            Self::Raw => 2,
            Self::Metrics => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Conversation => "[1] Conv",
            Self::Tools => "[2] Tools",
            Self::Raw => "[3] Raw",
            Self::Metrics => "[4] Metrics",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Conversation => Self::Tools,
            Self::Tools => Self::Raw,
            Self::Raw => Self::Metrics,
            Self::Metrics => Self::Conversation,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::Conversation => Self::Metrics,
            Self::Tools => Self::Conversation,
            Self::Raw => Self::Tools,
            Self::Metrics => Self::Raw,
        }
    }
}

/// Active keyboard input mode for the TUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputMode {
    #[default]
    Normal,
    Search,
}

/// Transient footer status notification.
#[derive(Debug, Clone)]
pub struct StatusToast {
    pub message: String,
    pub is_error: bool,
    pub created_at: Instant,
}

/// Precomputed searchable metadata extracted once when a trace enters the TUI.
#[derive(Debug, Clone)]
struct TraceEntry {
    trace: CompletedTrace,
    requested_model: Option<String>,
    display_route: String,
    search_tokens_haystack: Vec<String>,
    search_full_lower: String,
}

impl TraceEntry {
    fn from_trace(trace: CompletedTrace) -> Self {
        let parsed_req = serde_json::from_str::<Value>(&trace.request_json).ok();
        let requested_model = parsed_req
            .as_ref()
            .and_then(|v| v.get("model"))
            .and_then(Value::as_str)
            .map(str::to_owned);

        let display_route = match requested_model.as_deref() {
            Some(req_model) if !req_model.is_empty() && req_model != trace.model => {
                format!("{req_model}->{}", trace.model)
            }
            _ => trace.model.clone(),
        };

        let mut search_parts = Vec::new();
        search_parts.push(trace.model.to_lowercase());
        search_parts.push(trace.backend.to_lowercase());
        search_parts.push(display_route.to_lowercase());
        if let Some(ref req_m) = requested_model {
            search_parts.push(req_m.to_lowercase());
        }

        // Declared tool names from request JSON.
        if let Some(ref req_val) = parsed_req {
            for name in extract_declared_tool_names(req_val) {
                search_parts.push(name.to_lowercase());
            }
            let prompt_text = extract_prompt_text_for_search(req_val);
            if !prompt_text.is_empty() {
                search_parts.push(prompt_text.to_lowercase());
            }
        }

        // Emitted tool names.
        for tc in resolve_trace_tool_calls(&trace) {
            if !tc.function.name.is_empty() {
                search_parts.push(tc.function.name.to_lowercase());
            }
        }

        if !trace.assembled_text.is_empty() {
            search_parts.push(trace.assembled_text.to_lowercase());
        }

        let search_full_lower = search_parts.join(" ");
        let mut search_tokens_haystack = Vec::new();
        // Keep full identifiers (model, route, backend, tool names) intact as fuzzy targets.
        search_tokens_haystack.push(trace.model.to_lowercase());
        search_tokens_haystack.push(trace.backend.to_lowercase());
        search_tokens_haystack.push(display_route.to_lowercase());
        if let Some(ref req_m) = requested_model {
            search_tokens_haystack.push(req_m.to_lowercase());
        }
        if let Some(ref req_val) = parsed_req {
            for name in extract_declared_tool_names(req_val) {
                search_tokens_haystack.push(name.to_lowercase());
            }
        }
        for tc in resolve_trace_tool_calls(&trace) {
            if !tc.function.name.is_empty() {
                search_tokens_haystack.push(tc.function.name.to_lowercase());
            }
        }
        for word in search_full_lower
            .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']'))
            .filter(|w| !w.is_empty())
        {
            search_tokens_haystack.push(word.to_string());
        }

        Self {
            trace,
            requested_model,
            display_route,
            search_tokens_haystack,
            search_full_lower,
        }
    }

    fn matches_query(&self, query: &str) -> bool {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return true;
        }
        let lower_query = trimmed.to_lowercase();
        lower_query.split_whitespace().all(|needle| {
            self.search_full_lower.contains(needle)
                || self
                    .search_tokens_haystack
                    .iter()
                    .any(|token| is_subsequence(needle, token))
        })
    }
}

/// Returns true when every character in `needle` appears in `haystack` in order.
pub fn is_subsequence(needle: &str, haystack: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let mut needle_chars = needle.chars();
    let mut current = match needle_chars.next() {
        Some(c) => c,
        None => return true,
    };
    for h in haystack.chars() {
        if h == current {
            match needle_chars.next() {
                Some(next_c) => current = next_c,
                None => return true,
            }
        }
    }
    false
}

/// Core pure UI state for the live `ratatui` inspector.
pub struct TuiApp {
    bind_addr: String,
    cache_mode: CacheMode,
    backends: Vec<BackendHealth>,
    traces: VecDeque<TraceEntry>,
    seen_ids: HashSet<String>,
    metrics: MetricsTracker,
    active_tab: DetailTab,
    input_mode: InputMode,
    search_query: String,
    selected_filtered_idx: usize,
    selected_trace_id: Option<String>,
    detail_scroll: u16,
    toast: Option<StatusToast>,
    should_quit: bool,
}

impl TuiApp {
    pub fn new(
        bind_addr: impl Into<String>,
        cache_mode: CacheMode,
        backends: Vec<BackendHealth>,
    ) -> Self {
        Self {
            bind_addr: bind_addr.into(),
            cache_mode,
            backends,
            traces: VecDeque::with_capacity(MAX_TUI_TRACES),
            seen_ids: HashSet::new(),
            metrics: MetricsTracker::new(),
            active_tab: DetailTab::Conversation,
            input_mode: InputMode::Normal,
            search_query: String::new(),
            selected_filtered_idx: 0,
            selected_trace_id: None,
            detail_scroll: 0,
            toast: None,
            should_quit: false,
        }
    }

    pub fn with_bind_socket(
        addr: SocketAddr,
        cache_mode: CacheMode,
        backends: Vec<BackendHealth>,
    ) -> Self {
        Self::new(addr.to_string(), cache_mode, backends)
    }

    pub fn bind_addr(&self) -> &str {
        &self.bind_addr
    }

    pub fn cache_mode(&self) -> CacheMode {
        self.cache_mode
    }

    pub fn set_cache_mode(&mut self, mode: CacheMode) {
        self.cache_mode = mode;
    }

    pub fn set_backends(&mut self, backends: Vec<BackendHealth>) {
        self.backends = backends;
    }

    pub fn active_tab(&self) -> DetailTab {
        self.active_tab
    }

    pub fn set_active_tab(&mut self, tab: DetailTab) {
        if self.active_tab != tab {
            self.active_tab = tab;
            self.detail_scroll = 0;
        }
    }

    pub fn input_mode(&self) -> InputMode {
        self.input_mode
    }

    pub fn search_query(&self) -> &str {
        &self.search_query
    }

    pub fn set_search_query(&mut self, query: impl Into<String>) {
        self.search_query = query.into();
        self.reconcile_selection();
    }

    pub fn detail_scroll(&self) -> u16 {
        self.detail_scroll
    }

    pub fn metrics(&self) -> &MetricsTracker {
        &self.metrics
    }

    pub fn trace_count(&self) -> usize {
        self.traces.len()
    }

    pub fn should_quit(&self) -> bool {
        self.should_quit
    }

    pub fn set_toast(&mut self, message: impl Into<String>, is_error: bool) {
        self.toast = Some(StatusToast {
            message: message.into(),
            is_error,
            created_at: Instant::now(),
        });
    }

    pub fn toast(&self) -> Option<&StatusToast> {
        self.toast.as_ref()
    }

    pub fn expire_toast(&mut self) {
        if let Some(ref toast) = self.toast {
            if toast.created_at.elapsed() >= STATUS_TOAST_TTL {
                self.toast = None;
            }
        }
    }

    /// Preloads traces retrieved from SQLite (which arrive newest-first) in chronological order
    /// so rolling metrics and sparklines preserve exact history while displaying newest first.
    pub fn preload_traces(&mut self, newest_first: Vec<CompletedTrace>) {
        for trace in newest_first.into_iter().rev() {
            self.push_trace(trace);
        }
        self.selected_filtered_idx = 0;
        self.selected_trace_id = self.filtered_entries().first().map(|e| e.trace.id.clone());
    }

    /// Pushes a newly completed trace to the top of the live trace list, deduplicating by ID.
    pub fn push_trace(&mut self, trace: CompletedTrace) {
        if !self.seen_ids.insert(trace.id.clone()) {
            return;
        }
        let was_following_top = self.selected_filtered_idx == 0;
        let prev_selected_id = self.selected_trace_id.clone();

        self.metrics.record_completed_trace(&trace);
        let entry = TraceEntry::from_trace(trace);

        if self.traces.len() >= MAX_TUI_TRACES {
            if let Some(evicted) = self.traces.pop_back() {
                self.seen_ids.remove(&evicted.trace.id);
            }
        }
        self.traces.push_front(entry);

        if was_following_top || prev_selected_id.is_none() {
            self.selected_filtered_idx = 0;
            self.selected_trace_id = self.filtered_entries().first().map(|e| e.trace.id.clone());
        } else {
            self.selected_trace_id = prev_selected_id;
            self.reconcile_selection();
        }
    }

    fn filtered_entries(&self) -> Vec<&TraceEntry> {
        self.traces
            .iter()
            .filter(|entry| entry.matches_query(&self.search_query))
            .collect()
    }

    pub fn filtered_count(&self) -> usize {
        self.filtered_entries().len()
    }

    pub fn selected_trace(&self) -> Option<&CompletedTrace> {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            return None;
        }
        let idx = self.selected_filtered_idx.min(filtered.len() - 1);
        Some(&filtered[idx].trace)
    }

    fn selected_entry(&self) -> Option<&TraceEntry> {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            return None;
        }
        let idx = self.selected_filtered_idx.min(filtered.len() - 1);
        Some(filtered[idx])
    }

    fn reconcile_selection(&mut self) {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            drop(filtered);
            self.selected_filtered_idx = 0;
            self.selected_trace_id = None;
            return;
        }
        if let Some(ref target_id) = self.selected_trace_id {
            if let Some(pos) = filtered.iter().position(|e| &e.trace.id == target_id) {
                drop(filtered);
                self.selected_filtered_idx = pos;
                return;
            }
        }
        let clamped_idx = self.selected_filtered_idx.min(filtered.len() - 1);
        let new_id = filtered[clamped_idx].trace.id.clone();
        drop(filtered);
        self.selected_filtered_idx = clamped_idx;
        self.selected_trace_id = Some(new_id);
        self.detail_scroll = 0;
    }

    pub fn select_next(&mut self) {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            return;
        }
        let next = (self.selected_filtered_idx + 1).min(filtered.len() - 1);
        if next != self.selected_filtered_idx {
            let new_id = filtered[next].trace.id.clone();
            drop(filtered);
            self.selected_filtered_idx = next;
            self.selected_trace_id = Some(new_id);
            self.detail_scroll = 0;
        }
    }

    pub fn select_prev(&mut self) {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            return;
        }
        let prev = self.selected_filtered_idx.saturating_sub(1);
        if prev != self.selected_filtered_idx {
            let new_id = filtered[prev].trace.id.clone();
            drop(filtered);
            self.selected_filtered_idx = prev;
            self.selected_trace_id = Some(new_id);
            self.detail_scroll = 0;
        }
    }

    pub fn select_first(&mut self) {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            return;
        }
        let new_id = filtered[0].trace.id.clone();
        drop(filtered);
        self.selected_filtered_idx = 0;
        self.selected_trace_id = Some(new_id);
        self.detail_scroll = 0;
    }

    pub fn select_last(&mut self) {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            return;
        }
        let last = filtered.len() - 1;
        let new_id = filtered[last].trace.id.clone();
        drop(filtered);
        self.selected_filtered_idx = last;
        self.selected_trace_id = Some(new_id);
        self.detail_scroll = 0;
    }

    pub fn scroll_detail_down(&mut self, lines: u16) {
        self.detail_scroll = self.detail_scroll.saturating_add(lines);
    }

    pub fn scroll_detail_up(&mut self, lines: u16) {
        self.detail_scroll = self.detail_scroll.saturating_sub(lines);
    }

    /// Processes a single keyboard event for navigation, tabs, and live fuzzy search.
    pub fn handle_key_event(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) && matches!(key.code, KeyCode::Char('c')) {
            self.should_quit = true;
            return;
        }

        match self.input_mode {
            InputMode::Search => self.handle_search_key(key),
            InputMode::Normal => self.handle_normal_key(key),
        }
    }

    fn handle_search_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.search_query.clear();
                self.input_mode = InputMode::Normal;
                self.reconcile_selection();
            }
            KeyCode::Enter => {
                self.input_mode = InputMode::Normal;
            }
            KeyCode::Backspace => {
                self.search_query.pop();
                self.reconcile_selection();
            }
            KeyCode::Down => self.select_next(),
            KeyCode::Up => self.select_prev(),
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.search_query.push(c);
                self.reconcile_selection();
            }
            _ => {}
        }
    }

    fn handle_normal_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char('q') => self.should_quit = true,
            KeyCode::Char('1') => self.set_active_tab(DetailTab::Conversation),
            KeyCode::Char('2') => self.set_active_tab(DetailTab::Tools),
            KeyCode::Char('3') => self.set_active_tab(DetailTab::Raw),
            KeyCode::Char('4') => self.set_active_tab(DetailTab::Metrics),
            KeyCode::Tab => self.set_active_tab(self.active_tab.next()),
            KeyCode::BackTab => self.set_active_tab(self.active_tab.prev()),
            KeyCode::Char('/') => {
                self.input_mode = InputMode::Search;
            }
            KeyCode::Esc if !self.search_query.is_empty() => {
                self.search_query.clear();
                self.reconcile_selection();
            }
            KeyCode::Down | KeyCode::Char('j') => self.select_next(),
            KeyCode::Up | KeyCode::Char('k') => self.select_prev(),
            KeyCode::Home | KeyCode::Char('g') => self.select_first(),
            KeyCode::End | KeyCode::Char('G') => self.select_last(),
            KeyCode::Char('J') => self.scroll_detail_down(1),
            KeyCode::Char('K') => self.scroll_detail_up(1),
            KeyCode::PageDown => self.scroll_detail_down(10),
            KeyCode::PageUp => self.scroll_detail_up(10),
            KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.scroll_detail_down(10);
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.scroll_detail_up(10);
            }
            _ => {}
        }
    }

    /// Renders the complete inspector layout onto `frame`.
    pub fn render(&self, frame: &mut Frame<'_>) {
        let area = frame.area();
        if area.width < 4 || area.height < 4 {
            return;
        }

        let header_height = if area.height >= 12 { 4 } else { 3 };
        let footer_height = if self.toast.is_some() && area.height >= 14 {
            3
        } else {
            2
        };

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(header_height),
                Constraint::Min(3),
                Constraint::Length(footer_height),
            ])
            .split(area);

        self.render_header(frame, chunks[0]);
        self.render_body(frame, chunks[1]);
        self.render_footer(frame, chunks[2]);
    }

    fn render_header(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }

        let snap = self.metrics.snapshot();
        let mut line1 = vec![
            Span::styled(
                format!("llmtap v{}", env!("CARGO_PKG_VERSION")),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" | "),
            Span::styled(&self.bind_addr, Style::default().fg(Color::White)),
            Span::raw(" | "),
        ];

        if self.backends.is_empty() {
            line1.push(Span::styled(
                "no backends",
                Style::default().fg(Color::DarkGray),
            ));
        } else {
            for (idx, backend) in self.backends.iter().enumerate() {
                if idx > 0 {
                    line1.push(Span::raw(" "));
                }
                match backend.status {
                    HealthStatus::Healthy => {
                        line1.push(Span::styled("● ", Style::default().fg(Color::Green)));
                        let label = match backend.latency_ms {
                            Some(ms) => format!("{} ({ms}ms)", backend.name),
                            None => format!("{} (ok)", backend.name),
                        };
                        line1.push(Span::styled(label, Style::default().fg(Color::White)));
                    }
                    HealthStatus::Unhealthy => {
                        line1.push(Span::styled("● ", Style::default().fg(Color::Red)));
                        line1.push(Span::styled(
                            format!("{} (down)", backend.name),
                            Style::default().fg(Color::Red),
                        ));
                    }
                    HealthStatus::Unknown => {
                        line1.push(Span::styled("● ", Style::default().fg(Color::Yellow)));
                        line1.push(Span::styled(
                            format!("{} (?)", backend.name),
                            Style::default().fg(Color::Yellow),
                        ));
                    }
                }
            }
        }

        let mode_color = match self.cache_mode {
            CacheMode::Deterministic => Color::Cyan,
            CacheMode::All => Color::Green,
            CacheMode::Off => Color::DarkGray,
        };
        let hit_pct = (snap.cache_hit_rate * 100.0).round();
        let avg_tps = match snap.avg_tok_per_sec {
            Some(tps) => format!("{tps:.1}"),
            None => "--".to_string(),
        };

        let mut line2 = vec![
            Span::raw("cache: "),
            Span::styled(
                self.cache_mode.as_str(),
                Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                " ({hit_pct:.0}% hit, {} saved) | reqs: {} | avg tok/s: {avg_tps}",
                snap.cache_hits, snap.total_requests
            )),
        ];
        if snap.error_requests > 0 {
            line2.push(Span::styled(
                format!(" | err: {}", snap.error_requests),
                Style::default().fg(Color::Red),
            ));
        }

        let header = Paragraph::new(vec![Line::from(line1), Line::from(line2)]).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray)),
        );
        frame.render_widget(header, area);
    }

    fn render_body(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(40), Constraint::Percentage(60)])
            .split(area);

        self.render_trace_list(frame, panes[0]);
        self.render_detail_pane(frame, panes[1]);
    }

    fn render_trace_list(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width < 3 || area.height < 3 {
            return;
        }

        let filtered = self.filtered_entries();
        let title = if self.input_mode == InputMode::Search {
            format!(" Traces (/{}_) ", self.search_query)
        } else if !self.search_query.is_empty() {
            format!(
                " Traces [/{}] ({}/{}) ",
                self.search_query,
                filtered.len(),
                self.traces.len()
            )
        } else {
            " Traces (/ filter) ".to_string()
        };

        let border_color = if self.input_mode == InputMode::Search {
            Color::Yellow
        } else {
            Color::DarkGray
        };

        let block = Block::default()
            .title(Span::styled(
                title,
                Style::default()
                    .fg(if self.input_mode == InputMode::Search {
                        Color::Yellow
                    } else {
                        Color::Cyan
                    })
                    .add_modifier(Modifier::BOLD),
            ))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(border_color));

        let inner = block.inner(area);
        frame.render_widget(block, area);

        if inner.width == 0 || inner.height == 0 {
            return;
        }

        if filtered.is_empty() {
            let empty_msg = if self.traces.is_empty() {
                format!(
                    "No traces yet.\nSend requests to:\nhttp://{}/v1/chat/completions",
                    self.bind_addr
                )
            } else {
                format!(
                    "No traces matching '/{}'.\nPress Esc to clear filter.",
                    self.search_query
                )
            };
            let empty = Paragraph::new(empty_msg)
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(empty, inner);
            return;
        }

        let selected_idx = self.selected_filtered_idx.min(filtered.len() - 1);
        let max_width = inner.width as usize;

        let items: Vec<ListItem<'_>> = filtered
            .iter()
            .enumerate()
            .map(|(idx, entry)| {
                let is_selected = idx == selected_idx;
                let trace = &entry.trace;
                let marker = if is_selected { "> " } else { "  " };
                let time = format_hms(&trace.ts);
                let latency = format_latency(trace.total_ms);
                let is_err = trace.status_code >= 400 || trace.error_msg.is_some();
                let (badge_text, badge_color) = if is_err {
                    ("ERR", Color::Red)
                } else if trace.cache_hit {
                    ("HIT", Color::Green)
                } else {
                    ("MISS", Color::Yellow)
                };
                let has_tools = trace.has_tool_calls || !trace.tool_calls.is_empty();
                let tool_suffix_len = if has_tools { 7 } else { 0 }; // " [TOOL]"

                // Reserve space for marker (2) + time (8) + spaces (3) + badge + latency + tool badge.
                let fixed_len =
                    2 + time.len() + 1 + tool_suffix_len + 1 + badge_text.len() + 1 + latency.len();
                let model_budget = max_width.saturating_sub(fixed_len).max(4);
                let route_display = truncate_chars(&entry.display_route, model_budget);

                let mut spans = vec![
                    Span::styled(
                        marker,
                        Style::default()
                            .fg(if is_selected {
                                Color::Cyan
                            } else {
                                Color::DarkGray
                            })
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(time, Style::default().fg(Color::DarkGray)),
                    Span::raw(" "),
                    Span::styled(
                        route_display,
                        Style::default().fg(if is_selected {
                            Color::White
                        } else {
                            Color::Gray
                        }),
                    ),
                ];

                if has_tools {
                    spans.push(Span::raw(" "));
                    spans.push(Span::styled(
                        "[TOOL]",
                        Style::default()
                            .fg(Color::Magenta)
                            .add_modifier(Modifier::BOLD),
                    ));
                }

                spans.push(Span::raw(" "));
                spans.push(Span::styled(
                    badge_text,
                    Style::default()
                        .fg(badge_color)
                        .add_modifier(Modifier::BOLD),
                ));
                spans.push(Span::raw(" "));
                spans.push(Span::styled(latency, Style::default().fg(Color::Cyan)));

                ListItem::new(Line::from(spans))
            })
            .collect();

        let list = List::new(items).highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        );
        let mut state = ListState::default();
        state.select(Some(selected_idx));
        frame.render_stateful_widget(list, inner, &mut state);
    }

    fn render_detail_pane(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width < 3 || area.height < 3 {
            return;
        }

        let mut tab_spans = vec![Span::raw(" ")];
        for (idx, tab) in DetailTab::ALL.iter().enumerate() {
            if idx > 0 {
                tab_spans.push(Span::raw(" "));
            }
            let style = if *tab == self.active_tab {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::Gray)
            };
            tab_spans.push(Span::styled(tab.label(), style));
        }
        tab_spans.push(Span::raw(" "));

        let block = Block::default()
            .title(Line::from(tab_spans))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::DarkGray));
        let inner = block.inner(area);
        frame.render_widget(block, area);

        if inner.width == 0 || inner.height == 0 {
            return;
        }

        match self.active_tab {
            DetailTab::Conversation => self.render_conversation_tab(frame, inner),
            DetailTab::Tools => self.render_tools_tab(frame, inner),
            DetailTab::Raw => self.render_raw_tab(frame, inner),
            DetailTab::Metrics => self.render_metrics_tab(frame, inner),
        }
    }

    fn render_conversation_tab(&self, frame: &mut Frame<'_>, area: Rect) {
        let Some(entry) = self.selected_entry() else {
            let p = Paragraph::new("Select a trace to inspect conversation.")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(p, area);
            return;
        };

        let trace = &entry.trace;
        let mut lines: Vec<Line<'static>> = Vec::new();

        // Compact route/backend metadata line.
        let mut meta_parts = vec![format!("backend: {}", trace.backend)];
        if let Some(ref req_m) = entry.requested_model {
            if req_m != &trace.model {
                meta_parts.push(format!("route: {req_m} -> {}", trace.model));
            } else {
                meta_parts.push(format!("model: {}", trace.model));
            }
        } else {
            meta_parts.push(format!("model: {}", trace.model));
        }
        meta_parts.push(format!("status: {}", trace.status_code));
        lines.push(Line::from(Span::styled(
            meta_parts.join(" | "),
            Style::default().fg(Color::DarkGray),
        )));
        lines.push(Line::raw(""));

        let parsed_req = serde_json::from_str::<Value>(&trace.request_json).ok();
        if let Some(req) = parsed_req.as_ref() {
            if let Some(messages) = req.get("messages").and_then(Value::as_array) {
                for msg in messages {
                    let role = msg.get("role").and_then(Value::as_str).unwrap_or("unknown");
                    let (header, color) = match role {
                        "system" => ("SYSTEM:".to_string(), Color::Magenta),
                        "user" => ("USER:".to_string(), Color::Green),
                        "assistant" => ("ASSISTANT (history):".to_string(), Color::Cyan),
                        "tool" => {
                            let name = msg
                                .get("name")
                                .and_then(Value::as_str)
                                .or_else(|| msg.get("tool_call_id").and_then(Value::as_str))
                                .unwrap_or("result");
                            (format!("TOOL ({name}):"), Color::Yellow)
                        }
                        other => (format!("{}:", other.to_uppercase()), Color::Gray),
                    };

                    lines.push(Line::from(Span::styled(
                        header,
                        Style::default().fg(color).add_modifier(Modifier::BOLD),
                    )));

                    let content = extract_message_content(msg.get("content"));
                    if !content.is_empty() {
                        for text_line in content.lines() {
                            lines.push(Line::from(format!("  {text_line}")));
                        }
                    } else if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                        for tc in tcs {
                            let fname = tc
                                .pointer("/function/name")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown");
                            lines.push(Line::from(Span::styled(
                                format!("  [tool_call: {fname}]"),
                                Style::default().fg(Color::Yellow),
                            )));
                        }
                    } else {
                        lines.push(Line::from(Span::styled(
                            "  (empty)",
                            Style::default().fg(Color::DarkGray),
                        )));
                    }
                    lines.push(Line::raw(""));
                }
            } else if let Some(prompt) = req.get("prompt") {
                lines.push(Line::from(Span::styled(
                    "PROMPT:",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )));
                let text = value_to_display_text(prompt);
                for text_line in text.lines() {
                    lines.push(Line::from(format!("  {text_line}")));
                }
                lines.push(Line::raw(""));
            } else if let Some(input) = req.get("input") {
                lines.push(Line::from(Span::styled(
                    "EMBEDDING INPUT:",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )));
                let text = value_to_display_text(input);
                for text_line in text.lines() {
                    lines.push(Line::from(format!("  {text_line}")));
                }
                lines.push(Line::raw(""));
            }
        }

        // Assistant response bubble.
        let mut assistant_meta = vec![trace.model.clone()];
        if trace.cache_hit {
            assistant_meta.push(format!("CACHE HIT | {}", format_latency(trace.total_ms)));
        } else {
            if let Some(tps) = trace.tok_per_sec {
                assistant_meta.push(format!("{tps:.1} tok/s"));
            }
            if let Some(ttft) = trace.ttft_ms {
                assistant_meta.push(format!("TTFT {}", format_latency(ttft)));
            }
        }

        lines.push(Line::from(Span::styled(
            format!("ASSISTANT ({}):", assistant_meta.join(" | ")),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )));

        if let Some(ref err_msg) = trace.error_msg {
            lines.push(Line::from(Span::styled(
                format!("  ERROR: {err_msg}"),
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            )));
        }

        if !trace.assembled_text.is_empty() {
            for text_line in trace.assembled_text.lines() {
                lines.push(Line::from(format!("  {text_line}")));
            }
        }

        let tool_calls = resolve_trace_tool_calls(trace);
        if !tool_calls.is_empty() {
            if !trace.assembled_text.is_empty() {
                lines.push(Line::raw(""));
            }
            for tc in &tool_calls {
                let status = if is_tool_call_json_valid(tc) {
                    Span::styled(" [JSON OK]", Style::default().fg(Color::Green))
                } else {
                    Span::styled(
                        " [INVALID JSON]",
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    )
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("  TOOL CALL: {}({})", tc.function.name, tc.id),
                        Style::default().fg(Color::Yellow),
                    ),
                    status,
                ]));
            }
        } else if trace.assembled_text.is_empty() && trace.error_msg.is_none() {
            lines.push(Line::from(Span::styled(
                "  (no text output)",
                Style::default().fg(Color::DarkGray),
            )));
        }

        let p = Paragraph::new(Text::from(lines))
            .wrap(Wrap { trim: false })
            .scroll((self.detail_scroll, 0));
        frame.render_widget(p, area);
    }

    fn render_tools_tab(&self, frame: &mut Frame<'_>, area: Rect) {
        let Some(trace) = self.selected_trace() else {
            let p = Paragraph::new("Select a trace to inspect tool schemas & emitted calls.")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(p, area);
            return;
        };

        let mut lines: Vec<Line<'static>> = Vec::new();
        lines.push(Line::from(Span::styled(
            "DECLARED FUNCTION SCHEMAS",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )));

        let declared = extract_declared_tool_schemas(&trace.request_json);
        if declared.is_empty() {
            lines.push(Line::from(Span::styled(
                "  No function schemas declared in request.",
                Style::default().fg(Color::DarkGray),
            )));
        } else {
            for (idx, schema) in declared.iter().enumerate() {
                lines.push(Line::from(Span::styled(
                    format!("  {}. {}", idx + 1, schema.name),
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                )));
                if let Some(ref desc) = schema.description {
                    lines.push(Line::from(Span::styled(
                        format!("     {desc}"),
                        Style::default().fg(Color::Gray),
                    )));
                }
                if let Some(ref params_pretty) = schema.parameters_pretty {
                    for param_line in params_pretty.lines() {
                        lines.push(Line::from(Span::styled(
                            format!("     {param_line}"),
                            Style::default().fg(Color::White),
                        )));
                    }
                }
            }
        }

        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled(
            "EMITTED TOOL CALLS",
            Style::default()
                .fg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        )));

        let tool_calls = resolve_trace_tool_calls(trace);
        if tool_calls.is_empty() {
            lines.push(Line::from(Span::styled(
                "  No tool calls emitted by model.",
                Style::default().fg(Color::DarkGray),
            )));
        } else {
            for tc in &tool_calls {
                let parse_result = serde_json::from_str::<Value>(&tc.function.arguments);
                let valid = tc.arguments_valid_json && parse_result.is_ok();
                let header_badge = if valid {
                    Span::styled(
                        " [VALID JSON]",
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    )
                } else {
                    Span::styled(
                        " [INVALID JSON]",
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    )
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("  #{} {} (id: {})", tc.index, tc.function.name, tc.id),
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    ),
                    header_badge,
                ]));

                match parse_result {
                    Ok(val) if valid => {
                        let pretty = serde_json::to_string_pretty(&val)
                            .unwrap_or_else(|_| tc.function.arguments.clone());
                        for arg_line in pretty.lines() {
                            lines.push(Line::from(Span::styled(
                                format!("    {arg_line}"),
                                Style::default().fg(Color::Green),
                            )));
                        }
                    }
                    Ok(_) => {
                        for arg_line in tc.function.arguments.lines() {
                            lines.push(Line::from(Span::styled(
                                format!("    {arg_line}"),
                                Style::default().fg(Color::Red),
                            )));
                        }
                        lines.push(Line::from(Span::styled(
                            "    error: tool call arguments flagged invalid JSON",
                            Style::default().fg(Color::Red),
                        )));
                    }
                    Err(err) => {
                        if tc.function.arguments.is_empty() {
                            lines.push(Line::from(Span::styled(
                                "    (empty arguments)",
                                Style::default().fg(Color::Red),
                            )));
                        } else {
                            for arg_line in tc.function.arguments.lines() {
                                lines.push(Line::from(Span::styled(
                                    format!("    {arg_line}"),
                                    Style::default().fg(Color::Red),
                                )));
                            }
                        }
                        lines.push(Line::from(Span::styled(
                            format!("    parse error: {err}"),
                            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                        )));
                    }
                }
                lines.push(Line::raw(""));
            }
        }

        let p = Paragraph::new(Text::from(lines))
            .wrap(Wrap { trim: false })
            .scroll((self.detail_scroll, 0));
        frame.render_widget(p, area);
    }

    fn render_raw_tab(&self, frame: &mut Frame<'_>, area: Rect) {
        let Some(trace) = self.selected_trace() else {
            let p = Paragraph::new("Select a trace to inspect raw JSON payloads and HTTP headers.")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(p, area);
            return;
        };

        let mut lines: Vec<Line<'static>> = Vec::new();

        lines.push(Line::from(Span::styled(
            "METADATA",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )));
        lines.push(Line::from(format!(
            "  id={} ts={} endpoint={} status={} stream={} cache_hit={}",
            trace.id, trace.ts, trace.endpoint, trace.status_code, trace.stream, trace.cache_hit
        )));
        lines.push(Line::from(format!(
            "  backend={} model={} ttft={} total={} itl_p50={} itl_p95={}",
            trace.backend,
            trace.model,
            trace
                .ttft_ms
                .map(format_latency)
                .unwrap_or_else(|| "--".to_string()),
            format_latency(trace.total_ms),
            trace
                .itl_p50_ms
                .map(format_latency)
                .unwrap_or_else(|| "--".to_string()),
            trace
                .itl_p95_ms
                .map(format_latency)
                .unwrap_or_else(|| "--".to_string()),
        )));
        lines.push(Line::from(format!(
            "  tokens: prompt={} completion={} estimated={} tok/s={}",
            trace.prompt_tokens,
            trace.completion_tokens,
            trace.usage_estimated,
            trace
                .tok_per_sec
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".to_string()),
        )));
        lines.push(Line::raw(""));

        lines.push(Line::from(Span::styled(
            "REQUEST HEADERS",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )));
        if trace.request_headers.is_empty() {
            lines.push(Line::from(Span::styled(
                "  (none captured)",
                Style::default().fg(Color::DarkGray),
            )));
        } else {
            for (k, v) in &trace.request_headers {
                lines.push(Line::from(format!("  {k}: {v}")));
            }
        }
        lines.push(Line::raw(""));

        lines.push(Line::from(Span::styled(
            "RESPONSE HEADERS",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )));
        if trace.response_headers.is_empty() {
            lines.push(Line::from(format!("  x-llmtap-trace-id: {}", trace.id)));
            lines.push(Line::from(format!("  x-llmtap-backend: {}", trace.backend)));
            lines.push(Line::from(format!("  x-llmtap-model: {}", trace.model)));
            lines.push(Line::from(format!(
                "  x-llmtap-cache: {}",
                if trace.cache_hit { "HIT" } else { "MISS" }
            )));
        } else {
            for (k, v) in &trace.response_headers {
                lines.push(Line::from(format!("  {k}: {v}")));
            }
        }
        lines.push(Line::raw(""));

        lines.push(Line::from(Span::styled(
            "REQUEST JSON",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )));
        for json_line in pretty_json_or_raw(&trace.request_json).lines() {
            lines.push(Line::from(format!("  {json_line}")));
        }
        lines.push(Line::raw(""));

        lines.push(Line::from(Span::styled(
            "RESPONSE JSON / STREAM PAYLOAD",
            Style::default()
                .fg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        )));
        if let Some(ref raw_resp) = trace.response_json {
            for json_line in pretty_json_or_raw(raw_resp).lines() {
                lines.push(Line::from(format!("  {json_line}")));
            }
        } else if trace.stream {
            let synthetic = serde_json::json!({
                "stream": true,
                "saw_done": trace.saw_done,
                "malformed_sse_chunks": trace.malformed_sse_chunks,
                "assembled_text": trace.assembled_text,
                "tool_calls": resolve_trace_tool_calls(trace),
                "error_msg": trace.error_msg,
            });
            let pretty = serde_json::to_string_pretty(&synthetic).unwrap_or_default();
            for json_line in pretty.lines() {
                lines.push(Line::from(format!("  {json_line}")));
            }
        } else if let Some(ref err_msg) = trace.error_msg {
            lines.push(Line::from(Span::styled(
                format!("  {{\"error\": \"{err_msg}\"}}"),
                Style::default().fg(Color::Red),
            )));
        } else {
            lines.push(Line::from(Span::styled(
                "  (no response body recorded)",
                Style::default().fg(Color::DarkGray),
            )));
        }

        let p = Paragraph::new(Text::from(lines))
            .wrap(Wrap { trim: false })
            .scroll((self.detail_scroll, 0));
        frame.render_widget(p, area);
    }

    fn render_metrics_tab(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }

        let snap = self.metrics.snapshot();
        let summary_height = if area.height >= 10 { 4 } else { 3 }.min(area.height);
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(summary_height), Constraint::Min(0)])
            .split(area);

        let hit_pct = snap.cache_hit_rate * 100.0;
        let avg_ttft = snap
            .avg_ttft_ms
            .map(format_latency)
            .unwrap_or_else(|| "--".to_string());
        let avg_tps = snap
            .avg_tok_per_sec
            .map(|v| format!("{v:.1} tok/s"))
            .unwrap_or_else(|| "--".to_string());

        let summary_lines = vec![
            Line::from(vec![
                Span::styled(
                    "CACHE SAVINGS: ",
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(format!(
                    "{} hits / {} reqs ({hit_pct:.1}%) | est. saved: {:.2}s",
                    snap.cache_hits, snap.total_requests, snap.estimated_saved_secs
                )),
            ]),
            Line::from(format!(
                "GLOBAL TELEMETRY: avg TTFT {avg_ttft} | avg speed {avg_tps} | errors: {}",
                snap.error_requests
            )),
        ];
        let summary = Paragraph::new(summary_lines)
            .block(
                Block::default()
                    .borders(Borders::BOTTOM)
                    .border_style(Style::default().fg(Color::DarkGray)),
            )
            .wrap(Wrap { trim: true });
        frame.render_widget(summary, vertical[0]);

        let charts_area = vertical[1];
        if charts_area.height == 0 || charts_area.width == 0 {
            return;
        }

        if snap.models.is_empty() {
            let empty = Paragraph::new("No model metrics recorded yet.")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(empty, charts_area);
            return;
        }

        // Render per-model sparkline cards stacked vertically within available height.
        let card_height: u16 = if charts_area.width >= 44 { 5 } else { 7 };
        let scroll_offset = self.detail_scroll as usize;
        let visible_models = snap
            .models
            .iter()
            .skip(scroll_offset.min(snap.models.len().saturating_sub(1)));

        let mut cursor_y = charts_area.y;
        let max_y = charts_area.y.saturating_add(charts_area.height);

        for model_snap in visible_models {
            let remaining = max_y.saturating_sub(cursor_y);
            if remaining < 3 {
                break;
            }
            let h = card_height.min(remaining);
            let card_rect = Rect::new(charts_area.x, cursor_y, charts_area.width, h);
            cursor_y = cursor_y.saturating_add(h);

            let card_rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(2)])
                .split(card_rect);

            let ttft_str = model_snap
                .avg_ttft_ms
                .map(format_latency)
                .unwrap_or_else(|| "--".to_string());
            let p95_str = model_snap
                .p95_ttft_ms
                .map(format_latency)
                .unwrap_or_else(|| "--".to_string());
            let tps_str = model_snap
                .avg_tok_per_sec
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".to_string());

            let header = Paragraph::new(Line::from(vec![
                Span::styled(
                    model_snap.model.clone(),
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(format!(
                    " | reqs:{} hits:{} | TTFT:{ttft_str} p95:{p95_str} | tok/s:{tps_str} | saved:{:.2}s",
                    model_snap.total_requests,
                    model_snap.cache_hits,
                    model_snap.estimated_saved_secs
                )),
            ]));
            frame.render_widget(header, card_rows[0]);

            let spark_area = card_rows[1];
            if spark_area.height == 0 || spark_area.width == 0 {
                continue;
            }

            if spark_area.width >= 30 {
                let cols = Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                    .split(spark_area);
                render_sparkline_panel(
                    frame,
                    cols[0],
                    "TTFT (ms)",
                    &model_snap.ttft_sparkline,
                    Color::Cyan,
                );
                render_sparkline_panel(
                    frame,
                    cols[1],
                    "tok/s",
                    &model_snap.tok_per_sec_sparkline,
                    Color::Green,
                );
            } else {
                let rows = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                    .split(spark_area);
                render_sparkline_panel(
                    frame,
                    rows[0],
                    "TTFT (ms)",
                    &model_snap.ttft_sparkline,
                    Color::Cyan,
                );
                render_sparkline_panel(
                    frame,
                    rows[1],
                    "tok/s",
                    &model_snap.tok_per_sec_sparkline,
                    Color::Green,
                );
            }
        }
    }

    fn render_footer(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }

        let legend = if self.input_mode == InputMode::Search {
            Line::from(vec![
                Span::styled(
                    "SEARCH: ",
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(format!("/{}", self.search_query)),
                Span::styled(
                    "  [Enter] keep  [Esc] clear  [Up/Down] select",
                    Style::default().fg(Color::DarkGray),
                ),
            ])
        } else {
            Line::from(vec![Span::styled(
                "[1-4] tab  [/] search  [j/k] select  [J/K] scroll  [r] replay  [c] cache mode  [e] export  [q] quit",
                Style::default().fg(Color::Gray),
            )])
        };

        let mut lines = Vec::new();
        if let Some(ref toast) = self.toast {
            if area.height >= 3 {
                lines.push(Line::from(Span::styled(
                    toast.message.clone(),
                    Style::default()
                        .fg(if toast.is_error {
                            Color::Red
                        } else {
                            Color::Green
                        })
                        .add_modifier(Modifier::BOLD),
                )));
            }
        }
        lines.push(legend);

        let footer = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::TOP)
                .border_style(Style::default().fg(Color::DarkGray)),
        );
        frame.render_widget(footer, area);
    }
}

fn render_sparkline_panel(
    frame: &mut Frame<'_>,
    area: Rect,
    title: &str,
    data: &[u64],
    color: Color,
) {
    if area.width < 3 || area.height < 2 {
        return;
    }
    let sparkline = Sparkline::default()
        .block(
            Block::default()
                .title(Span::styled(title, Style::default().fg(color)))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray)),
        )
        .data(data)
        .style(Style::default().fg(color));
    frame.render_widget(sparkline, area);
}

struct DeclaredToolSchema {
    name: String,
    description: Option<String>,
    parameters_pretty: Option<String>,
}

fn extract_declared_tool_schemas(request_json: &str) -> Vec<DeclaredToolSchema> {
    let Ok(val) = serde_json::from_str::<Value>(request_json) else {
        return Vec::new();
    };
    let mut out = Vec::new();

    if let Some(tools) = val.get("tools").and_then(Value::as_array) {
        for tool in tools {
            let func = tool.get("function").unwrap_or(tool);
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("(unnamed)")
                .to_string();
            let description = func
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let parameters_pretty = func
                .get("parameters")
                .and_then(|p| serde_json::to_string_pretty(p).ok());
            out.push(DeclaredToolSchema {
                name,
                description,
                parameters_pretty,
            });
        }
    }

    if let Some(functions) = val.get("functions").and_then(Value::as_array) {
        for func in functions {
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("(unnamed)")
                .to_string();
            let description = func
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let parameters_pretty = func
                .get("parameters")
                .and_then(|p| serde_json::to_string_pretty(p).ok());
            out.push(DeclaredToolSchema {
                name,
                description,
                parameters_pretty,
            });
        }
    }

    out
}

fn extract_declared_tool_names(req: &Value) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(tools) = req.get("tools").and_then(Value::as_array) {
        for tool in tools {
            if let Some(name) = tool
                .pointer("/function/name")
                .or_else(|| tool.get("name"))
                .and_then(Value::as_str)
            {
                names.push(name.to_string());
            }
        }
    }
    if let Some(functions) = req.get("functions").and_then(Value::as_array) {
        for func in functions {
            if let Some(name) = func.get("name").and_then(Value::as_str) {
                names.push(name.to_string());
            }
        }
    }
    names
}

fn extract_prompt_text_for_search(req: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        for msg in messages {
            let text = extract_message_content(msg.get("content"));
            if !text.is_empty() {
                parts.push(text);
            }
            if let Some(name) = msg.get("name").and_then(Value::as_str) {
                parts.push(name.to_string());
            }
        }
    }
    if let Some(prompt) = req.get("prompt") {
        let text = value_to_display_text(prompt);
        if !text.is_empty() {
            parts.push(text);
        }
    }
    if let Some(input) = req.get("input") {
        let text = value_to_display_text(input);
        if !text.is_empty() {
            parts.push(text);
        }
    }
    parts.join(" ")
}

fn extract_message_content(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| {
                if let Some(s) = part.as_str() {
                    Some(s.to_string())
                } else {
                    part.get("text").and_then(Value::as_str).map(str::to_owned)
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn value_to_display_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .map(|item| match item {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn resolve_trace_tool_calls(trace: &CompletedTrace) -> Vec<AssembledToolCall> {
    if !trace.tool_calls.is_empty() {
        return trace.tool_calls.clone();
    }
    trace
        .tool_calls_json
        .as_deref()
        .and_then(|raw| serde_json::from_str::<Vec<AssembledToolCall>>(raw).ok())
        .unwrap_or_default()
}

fn is_tool_call_json_valid(tc: &AssembledToolCall) -> bool {
    tc.arguments_valid_json && serde_json::from_str::<Value>(&tc.function.arguments).is_ok()
}

fn pretty_json_or_raw(raw: &str) -> String {
    serde_json::from_str::<Value>(raw)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok())
        .unwrap_or_else(|| raw.to_string())
}

fn format_hms(ts: &str) -> String {
    if let Ok(dt) = DateTime::parse_from_rfc3339(ts) {
        return dt.format("%H:%M:%S").to_string();
    }
    if let Some((_, time_part)) = ts.split_once('T') {
        let chars: String = time_part.chars().take(8).collect();
        if chars.len() == 8 {
            return chars;
        }
    }
    truncate_chars(ts, 8)
}

fn format_latency(ms: f64) -> String {
    if !ms.is_finite() || ms < 0.0 {
        return "--".to_string();
    }
    if ms >= 1000.0 {
        format!("{:.1}s", ms / 1000.0)
    } else {
        format!("{:.0}ms", ms)
    }
}

/// UTF-8 char-boundary safe truncation with `…` suffix when truncated.
fn truncate_chars(input: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = input.chars().count();
    if count <= max_chars {
        return input.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = input.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

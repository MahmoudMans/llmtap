use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{HashSet, VecDeque};
use std::fs::OpenOptions;
use std::io::{IsTerminal, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{
    Block, Borders, Clear, List, ListItem, ListState, Paragraph, Sparkline, Wrap,
};
use ratatui::{Frame, Terminal};
use serde_json::{json, Value};
use tokio::sync::{broadcast, mpsc, watch};
use tokio::task::JoinSet;

use crate::cli::ExportFormat;
use crate::config::{BackendConfig, CacheMode, RouteConfig};
use crate::error::{LlmtapError, Result};
use crate::metrics::MetricsTracker;
use crate::proxy::{CompletedTrace, ProxyState};
use crate::router::{BackendHealth, HealthStatus};
use crate::sse::AssembledToolCall;
use crate::storage::TraceQuery;

/// Maximum number of traces retained in the TUI scrolling list.
pub const MAX_TUI_TRACES: usize = 500;

/// Duration a footer status toast remains visible before auto-clearing.
const STATUS_TOAST_TTL: Duration = Duration::from_secs(5);

/// Maximum number of recent traces preloaded from SQLite when launching the TUI.
const PRELOAD_TRACE_LIMIT: usize = 200;

/// Maximum prompt/response characters indexed per trace for live fuzzy search so multi-megabyte
/// payloads never cause unbounded allocations or UI stalls.
const MAX_SEARCH_INDEX_CHARS: usize = 16_384;

/// Maximum number of unique tokens indexed per trace for subsequence fuzzy matching.
const MAX_SEARCH_TOKENS: usize = 512;

/// Maximum raw JSON payload size displayed inline per section inside the Raw tab before truncating
/// with a pointer to `[e] export -> JSON`.
const MAX_RAW_TAB_DISPLAY_BYTES: usize = 64 * 1024;

/// Maximum text bytes rendered inline per message or assistant bubble inside the Conversation tab
/// so multi-megabyte contexts never stall interactive TUI frames.
const MAX_CONV_TEXT_DISPLAY_BYTES: usize = 64 * 1024;

/// Maximum JSON/argument bytes rendered inline per tool call or schema inside the Tools tab.
const MAX_TOOL_ITEM_DISPLAY_BYTES: usize = 16 * 1024;

/// Maximum total lines rendered per frame inside Conversation, Tools, and Raw detail tabs so huge
/// multi-megabyte requests or thousands of messages never stall interactive rendering.
const MAX_RENDERED_LINES: usize = 4096;

/// Maximum `request_json` / `tool_calls_json` byte length parsed in `TraceEntry::from_trace` for
/// live Conversation/Tools preview extraction.
const MAX_TRACE_PREVIEW_PARSE_BYTES: usize = 8 * 1024 * 1024;

/// Maximum declared tool schemas extracted per trace for live Tools tab preview.
const MAX_DECLARED_TOOLS_PREVIEW: usize = 128;

/// Maximum live trace events coalesced per TUI draw cycle.
const MAX_TRACE_BATCH: usize = 64;

static TUI_RAW_MODE_ACTIVE: AtomicBool = AtomicBool::new(false);
static TUI_ALT_SCREEN_ACTIVE: AtomicBool = AtomicBool::new(false);
static PANIC_HOOK_INSTALLED: Once = Once::new();

/// Restores raw mode, alternate screen, and cursor visibility if the TUI terminal is active.
///
/// Safe to invoke repeatedly from normal shutdown, error paths, or the panic hook. Never emits
/// ANSI escape codes unless alternate screen mode was actually entered.
pub fn restore_terminal() {
    if TUI_ALT_SCREEN_ACTIVE.swap(false, Ordering::SeqCst) {
        let mut stdout = std::io::stdout();
        let _ = crossterm::execute!(stdout, LeaveAlternateScreen, crossterm::cursor::Show);
        let _ = stdout.flush();
    }
    if TUI_RAW_MODE_ACTIVE.swap(false, Ordering::SeqCst) {
        let _ = crossterm::terminal::disable_raw_mode();
    }
}

/// Installs an idempotent process panic hook that restores terminal state before delegating to
/// the previous panic hook.
pub fn install_terminal_panic_hook() {
    PANIC_HOOK_INSTALLED.call_once(|| {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal();
            default_hook(info);
        }));
    });
}

fn ensure_interactive_tty() -> Result<()> {
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err(LlmtapError::Io(std::io::Error::other(
            "TUI requires an interactive terminal on stdin and stdout (pass --headless for non-interactive mode)",
        )));
    }
    Ok(())
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        ensure_interactive_tty()?;
        if let Err(err) = crossterm::terminal::enable_raw_mode() {
            return Err(LlmtapError::Io(std::io::Error::new(
                err.kind(),
                format!(
                    "failed to initialize TUI terminal (pass --headless for non-interactive mode): {err}"
                ),
            )));
        }
        TUI_RAW_MODE_ACTIVE.store(true, Ordering::SeqCst);

        let mut stdout = std::io::stdout();
        if let Err(err) = crossterm::execute!(stdout, EnterAlternateScreen, crossterm::cursor::Hide)
        {
            restore_terminal();
            return Err(LlmtapError::Io(err));
        }
        TUI_ALT_SCREEN_ACTIVE.store(true, Ordering::SeqCst);
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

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

/// Side-effect requested by [`TuiApp::handle_key_event`] for execution by the async TUI runner.
#[derive(Debug, Clone)]
pub enum TuiAction {
    CycleCacheMode(CacheMode),
    Replay {
        trace: Box<CompletedTrace>,
        backend: String,
        model: String,
    },
    Export {
        trace: Box<CompletedTrace>,
        format: ExportFormat,
    },
    Quit,
}

/// Candidate replay target displayed inside the `[r]` replay picker modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayOption {
    pub label: String,
    pub backend: String,
    pub model: String,
    pub is_same: bool,
}

/// Active interactive modal overlay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActiveModal {
    ReplayPicker {
        trace_id: String,
        options: Vec<ReplayOption>,
        selected: usize,
        editing_model: bool,
        custom_model: String,
    },
    ExportPicker {
        trace_id: String,
        selected: usize,
    },
}

const EXPORT_OPTIONS: [(ExportFormat, &str); 3] = [
    (ExportFormat::Curl, "[1] cURL command (.sh)"),
    (ExportFormat::Json, "[2] Raw JSON (.json)"),
    (ExportFormat::Md, "[3] Markdown (.md)"),
];

/// Transient footer status notification.
#[derive(Debug, Clone)]
pub struct StatusToast {
    pub message: String,
    pub is_error: bool,
    pub created_at: Instant,
}

/// Precomputed conversation message preview extracted once per trace.
#[derive(Debug, Clone)]
struct PreviewHistoryToolCall {
    label: String,
}

#[derive(Debug, Clone)]
struct PreviewMessage {
    header: String,
    color: Color,
    content_display: Option<String>,
    tool_calls: Vec<PreviewHistoryToolCall>,
}

#[derive(Debug, Clone)]
enum RequestPreview {
    None,
    TooLarge {
        bytes: usize,
    },
    Messages {
        messages: Vec<PreviewMessage>,
        truncated: bool,
    },
    Prompt(String),
    Input(String),
}

#[derive(Debug, Clone)]
struct CachedDetailLines {
    trace_id: String,
    tab: DetailTab,
    lines: Vec<Line<'static>>,
    last_wrapped: Option<(u16, u16)>,
}

/// Precomputed searchable metadata and bounded live previews extracted once when a trace enters the TUI.
#[derive(Debug, Clone)]
struct TraceEntry {
    trace: CompletedTrace,
    requested_model: Option<String>,
    display_route: String,
    search_tokens_haystack: Vec<String>,
    search_full_lower: String,
    conv_preview: RequestPreview,
    declared_tools: Vec<DeclaredToolSchema>,
    declared_tools_truncated: bool,
    parsed_tool_calls: Vec<AssembledToolCall>,
}

impl TraceEntry {
    fn from_trace(mut trace: CompletedTrace) -> Self {
        // M-1: TUI never uses raw_sse_chunks; drop immediately so 500-entry ring does not retain them.
        trace.raw_sse_chunks = Vec::new();

        let parsed_tool_calls = if trace.tool_calls.is_empty() {
            trace
                .tool_calls_json
                .as_deref()
                .filter(|raw| raw.len() <= MAX_TRACE_PREVIEW_PARSE_BYTES)
                .and_then(|raw| serde_json::from_str::<Vec<AssembledToolCall>>(raw).ok())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let request_too_large = trace.request_json.len() > MAX_TRACE_PREVIEW_PARSE_BYTES;
        let parsed_req = if request_too_large {
            None
        } else {
            serde_json::from_str::<Value>(&trace.request_json).ok()
        };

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
        let mut priority_tokens = Vec::new();
        priority_tokens.push(trace.model.to_lowercase());
        priority_tokens.push(trace.backend.to_lowercase());
        priority_tokens.push(display_route.to_lowercase());
        if let Some(ref req_m) = requested_model {
            priority_tokens.push(req_m.to_lowercase());
        }

        let (conv_preview, declared_tools, declared_tools_truncated) =
            if let Some(ref req_val) = parsed_req {
                for name in extract_declared_tool_names(req_val) {
                    let lower = name.to_lowercase();
                    search_parts.push(lower.clone());
                    priority_tokens.push(lower);
                }
                let prompt_text = extract_prompt_text_for_search(req_val);
                if !prompt_text.is_empty() {
                    let capped = take_chars(&prompt_text, MAX_SEARCH_INDEX_CHARS);
                    search_parts.push(capped.to_lowercase());
                }
                let conv = extract_request_preview(req_val);
                let (tools, tools_truncated) = extract_declared_tool_schemas_from_value(req_val);
                (conv, tools, tools_truncated)
            } else if request_too_large {
                (
                    RequestPreview::TooLarge {
                        bytes: trace.request_json.len(),
                    },
                    Vec::new(),
                    true,
                )
            } else {
                (RequestPreview::None, Vec::new(), false)
            };

        // Emitted tool names.
        let emitted_calls = if !trace.tool_calls.is_empty() {
            &trace.tool_calls
        } else {
            &parsed_tool_calls
        };
        for tc in emitted_calls {
            if !tc.function.name.is_empty() {
                let lower = tc.function.name.to_lowercase();
                search_parts.push(lower.clone());
                priority_tokens.push(lower);
            }
        }

        if !trace.assembled_text.is_empty() {
            let capped = take_chars(&trace.assembled_text, MAX_SEARCH_INDEX_CHARS / 2);
            search_parts.push(capped.to_lowercase());
        }

        let search_full_lower = search_parts.join(" ");
        let mut seen_tokens: HashSet<String> = HashSet::new();
        let mut search_tokens_haystack = Vec::new();
        // Keep full identifiers (model, route, backend, tool names) intact first.
        for tok in priority_tokens {
            if !tok.is_empty() && seen_tokens.insert(tok.clone()) {
                search_tokens_haystack.push(tok);
            }
        }
        for word in search_full_lower
            .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']'))
            .filter(|w| !w.is_empty())
        {
            if search_tokens_haystack.len() >= MAX_SEARCH_TOKENS {
                break;
            }
            let w = word.to_string();
            if seen_tokens.insert(w.clone()) {
                search_tokens_haystack.push(w);
            }
        }

        Self {
            trace,
            requested_model,
            display_route,
            search_tokens_haystack,
            search_full_lower,
            conv_preview,
            declared_tools,
            declared_tools_truncated,
            parsed_tool_calls,
        }
    }

    fn tool_calls(&self) -> &[AssembledToolCall] {
        if !self.trace.tool_calls.is_empty() {
            &self.trace.tool_calls
        } else {
            &self.parsed_tool_calls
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
    available_backends: Vec<BackendConfig>,
    available_routes: Vec<RouteConfig>,
    traces: VecDeque<TraceEntry>,
    seen_ids: HashSet<String>,
    metrics: MetricsTracker,
    active_tab: DetailTab,
    input_mode: InputMode,
    modal: Option<ActiveModal>,
    modal_trace: Option<CompletedTrace>,
    search_query: String,
    selected_filtered_idx: usize,
    selected_trace_id: Option<String>,
    trace_list_offset: Cell<usize>,
    replay_list_offset: Cell<usize>,
    detail_scroll: Cell<u16>,
    last_detail_max_scroll: Cell<Option<u16>>,
    last_detail_page_step: Cell<u16>,
    cached_detail: RefCell<Option<CachedDetailLines>>,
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
            available_backends: Vec::new(),
            available_routes: Vec::new(),
            traces: VecDeque::with_capacity(MAX_TUI_TRACES),
            seen_ids: HashSet::new(),
            metrics: MetricsTracker::new(),
            active_tab: DetailTab::Conversation,
            input_mode: InputMode::Normal,
            modal: None,
            modal_trace: None,
            search_query: String::new(),
            selected_filtered_idx: 0,
            selected_trace_id: None,
            trace_list_offset: Cell::new(0),
            replay_list_offset: Cell::new(0),
            detail_scroll: Cell::new(0),
            last_detail_max_scroll: Cell::new(None),
            last_detail_page_step: Cell::new(10),
            cached_detail: RefCell::new(None),
            toast: None,
            should_quit: false,
        }
    }

    pub fn set_routing_catalog(&mut self, backends: Vec<BackendConfig>, routes: Vec<RouteConfig>) {
        self.available_backends = backends;
        self.available_routes = routes;
    }

    pub fn active_modal(&self) -> Option<&ActiveModal> {
        self.modal.as_ref()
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
            self.reset_detail_scroll();
        }
    }

    fn reset_detail_scroll(&self) {
        self.detail_scroll.set(0);
        self.last_detail_max_scroll.set(None);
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
        self.detail_scroll.get()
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
        let _ = self.expire_toast_if_elapsed();
    }

    fn expire_toast_if_elapsed(&mut self) -> bool {
        if let Some(ref toast) = self.toast {
            if toast.created_at.elapsed() >= STATUS_TOAST_TTL {
                self.toast = None;
                return true;
            }
        }
        false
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
    pub fn push_trace(&mut self, mut trace: CompletedTrace) {
        if !self.seen_ids.insert(trace.id.clone()) {
            return;
        }
        trace.raw_sse_chunks = Vec::new();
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
            let new_top_id = self.filtered_entries().first().map(|e| e.trace.id.clone());
            let changed = new_top_id != prev_selected_id;
            self.selected_filtered_idx = 0;
            self.selected_trace_id = new_top_id;
            if changed && self.active_tab != DetailTab::Metrics {
                self.reset_detail_scroll();
            }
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

    fn reconcile_selection(&mut self) {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            drop(filtered);
            self.selected_filtered_idx = 0;
            self.selected_trace_id = None;
            self.trace_list_offset.set(0);
            if self.active_tab != DetailTab::Metrics {
                self.reset_detail_scroll();
            }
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
        if self.active_tab != DetailTab::Metrics {
            self.reset_detail_scroll();
        }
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
            if self.active_tab != DetailTab::Metrics {
                self.reset_detail_scroll();
            }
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
            if self.active_tab != DetailTab::Metrics {
                self.reset_detail_scroll();
            }
        }
    }

    pub fn select_first(&mut self) {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            return;
        }
        let new_id = filtered[0].trace.id.clone();
        drop(filtered);
        let changed = self.selected_trace_id.as_deref() != Some(new_id.as_str());
        self.selected_filtered_idx = 0;
        self.selected_trace_id = Some(new_id);
        if changed && self.active_tab != DetailTab::Metrics {
            self.reset_detail_scroll();
        }
    }

    pub fn select_last(&mut self) {
        let filtered = self.filtered_entries();
        if filtered.is_empty() {
            return;
        }
        let last = filtered.len() - 1;
        let new_id = filtered[last].trace.id.clone();
        drop(filtered);
        let changed = self.selected_trace_id.as_deref() != Some(new_id.as_str());
        self.selected_filtered_idx = last;
        self.selected_trace_id = Some(new_id);
        if changed && self.active_tab != DetailTab::Metrics {
            self.reset_detail_scroll();
        }
    }

    pub fn scroll_detail_down(&mut self, lines: u16) {
        if self.active_tab != DetailTab::Metrics && self.selected_trace().is_none() {
            self.reset_detail_scroll();
            return;
        }
        if self.active_tab == DetailTab::Metrics && self.metrics.models().is_empty() {
            self.reset_detail_scroll();
            return;
        }
        let next = self.detail_scroll.get().saturating_add(lines);
        let clamped = match self.last_detail_max_scroll.get() {
            Some(max_scroll) => next.min(max_scroll),
            None => next,
        };
        self.detail_scroll.set(clamped);
    }

    pub fn scroll_detail_up(&mut self, lines: u16) {
        self.detail_scroll
            .set(self.detail_scroll.get().saturating_sub(lines));
    }

    fn detail_page_step(&self) -> u16 {
        match self.active_tab {
            DetailTab::Metrics => self.last_detail_page_step.get().max(1),
            _ => 10,
        }
    }

    /// Processes a single keyboard event and returns an optional [`TuiAction`] for the runner.
    pub fn handle_key_event(&mut self, key: KeyEvent) -> Option<TuiAction> {
        if key.kind == KeyEventKind::Release {
            return None;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) && matches!(key.code, KeyCode::Char('c')) {
            self.should_quit = true;
            return Some(TuiAction::Quit);
        }

        if self.modal.is_some() {
            return self.handle_modal_key(key);
        }

        match self.input_mode {
            InputMode::Search => {
                self.handle_search_key(key);
                None
            }
            InputMode::Normal => self.handle_normal_key(key),
        }
    }

    fn handle_modal_key(&mut self, key: KeyEvent) -> Option<TuiAction> {
        let modal = self.modal.take()?;
        match modal {
            ActiveModal::ReplayPicker {
                trace_id,
                options,
                mut selected,
                mut editing_model,
                mut custom_model,
            } => {
                if editing_model {
                    match key.code {
                        KeyCode::Esc => {
                            editing_model = false;
                            if let Some(opt) = options.get(selected) {
                                custom_model = opt.model.clone();
                            }
                            self.modal = Some(ActiveModal::ReplayPicker {
                                trace_id,
                                options,
                                selected,
                                editing_model,
                                custom_model,
                            });
                            return None;
                        }
                        KeyCode::Tab => {
                            editing_model = false;
                            self.modal = Some(ActiveModal::ReplayPicker {
                                trace_id,
                                options,
                                selected,
                                editing_model,
                                custom_model,
                            });
                            return None;
                        }
                        KeyCode::Backspace => {
                            custom_model.pop();
                            self.modal = Some(ActiveModal::ReplayPicker {
                                trace_id,
                                options,
                                selected,
                                editing_model,
                                custom_model,
                            });
                            return None;
                        }
                        KeyCode::Enter => {
                            return self.confirm_replay_selection(
                                &trace_id,
                                &options,
                                selected,
                                Some(&custom_model),
                            );
                        }
                        KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                            custom_model.push(c);
                            self.modal = Some(ActiveModal::ReplayPicker {
                                trace_id,
                                options,
                                selected,
                                editing_model,
                                custom_model,
                            });
                            return None;
                        }
                        _ => {
                            self.modal = Some(ActiveModal::ReplayPicker {
                                trace_id,
                                options,
                                selected,
                                editing_model,
                                custom_model,
                            });
                            return None;
                        }
                    }
                }

                match key.code {
                    KeyCode::Esc => {
                        self.modal_trace = None;
                        None
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        if !options.is_empty() {
                            selected = (selected + 1).min(options.len() - 1);
                            custom_model = options[selected].model.clone();
                        }
                        self.modal = Some(ActiveModal::ReplayPicker {
                            trace_id,
                            options,
                            selected,
                            editing_model,
                            custom_model,
                        });
                        None
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        selected = selected.saturating_sub(1);
                        if let Some(opt) = options.get(selected) {
                            custom_model = opt.model.clone();
                        }
                        self.modal = Some(ActiveModal::ReplayPicker {
                            trace_id,
                            options,
                            selected,
                            editing_model,
                            custom_model,
                        });
                        None
                    }
                    KeyCode::Char('m') | KeyCode::Tab => {
                        editing_model = true;
                        self.modal = Some(ActiveModal::ReplayPicker {
                            trace_id,
                            options,
                            selected,
                            editing_model,
                            custom_model,
                        });
                        None
                    }
                    KeyCode::Enter => self.confirm_replay_selection(
                        &trace_id,
                        &options,
                        selected,
                        Some(&custom_model),
                    ),
                    _ => {
                        self.modal = Some(ActiveModal::ReplayPicker {
                            trace_id,
                            options,
                            selected,
                            editing_model,
                            custom_model,
                        });
                        None
                    }
                }
            }
            ActiveModal::ExportPicker {
                trace_id,
                mut selected,
            } => match key.code {
                KeyCode::Esc => {
                    self.modal_trace = None;
                    None
                }
                KeyCode::Char('1') => self.confirm_export_selection(&trace_id, ExportFormat::Curl),
                KeyCode::Char('2') => self.confirm_export_selection(&trace_id, ExportFormat::Json),
                KeyCode::Char('3') => self.confirm_export_selection(&trace_id, ExportFormat::Md),
                KeyCode::Down | KeyCode::Char('j') => {
                    selected = (selected + 1).min(EXPORT_OPTIONS.len() - 1);
                    self.modal = Some(ActiveModal::ExportPicker { trace_id, selected });
                    None
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    selected = selected.saturating_sub(1);
                    self.modal = Some(ActiveModal::ExportPicker { trace_id, selected });
                    None
                }
                KeyCode::Enter => {
                    let format = EXPORT_OPTIONS
                        .get(selected)
                        .map(|(fmt, _)| *fmt)
                        .unwrap_or(ExportFormat::Curl);
                    self.confirm_export_selection(&trace_id, format)
                }
                _ => {
                    self.modal = Some(ActiveModal::ExportPicker { trace_id, selected });
                    None
                }
            },
        }
    }

    fn confirm_replay_selection(
        &mut self,
        trace_id: &str,
        options: &[ReplayOption],
        selected: usize,
        model_override: Option<&str>,
    ) -> Option<TuiAction> {
        let snap_trace = self.modal_trace.take();
        let opt = options.get(selected)?;
        let Some(trace) = snap_trace
            .filter(|t| t.id == trace_id)
            .or_else(|| self.find_trace_by_id(trace_id).cloned())
        else {
            self.set_toast(format!("Trace '{trace_id}' is no longer available"), true);
            return None;
        };
        let model = model_override
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(&opt.model)
            .to_string();
        let backend = opt.backend.clone();
        self.set_toast(format!("Replaying against {backend}/{model}..."), false);
        Some(TuiAction::Replay {
            trace: Box::new(trace),
            backend,
            model,
        })
    }

    fn confirm_export_selection(
        &mut self,
        trace_id: &str,
        format: ExportFormat,
    ) -> Option<TuiAction> {
        let snap_trace = self.modal_trace.take();
        let Some(trace) = snap_trace
            .filter(|t| t.id == trace_id)
            .or_else(|| self.find_trace_by_id(trace_id).cloned())
        else {
            self.set_toast(format!("Trace '{trace_id}' is no longer available"), true);
            return None;
        };
        let fmt_label = match format {
            ExportFormat::Curl => "curl",
            ExportFormat::Json => "json",
            ExportFormat::Md => "md",
        };
        self.set_toast(
            format!("Exporting trace {} ({fmt_label})...", trace.id),
            false,
        );
        Some(TuiAction::Export {
            trace: Box::new(trace),
            format,
        })
    }

    fn find_trace_by_id(&self, trace_id: &str) -> Option<&CompletedTrace> {
        self.traces
            .iter()
            .find(|entry| entry.trace.id == trace_id)
            .map(|entry| &entry.trace)
    }

    fn open_replay_picker(&mut self) {
        let Some(trace) = self.selected_trace().cloned() else {
            self.set_toast("No trace selected to replay", true);
            return;
        };

        let mut options = Vec::new();
        let mut seen = HashSet::new();

        // Option 0: exact same backend & model.
        seen.insert((trace.backend.clone(), trace.model.clone()));
        options.push(ReplayOption {
            label: format!("Same target: {} / {}", trace.backend, trace.model),
            backend: trace.backend.clone(),
            model: trace.model.clone(),
            is_same: true,
        });

        // Configured route targets.
        for route in &self.available_routes {
            let mut targets = Vec::new();
            if let Some(ref p) = route.primary {
                targets.push((format!("Route '{}'", route.alias), p));
            }
            if let Some(ref s) = route.short_target {
                targets.push((format!("Route '{}' (short)", route.alias), s));
            }
            if let Some(ref l) = route.long_target {
                targets.push((format!("Route '{}' (long)", route.alias), l));
            }
            for fb in &route.fallback {
                targets.push((format!("Route '{}' (fallback)", route.alias), fb));
            }
            for (prefix, target) in targets {
                if seen.insert((target.backend.clone(), target.model.clone())) {
                    options.push(ReplayOption {
                        label: format!("{prefix}: {} / {}", target.backend, target.model),
                        backend: target.backend.clone(),
                        model: target.model.clone(),
                        is_same: false,
                    });
                }
            }
        }

        // All configured backends (with the trace's model so any backend can be picked directly).
        let backend_names: Vec<String> = if !self.available_backends.is_empty() {
            self.available_backends
                .iter()
                .map(|b| b.name.clone())
                .collect()
        } else {
            self.backends.iter().map(|b| b.name.clone()).collect()
        };

        for name in backend_names {
            if seen.insert((name.clone(), trace.model.clone())) {
                options.push(ReplayOption {
                    label: format!("Backend '{name}': {name} / {}", trace.model),
                    backend: name,
                    model: trace.model.clone(),
                    is_same: false,
                });
            }
        }

        let initial_model = options
            .first()
            .map(|o| o.model.clone())
            .unwrap_or_else(|| trace.model.clone());
        let trace_id = trace.id.clone();
        self.replay_list_offset.set(0);
        self.modal_trace = Some(trace);
        self.modal = Some(ActiveModal::ReplayPicker {
            trace_id,
            options,
            selected: 0,
            editing_model: false,
            custom_model: initial_model,
        });
    }

    fn open_export_picker(&mut self) {
        let Some(trace) = self.selected_trace().cloned() else {
            self.set_toast("No trace selected to export", true);
            return;
        };
        let trace_id = trace.id.clone();
        self.modal_trace = Some(trace);
        self.modal = Some(ActiveModal::ExportPicker {
            trace_id,
            selected: 0,
        });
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

    fn handle_normal_key(&mut self, key: KeyEvent) -> Option<TuiAction> {
        match key.code {
            KeyCode::Char('q') => {
                self.should_quit = true;
                Some(TuiAction::Quit)
            }
            KeyCode::Char('c') => {
                let next = self.cache_mode.next();
                self.cache_mode = next;
                self.set_toast(format!("Cache mode -> {}", next.as_str()), false);
                Some(TuiAction::CycleCacheMode(next))
            }
            KeyCode::Char('r') => {
                self.open_replay_picker();
                None
            }
            KeyCode::Char('e') => {
                self.open_export_picker();
                None
            }
            KeyCode::Char('1') => {
                self.set_active_tab(DetailTab::Conversation);
                None
            }
            KeyCode::Char('2') => {
                self.set_active_tab(DetailTab::Tools);
                None
            }
            KeyCode::Char('3') => {
                self.set_active_tab(DetailTab::Raw);
                None
            }
            KeyCode::Char('4') => {
                self.set_active_tab(DetailTab::Metrics);
                None
            }
            KeyCode::Tab => {
                self.set_active_tab(self.active_tab.next());
                None
            }
            KeyCode::BackTab => {
                self.set_active_tab(self.active_tab.prev());
                None
            }
            KeyCode::Char('/') => {
                self.input_mode = InputMode::Search;
                None
            }
            KeyCode::Esc if !self.search_query.is_empty() => {
                self.search_query.clear();
                self.reconcile_selection();
                None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.select_next();
                None
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.select_prev();
                None
            }
            KeyCode::Home | KeyCode::Char('g') => {
                self.select_first();
                None
            }
            KeyCode::End | KeyCode::Char('G') => {
                self.select_last();
                None
            }
            KeyCode::Char('J') => {
                self.scroll_detail_down(1);
                None
            }
            KeyCode::Char('K') => {
                self.scroll_detail_up(1);
                None
            }
            KeyCode::PageDown => {
                let step = self.detail_page_step();
                self.scroll_detail_down(step);
                None
            }
            KeyCode::PageUp => {
                let step = self.detail_page_step();
                self.scroll_detail_up(step);
                None
            }
            KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let step = self.detail_page_step();
                self.scroll_detail_down(step);
                None
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let step = self.detail_page_step();
                self.scroll_detail_up(step);
                None
            }
            _ => None,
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

        if let Some(ref modal) = self.modal {
            self.render_modal(frame, area, modal);
        }
    }

    fn render_modal(&self, frame: &mut Frame<'_>, area: Rect, modal: &ActiveModal) {
        if area.width < 4 || area.height < 4 {
            return;
        }
        if area.width < 12 || area.height < 6 {
            let notice = match modal {
                ActiveModal::ReplayPicker { .. } => "[Replay: Enter/Esc]",
                ActiveModal::ExportPicker { .. } => "[Export: 1-3/Esc]",
            };
            let box_h = area.height.min(2);
            let box_y = area.y.saturating_add(area.height.saturating_sub(box_h) / 2);
            let fallback_rect = Rect::new(area.x, box_y, area.width, box_h);
            frame.render_widget(Clear, fallback_rect);
            let p = Paragraph::new(Span::styled(
                truncate_to_display_width(notice, usize::from(area.width)),
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ))
            .wrap(Wrap { trim: false });
            frame.render_widget(p, fallback_rect);
            return;
        }
        match modal {
            ActiveModal::ReplayPicker {
                trace_id,
                options,
                selected,
                editing_model,
                custom_model,
            } => {
                let desired_height = (options.len().min(12) as u16 + 6).clamp(7, 18);
                let popup = centered_rect(76, desired_height, area);
                frame.render_widget(Clear, popup);

                let block = Block::default()
                    .title(Span::styled(
                        format!(" Replay Trace {} ", truncate_chars(trace_id, 18)),
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ))
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Cyan));
                let inner = block.inner(popup);
                frame.render_widget(block, popup);
                if inner.width == 0 || inner.height < 3 {
                    return;
                }

                let rows = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Min(1),
                        Constraint::Length(1),
                        Constraint::Length(1),
                    ])
                    .split(inner);

                let items: Vec<ListItem<'_>> = options
                    .iter()
                    .enumerate()
                    .map(|(idx, opt)| {
                        let prefix = if idx == *selected { "> " } else { "  " };
                        let style = if idx == *selected {
                            Style::default()
                                .fg(Color::Black)
                                .bg(Color::Cyan)
                                .add_modifier(Modifier::BOLD)
                        } else {
                            Style::default().fg(Color::White)
                        };
                        ListItem::new(Line::from(Span::styled(
                            format!("{prefix}{}", opt.label),
                            style,
                        )))
                    })
                    .collect();
                let list = List::new(items);
                let mut list_state =
                    ListState::default().with_offset(self.replay_list_offset.get());
                if !options.is_empty() {
                    list_state.select(Some((*selected).min(options.len() - 1)));
                }
                frame.render_stateful_widget(list, rows[0], &mut list_state);
                self.replay_list_offset.set(list_state.offset());

                let model_line = if *editing_model {
                    Line::from(vec![
                        Span::styled(
                            "Model override: ",
                            Style::default()
                                .fg(Color::Yellow)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("{custom_model}_"),
                            Style::default().fg(Color::White),
                        ),
                    ])
                } else {
                    Line::from(vec![
                        Span::styled("Model: ", Style::default().fg(Color::DarkGray)),
                        Span::styled(custom_model.clone(), Style::default().fg(Color::Gray)),
                    ])
                };
                frame.render_widget(Paragraph::new(model_line), rows[1]);

                let hint = if *editing_model {
                    "[Enter] replay with custom model  [Tab/Esc] back to list"
                } else {
                    "[j/k] pick target  [m] edit model  [Enter] replay  [Esc] cancel"
                };
                frame.render_widget(
                    Paragraph::new(Span::styled(hint, Style::default().fg(Color::DarkGray))),
                    rows[2],
                );
            }
            ActiveModal::ExportPicker { trace_id, selected } => {
                let popup = centered_rect(58, 8, area);
                frame.render_widget(Clear, popup);

                let block = Block::default()
                    .title(Span::styled(
                        format!(" Export Trace {} ", truncate_chars(trace_id, 18)),
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    ))
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Green));
                let inner = block.inner(popup);
                frame.render_widget(block, popup);
                if inner.width == 0 || inner.height < 2 {
                    return;
                }

                let rows = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Min(1), Constraint::Length(1)])
                    .split(inner);

                let items: Vec<ListItem<'_>> = EXPORT_OPTIONS
                    .iter()
                    .enumerate()
                    .map(|(idx, (_, label))| {
                        let prefix = if idx == *selected { "> " } else { "  " };
                        let style = if idx == *selected {
                            Style::default()
                                .fg(Color::Black)
                                .bg(Color::Green)
                                .add_modifier(Modifier::BOLD)
                        } else {
                            Style::default().fg(Color::White)
                        };
                        ListItem::new(Line::from(Span::styled(format!("{prefix}{label}"), style)))
                    })
                    .collect();
                let mut list_state = ListState::default();
                list_state.select(Some((*selected).min(EXPORT_OPTIONS.len() - 1)));
                frame.render_stateful_widget(List::new(items), rows[0], &mut list_state);

                frame.render_widget(
                    Paragraph::new(Span::styled(
                        "[1-3] quick export  [Enter] save file  [Esc] cancel",
                        Style::default().fg(Color::DarkGray),
                    )),
                    rows[1],
                );
            }
        }
    }

    fn render_header(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }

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
        let hit_pct = (self.metrics.cache_hit_rate() * 100.0).round();
        let avg_tps = match self.metrics.avg_tok_per_sec() {
            Some(tps) => format!("{tps:.1}"),
            None => "--".to_string(),
        };
        let cache_hits = self.metrics.cache_hits();
        let total_requests = self.metrics.total_requests();
        let error_requests = self.metrics.error_requests();

        let mut line2 = vec![
            Span::raw("cache: "),
            Span::styled(
                self.cache_mode.as_str(),
                Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                " ({hit_pct:.0}% hit, {cache_hits} saved) | reqs: {total_requests} | avg tok/s: {avg_tps}"
            )),
        ];
        if error_requests > 0 {
            line2.push(Span::styled(
                format!(" | err: {error_requests}"),
                Style::default().fg(Color::Red),
            ));
        }

        let block = if area.height <= 3 {
            Block::default()
                .borders(Borders::BOTTOM)
                .border_style(Style::default().fg(Color::DarkGray))
        } else {
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray))
        };
        let header = Paragraph::new(vec![Line::from(line1), Line::from(line2)]).block(block);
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

        let filtered = self.filtered_entries();
        let selected_entry = if filtered.is_empty() {
            None
        } else {
            let idx = self.selected_filtered_idx.min(filtered.len() - 1);
            Some(filtered[idx])
        };

        self.render_trace_list(frame, panes[0], &filtered);
        self.render_detail_pane(frame, panes[1], selected_entry);
    }

    fn render_trace_list(&self, frame: &mut Frame<'_>, area: Rect, filtered: &[&TraceEntry]) {
        if area.width < 3 || area.height < 3 {
            return;
        }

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
            self.trace_list_offset.set(0);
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
                let has_tools = trace.has_tool_calls || !entry.tool_calls().is_empty();
                let badge_w = display_width(badge_text);
                let latency_w = display_width(&latency);
                let tool_suffix_len = if has_tools { 7 } else { 0 }; // " [TOOL]"

                // Adapt timestamp, [TOOL], and latency progressively by terminal display width so
                // status badges (HIT/MISS/ERR) and CJK/emoji routes never clip off the right edge.
                let base_with_tool = 2 + tool_suffix_len + 1 + badge_w + 1 + latency_w;
                let base_no_tool = 2 + 1 + badge_w + 1 + latency_w;
                let base_badge_only = 2 + 1 + badge_w;

                let time_hms_w = display_width(&time);
                let time_hm: String = time.chars().take(5).collect();
                let time_hm_w = display_width(&time_hm);

                let (shown_time, show_tool, show_latency, fixed_len) =
                    if max_width >= base_with_tool + time_hms_w + 1 + 4 {
                        (Some(time), has_tools, true, base_with_tool + time_hms_w + 1)
                    } else if max_width >= base_with_tool + time_hm_w + 1 + 3 {
                        (
                            Some(time_hm),
                            has_tools,
                            true,
                            base_with_tool + time_hm_w + 1,
                        )
                    } else if max_width >= base_with_tool + 2 {
                        (None, has_tools, true, base_with_tool)
                    } else if max_width >= base_no_tool + 2 {
                        (None, false, true, base_no_tool)
                    } else {
                        (None, false, false, base_badge_only)
                    };

                let mut spans = vec![Span::styled(
                    marker,
                    Style::default()
                        .fg(if is_selected {
                            Color::Cyan
                        } else {
                            Color::DarkGray
                        })
                        .add_modifier(Modifier::BOLD),
                )];
                if let Some(t) = shown_time {
                    spans.push(Span::styled(t, Style::default().fg(Color::DarkGray)));
                    spans.push(Span::raw(" "));
                }

                if max_width > base_badge_only {
                    let model_budget = max_width.saturating_sub(fixed_len).max(1);
                    let route_display =
                        truncate_to_display_width(&entry.display_route, model_budget);
                    spans.push(Span::styled(
                        route_display,
                        Style::default().fg(if is_selected {
                            Color::White
                        } else {
                            Color::Gray
                        }),
                    ));

                    if show_tool {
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
                    if show_latency {
                        spans.push(Span::raw(" "));
                        spans.push(Span::styled(latency, Style::default().fg(Color::Cyan)));
                    }
                } else {
                    let compact_budget = max_width.saturating_sub(2);
                    spans.push(Span::styled(
                        truncate_to_display_width(badge_text, compact_budget),
                        Style::default()
                            .fg(badge_color)
                            .add_modifier(Modifier::BOLD),
                    ));
                }

                ListItem::new(Line::from(spans))
            })
            .collect();

        let list = List::new(items).highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        );
        let mut state = ListState::default().with_offset(self.trace_list_offset.get());
        state.select(Some(selected_idx));
        frame.render_stateful_widget(list, inner, &mut state);
        self.trace_list_offset.set(state.offset());
    }

    fn render_detail_pane(
        &self,
        frame: &mut Frame<'_>,
        area: Rect,
        selected_entry: Option<&TraceEntry>,
    ) {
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
            DetailTab::Conversation => self.render_conversation_tab(frame, inner, selected_entry),
            DetailTab::Tools => self.render_tools_tab(frame, inner, selected_entry),
            DetailTab::Raw => self.render_raw_tab(frame, inner, selected_entry),
            DetailTab::Metrics => self.render_metrics_tab(frame, inner),
        }
    }

    fn render_conversation_tab(
        &self,
        frame: &mut Frame<'_>,
        area: Rect,
        selected_entry: Option<&TraceEntry>,
    ) {
        let Some(entry) = selected_entry else {
            self.reset_detail_scroll();
            let p = Paragraph::new("Select a trace to inspect conversation.")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(p, area);
            return;
        };

        self.render_cached_scrollable_tab(frame, area, entry, DetailTab::Conversation, || {
            build_conversation_lines(entry)
        });
    }

    fn render_tools_tab(
        &self,
        frame: &mut Frame<'_>,
        area: Rect,
        selected_entry: Option<&TraceEntry>,
    ) {
        let Some(entry) = selected_entry else {
            self.reset_detail_scroll();
            let p = Paragraph::new("Select a trace to inspect tool schemas & emitted calls.")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(p, area);
            return;
        };

        self.render_cached_scrollable_tab(frame, area, entry, DetailTab::Tools, || {
            build_tools_lines(entry)
        });
    }

    fn render_raw_tab(
        &self,
        frame: &mut Frame<'_>,
        area: Rect,
        selected_entry: Option<&TraceEntry>,
    ) {
        let Some(entry) = selected_entry else {
            self.reset_detail_scroll();
            let p = Paragraph::new("Select a trace to inspect raw JSON payloads and HTTP headers.")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(p, area);
            return;
        };

        self.render_cached_scrollable_tab(frame, area, entry, DetailTab::Raw, || {
            build_raw_lines(entry)
        });
    }

    fn render_cached_scrollable_tab<F>(
        &self,
        frame: &mut Frame<'_>,
        area: Rect,
        entry: &TraceEntry,
        tab: DetailTab,
        build: F,
    ) where
        F: FnOnce() -> Vec<Line<'static>>,
    {
        let mut cache_slot = self.cached_detail.borrow_mut();
        let needs_rebuild = match cache_slot.as_ref() {
            Some(cached) => cached.trace_id != entry.trace.id || cached.tab != tab,
            None => true,
        };
        if needs_rebuild {
            *cache_slot = Some(CachedDetailLines {
                trace_id: entry.trace.id.clone(),
                tab,
                lines: build(),
                last_wrapped: None,
            });
        }
        if let Some(cached) = cache_slot.as_mut() {
            let total_lines = match cached.last_wrapped {
                Some((w, total)) if w == area.width => total,
                _ => {
                    let computed =
                        wrapped_line_count(&cached.lines, area.width).min(u16::MAX as usize) as u16;
                    cached.last_wrapped = Some((area.width, computed));
                    computed
                }
            };
            let max_scroll = total_lines.saturating_sub(area.height);
            let scroll = self.detail_scroll.get().min(max_scroll);
            self.detail_scroll.set(scroll);
            self.last_detail_max_scroll.set(Some(max_scroll));
            self.last_detail_page_step.set(10);
            let p = Paragraph::new(Text::from(cached.lines.clone()))
                .wrap(Wrap { trim: false })
                .scroll((scroll, 0));
            frame.render_widget(p, area);
        }
    }

    fn render_metrics_tab(&self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }

        let snap = self.metrics.snapshot();
        let hit_pct = snap.cache_hit_rate * 100.0;
        let avg_ttft = snap
            .avg_ttft_ms
            .map(format_latency)
            .unwrap_or_else(|| "--".to_string());
        let avg_tps = snap
            .avg_tok_per_sec
            .map(|v| format!("{v:.1} tok/s"))
            .unwrap_or_else(|| "--".to_string());

        let summary_lines = if area.width >= 45 {
            vec![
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
            ]
        } else {
            let compact_tps = snap
                .avg_tok_per_sec
                .map(|v| format!("{v:.1}t/s"))
                .unwrap_or_else(|| "--".to_string());
            vec![
                Line::from(vec![
                    Span::styled(
                        "CACHE: ",
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(format!(
                        "{}/{} ({hit_pct:.0}%) {:.2}s",
                        snap.cache_hits, snap.total_requests, snap.estimated_saved_secs
                    )),
                ]),
                Line::from(format!(
                    "GLOBAL TELEMETRY: {avg_ttft} {compact_tps} e:{}",
                    snap.error_requests
                )),
            ]
        };
        let summary_content_rows = wrapped_line_count(&summary_lines, area.width).max(1) as u16;
        let show_summary_border = area.height > summary_content_rows;
        let border_rows = if show_summary_border { 1 } else { 0 };
        let summary_height = if area.height >= 10 {
            (summary_content_rows + border_rows).clamp(3, area.height.saturating_sub(4).max(3))
        } else {
            (summary_content_rows + border_rows).min(area.height)
        };
        let vertical = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(summary_height), Constraint::Min(0)])
            .split(area);

        let mut summary = Paragraph::new(summary_lines).wrap(Wrap { trim: true });
        if show_summary_border {
            summary = summary.block(
                Block::default()
                    .borders(Borders::BOTTOM)
                    .border_style(Style::default().fg(Color::DarkGray)),
            );
        }
        frame.render_widget(summary, vertical[0]);

        let charts_area = vertical[1];
        if charts_area.height == 0 || charts_area.width == 0 {
            return;
        }

        if snap.models.is_empty() {
            self.detail_scroll.set(0);
            self.last_detail_max_scroll.set(Some(0));
            self.last_detail_page_step.set(1);
            let empty = Paragraph::new("No model metrics recorded yet.")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true });
            frame.render_widget(empty, charts_area);
            return;
        }

        // Render per-model sparkline cards stacked vertically within available height.
        let card_height: u16 = if charts_area.width >= 68 {
            5
        } else if charts_area.width >= 44 {
            6
        } else {
            8
        };
        let visible_cards = (charts_area.height / card_height).max(1) as usize;
        let max_scroll = snap
            .models
            .len()
            .saturating_sub(visible_cards)
            .min(u16::MAX as usize) as u16;
        let scroll_offset = self.detail_scroll.get().min(max_scroll);
        self.detail_scroll.set(scroll_offset);
        self.last_detail_max_scroll.set(Some(max_scroll));
        self.last_detail_page_step
            .set(visible_cards.clamp(1, u16::MAX as usize) as u16);

        let visible_models = snap.models.iter().skip(scroll_offset as usize);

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

            let header_line = Line::from(vec![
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
            ]);
            let max_header_rows = card_rect.height.saturating_sub(2).max(1) as usize;
            let header_rows =
                wrapped_line_count(std::slice::from_ref(&header_line), card_rect.width)
                    .clamp(1, max_header_rows) as u16;
            let card_rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(header_rows), Constraint::Min(2)])
                .split(card_rect);

            let header = Paragraph::new(header_line).wrap(Wrap { trim: true });
            frame.render_widget(header, card_rows[0]);

            let spark_area = card_rows[1];
            if spark_area.height < 2 || spark_area.width < 3 {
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
            } else if spark_area.height >= 4 {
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
            } else {
                render_sparkline_panel(
                    frame,
                    spark_area,
                    "TTFT (ms)",
                    &model_snap.ttft_sparkline,
                    Color::Cyan,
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
                    if area.width >= 60 {
                        "  [Enter] keep  [Esc] clear  [Up/Down] select"
                    } else {
                        "  [Enter] [Esc]"
                    },
                    Style::default().fg(Color::DarkGray),
                ),
            ])
        } else {
            let text = if area.width >= 100 {
                "[1-4] tab  [/] search  [j/k] select  [J/K] scroll  [r] replay  [c] cache mode  [e] export  [q] quit"
            } else if area.width >= 73 {
                "[1-4] tab  [/] search  [r] replay  [c] cache mode  [e] export  [q] quit"
            } else {
                "[1-4] [/] [r]eplay [c]ache [e]xport [q]uit"
            };
            Line::from(vec![Span::styled(text, Style::default().fg(Color::Gray))])
        };

        let mut lines = Vec::new();
        if let Some(ref toast) = self.toast {
            let toast_line = Line::from(Span::styled(
                toast.message.clone(),
                Style::default()
                    .fg(if toast.is_error {
                        Color::Red
                    } else {
                        Color::Green
                    })
                    .add_modifier(Modifier::BOLD),
            ));
            lines.push(toast_line);
            if area.height >= 3 {
                lines.push(legend);
            }
        } else {
            lines.push(legend);
        }

        let footer = Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::TOP)
                .border_style(Style::default().fg(Color::DarkGray)),
        );
        frame.render_widget(footer, area);
    }
}

fn push_capped_line(
    lines: &mut Vec<Line<'static>>,
    line: Line<'static>,
    truncated: &mut bool,
) -> bool {
    if lines.len() >= MAX_RENDERED_LINES {
        *truncated = true;
        return false;
    }
    lines.push(line);
    true
}

fn finish_capped_lines(lines: &mut Vec<Line<'static>>, truncated: bool) {
    if truncated {
        if lines.len() >= MAX_RENDERED_LINES {
            lines.pop();
        }
        lines.push(Line::from(Span::styled(
            "... (truncated at 4096 lines for live view; press [e] to export full trace)",
            Style::default().fg(Color::DarkGray),
        )));
    }
}

fn build_conversation_lines(entry: &TraceEntry) -> Vec<Line<'static>> {
    let trace = &entry.trace;
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut truncated = false;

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
    let _ = push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            meta_parts.join(" | "),
            Style::default().fg(Color::DarkGray),
        )),
        &mut truncated,
    );
    let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);

    match &entry.conv_preview {
        RequestPreview::None => {}
        RequestPreview::TooLarge { bytes } => {
            let _ = push_capped_line(
                &mut lines,
                Line::from(Span::styled(
                    format!(
                        "  (request JSON is {bytes} bytes — too large for live preview; press [e] -> JSON)"
                    ),
                    Style::default().fg(Color::DarkGray),
                )),
                &mut truncated,
            );
            let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);
        }
        RequestPreview::Messages {
            messages,
            truncated: preview_truncated,
        } => {
            for msg in messages {
                if !push_capped_line(
                    &mut lines,
                    Line::from(Span::styled(
                        msg.header.clone(),
                        Style::default().fg(msg.color).add_modifier(Modifier::BOLD),
                    )),
                    &mut truncated,
                ) {
                    break;
                }
                let mut rendered_any = false;
                if let Some(ref display_content) = msg.content_display {
                    rendered_any = true;
                    for text_line in display_content.lines() {
                        if !push_capped_line(
                            &mut lines,
                            Line::from(format!("  {text_line}")),
                            &mut truncated,
                        ) {
                            break;
                        }
                    }
                }
                for tc in &msg.tool_calls {
                    rendered_any = true;
                    if !push_capped_line(
                        &mut lines,
                        Line::from(Span::styled(
                            tc.label.clone(),
                            Style::default().fg(Color::Yellow),
                        )),
                        &mut truncated,
                    ) {
                        break;
                    }
                }
                if !rendered_any
                    && !push_capped_line(
                        &mut lines,
                        Line::from(Span::styled(
                            "  (empty)",
                            Style::default().fg(Color::DarkGray),
                        )),
                        &mut truncated,
                    )
                {
                    break;
                }
                if !push_capped_line(&mut lines, Line::raw(""), &mut truncated) {
                    break;
                }
            }
            if *preview_truncated {
                truncated = true;
            }
        }
        RequestPreview::Prompt(display_text) => {
            if push_capped_line(
                &mut lines,
                Line::from(Span::styled(
                    "PROMPT:",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )),
                &mut truncated,
            ) {
                for text_line in display_text.lines() {
                    if !push_capped_line(
                        &mut lines,
                        Line::from(format!("  {text_line}")),
                        &mut truncated,
                    ) {
                        break;
                    }
                }
                let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);
            }
        }
        RequestPreview::Input(display_text) => {
            if push_capped_line(
                &mut lines,
                Line::from(Span::styled(
                    "EMBEDDING INPUT:",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )),
                &mut truncated,
            ) {
                for text_line in display_text.lines() {
                    if !push_capped_line(
                        &mut lines,
                        Line::from(format!("  {text_line}")),
                        &mut truncated,
                    ) {
                        break;
                    }
                }
                let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);
            }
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

    if push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            format!("ASSISTANT ({}):", assistant_meta.join(" | ")),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )),
        &mut truncated,
    ) {
        if let Some(ref err_msg) = trace.error_msg {
            let _ = push_capped_line(
                &mut lines,
                Line::from(Span::styled(
                    format!("  ERROR: {err_msg}"),
                    Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                )),
                &mut truncated,
            );
        }

        if !trace.assembled_text.is_empty() {
            let display_output = cap_display_text(
                &trace.assembled_text,
                MAX_CONV_TEXT_DISPLAY_BYTES,
                "Markdown",
            );
            for text_line in display_output.lines() {
                if !push_capped_line(
                    &mut lines,
                    Line::from(format!("  {text_line}")),
                    &mut truncated,
                ) {
                    break;
                }
            }
        }

        let tool_calls = entry.tool_calls();
        if !tool_calls.is_empty() {
            if !trace.assembled_text.is_empty() {
                let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);
            }
            for tc in tool_calls {
                let status = if is_tool_call_json_valid(tc) {
                    Span::styled(" [JSON OK]", Style::default().fg(Color::Green))
                } else {
                    Span::styled(
                        " [INVALID JSON]",
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    )
                };
                if !push_capped_line(
                    &mut lines,
                    Line::from(vec![
                        Span::styled(
                            format!("  TOOL CALL: {}({})", tc.function.name, tc.id),
                            Style::default().fg(Color::Yellow),
                        ),
                        status,
                    ]),
                    &mut truncated,
                ) {
                    break;
                }
            }
        } else if trace.assembled_text.is_empty() && trace.error_msg.is_none() {
            let _ = push_capped_line(
                &mut lines,
                Line::from(Span::styled(
                    "  (no text output)",
                    Style::default().fg(Color::DarkGray),
                )),
                &mut truncated,
            );
        }
    }

    finish_capped_lines(&mut lines, truncated);
    lines
}

fn build_tools_lines(entry: &TraceEntry) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut truncated = false;

    let _ = push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            "EMITTED TOOL CALLS",
            Style::default()
                .fg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        )),
        &mut truncated,
    );

    let tool_calls = entry.tool_calls();
    if tool_calls.is_empty() {
        let _ = push_capped_line(
            &mut lines,
            Line::from(Span::styled(
                "  No tool calls emitted by model.",
                Style::default().fg(Color::DarkGray),
            )),
            &mut truncated,
        );
        let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);
    } else {
        for tc in tool_calls {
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
            if !push_capped_line(
                &mut lines,
                Line::from(vec![
                    Span::styled(
                        format!("  #{} {}", tc.index, tc.function.name),
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    ),
                    header_badge,
                ]),
                &mut truncated,
            ) {
                break;
            }
            if !tc.id.is_empty()
                && !push_capped_line(
                    &mut lines,
                    Line::from(Span::styled(
                        format!("    id: {}", tc.id),
                        Style::default().fg(Color::DarkGray),
                    )),
                    &mut truncated,
                )
            {
                break;
            }

            match parse_result {
                Ok(val) if valid => {
                    let pretty = serde_json::to_string_pretty(&val)
                        .unwrap_or_else(|_| tc.function.arguments.clone());
                    let display = cap_display_text(&pretty, MAX_TOOL_ITEM_DISPLAY_BYTES, "JSON");
                    for arg_line in display.lines() {
                        if !push_capped_line(
                            &mut lines,
                            Line::from(Span::styled(
                                format!("    {arg_line}"),
                                Style::default().fg(Color::Green),
                            )),
                            &mut truncated,
                        ) {
                            break;
                        }
                    }
                }
                Ok(_) => {
                    let display = cap_display_text(
                        &tc.function.arguments,
                        MAX_TOOL_ITEM_DISPLAY_BYTES,
                        "JSON",
                    );
                    for arg_line in display.lines() {
                        if !push_capped_line(
                            &mut lines,
                            Line::from(Span::styled(
                                format!("    {arg_line}"),
                                Style::default().fg(Color::Red),
                            )),
                            &mut truncated,
                        ) {
                            break;
                        }
                    }
                    let _ = push_capped_line(
                        &mut lines,
                        Line::from(Span::styled(
                            "    error: tool call arguments flagged invalid JSON",
                            Style::default().fg(Color::Red),
                        )),
                        &mut truncated,
                    );
                }
                Err(err) => {
                    if tc.function.arguments.is_empty() {
                        let _ = push_capped_line(
                            &mut lines,
                            Line::from(Span::styled(
                                "    (empty arguments)",
                                Style::default().fg(Color::Red),
                            )),
                            &mut truncated,
                        );
                    } else {
                        let display = cap_display_text(
                            &tc.function.arguments,
                            MAX_TOOL_ITEM_DISPLAY_BYTES,
                            "JSON",
                        );
                        for arg_line in display.lines() {
                            if !push_capped_line(
                                &mut lines,
                                Line::from(Span::styled(
                                    format!("    {arg_line}"),
                                    Style::default().fg(Color::Red),
                                )),
                                &mut truncated,
                            ) {
                                break;
                            }
                        }
                    }
                    let _ = push_capped_line(
                        &mut lines,
                        Line::from(Span::styled(
                            format!("    parse error: {err}"),
                            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                        )),
                        &mut truncated,
                    );
                }
            }
            if !push_capped_line(&mut lines, Line::raw(""), &mut truncated) {
                break;
            }
        }
    }

    if push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            "DECLARED FUNCTION SCHEMAS",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )),
        &mut truncated,
    ) {
        if entry.declared_tools.is_empty() {
            let msg = if entry.declared_tools_truncated {
                "  (request JSON too large to parse declared schemas in live view; press [e] -> JSON)"
            } else {
                "  No function schemas declared in request."
            };
            let _ = push_capped_line(
                &mut lines,
                Line::from(Span::styled(msg, Style::default().fg(Color::DarkGray))),
                &mut truncated,
            );
        } else {
            for (idx, schema) in entry.declared_tools.iter().enumerate() {
                if !push_capped_line(
                    &mut lines,
                    Line::from(Span::styled(
                        format!("  {}. {}", idx + 1, schema.name),
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    )),
                    &mut truncated,
                ) {
                    break;
                }
                if let Some(ref desc) = schema.description {
                    if !push_capped_line(
                        &mut lines,
                        Line::from(Span::styled(
                            format!("     {desc}"),
                            Style::default().fg(Color::Gray),
                        )),
                        &mut truncated,
                    ) {
                        break;
                    }
                }
                if let Some(ref params_pretty) = schema.parameters_pretty {
                    let display =
                        cap_display_text(params_pretty, MAX_TOOL_ITEM_DISPLAY_BYTES, "JSON");
                    for param_line in display.lines() {
                        if !push_capped_line(
                            &mut lines,
                            Line::from(Span::styled(
                                format!("     {param_line}"),
                                Style::default().fg(Color::White),
                            )),
                            &mut truncated,
                        ) {
                            break;
                        }
                    }
                }
            }
            if entry.declared_tools_truncated {
                truncated = true;
            }
        }
    }

    finish_capped_lines(&mut lines, truncated);
    lines
}

fn build_raw_lines(entry: &TraceEntry) -> Vec<Line<'static>> {
    let trace = &entry.trace;
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut truncated = false;

    let _ = push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            "METADATA",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )),
        &mut truncated,
    );
    let _ = push_capped_line(
        &mut lines,
        Line::from(format!(
            "  id={} ts={} endpoint={} status={} stream={} cache_hit={}",
            trace.id, trace.ts, trace.endpoint, trace.status_code, trace.stream, trace.cache_hit
        )),
        &mut truncated,
    );
    let _ = push_capped_line(
        &mut lines,
        Line::from(format!(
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
        )),
        &mut truncated,
    );
    let _ = push_capped_line(
        &mut lines,
        Line::from(format!(
            "  tokens: prompt={} completion={} estimated={} tok/s={}",
            trace.prompt_tokens,
            trace.completion_tokens,
            trace.usage_estimated,
            trace
                .tok_per_sec
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".to_string()),
        )),
        &mut truncated,
    );
    let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);

    let _ = push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            "REQUEST HEADERS",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )),
        &mut truncated,
    );
    if trace.request_headers.is_empty() {
        let _ = push_capped_line(
            &mut lines,
            Line::from(Span::styled(
                "  (none captured)",
                Style::default().fg(Color::DarkGray),
            )),
            &mut truncated,
        );
    } else {
        for (k, v) in &trace.request_headers {
            if !push_capped_line(
                &mut lines,
                Line::from(format!("  {k}: {v}")),
                &mut truncated,
            ) {
                break;
            }
        }
    }
    let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);

    let _ = push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            "RESPONSE HEADERS",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )),
        &mut truncated,
    );
    if trace.response_headers.is_empty() {
        let _ = push_capped_line(
            &mut lines,
            Line::from(format!("  x-llmtap-trace-id: {}", trace.id)),
            &mut truncated,
        );
        let _ = push_capped_line(
            &mut lines,
            Line::from(format!("  x-llmtap-backend: {}", trace.backend)),
            &mut truncated,
        );
        let _ = push_capped_line(
            &mut lines,
            Line::from(format!("  x-llmtap-model: {}", trace.model)),
            &mut truncated,
        );
        let _ = push_capped_line(
            &mut lines,
            Line::from(format!(
                "  x-llmtap-cache: {}",
                if trace.cache_hit { "HIT" } else { "MISS" }
            )),
            &mut truncated,
        );
    } else {
        for (k, v) in &trace.response_headers {
            if !push_capped_line(
                &mut lines,
                Line::from(format!("  {k}: {v}")),
                &mut truncated,
            ) {
                break;
            }
        }
    }
    let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);

    let _ = push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            "REQUEST JSON",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )),
        &mut truncated,
    );
    for json_line in pretty_json_capped(&trace.request_json, MAX_RAW_TAB_DISPLAY_BYTES).lines() {
        if !push_capped_line(
            &mut lines,
            Line::from(format!("  {json_line}")),
            &mut truncated,
        ) {
            break;
        }
    }
    let _ = push_capped_line(&mut lines, Line::raw(""), &mut truncated);

    if push_capped_line(
        &mut lines,
        Line::from(Span::styled(
            "RESPONSE JSON / STREAM PAYLOAD",
            Style::default()
                .fg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        )),
        &mut truncated,
    ) {
        if let Some(ref raw_resp) = trace.response_json {
            for json_line in pretty_json_capped(raw_resp, MAX_RAW_TAB_DISPLAY_BYTES).lines() {
                if !push_capped_line(
                    &mut lines,
                    Line::from(format!("  {json_line}")),
                    &mut truncated,
                ) {
                    break;
                }
            }
        } else if trace.stream {
            let synthetic = serde_json::json!({
                "stream": true,
                "saw_done": trace.saw_done,
                "malformed_sse_chunks": trace.malformed_sse_chunks,
                "assembled_text": cap_display_text(
                    &trace.assembled_text,
                    MAX_RAW_TAB_DISPLAY_BYTES,
                    "JSON",
                ),
                "tool_calls": entry.tool_calls(),
                "error_msg": trace.error_msg,
            });
            let pretty = serde_json::to_string_pretty(&synthetic).unwrap_or_default();
            let display = cap_display_text(&pretty, MAX_RAW_TAB_DISPLAY_BYTES, "JSON");
            for json_line in display.lines() {
                if !push_capped_line(
                    &mut lines,
                    Line::from(format!("  {json_line}")),
                    &mut truncated,
                ) {
                    break;
                }
            }
        } else if let Some(ref err_msg) = trace.error_msg {
            let err_json = serde_json::to_string_pretty(&json!({ "error": err_msg }))
                .unwrap_or_else(|_| "{}".to_string());
            for err_line in err_json.lines() {
                if !push_capped_line(
                    &mut lines,
                    Line::from(Span::styled(
                        format!("  {err_line}"),
                        Style::default().fg(Color::Red),
                    )),
                    &mut truncated,
                ) {
                    break;
                }
            }
        } else {
            let _ = push_capped_line(
                &mut lines,
                Line::from(Span::styled(
                    "  (no response body recorded)",
                    Style::default().fg(Color::DarkGray),
                )),
                &mut truncated,
            );
        }
    }

    finish_capped_lines(&mut lines, truncated);
    lines
}

fn advance_overlong_token(token: &str, max_w: usize, rows: &mut usize, col: &mut usize) {
    for ch in token.chars() {
        let mut tmp = [0u8; 4];
        let ch_s: &str = ch.encode_utf8(&mut tmp);
        let ch_w = Span::raw(ch_s).width();
        if ch_w > max_w {
            continue;
        }
        if *col + ch_w <= max_w {
            *col += ch_w;
        } else {
            *rows = rows.saturating_add(1);
            *col = ch_w;
        }
    }
}

fn wrapped_line_count(lines: &[Line<'_>], width: u16) -> usize {
    let max_w = usize::from(width);
    if max_w == 0 {
        return 0;
    }
    let mut total = 0usize;
    for line in lines {
        let line_w = line.width();
        if line_w <= max_w {
            total = total.saturating_add(1);
            continue;
        }
        // Simulate word-wrapping (`Wrap { trim: false }`) using ratatui's per-character display width.
        let mut flat = String::new();
        for span in &line.spans {
            flat.push_str(span.content.as_ref());
        }
        let mut rows = 1usize;
        let mut col = 0usize;
        let mut chars = flat.char_indices().peekable();
        while let Some(&(start, first)) = chars.peek() {
            let is_ws = first.is_whitespace();
            let mut end = start + first.len_utf8();
            chars.next();
            while let Some(&(idx, ch)) = chars.peek() {
                if ch.is_whitespace() != is_ws {
                    break;
                }
                end = idx + ch.len_utf8();
                chars.next();
            }
            let token = &flat[start..end];
            let tok_w = Span::raw(token).width();
            if col == 0 {
                if tok_w <= max_w {
                    col = tok_w;
                } else {
                    advance_overlong_token(token, max_w, &mut rows, &mut col);
                }
            } else if col + tok_w <= max_w {
                col += tok_w;
            } else if is_ws {
                rows = rows.saturating_add(1);
                col = 0;
                if tok_w <= max_w {
                    col = tok_w;
                } else {
                    advance_overlong_token(token, max_w, &mut rows, &mut col);
                }
            } else if tok_w <= max_w {
                rows = rows.saturating_add(1);
                col = tok_w;
            } else {
                rows = rows.saturating_add(1);
                col = 0;
                advance_overlong_token(token, max_w, &mut rows, &mut col);
            }
        }
        total = total.saturating_add(rows);
    }
    total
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
    let inner_w = usize::from(area.width.saturating_sub(2));
    let visible = &data[data.len().saturating_sub(inner_w)..];
    let sparkline = Sparkline::default()
        .block(
            Block::default()
                .title(Span::styled(title, Style::default().fg(color)))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray)),
        )
        .data(visible)
        .style(Style::default().fg(color));
    frame.render_widget(sparkline, area);
}

#[derive(Debug, Clone)]
struct DeclaredToolSchema {
    name: String,
    description: Option<String>,
    parameters_pretty: Option<String>,
}

fn extract_request_preview(req: &Value) -> RequestPreview {
    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        let mut preview_msgs = Vec::new();
        let mut approx_lines = 0usize;
        let mut truncated = false;

        for msg in messages {
            if approx_lines >= MAX_RENDERED_LINES {
                truncated = true;
                break;
            }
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
            approx_lines = approx_lines.saturating_add(1);

            let content = extract_message_content(msg.get("content"));
            let content_display = if !content.is_empty() {
                let capped = cap_display_text(&content, MAX_CONV_TEXT_DISPLAY_BYTES, "Markdown");
                approx_lines = approx_lines.saturating_add(capped.lines().count().max(1));
                Some(capped)
            } else {
                None
            };

            let mut tool_calls = Vec::new();
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if approx_lines >= MAX_RENDERED_LINES {
                        truncated = true;
                        break;
                    }
                    let fname = tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let args_preview = tc
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .map(|s| truncate_chars(s, 80))
                        .filter(|s| !s.is_empty());
                    let label = match args_preview {
                        Some(args) => format!("  [tool_call: {fname}({args})]"),
                        None => format!("  [tool_call: {fname}]"),
                    };
                    tool_calls.push(PreviewHistoryToolCall { label });
                    approx_lines = approx_lines.saturating_add(1);
                }
            }

            if content_display.is_none() && tool_calls.is_empty() {
                approx_lines = approx_lines.saturating_add(1);
            }
            approx_lines = approx_lines.saturating_add(1);
            preview_msgs.push(PreviewMessage {
                header,
                color,
                content_display,
                tool_calls,
            });
        }
        return RequestPreview::Messages {
            messages: preview_msgs,
            truncated,
        };
    }

    if let Some(prompt) = req.get("prompt") {
        let text = value_to_display_text(prompt);
        return RequestPreview::Prompt(cap_display_text(
            &text,
            MAX_CONV_TEXT_DISPLAY_BYTES,
            "Markdown",
        ));
    }

    if let Some(input) = req.get("input") {
        let text = value_to_display_text(input);
        return RequestPreview::Input(cap_display_text(&text, MAX_CONV_TEXT_DISPLAY_BYTES, "JSON"));
    }

    RequestPreview::None
}

fn extract_declared_tool_schemas_from_value(val: &Value) -> (Vec<DeclaredToolSchema>, bool) {
    let mut out = Vec::new();
    let mut truncated = false;

    if let Some(tools) = val.get("tools").and_then(Value::as_array) {
        for tool in tools {
            if out.len() >= MAX_DECLARED_TOOLS_PREVIEW {
                truncated = true;
                break;
            }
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
                .and_then(|p| serde_json::to_string_pretty(p).ok())
                .map(|pretty| cap_display_text(&pretty, MAX_TOOL_ITEM_DISPLAY_BYTES, "JSON"));
            out.push(DeclaredToolSchema {
                name,
                description,
                parameters_pretty,
            });
        }
    }

    if !truncated {
        if let Some(functions) = val.get("functions").and_then(Value::as_array) {
            for func in functions {
                if out.len() >= MAX_DECLARED_TOOLS_PREVIEW {
                    truncated = true;
                    break;
                }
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
                    .and_then(|p| serde_json::to_string_pretty(p).ok())
                    .map(|pretty| cap_display_text(&pretty, MAX_TOOL_ITEM_DISPLAY_BYTES, "JSON"));
                out.push(DeclaredToolSchema {
                    name,
                    description,
                    parameters_pretty,
                });
            }
        }
    }

    (out, truncated)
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
                } else if let Some(text) = part.get("text").and_then(Value::as_str) {
                    Some(text.to_string())
                } else {
                    part.get("type")
                        .and_then(Value::as_str)
                        .map(|kind| format!("[{kind}]"))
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

fn resolve_trace_tool_calls(trace: &CompletedTrace) -> Cow<'_, [AssembledToolCall]> {
    if !trace.tool_calls.is_empty() {
        return Cow::Borrowed(&trace.tool_calls);
    }
    Cow::Owned(
        trace
            .tool_calls_json
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Vec<AssembledToolCall>>(raw).ok())
            .unwrap_or_default(),
    )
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

fn cap_display_text(input: &str, max_bytes: usize, export_hint: &str) -> String {
    if input.len() <= max_bytes {
        return input.to_string();
    }
    let slice = truncate_utf8_bytes(input, max_bytes);
    let omitted = input.len().saturating_sub(slice.len());
    format!(
        "{slice}\n... (truncated {omitted} bytes for live view; press [e] -> {export_hint} for full payload)"
    )
}

fn pretty_json_capped(raw: &str, max_bytes: usize) -> String {
    if raw.len() > max_bytes {
        return cap_display_text(raw, max_bytes, "JSON");
    }
    let pretty = pretty_json_or_raw(raw);
    cap_display_text(&pretty, max_bytes, "JSON")
}

fn truncate_utf8_bytes(input: &str, max_bytes: usize) -> &str {
    if input.len() <= max_bytes {
        return input;
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    &input[..end]
}

fn take_chars(input: &str, max_chars: usize) -> &str {
    match input.char_indices().nth(max_chars) {
        Some((idx, _)) => &input[..idx],
        None => input,
    }
}

fn format_hms(ts: &str) -> String {
    if let Ok(dt) = DateTime::parse_from_rfc3339(ts) {
        return dt.format("%H:%M:%S").to_string();
    }
    if let Some((_, time_part)) = ts.split_once('T') {
        let chars: String = time_part.chars().take(8).collect();
        if chars.chars().count() == 8 && chars.is_ascii() {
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

/// Terminal display column width using ratatui's `Span` measurement.
fn display_width(input: &str) -> usize {
    Span::raw(input).width()
}

/// UTF-8 and display-column safe truncation with `…` suffix when truncated.
fn truncate_to_display_width(input: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    if display_width(input) <= max_cols {
        return input.to_string();
    }
    if max_cols == 1 {
        return "…".to_string();
    }
    let budget = max_cols - 1;
    let mut out = String::new();
    let mut used = 0usize;
    for ch in input.chars() {
        let mut tmp = [0u8; 4];
        let ch_s: &str = ch.encode_utf8(&mut tmp);
        let ch_w = Span::raw(ch_s).width();
        if used + ch_w > budget {
            break;
        }
        out.push(ch);
        used += ch_w;
    }
    out.push('…');
    out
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

fn centered_rect(percent_x: u16, height: u16, area: Rect) -> Rect {
    if area.width == 0 || area.height == 0 {
        return Rect::new(area.x, area.y, 0, 0);
    }
    let width = ((u32::from(area.width) * u32::from(percent_x.min(100))) / 100)
        .max(10)
        .min(u32::from(area.width)) as u16;
    let clamped_height = height.min(area.height).max(1);
    let x = area.x.saturating_add(area.width.saturating_sub(width) / 2);
    let y = area
        .y
        .saturating_add(area.height.saturating_sub(clamped_height) / 2);
    Rect::new(x, y, width, clamped_height)
}

fn shell_single_quote(input: &str) -> String {
    format!("'{}'", input.replace('\'', "'\\''"))
}

fn sanitize_filename_component(raw: &str) -> String {
    let sanitized: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    if sanitized.is_empty() {
        "trace".to_string()
    } else {
        sanitized
    }
}

fn sanitize_shell_comment(input: &str) -> String {
    input
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

fn connectable_bind_addr(bind_addr: &str) -> String {
    if let Ok(addr) = bind_addr.parse::<std::net::SocketAddr>() {
        if addr.ip().is_unspecified() {
            return match addr {
                std::net::SocketAddr::V4(v4) => format!("127.0.0.1:{}", v4.port()),
                std::net::SocketAddr::V6(v6) => format!("[::1]:{}", v6.port()),
            };
        }
    }
    bind_addr.to_string()
}

fn sanitize_export_endpoint(endpoint: &str) -> &str {
    let valid = endpoint.starts_with("/v1/")
        && !endpoint.starts_with("//")
        && !endpoint.contains(['?', '#', '\\'])
        && !endpoint
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
        && !endpoint.split('/').any(|seg| seg == "..")
        && !endpoint.to_ascii_lowercase().contains("%2e");
    if valid {
        endpoint
    } else {
        "/v1/chat/completions"
    }
}

/// Formats a captured trace as a reproducible `curl` command, structured JSON, or Markdown report.
pub fn format_trace_export(
    trace: &CompletedTrace,
    bind_addr: &str,
    format: ExportFormat,
) -> String {
    match format {
        ExportFormat::Curl => {
            let endpoint = sanitize_export_endpoint(&trace.endpoint);
            let host = connectable_bind_addr(bind_addr);
            let url = format!("http://{host}{endpoint}");
            let stream_flag = if trace.stream { " -N" } else { "" };
            let quoted_url = shell_single_quote(&url);
            let quoted_body = shell_single_quote(&trace.request_json);
            format!(
                "#!/usr/bin/env bash\n# llmtap trace {} ({} / {})\ncurl -sS{stream_flag} -X POST {quoted_url} \\\n  -H 'Content-Type: application/json' \\\n  -d {quoted_body}\n",
                sanitize_shell_comment(&trace.id),
                sanitize_shell_comment(&trace.backend),
                sanitize_shell_comment(&trace.model)
            )
        }
        ExportFormat::Json => {
            let parsed_req = serde_json::from_str::<Value>(&trace.request_json)
                .unwrap_or_else(|_| Value::String(trace.request_json.clone()));
            let parsed_resp = trace.response_json.as_deref().map(|raw| {
                serde_json::from_str::<Value>(raw)
                    .unwrap_or_else(|_| Value::String(raw.to_string()))
            });
            let doc = json!({
                "id": trace.id,
                "ts": trace.ts,
                "backend": trace.backend,
                "model": trace.model,
                "endpoint": trace.endpoint,
                "stream": trace.stream,
                "cache_hit": trace.cache_hit,
                "status_code": trace.status_code,
                "ttft_ms": trace.ttft_ms,
                "total_ms": trace.total_ms,
                "itl_p50_ms": trace.itl_p50_ms,
                "itl_p95_ms": trace.itl_p95_ms,
                "prompt_tokens": trace.prompt_tokens,
                "completion_tokens": trace.completion_tokens,
                "usage_estimated": trace.usage_estimated,
                "tok_per_sec": trace.tok_per_sec,
                "has_tool_calls": trace.has_tool_calls,
                "request_headers": trace.request_headers,
                "response_headers": trace.response_headers,
                "request": parsed_req,
                "response": parsed_resp,
                "assembled_text": trace.assembled_text,
                "tool_calls": resolve_trace_tool_calls(trace),
                "error_msg": trace.error_msg,
            });
            serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string()) + "\n"
        }
        ExportFormat::Md => {
            let mut md = String::new();
            md.push_str(&format!("# llmtap Trace `{}`\n\n", trace.id));
            md.push_str("| Field | Value |\n| --- | --- |\n");
            md.push_str(&format!("| Timestamp | `{}` |\n", trace.ts));
            md.push_str(&format!("| Endpoint | `{}` |\n", trace.endpoint));
            md.push_str(&format!("| Backend | `{}` |\n", trace.backend));
            md.push_str(&format!("| Model | `{}` |\n", trace.model));
            md.push_str(&format!("| Status | `{}` |\n", trace.status_code));
            let cache_status = trace
                .response_headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("x-llmtap-cache"))
                .map(|(_, v)| v.as_str())
                .unwrap_or(if trace.cache_hit { "HIT" } else { "MISS" });
            md.push_str(&format!("| Cache | `{cache_status}` |\n"));
            md.push_str(&format!(
                "| TTFT | `{}` |\n",
                trace
                    .ttft_ms
                    .map(format_latency)
                    .unwrap_or_else(|| "--".to_string())
            ));
            md.push_str(&format!(
                "| Total | `{}` |\n",
                format_latency(trace.total_ms)
            ));
            md.push_str(&format!(
                "| Throughput | `{}` |\n",
                trace
                    .tok_per_sec
                    .map(|v| format!("{v:.1} tok/s"))
                    .unwrap_or_else(|| "--".to_string())
            ));
            md.push_str(&format!(
                "| Tokens | `{} prompt / {} completion{}` |\n\n",
                trace.prompt_tokens,
                trace.completion_tokens,
                if trace.usage_estimated { " (est)" } else { "" }
            ));

            md.push_str("## Request\n\n```json\n");
            md.push_str(&pretty_json_or_raw(&trace.request_json));
            md.push_str("\n```\n\n");

            md.push_str("## Assistant Output\n\n");
            if let Some(ref err_msg) = trace.error_msg {
                md.push_str(&format!("> **Error:** `{err_msg}`\n\n"));
            }
            if !trace.assembled_text.is_empty() {
                md.push_str(&trace.assembled_text);
                md.push_str("\n\n");
            } else {
                md.push_str("_(no text output)_\n\n");
            }

            let tool_calls = resolve_trace_tool_calls(trace);
            if !tool_calls.is_empty() {
                md.push_str("## Tool Calls\n\n");
                for tc in tool_calls.iter() {
                    let status = if is_tool_call_json_valid(tc) {
                        "valid JSON"
                    } else {
                        "INVALID JSON"
                    };
                    md.push_str(&format!(
                        "### `#{} {}` (`{}` — {status})\n\n```json\n{}\n```\n\n",
                        tc.index,
                        tc.function.name,
                        tc.id,
                        tc.pretty_arguments()
                    ));
                }
            }

            md
        }
    }
}

/// Writes a formatted trace export to a timestamped file inside `dir` and returns its path.
pub fn export_trace_to_dir(
    trace: &CompletedTrace,
    bind_addr: &str,
    format: ExportFormat,
    dir: &Path,
) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let ext = match format {
        ExportFormat::Curl => "sh",
        ExportFormat::Json => "json",
        ExportFormat::Md => "md",
    };
    let safe_id = sanitize_filename_component(&trace.id);
    let stamp = Utc::now().format("%Y%m%d-%H%M%S-%3f");
    let content = format_trace_export(trace, bind_addr, format);

    for attempt in 0u32..100 {
        let filename = if attempt == 0 {
            format!("llmtap-trace-{safe_id}-{stamp}.{ext}")
        } else {
            format!("llmtap-trace-{safe_id}-{stamp}-{attempt}.{ext}")
        };
        let path = dir.join(filename);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                file.write_all(content.as_bytes())?;
                return Ok(path);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(LlmtapError::Io(err)),
        }
    }
    Err(LlmtapError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique export filename after 100 attempts",
    )))
}

struct AsyncNotice {
    message: String,
    is_error: bool,
}

fn parse_ts_sort_key(ts: &str) -> Option<i128> {
    DateTime::parse_from_rfc3339(ts)
        .ok()
        .and_then(|dt| dt.timestamp_nanos_opt().map(i128::from))
}

/// Merges SQLite preloaded traces (newest-first) and in-memory recent traces (oldest-first),
/// deduplicating by ID and returning traces in newest-first order for [`TuiApp::preload_traces`].
fn merge_preloaded_and_recent(
    preloaded_newest_first: Vec<CompletedTrace>,
    recent_oldest_first: Vec<Arc<CompletedTrace>>,
) -> Vec<CompletedTrace> {
    let preloaded_ids: HashSet<String> = preloaded_newest_first
        .iter()
        .map(|t| t.id.clone())
        .collect();
    let first_shared = recent_oldest_first
        .iter()
        .position(|t| preloaded_ids.contains(&t.id));
    let last_shared = recent_oldest_first
        .iter()
        .rposition(|t| preloaded_ids.contains(&t.id));

    let mut chronological: Vec<CompletedTrace> =
        Vec::with_capacity(preloaded_newest_first.len() + recent_oldest_first.len());
    let mut seen: HashSet<String> = HashSet::new();

    if let (Some(first), Some(last)) = (first_shared, last_shared) {
        for t in &recent_oldest_first[..first] {
            if seen.insert(t.id.clone()) {
                chronological.push((**t).clone());
            }
        }
        for t in preloaded_newest_first.into_iter().rev() {
            if seen.insert(t.id.clone()) {
                chronological.push(t);
            }
        }
        for t in &recent_oldest_first[first..=last] {
            if seen.insert(t.id.clone()) {
                chronological.push((**t).clone());
            }
        }
        for t in &recent_oldest_first[last + 1..] {
            if seen.insert(t.id.clone()) {
                chronological.push((**t).clone());
            }
        }
    } else {
        for t in preloaded_newest_first.into_iter().rev() {
            if seen.insert(t.id.clone()) {
                chronological.push(t);
            }
        }
        for t in &recent_oldest_first {
            if seen.insert(t.id.clone()) {
                chronological.push((**t).clone());
            }
        }
    }

    chronological.sort_by(
        |a, b| match (parse_ts_sort_key(&a.ts), parse_ts_sort_key(&b.ts)) {
            (Some(ta), Some(tb)) => ta.cmp(&tb),
            _ => a.ts.cmp(&b.ts),
        },
    );

    chronological.reverse();
    chronological
}

fn backends_display_eq(a: &[BackendHealth], b: &[BackendHealth]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.name == y.name && x.status == y.status && x.latency_ms == y.latency_ms)
}

fn sync_lagged_traces(app: &mut TuiApp, state: &ProxyState, skipped: u64) {
    for recent in state.recent_traces_arc() {
        if !app.seen_ids.contains(&recent.id) {
            app.push_trace((*recent).clone());
        }
    }
    app.set_toast(
        format!("Trace stream lagged ({skipped} skipped); synced recent"),
        false,
    );
}

/// Launches the live `ratatui` inspector attached to `state`, preloading recent traces from
/// SQLite, subscribing to live trace broadcasts, and polling keyboard input on a dedicated OS
/// thread so Tokio worker threads never block.
pub async fn run_tui(state: Arc<ProxyState>, bind_addr: SocketAddr) -> Result<()> {
    install_terminal_panic_hook();
    ensure_interactive_tty()?;

    // Subscribe BEFORE querying SQLite so traces completing during startup are never missed.
    let mut trace_rx = state.subscribe_traces();
    let preloaded_stored = state
        .storage()
        .list_traces(TraceQuery {
            limit: PRELOAD_TRACE_LIMIT,
            model: None,
            tools_only: false,
        })
        .await
        .unwrap_or_default();

    let mut app = TuiApp::with_bind_socket(
        bind_addr,
        state.cache_mode(),
        state.router().health_snapshot(),
    );
    app.set_routing_catalog(state.config.backends.clone(), state.config.routes.clone());
    let merged_initial = merge_preloaded_and_recent(
        preloaded_stored
            .into_iter()
            .map(CompletedTrace::from)
            .collect(),
        state.recent_traces_arc(),
    );
    app.preload_traces(merged_initial);

    let guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(std::io::stdout());
    let mut terminal = Terminal::new(backend).map_err(LlmtapError::Io)?;
    terminal.clear().map_err(LlmtapError::Io)?;

    // Dedicated OS thread polls crossterm events so Tokio worker threads never block.
    // Bounded channel (U-2) ensures resize/key bursts never grow unboundedly or block the input thread.
    let (input_tx, mut input_rx) = mpsc::channel::<Event>(256);
    let stop_input = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop_input);
    let input_thread = std::thread::Builder::new()
        .name("llmtap-tui-input".to_string())
        .spawn(move || {
            while !stop_flag.load(Ordering::Acquire) {
                match crossterm::event::poll(Duration::from_millis(50)) {
                    Ok(true) => match crossterm::event::read() {
                        Ok(ev) => match input_tx.try_send(ev) {
                            Ok(()) => {}
                            Err(mpsc::error::TrySendError::Closed(_)) => break,
                            Err(mpsc::error::TrySendError::Full(_)) => {}
                        },
                        Err(_) => break,
                    },
                    Ok(false) => {}
                    Err(_) => break,
                }
            }
        })
        .map_err(LlmtapError::Io)?;

    let (notice_tx, mut notice_rx) = mpsc::channel::<AsyncNotice>(64);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut replay_tasks: JoinSet<()> = JoinSet::new();
    let mut tick = tokio::time::interval(Duration::from_millis(200));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);

    let mut needs_redraw = true;
    let run_result: Result<()> = loop {
        if needs_redraw {
            if let Err(err) = terminal.draw(|frame| app.render(frame)) {
                break Err(LlmtapError::Io(err));
            }
            needs_redraw = false;
        }

        if app.should_quit() {
            break Ok(());
        }

        tokio::select! {
            maybe_ev = input_rx.recv() => {
                let Some(ev) = maybe_ev else {
                    break Ok(());
                };
                match ev {
                    Event::Key(key) => {
                        if key.kind != KeyEventKind::Release {
                            needs_redraw = true;
                        }
                        if let Some(action) = app.handle_key_event(key) {
                            match action {
                                TuiAction::Quit => break Ok(()),
                                TuiAction::CycleCacheMode(mode) => {
                                    state.set_cache_mode(mode);
                                }
                                TuiAction::Replay { trace, backend, model } => {
                                    while replay_tasks.try_join_next().is_some() {}
                                    let replay_state = Arc::clone(&state);
                                    let tx = notice_tx.clone();
                                    let mut task_shutdown = shutdown_rx.clone();
                                    replay_tasks.spawn(async move {
                                        let replay_fut = replay_state
                                            .replay_trace(&trace, Some(&backend), Some(&model));
                                        tokio::select! {
                                            _ = task_shutdown.changed() => {}
                                            res = replay_fut => {
                                                let notice = match res {
                                                    Ok(done) => {
                                                        let is_error = done.status_code >= 400
                                                            || done.error_msg.is_some();
                                                        let message = if let Some(ref err_msg) = done.error_msg
                                                        {
                                                            format!(
                                                                "Replay error: {}/{} (HTTP {}: {})",
                                                                done.backend,
                                                                done.model,
                                                                done.status_code,
                                                                truncate_chars(err_msg, 60)
                                                            )
                                                        } else if done.status_code >= 400 {
                                                            format!(
                                                                "Replay HTTP {}: {}/{} ({})",
                                                                done.status_code,
                                                                done.backend,
                                                                done.model,
                                                                format_latency(done.total_ms)
                                                            )
                                                        } else {
                                                            format!(
                                                                "Replay complete: {}/{} (HTTP {}, {})",
                                                                done.backend,
                                                                done.model,
                                                                done.status_code,
                                                                format_latency(done.total_ms)
                                                            )
                                                        };
                                                        AsyncNotice { message, is_error }
                                                    }
                                                    Err(err) => AsyncNotice {
                                                        message: format!("Replay failed: {err}"),
                                                        is_error: true,
                                                    },
                                                };
                                                let _ = tx.send(notice).await;
                                            }
                                        }
                                    });
                                }
                                TuiAction::Export { trace, format } => {
                                    let bind_str = app.bind_addr().to_string();
                                    let export_dir = std::env::current_dir()
                                        .unwrap_or_else(|_| PathBuf::from("."));
                                    let tx = notice_tx.clone();
                                    tokio::task::spawn_blocking(move || {
                                        let notice = match export_trace_to_dir(
                                            &trace,
                                            &bind_str,
                                            format,
                                            &export_dir,
                                        ) {
                                            Ok(path) => {
                                                let display_name = path
                                                    .file_name()
                                                    .and_then(|n| n.to_str())
                                                    .map(str::to_owned)
                                                    .unwrap_or_else(|| path.display().to_string());
                                                AsyncNotice {
                                                    message: format!("Exported trace to {display_name}"),
                                                    is_error: false,
                                                }
                                            }
                                            Err(err) => AsyncNotice {
                                                message: format!("Export failed: {err}"),
                                                is_error: true,
                                            },
                                        };
                                        let _ = tx.try_send(notice);
                                    });
                                }
                            }
                        }
                    }
                    Event::Resize(_, _) => {
                        needs_redraw = true;
                    }
                    _ => {}
                }
            }
            trace_res = trace_rx.recv() => {
                match trace_res {
                    Ok(trace) => {
                        app.push_trace(trace);
                        needs_redraw = true;
                        for _ in 1..MAX_TRACE_BATCH {
                            match trace_rx.try_recv() {
                                Ok(more) => app.push_trace(more),
                                Err(broadcast::error::TryRecvError::Lagged(skipped)) => {
                                    sync_lagged_traces(&mut app, &state, skipped);
                                    break;
                                }
                                Err(broadcast::error::TryRecvError::Empty)
                                | Err(broadcast::error::TryRecvError::Closed) => break,
                            }
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        sync_lagged_traces(&mut app, &state, skipped);
                        needs_redraw = true;
                    }
                    Err(broadcast::error::RecvError::Closed) => break Ok(()),
                }
            }
            maybe_notice = notice_rx.recv() => {
                if let Some(notice) = maybe_notice {
                    app.set_toast(notice.message, notice.is_error);
                    needs_redraw = true;
                }
            }
            _ = tick.tick() => {
                let new_backends = state.router().health_snapshot();
                let new_cache_mode = state.cache_mode();
                let mut changed = false;
                if !backends_display_eq(&app.backends, &new_backends) {
                    app.set_backends(new_backends);
                    changed = true;
                }
                if app.cache_mode() != new_cache_mode {
                    app.set_cache_mode(new_cache_mode);
                    changed = true;
                }
                if app.expire_toast_if_elapsed() {
                    changed = true;
                }
                if changed {
                    needs_redraw = true;
                }
            }
            _ = &mut ctrl_c => {
                break Ok(());
            }
        }
    };

    let _ = shutdown_tx.send(true);
    replay_tasks.abort_all();
    while replay_tasks.join_next().await.is_some() {}

    stop_input.store(true, Ordering::Release);
    drop(input_rx);
    let _ = tokio::time::timeout(
        Duration::from_millis(250),
        tokio::task::spawn_blocking(move || {
            let _ = input_thread.join();
        }),
    )
    .await;
    drop(terminal);
    drop(guard);

    run_result
}

#[cfg(test)]
mod tests {
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;

    use super::*;
    use crate::config::{CacheConfig, Config, RouteTarget, ServerConfig};
    use crate::mock_server::{spawn_mock_server, MockServerConfig};
    use crate::proxy::spawn_proxy_server_with_state;

    const TEST_SIZES: [(u16, u16); 3] = [(80, 24), (140, 40), (50, 15)];

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl_key(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    fn sample_backends() -> Vec<BackendHealth> {
        vec![
            BackendHealth {
                name: "ollama".to_string(),
                base_url: "http://127.0.0.1:11434".to_string(),
                status: HealthStatus::Healthy,
                latency_ms: Some(12),
                last_checked_epoch_ms: Some(1_700_000_000_000),
            },
            BackendHealth {
                name: "llamacpp".to_string(),
                base_url: "http://127.0.0.1:8081".to_string(),
                status: HealthStatus::Unhealthy,
                latency_ms: None,
                last_checked_epoch_ms: Some(1_700_000_000_000),
            },
        ]
    }

    fn render_to_buffer(app: &TuiApp, width: u16, height: u16) -> Buffer {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        terminal
            .draw(|frame| app.render(frame))
            .expect("draw succeeds");
        terminal.backend().buffer().clone()
    }

    fn buffer_to_string(buf: &Buffer) -> String {
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn make_trace(
        id: &str,
        ts: &str,
        backend: &str,
        model: &str,
        cache_hit: bool,
        status_code: u16,
        request_json: String,
        assembled_text: &str,
        tool_calls: Vec<AssembledToolCall>,
    ) -> CompletedTrace {
        let has_tool_calls = !tool_calls.is_empty();
        let tool_calls_json = if has_tool_calls {
            serde_json::to_string(&tool_calls).ok()
        } else {
            None
        };
        CompletedTrace {
            id: id.to_string(),
            ts: ts.to_string(),
            backend: backend.to_string(),
            model: model.to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            stream: true,
            cache_hit,
            status_code,
            ttft_ms: if status_code < 400 {
                Some(if cache_hit { 2.5 } else { 42.0 })
            } else {
                None
            },
            total_ms: if cache_hit { 3.0 } else { 210.0 },
            itl_p50_ms: if cache_hit { None } else { Some(14.0) },
            itl_p95_ms: if cache_hit { None } else { Some(22.0) },
            prompt_tokens: 24,
            completion_tokens: if status_code < 400 { 48 } else { 0 },
            usage_estimated: false,
            tok_per_sec: if !cache_hit && status_code < 400 {
                Some(62.4)
            } else {
                None
            },
            has_tool_calls,
            request_json,
            response_json: None,
            assembled_text: assembled_text.to_string(),
            tool_calls,
            tool_calls_json,
            error_msg: if status_code >= 400 {
                Some(format!("upstream HTTP {status_code}"))
            } else {
                None
            },
            request_headers: vec![
                ("content-type".to_string(), "application/json".to_string()),
                ("authorization".to_string(), "[REDACTED]".to_string()),
            ],
            response_headers: vec![
                ("content-type".to_string(), "text/event-stream".to_string()),
                ("x-llmtap-trace-id".to_string(), id.to_string()),
                ("x-llmtap-backend".to_string(), backend.to_string()),
                ("x-llmtap-model".to_string(), model.to_string()),
                (
                    "x-llmtap-cache".to_string(),
                    if cache_hit { "HIT" } else { "MISS" }.to_string(),
                ),
            ],
            raw_sse_chunks: Vec::new(),
            raw_sse_truncated: false,
            malformed_sse_chunks: 0,
            saw_done: status_code < 400,
        }
    }

    fn build_rich_app() -> TuiApp {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        app.set_routing_catalog(
            vec![
                BackendConfig {
                    name: "ollama".to_string(),
                    base_url: "http://127.0.0.1:11434".to_string(),
                    health_path: "/api/tags".to_string(),
                    timeout_ms: 60_000,
                },
                BackendConfig {
                    name: "llamacpp".to_string(),
                    base_url: "http://127.0.0.1:8081".to_string(),
                    health_path: "/health".to_string(),
                    timeout_ms: 60_000,
                },
            ],
            vec![RouteConfig {
                alias: "auto".to_string(),
                primary: None,
                fallback: vec![RouteTarget {
                    backend: "llamacpp".to_string(),
                    model: "default".to_string(),
                }],
                max_prompt_chars: Some(600),
                short_target: Some(RouteTarget {
                    backend: "ollama".to_string(),
                    model: "qwen2.5:1.5b".to_string(),
                }),
                long_target: Some(RouteTarget {
                    backend: "ollama".to_string(),
                    model: "qwen2.5:7b".to_string(),
                }),
            }],
        );

        let err_trace = make_trace(
            "t-err",
            "2026-12-27T14:21:00Z",
            "llamacpp",
            "llama3:8b",
            false,
            503,
            json!({
                "model": "llama3:8b",
                "messages": [{"role": "user", "content": "Explain SIMD lanes"}]
            })
            .to_string(),
            "",
            Vec::new(),
        );

        let route_trace = make_trace(
            "t-route",
            "2026-12-27T14:21:41Z",
            "ollama",
            "qwen2.5:7b",
            false,
            200,
            json!({
                "model": "auto",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust debugger."},
                    {"role": "user", "content": "Summarize this stack trace in 2 lines."}
                ]
            })
            .to_string(),
            "The panic comes from an out-of-bounds slice index on line 42.",
            Vec::new(),
        );

        let tool_trace = make_trace(
            "t-tool",
            "2026-12-27T14:21:58Z",
            "ollama",
            "qwen2.5:1.5b",
            false,
            200,
            json!({
                "model": "fast",
                "messages": [{"role": "user", "content": "Check weather in Tunis 🌍 مرحبا"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Look up local forecast",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string"}
                            },
                            "required": ["city"]
                        }
                    }
                }]
            })
            .to_string(),
            "",
            vec![AssembledToolCall::from_parts(
                0,
                "call_weather_1".to_string(),
                "function".to_string(),
                "get_weather".to_string(),
                r#"{"city":"Tunis","unit":"celsius"}"#.to_string(),
            )],
        );

        let hit_trace = make_trace(
            "t-hit",
            "2026-12-27T14:22:08Z",
            "ollama",
            "qwen2.5:1.5b",
            true,
            200,
            json!({
                "model": "qwen2.5:1.5b",
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Summarize this stack trace in 2 lines."}
                ]
            })
            .to_string(),
            "Out-of-bounds slice index on line 42.",
            Vec::new(),
        );

        app.push_trace(err_trace);
        app.push_trace(route_trace);
        app.push_trace(tool_trace);
        app.push_trace(hit_trace);
        app
    }

    #[test]
    fn renders_empty_state_across_all_tabs_and_terminal_sizes() {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );

        for &(w, h) in &[(80, 24), (140, 40), (50, 15), (20, 8)] {
            for tab in DetailTab::ALL {
                app.set_active_tab(tab);
                let buf = render_to_buffer(&app, w, h);
                let text = buffer_to_string(&buf);
                if w >= 80 {
                    assert!(text.contains("llmtap v"), "missing version at {w}x{h}");
                    assert!(text.contains("127.0.0.1:8080"), "missing bind at {w}x{h}");
                    assert!(
                        text.contains("ollama (12ms)"),
                        "missing healthy pill at {w}x{h}"
                    );
                    assert!(
                        text.contains("llamacpp (down)"),
                        "missing down pill at {w}x{h}"
                    );
                    assert!(text.contains("reqs: 0"), "missing reqs counter at {w}x{h}");
                    assert!(
                        text.contains("No traces yet"),
                        "missing empty trace notice at {w}x{h}"
                    );
                }
            }
        }
    }

    #[test]
    fn renders_all_four_tabs_with_rich_traces_at_multiple_sizes() {
        let mut app = build_rich_app();

        // Tab 1: Conversation (select newest trace t-hit, then route trace t-route)
        for &(w, h) in &TEST_SIZES {
            app.set_active_tab(DetailTab::Conversation);
            let buf = render_to_buffer(&app, w, h);
            let text = buffer_to_string(&buf);
            assert!(text.contains("[1] Conv"), "missing tab bar at {w}x{h}");
            if w >= 80 {
                assert!(text.contains("USER:"), "missing USER bubble at {w}x{h}");
                assert!(
                    text.contains("ASSISTANT"),
                    "missing ASSISTANT bubble at {w}x{h}"
                );
                assert!(text.contains("HIT"), "missing HIT badge at {w}x{h}");
                assert!(text.contains("MISS"), "missing MISS badge at {w}x{h}");
                assert!(text.contains("ERR"), "missing ERR badge at {w}x{h}");
                assert!(text.contains("[TOOL]"), "missing [TOOL] badge at {w}x{h}");
            }
            if w >= 140 {
                assert!(
                    text.contains("auto->qwen2.5:7b"),
                    "missing alias->model route display at {w}x{h}:\n{text}"
                );
            }
        }

        // Select tool trace (index 1: newest is t-hit=0, t-tool=1) and check Tab 2 (Tools).
        app.handle_key_event(key(KeyCode::Char('j')));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-tool"));
        app.handle_key_event(key(KeyCode::Char('2')));
        assert_eq!(app.active_tab(), DetailTab::Tools);
        for &(w, h) in &TEST_SIZES {
            let buf = render_to_buffer(&app, w, h);
            let text = buffer_to_string(&buf);
            if w >= 80 {
                assert!(
                    text.contains("DECLARED FUNCTION SCHEMAS"),
                    "missing schemas at {w}x{h}"
                );
                assert!(text.contains("get_weather"), "missing tool name at {w}x{h}");
                assert!(
                    text.contains("EMITTED TOOL CALLS"),
                    "missing emitted section at {w}x{h}"
                );
                assert!(
                    text.contains("[VALID JSON]"),
                    "missing valid json badge at {w}x{h}"
                );
                assert!(
                    text.contains("Tunis"),
                    "missing pretty-printed arg at {w}x{h}"
                );
            }
        }

        // Tab 3: Raw JSON + headers + vertical scrolling.
        app.handle_key_event(key(KeyCode::Char('3')));
        assert_eq!(app.active_tab(), DetailTab::Raw);
        for &(w, h) in &TEST_SIZES {
            let buf = render_to_buffer(&app, w, h);
            let text = buffer_to_string(&buf);
            if w >= 80 {
                assert!(
                    text.contains("REQUEST HEADERS"),
                    "missing req headers at {w}x{h}"
                );
                assert!(
                    text.contains("RESPONSE HEADERS"),
                    "missing resp headers at {w}x{h}"
                );
                assert!(
                    text.contains("x-llmtap-trace-id"),
                    "missing trace id header at {w}x{h}"
                );
                assert!(
                    text.contains("[REDACTED]"),
                    "missing redacted auth header at {w}x{h}"
                );
            }
        }
        let before_scroll = buffer_to_string(&render_to_buffer(&app, 100, 24));
        app.handle_key_event(key(KeyCode::PageDown));
        assert_eq!(app.detail_scroll(), 10);
        let after_scroll = buffer_to_string(&render_to_buffer(&app, 100, 24));
        assert_ne!(
            before_scroll, after_scroll,
            "PageDown should scroll Raw tab vertically"
        );
        app.handle_key_event(key(KeyCode::PageUp));
        assert_eq!(app.detail_scroll(), 0);

        // Tab 4: Metrics sparklines & cache savings summary.
        app.handle_key_event(key(KeyCode::Char('4')));
        assert_eq!(app.active_tab(), DetailTab::Metrics);
        for &(w, h) in &TEST_SIZES {
            let buf = render_to_buffer(&app, w, h);
            let text = buffer_to_string(&buf);
            if w >= 80 {
                assert!(
                    text.contains("CACHE SAVINGS"),
                    "missing cache savings at {w}x{h}"
                );
                assert!(
                    text.contains("TTFT (ms)"),
                    "missing TTFT sparkline at {w}x{h}"
                );
                assert!(text.contains("tok/s"), "missing tok/s sparkline at {w}x{h}");
                assert!(
                    text.contains("qwen2.5:1.5b"),
                    "missing model sparkline card at {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn highlights_invalid_tool_call_json_in_red_across_sizes() {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        let invalid_args = r#"{"city": "Tunis", "unit":"#;
        let trace = make_trace(
            "t-bad-tool",
            "2026-12-27T14:25:00Z",
            "ollama",
            "qwen2.5:1.5b",
            false,
            200,
            json!({
                "model": "qwen2.5:1.5b",
                "messages": [{"role": "user", "content": "Call tool"}],
                "tools": [{
                    "type": "function",
                    "function": {"name": "broken_tool", "parameters": {"type": "object"}}
                }]
            })
            .to_string(),
            "",
            vec![
                AssembledToolCall::from_parts(
                    0,
                    "call_ok".to_string(),
                    "function".to_string(),
                    "good_tool".to_string(),
                    r#"{"ok":true}"#.to_string(),
                ),
                AssembledToolCall::from_parts(
                    1,
                    "call_bad".to_string(),
                    "function".to_string(),
                    "broken_tool".to_string(),
                    invalid_args.to_string(),
                ),
            ],
        );
        app.push_trace(trace);
        app.set_active_tab(DetailTab::Tools);

        for &(w, h) in &TEST_SIZES {
            let buf = render_to_buffer(&app, w, h);
            if w >= 80 {
                let mut found_red_invalid_badge = false;
                let mut found_red_invalid_arg = false;
                let mut found_green_valid_badge = false;

                for y in 0..buf.area.height {
                    let row_text: String =
                        (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect();

                    if let Some(byte_idx) = row_text.find("[INVALID JSON]") {
                        let col = row_text[..byte_idx].chars().count() as u16;
                        if buf[(col, y)].fg == Color::Red {
                            found_red_invalid_badge = true;
                        }
                    }
                    if let Some(byte_idx) = row_text.find("{\"city\": \"Tunis\"") {
                        let col = row_text[..byte_idx].chars().count() as u16;
                        if buf[(col, y)].fg == Color::Red {
                            found_red_invalid_arg = true;
                        }
                    }
                    if let Some(byte_idx) = row_text.find("[VALID JSON]") {
                        let col = row_text[..byte_idx].chars().count() as u16;
                        if buf[(col, y)].fg == Color::Green {
                            found_green_valid_badge = true;
                        }
                    }
                }

                assert!(
                    found_red_invalid_badge,
                    "expected [INVALID JSON] badge rendered in Color::Red at {w}x{h}"
                );
                assert!(
                    found_red_invalid_arg,
                    "expected malformed JSON argument line rendered in Color::Red at {w}x{h}"
                );
                assert!(
                    found_green_valid_badge,
                    "expected [VALID JSON] badge rendered in Color::Green at {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn fuzzy_filter_matches_model_backend_prompt_and_tool_names() {
        let mut app = build_rich_app();
        assert_eq!(app.filtered_count(), 4);

        let type_search = |app: &mut TuiApp, query: &str| {
            app.handle_key_event(key(KeyCode::Char('/')));
            assert_eq!(app.input_mode(), InputMode::Search);
            for ch in query.chars() {
                app.handle_key_event(key(KeyCode::Char(ch)));
            }
            app.handle_key_event(key(KeyCode::Enter));
            assert_eq!(app.input_mode(), InputMode::Normal);
        };

        // 1. Fuzzy model subsequence ("qwn7" -> "qwen2.5:7b")
        type_search(&mut app, "qwn7");
        assert_eq!(app.filtered_count(), 1);
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-route"));

        // Clear via Esc in normal mode.
        app.handle_key_event(key(KeyCode::Esc));
        assert_eq!(app.filtered_count(), 4);

        // 2. Backend filter ("llamacpp")
        type_search(&mut app, "llamacpp");
        assert_eq!(app.filtered_count(), 1);
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-err"));

        // 3. Prompt text filter ("stack trace")
        app.handle_key_event(key(KeyCode::Esc));
        type_search(&mut app, "stack trace");
        assert_eq!(app.filtered_count(), 2);

        // 4. Fuzzy tool name filter ("gtwthr" -> "get_weather")
        app.handle_key_event(key(KeyCode::Esc));
        type_search(&mut app, "gtwthr");
        assert_eq!(app.filtered_count(), 1);
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-tool"));

        // 5. Non-matching query renders empty filtered state safely at all sizes.
        app.handle_key_event(key(KeyCode::Esc));
        type_search(&mut app, "zzzxxyy_no_match");
        assert_eq!(app.filtered_count(), 0);
        assert!(app.selected_trace().is_none());
        for &(w, h) in &TEST_SIZES {
            let text = buffer_to_string(&render_to_buffer(&app, w, h));
            if w >= 80 {
                assert!(
                    text.contains("No traces matching"),
                    "missing empty search msg at {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn live_cache_mode_cycling_updates_ui_and_proxy_state() {
        let mut cfg = Config::default();
        cfg.cache.db_path = PathBuf::from(":memory:");
        cfg.cache.mode = CacheMode::Deterministic;
        let state = Arc::new(ProxyState::new(cfg).expect("in-memory proxy state"));

        let mut app = TuiApp::new("127.0.0.1:8080", state.cache_mode(), sample_backends());

        for expected in [CacheMode::All, CacheMode::Off, CacheMode::Deterministic] {
            let action = app.handle_key_event(key(KeyCode::Char('c')));
            assert!(
                matches!(action, Some(TuiAction::CycleCacheMode(m)) if m == expected),
                "expected CycleCacheMode({expected:?}), got {action:?}"
            );
            state.set_cache_mode(expected);
            assert_eq!(state.cache_mode(), expected);
            assert_eq!(app.cache_mode(), expected);

            for &(w, h) in &TEST_SIZES {
                let text = buffer_to_string(&render_to_buffer(&app, w, h));
                if w >= 80 {
                    assert!(
                        text.contains(&format!("cache: {}", expected.as_str())),
                        "header should display active cache mode '{}' at {w}x{h}",
                        expected.as_str()
                    );
                }
            }
        }
    }

    #[test]
    fn replay_picker_export_modal_and_quit_actions_work_across_sizes() {
        let mut app = build_rich_app();

        // Open Replay picker with 'r' and verify rendering across sizes.
        assert!(app.handle_key_event(key(KeyCode::Char('r'))).is_none());
        assert!(matches!(
            app.active_modal(),
            Some(ActiveModal::ReplayPicker { .. })
        ));
        for &(w, h) in &TEST_SIZES {
            let text = buffer_to_string(&render_to_buffer(&app, w, h));
            if w >= 80 {
                assert!(
                    text.contains("Replay Trace"),
                    "missing replay modal at {w}x{h}"
                );
                assert!(
                    text.contains("Same target:"),
                    "missing same target option at {w}x{h}"
                );
            }
        }

        // Navigate to an alternate target, enter custom model edit mode, append suffix, and confirm.
        app.handle_key_event(key(KeyCode::Char('j')));
        app.handle_key_event(key(KeyCode::Char('m')));
        app.handle_key_event(key(KeyCode::Char('-')));
        app.handle_key_event(key(KeyCode::Char('v')));
        app.handle_key_event(key(KeyCode::Char('2')));
        let replay_action = app.handle_key_event(key(KeyCode::Enter));
        assert!(app.active_modal().is_none());
        match replay_action {
            Some(TuiAction::Replay {
                trace,
                backend,
                model,
            }) => {
                assert_eq!(trace.id, "t-hit");
                assert!(!backend.is_empty());
                assert!(
                    model.ends_with("-v2"),
                    "expected custom model suffix, got {model}"
                );
            }
            other => panic!("expected Replay action, got {other:?}"),
        }

        // Open Export picker with 'e', render across sizes, and test curl/json/md exports to disk.
        let tmp = tempfile::tempdir().expect("tempdir");
        for (shortcut, expected_fmt, expected_ext) in [
            ('1', ExportFormat::Curl, "sh"),
            ('2', ExportFormat::Json, "json"),
            ('3', ExportFormat::Md, "md"),
        ] {
            assert!(app.handle_key_event(key(KeyCode::Char('e'))).is_none());
            assert!(matches!(
                app.active_modal(),
                Some(ActiveModal::ExportPicker { .. })
            ));
            for &(w, h) in &TEST_SIZES {
                let text = buffer_to_string(&render_to_buffer(&app, w, h));
                if w >= 80 {
                    assert!(
                        text.contains("Export Trace"),
                        "missing export modal at {w}x{h}"
                    );
                }
            }
            let action = app.handle_key_event(key(KeyCode::Char(shortcut)));
            let Some(TuiAction::Export { trace, format }) = action else {
                panic!("expected Export action for '{shortcut}'");
            };
            assert_eq!(format, expected_fmt);
            let written =
                export_trace_to_dir(&trace, app.bind_addr(), format, tmp.path()).expect("export");
            assert_eq!(
                written.extension().and_then(|e| e.to_str()),
                Some(expected_ext)
            );
            let content = std::fs::read_to_string(&written).expect("read exported file");
            match format {
                ExportFormat::Curl => {
                    assert!(content.contains("curl "));
                    assert!(content.contains("http://127.0.0.1:8080/v1/chat/completions"));
                }
                ExportFormat::Json => {
                    let parsed: Value =
                        serde_json::from_str(&content).expect("valid exported json");
                    assert_eq!(parsed["id"], "t-hit");
                }
                ExportFormat::Md => {
                    assert!(content.contains("# llmtap Trace `t-hit`"));
                    assert!(content.contains("Out-of-bounds slice index"));
                }
            }
        }

        // Quit via 'q' and Ctrl-C.
        let quit_action = app.handle_key_event(key(KeyCode::Char('q')));
        assert!(matches!(quit_action, Some(TuiAction::Quit)));
        assert!(app.should_quit());

        let mut app2 = build_rich_app();
        let ctrl_c_action = app2.handle_key_event(ctrl_key('c'));
        assert!(matches!(ctrl_c_action, Some(TuiAction::Quit)));
        assert!(app2.should_quit());
    }

    #[tokio::test]
    async fn async_replay_sqlite_preload_and_live_broadcast_integrate_cleanly() {
        let primary_mock = spawn_mock_server(MockServerConfig {
            bind: "127.0.0.1:0".to_string(),
            model: "m-primary".to_string(),
            ttft_ms: 5,
            tok_per_sec: 1000,
            fail_every: 0,
            emit_tool_call: false,
            allow_lan: false,
        })
        .await
        .expect("primary mock starts");

        let alt_mock = spawn_mock_server(MockServerConfig {
            bind: "127.0.0.1:0".to_string(),
            model: "m-alt".to_string(),
            ttft_ms: 5,
            tok_per_sec: 1000,
            fail_every: 0,
            emit_tool_call: false,
            allow_lan: false,
        })
        .await
        .expect("alt mock starts");

        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = Config {
            server: ServerConfig {
                bind: "127.0.0.1:0".to_string(),
                allow_lan: false,
            },
            cache: CacheConfig {
                mode: CacheMode::Deterministic,
                db_path: tmp.path().join("tui_replay.db"),
                ..CacheConfig::default()
            },
            backends: vec![
                BackendConfig {
                    name: "primary".to_string(),
                    base_url: primary_mock.base_url(),
                    health_path: "/health".to_string(),
                    timeout_ms: 5000,
                },
                BackendConfig {
                    name: "alt".to_string(),
                    base_url: alt_mock.base_url(),
                    health_path: "/health".to_string(),
                    timeout_ms: 5000,
                },
            ],
            routes: Vec::new(),
        };

        let (proxy, state) = spawn_proxy_server_with_state(cfg)
            .await
            .expect("proxy starts");

        // Send an initial streaming request through the proxy.
        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{}/v1/chat/completions", proxy.base_url()))
            .json(&json!({
                "model": "m-primary",
                "stream": true,
                "messages": [{"role": "user", "content": "Hello from replay test"}]
            }))
            .send()
            .await
            .expect("initial request succeeds");
        assert_eq!(resp.status(), 200);
        let _ = resp.text().await;

        // Preload from SQLite (simulating TUI startup) and subscribe to live broadcasts.
        let mut trace_rx = state.subscribe_traces();
        let stored = state
            .storage()
            .list_traces(TraceQuery {
                limit: 50,
                model: None,
                tools_only: false,
            })
            .await
            .expect("list stored traces");
        assert_eq!(stored.len(), 1);

        let mut app = TuiApp::with_bind_socket(
            proxy.addr,
            state.cache_mode(),
            state.router().health_snapshot(),
        );
        app.preload_traces(stored.into_iter().map(CompletedTrace::from).collect());
        assert_eq!(app.trace_count(), 1);
        let original = app.selected_trace().expect("preloaded trace").clone();
        assert_eq!(original.backend, "primary");
        assert_eq!(original.model, "m-primary");

        // Replay asynchronously against alternate backend/model and verify broadcast delivery.
        let replayed = state
            .replay_trace(&original, Some("alt"), Some("m-alt"))
            .await
            .expect("async replay succeeds");
        assert_ne!(replayed.id, original.id);
        assert_eq!(replayed.backend, "alt");
        assert_eq!(replayed.model, "m-alt");
        assert!(!replayed.cache_hit);
        assert_eq!(replayed.status_code, 200);

        let broadcasted = tokio::time::timeout(Duration::from_secs(2), trace_rx.recv())
            .await
            .expect("broadcast arrives promptly")
            .expect("broadcast ok");
        assert_eq!(broadcasted.id, replayed.id);

        app.push_trace(broadcasted);
        assert_eq!(app.trace_count(), 2);
        assert_eq!(
            app.selected_trace().map(|t| t.id.as_str()),
            Some(replayed.id.as_str())
        );
        assert_eq!(app.metrics().total_requests(), 2);
        assert!(app.metrics().model_metrics("m-primary").is_some());
        assert!(app.metrics().model_metrics("m-alt").is_some());

        proxy.shutdown().await.expect("proxy shutdown");
        primary_mock.shutdown().await.expect("primary shutdown");
        alt_mock.shutdown().await.expect("alt shutdown");
    }

    #[test]
    fn footer_legend_header_and_trace_list_do_not_clip_key_fields_across_sizes() {
        let app = build_rich_app();

        // Standard 80x24: footer must show [e] export and [q] quit, and [TOOL] row must show latency.
        let text_80 = buffer_to_string(&render_to_buffer(&app, 80, 24));
        assert!(
            text_80.contains("[e] export"),
            "80x24 footer must show [e] export:\n{text_80}"
        );
        assert!(
            text_80.contains("[q] quit"),
            "80x24 footer must show [q] quit:\n{text_80}"
        );
        assert!(
            text_80.contains("[TOOL] MISS 210ms"),
            "80x24 trace list must not clip latency on [TOOL] rows:\n{text_80}"
        );

        // Wide 140x40: footer shows full legend including scroll/select hints.
        let text_140 = buffer_to_string(&render_to_buffer(&app, 140, 40));
        assert!(text_140.contains("[j/k] select"));
        assert!(text_140.contains("[q] quit"));

        // Narrow 50x15: compact footer legend fits completely.
        let text_50 = buffer_to_string(&render_to_buffer(&app, 50, 15));
        assert!(
            text_50.contains("[q]uit"),
            "50x15 footer must show compact [q]uit:\n{text_50}"
        );
        assert!(
            text_50.contains("[e]xport"),
            "50x15 footer must show compact [e]xport:\n{text_50}"
        );

        // Short 80x10 (height < 12): header must still display BOTH line 1 and line 2.
        let text_short = buffer_to_string(&render_to_buffer(&app, 80, 10));
        assert!(
            text_short.contains("llmtap v"),
            "short terminal must show header line 1:\n{text_short}"
        );
        assert!(
            text_short.contains("cache: deterministic"),
            "short terminal must show header line 2:\n{text_short}"
        );
    }

    #[test]
    fn detail_scroll_clamps_on_tabs_1_to_3_and_pages_by_viewport_on_tab_4() {
        let mut app = build_rich_app();

        // Tabs 1-3: repeated PageDown must clamp cleanly so 1 'K' press scrolls up immediately.
        for tab in [DetailTab::Conversation, DetailTab::Tools, DetailTab::Raw] {
            app.set_active_tab(tab);
            let _ = render_to_buffer(&app, 80, 24);
            for _ in 0..30 {
                app.handle_key_event(key(KeyCode::PageDown));
            }
            let _ = render_to_buffer(&app, 80, 24);
            let clamped = app.detail_scroll();
            app.handle_key_event(key(KeyCode::PageDown));
            let _ = render_to_buffer(&app, 80, 24);
            assert_eq!(
                app.detail_scroll(),
                clamped,
                "Tab {tab:?} scroll should stay clamped at max_scroll"
            );
            if clamped > 0 {
                app.handle_key_event(key(KeyCode::Char('K')));
                assert_eq!(
                    app.detail_scroll(),
                    clamped - 1,
                    "single 'K' press on Tab {tab:?} should immediately move up from clamped bottom"
                );
            }
        }

        // Tab 4: add 6 distinct models so viewport fits ~2 cards at 80x24.
        let mut metrics_app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        for i in 0..6 {
            metrics_app.push_trace(make_trace(
                &format!("tm-{i}"),
                "2026-12-27T14:30:00Z",
                "ollama",
                &format!("model-{i:02}"),
                false,
                200,
                json!({"model": format!("model-{i:02}"), "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
                "ok",
                Vec::new(),
            ));
        }
        metrics_app.set_active_tab(DetailTab::Metrics);
        let _ = render_to_buffer(&metrics_app, 80, 24);
        let initial_step = metrics_app.last_detail_page_step.get();
        assert!(
            (1..=4).contains(&initial_step),
            "expected Tab 4 page step to reflect viewport card count, got {initial_step}"
        );
        metrics_app.handle_key_event(key(KeyCode::PageDown));
        assert_eq!(
            metrics_app.detail_scroll(),
            initial_step,
            "Tab 4 PageDown should advance by visible card count, not jump by 10"
        );
        for _ in 0..10 {
            metrics_app.handle_key_event(key(KeyCode::PageDown));
        }
        let max_scroll = metrics_app.detail_scroll();
        assert!(
            max_scroll < 6,
            "Tab 4 scroll must clamp to models.len() - visible_cards, got {max_scroll}"
        );
        metrics_app.handle_key_event(key(KeyCode::Char('K')));
        assert_eq!(
            metrics_app.detail_scroll(),
            max_scroll.saturating_sub(1),
            "single 'K' press on Tab 4 should immediately scroll back 1 model"
        );
    }

    #[test]
    fn replay_picker_tab_preserves_custom_model_esc_reverts_and_eviction_is_safe() {
        let mut app = build_rich_app();

        // 1. Edit model with 'm', return to list with Tab (keeping custom model), confirm with Enter.
        app.handle_key_event(key(KeyCode::Char('r')));
        app.handle_key_event(key(KeyCode::Char('m')));
        for ch in "-custom".chars() {
            app.handle_key_event(key(KeyCode::Char(ch)));
        }
        app.handle_key_event(key(KeyCode::Tab));
        match app.active_modal() {
            Some(ActiveModal::ReplayPicker {
                editing_model,
                custom_model,
                ..
            }) => {
                assert!(!editing_model);
                assert!(custom_model.ends_with("-custom"));
            }
            other => panic!("expected ReplayPicker after Tab, got {other:?}"),
        }
        match app.handle_key_event(key(KeyCode::Enter)) {
            Some(TuiAction::Replay { model, .. }) => {
                assert!(
                    model.ends_with("-custom"),
                    "Enter after Tab must honor custom model, got {model}"
                );
            }
            other => panic!("expected Replay action, got {other:?}"),
        }

        // 2. Edit model with 'm', cancel edit with Esc -> reverts to option's original model.
        app.handle_key_event(key(KeyCode::Char('r')));
        app.handle_key_event(key(KeyCode::Char('m')));
        for ch in "-discard".chars() {
            app.handle_key_event(key(KeyCode::Char(ch)));
        }
        app.handle_key_event(key(KeyCode::Esc));
        match app.handle_key_event(key(KeyCode::Enter)) {
            Some(TuiAction::Replay { model, .. }) => {
                assert_eq!(
                    model, "qwen2.5:1.5b",
                    "Esc while editing should revert custom model"
                );
            }
            other => panic!("expected Replay action, got {other:?}"),
        }

        // 3. Evict target trace (> MAX_TUI_TRACES) while modal is open -> confirm still succeeds.
        app.handle_key_event(key(KeyCode::Char('r')));
        for i in 0..(MAX_TUI_TRACES + 20) {
            app.push_trace(make_trace(
                &format!("evict-{i}"),
                "2026-12-27T14:40:00Z",
                "ollama",
                "qwen2.5:1.5b",
                false,
                200,
                json!({"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "flood"}]})
                    .to_string(),
                "ok",
                Vec::new(),
            ));
        }
        assert!(
            app.find_trace_by_id("t-hit").is_none(),
            "original trace should have been evicted from ring"
        );
        match app.handle_key_event(key(KeyCode::Enter)) {
            Some(TuiAction::Replay { trace, .. }) => {
                assert_eq!(
                    trace.id, "t-hit",
                    "modal should retain snapshotted trace even after ring eviction"
                );
            }
            other => panic!("expected Replay action despite eviction, got {other:?}"),
        }
    }

    #[test]
    fn conversation_renders_assistant_content_plus_tool_calls_and_raw_escapes_errors() {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        let mut trace = make_trace(
            "t-combo",
            "2026-12-27T14:45:00Z",
            "ollama",
            "qwen2.5:7b",
            false,
            502,
            json!({
                "model": "qwen2.5:7b",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Inspect this image"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": "Checking weather now.",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "lookup_weather",
                                "arguments": "{\"city\":\"Tunis\"}"
                            }
                        }]
                    }
                ]
            })
            .to_string(),
            "",
            Vec::new(),
        );
        trace.stream = false;
        trace.error_msg = Some("upstream \"quoted\"\nsecond line".to_string());
        app.push_trace(trace);

        app.set_active_tab(DetailTab::Conversation);
        let conv_text = buffer_to_string(&render_to_buffer(&app, 120, 35));
        assert!(conv_text.contains("Inspect this image"));
        assert!(conv_text.contains("[image_url]"));
        assert!(conv_text.contains("Checking weather now."));
        assert!(
            conv_text.contains("[tool_call: lookup_weather("),
            "assistant history with content must ALSO render tool_calls:\n{conv_text}"
        );

        app.set_active_tab(DetailTab::Raw);
        app.scroll_detail_down(40);
        let raw_text = buffer_to_string(&render_to_buffer(&app, 120, 35));
        assert!(
            raw_text.contains(r#"upstream \"quoted\"\nsecond line"#),
            "Raw tab error JSON must properly escape quotes and newlines:\n{raw_text}"
        );
    }

    #[test]
    fn push_trace_handles_scroll_reset_and_non_zero_selection_across_eviction() {
        let mut app = build_rich_app();
        app.set_active_tab(DetailTab::Raw);
        let _ = render_to_buffer(&app, 100, 24);
        app.scroll_detail_down(8);
        assert_eq!(app.detail_scroll(), 8);

        // Under an active filter that keeps the same trace selected, detail_scroll stays intact,
        // and a non-matching trace must NOT reset detail_scroll.
        app.set_search_query("qwen2.5:1.5b");
        assert_eq!(app.detail_scroll(), 8);
        app.push_trace(make_trace(
            "t-unmatched",
            "2026-12-27T14:50:00Z",
            "llamacpp",
            "other-model",
            false,
            200,
            json!({"model": "other-model", "messages": [{"role": "user", "content": "nope"}]})
                .to_string(),
            "nope",
            Vec::new(),
        ));
        assert_eq!(
            app.detail_scroll(),
            8,
            "non-matching trace should preserve current selection and detail_scroll"
        );

        // A matching trace arriving while following top (idx == 0) switches selection and resets scroll.
        app.push_trace(make_trace(
            "t-matched-top",
            "2026-12-27T14:50:01Z",
            "ollama",
            "qwen2.5:1.5b",
            false,
            200,
            json!({"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "top"}]})
                .to_string(),
            "top",
            Vec::new(),
        ));
        assert_eq!(
            app.selected_trace().map(|t| t.id.as_str()),
            Some("t-matched-top")
        );
        assert_eq!(
            app.detail_scroll(),
            0,
            "switching to new top trace must reset detail_scroll to 0"
        );

        // Hold a non-zero selection index and push > MAX_TUI_TRACES to evict it safely.
        app.set_search_query("");
        app.select_next();
        app.select_next();
        let held_id = app.selected_trace().expect("held").id.clone();
        for i in 0..(MAX_TUI_TRACES + 5) {
            app.push_trace(make_trace(
                &format!("bulk-{i}"),
                "2026-12-27T14:55:00Z",
                "ollama",
                "qwen2.5:1.5b",
                false,
                200,
                json!({"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "m"}]})
                    .to_string(),
                "ok",
                Vec::new(),
            ));
        }
        assert_eq!(app.trace_count(), MAX_TUI_TRACES);
        assert_eq!(app.seen_ids.len(), MAX_TUI_TRACES);
        let selected = app.selected_trace().expect("selection stays valid");
        assert_ne!(selected.id, held_id, "held trace should have been evicted");
        let _ = render_to_buffer(&app, 80, 24);
    }

    #[test]
    fn export_sanitizes_curl_comment_and_avoids_same_millisecond_overwrite() {
        let mut trace = make_trace(
            "t-export",
            "2026-12-27T15:00:00Z",
            "ollama",
            "evil\nrm -rf /",
            false,
            200,
            json!({"model": "evil", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
            "ok",
            Vec::new(),
        );
        trace.response_headers = vec![("x-llmtap-cache".to_string(), "BYPASS".to_string())];

        let curl = format_trace_export(&trace, "127.0.0.1:8080", ExportFormat::Curl);
        let comment_line = curl.lines().nth(1).expect("comment line");
        assert!(comment_line.starts_with("# llmtap trace "));
        assert!(
            !curl.lines().any(|l| l.trim_start().starts_with("rm -rf")),
            "newline in model name must never break out of bash comment:\n{curl}"
        );

        let md = format_trace_export(&trace, "127.0.0.1:8080", ExportFormat::Md);
        assert!(
            md.contains("| Cache | `BYPASS` |"),
            "Markdown export should preserve BYPASS cache header:\n{md}"
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        let mut paths = HashSet::new();
        for _ in 0..5 {
            let p = export_trace_to_dir(&trace, "127.0.0.1:8080", ExportFormat::Json, tmp.path())
                .expect("export succeeds");
            assert!(paths.insert(p), "each export must produce a unique file");
        }
        assert_eq!(paths.len(), 5);
    }

    #[tokio::test]
    async fn replay_trace_error_paths_record_failed_traces_and_reject_invalid_json() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. Raw HTTP 500 server.
        let err500_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind 500");
        let err500_addr = err500_listener.local_addr().expect("addr");
        let err500_task = tokio::spawn(async move {
            if let Ok((mut sock, _)) = err500_listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let body = r#"{"error":{"message":"backend exploded"}}"#;
                let resp = format!(
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        // 2. Raw SSE mid-stream TCP reset server.
        let sse_reset_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind sse");
        let sse_reset_addr = sse_reset_listener.local_addr().expect("addr");
        let sse_reset_task = tokio::spawn(async move {
            if let Ok((mut sock, _)) = sse_reset_listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let chunk = "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n",
                    chunk.len(),
                    chunk
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
                // Drop socket without terminal 0\r\n\r\n chunk to trigger mid-stream error.
            }
        });

        // 3. Raw non-streaming truncated body server (triggers body read transport error).
        let body_reset_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind body");
        let body_reset_addr = body_reset_listener.local_addr().expect("addr");
        let body_reset_task = tokio::spawn(async move {
            if let Ok((mut sock, _)) = body_reset_listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 500\r\nConnection: close\r\n\r\n{\"partial\":";
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
                // Drop prematurely before 500 bytes.
            }
        });

        // 4. Closed port for connection refused.
        let closed_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind closed");
        let closed_addr = closed_listener.local_addr().expect("addr");
        drop(closed_listener);

        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = Config {
            server: ServerConfig {
                bind: "127.0.0.1:0".to_string(),
                allow_lan: false,
            },
            cache: CacheConfig {
                mode: CacheMode::Deterministic,
                db_path: tmp.path().join("replay_errors.db"),
                ..CacheConfig::default()
            },
            backends: vec![
                BackendConfig {
                    name: "err500".to_string(),
                    base_url: format!("http://{err500_addr}"),
                    health_path: "/health".to_string(),
                    timeout_ms: 2000,
                },
                BackendConfig {
                    name: "ssereset".to_string(),
                    base_url: format!("http://{sse_reset_addr}"),
                    health_path: "/health".to_string(),
                    timeout_ms: 2000,
                },
                BackendConfig {
                    name: "bodyreset".to_string(),
                    base_url: format!("http://{body_reset_addr}"),
                    health_path: "/health".to_string(),
                    timeout_ms: 2000,
                },
                BackendConfig {
                    name: "dead".to_string(),
                    base_url: format!("http://{closed_addr}"),
                    health_path: "/health".to_string(),
                    timeout_ms: 2000,
                },
            ],
            routes: Vec::new(),
        };

        let storage = crate::Storage::open(&cfg.cache.db_path)
            .await
            .expect("open storage");
        let state = Arc::new(ProxyState::new_with_storage(cfg, storage));
        let mut trace_rx = state.subscribe_traces();

        // A. Invalid request_json -> BadRequest.
        let bad_json_trace = make_trace(
            "t-badjson",
            "2026-12-27T15:00:00Z",
            "err500",
            "m",
            false,
            200,
            "{not valid json".to_string(),
            "",
            Vec::new(),
        );
        assert!(matches!(
            state.replay_trace(&bad_json_trace, None, None).await,
            Err(LlmtapError::BadRequest(_))
        ));

        // B. Unknown backend -> BadRequest.
        let valid_non_stream = make_trace(
            "t-valid",
            "2026-12-27T15:00:00Z",
            "err500",
            "m",
            false,
            200,
            json!({"model": "m", "stream": false, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            "",
            Vec::new(),
        );
        assert!(matches!(
            state
                .replay_trace(&valid_non_stream, Some("nonexistent"), None)
                .await,
            Err(LlmtapError::BadRequest(_))
        ));

        // C. HTTP 500 -> Ok(trace) with status 500 + error_msg, recorded and broadcast.
        let t500 = state
            .replay_trace(&valid_non_stream, Some("err500"), Some("m"))
            .await
            .expect("500 returns recorded trace");
        assert_eq!(t500.status_code, 500);
        assert!(t500.error_msg.is_some());
        let b500 = trace_rx.recv().await.expect("broadcast 500");
        assert_eq!(b500.id, t500.id);

        // D. Mid-stream SSE TCP reset -> Ok(trace) with partial text + stream error_msg.
        let valid_stream = make_trace(
            "t-stream",
            "2026-12-27T15:00:00Z",
            "ssereset",
            "m",
            false,
            200,
            json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            "",
            Vec::new(),
        );
        let tsse = state
            .replay_trace(&valid_stream, Some("ssereset"), Some("m"))
            .await
            .expect("mid-stream reset returns partial trace");
        assert_eq!(tsse.assembled_text, "partial");
        assert!(
            tsse.error_msg.is_some(),
            "mid-stream TCP reset must record error_msg"
        );
        let bsse = trace_rx.recv().await.expect("broadcast sse");
        assert_eq!(bsse.id, tsse.id);

        // E. Non-streaming body TCP reset -> Err(UpstreamTransport) AND persists/broadcasts failed 502 trace.
        let body_err = state
            .replay_trace(&valid_non_stream, Some("bodyreset"), Some("m"))
            .await;
        assert!(
            matches!(body_err, Err(LlmtapError::UpstreamTransport(_))),
            "expected UpstreamTransport on truncated body, got {body_err:?}"
        );
        let bbody = trace_rx.recv().await.expect("broadcast body reset");
        assert_eq!(bbody.status_code, 502);
        assert_eq!(bbody.backend, "bodyreset");
        assert!(bbody.error_msg.is_some());

        // F. Connection refused -> Err(UpstreamTransport) AND persists/broadcasts failed 502 trace.
        let dead_err = state
            .replay_trace(&valid_non_stream, Some("dead"), Some("m"))
            .await;
        assert!(
            matches!(dead_err, Err(LlmtapError::UpstreamTransport(_))),
            "expected UpstreamTransport on closed port, got {dead_err:?}"
        );
        let bdead = trace_rx.recv().await.expect("broadcast dead");
        assert_eq!(bdead.status_code, 502);
        assert_eq!(bdead.backend, "dead");

        // All 4 failed/error replays must be persisted in SQLite.
        let stored = state
            .storage()
            .list_traces(TraceQuery {
                limit: 20,
                model: None,
                tools_only: false,
            })
            .await
            .expect("list stored");
        assert_eq!(stored.len(), 4);

        let _ = err500_task.await;
        let _ = sse_reset_task.await;
        let _ = body_reset_task.await;
    }

    #[test]
    fn format_trace_export_normalizes_wildcard_bind_addresses_for_curl() {
        let trace = make_trace(
            "wc-1",
            "2026-12-28T01:00:00Z",
            "mock",
            "mock-fast",
            false,
            200,
            json!({"model": "mock-fast", "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            "hello",
            Vec::new(),
        );

        let cases = [
            ("0.0.0.0:8080", "http://127.0.0.1:8080/v1/chat/completions"),
            ("[::]:8080", "http://[::1]:8080/v1/chat/completions"),
            (
                "127.0.0.1:8080",
                "http://127.0.0.1:8080/v1/chat/completions",
            ),
            ("[::1]:8080", "http://[::1]:8080/v1/chat/completions"),
            (
                "192.168.1.5:8080",
                "http://192.168.1.5:8080/v1/chat/completions",
            ),
        ];

        for (bind_addr, expected_url) in cases {
            let exported = format_trace_export(&trace, bind_addr, ExportFormat::Curl);
            assert!(
                exported.contains(expected_url),
                "for bind_addr={bind_addr:?}, expected {expected_url:?} in:\n{exported}"
            );
        }
    }

    #[test]
    fn adversarial_huge_payloads_malformed_tools_html_502_and_tiny_rects_stay_bounded() {
        // 1. centered_rect must NEVER exceed area bounds, even on zero-height/zero-width Rect.
        let zero_h = centered_rect(58, 8, Rect::new(0, 0, 20, 0));
        assert_eq!(
            zero_h.height, 0,
            "centered_rect must not exceed area.height"
        );
        let zero_w = centered_rect(58, 8, Rect::new(0, 0, 0, 20));
        assert_eq!(zero_w.width, 0, "centered_rect must not exceed area.width");

        // 2. pretty_json_capped must cap AFTER pretty-printing too (compact JSON expansion bomb).
        let compact_array = format!("[{}]", vec!["1"; 20_000].join(","));
        assert!(compact_array.len() < MAX_RAW_TAB_DISPLAY_BYTES);
        let capped = pretty_json_capped(&compact_array, MAX_RAW_TAB_DISPLAY_BYTES);
        assert!(
            capped.len() <= MAX_RAW_TAB_DISPLAY_BYTES + 256,
            "pretty_json_capped must bound expanded output size, got {} bytes",
            capped.len()
        );
        assert!(capped.contains("truncated"));

        // 3. Adversarial traces: >300KB multibyte prompt + >300KB streaming output + 120 tool calls,
        //    HTML 502 error trace, and empty/binary non-streaming trace.
        let huge_prompt = "مرحبا 日本語 🚀 ".repeat(18_000); // > 350 KB UTF-8
        let huge_output = "token-stream-output-🌍 ".repeat(16_000); // > 350 KB UTF-8
        let mut tool_calls = Vec::with_capacity(120);
        for i in 0..120usize {
            let args = if i % 2 == 0 {
                format!("{{\"idx\":{i},\"broken\": ")
            } else {
                format!("{{\"idx\":{i},\"payload\":\"{}\"}}", "x".repeat(512))
            };
            tool_calls.push(AssembledToolCall::from_parts(
                i,
                format!("call_{i}"),
                "function".to_string(),
                format!("tool_{}", i % 5),
                args,
            ));
        }
        let mut huge_trace = make_trace(
            "huge-1",
            "2026-12-28T01:10:00Z",
            "primary",
            "mock-huge",
            true,
            200,
            json!({
                "model": "mock-huge",
                "stream": true,
                "messages": [{"role": "user", "content": huge_prompt}],
                "tools": [{"type": "function", "function": {"name": "tool_0", "parameters": {"type": "object"}}}]
            })
            .to_string(),
            &huge_output,
            tool_calls,
        );
        huge_trace.response_json = None;

        let mut html_502 = make_trace(
            "html-502",
            "2026-12-28T01:10:01Z",
            "edge",
            "mock-err",
            false,
            502,
            json!({"model": "mock-err", "messages": []}).to_string(),
            "",
            Vec::new(),
        );
        html_502.response_json =
            Some("<html><body><h1>502 Bad Gateway</h1><p>nginx</p></body></html>".to_string());
        html_502.error_msg = Some("upstream HTTP 502".to_string());

        let mut binary_200 = make_trace(
            "bin-200",
            "2026-12-28T01:10:02Z",
            "edge",
            "mock-bin",
            false,
            200,
            compact_array,
            "",
            Vec::new(),
        );
        binary_200.response_json = None;

        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        app.push_trace(binary_200);
        app.push_trace(html_502);
        app.push_trace(huge_trace);

        // Render all 4 tabs on the huge streaming trace and verify bounded output & fast draw.
        let draw_start = Instant::now();
        for tab in DetailTab::ALL {
            app.set_active_tab(tab);
            for (w, h) in [
                (0, 0),
                (1, 1),
                (4, 4),
                (12, 6),
                (50, 15),
                (80, 24),
                (140, 40),
            ] {
                let _ = render_to_buffer(&app, w, h);
            }
            // Exercise scrolling and modals on each tab.
            app.handle_key_event(key(KeyCode::PageDown));
            app.handle_key_event(key(KeyCode::Char('J')));
            app.handle_key_event(key(KeyCode::Char('K')));
            app.handle_key_event(key(KeyCode::PageUp));
        }
        assert!(
            draw_start.elapsed() < Duration::from_secs(3),
            "rendering huge trace across all tabs and terminal sizes took too long: {:?}",
            draw_start.elapsed()
        );

        // Verify Raw tab caps streaming synthetic payload too (no 350KB+ unbounded render).
        app.set_active_tab(DetailTab::Raw);
        let _ = render_to_buffer(&app, 80, 24);
        let raw_max_scroll = app.last_detail_max_scroll.get().unwrap_or(0);
        assert!(
            raw_max_scroll < 10_000,
            "Raw tab on huge streaming trace should be capped, got max_scroll={raw_max_scroll}"
        );

        // Cycle through all traces, search filter, export modal, and replay modal cleanly.
        app.handle_key_event(key(KeyCode::Char('j')));
        app.set_active_tab(DetailTab::Raw);
        let _ = render_to_buffer(&app, 80, 24);
        app.handle_key_event(key(KeyCode::Char('j')));
        let _ = render_to_buffer(&app, 80, 24);

        app.handle_key_event(key(KeyCode::Char('/')));
        app.handle_key_event(key(KeyCode::Char('5')));
        app.handle_key_event(key(KeyCode::Char('0')));
        app.handle_key_event(key(KeyCode::Char('2')));
        let _ = render_to_buffer(&app, 80, 24);
        app.handle_key_event(key(KeyCode::Esc));

        app.handle_key_event(key(KeyCode::Char('e')));
        let _ = render_to_buffer(&app, 50, 15);
        app.handle_key_event(key(KeyCode::Esc));

        app.handle_key_event(key(KeyCode::Char('r')));
        let _ = render_to_buffer(&app, 50, 15);
        app.handle_key_event(key(KeyCode::Char('m')));
        app.handle_key_event(key(KeyCode::Char('x')));
        let _ = render_to_buffer(&app, 50, 15);
        app.handle_key_event(key(KeyCode::Esc));
        app.handle_key_event(key(KeyCode::Esc));
    }

    #[test]
    fn all_keystrokes_tabs_navigation_search_scroll_and_modals() {
        let mut app = build_rich_app();

        // 1. Tab switching via '1'..'4', Tab, and BackTab.
        app.handle_key_event(key(KeyCode::Char('4')));
        assert_eq!(app.active_tab(), DetailTab::Metrics);
        app.handle_key_event(key(KeyCode::Char('1')));
        assert_eq!(app.active_tab(), DetailTab::Conversation);
        app.handle_key_event(key(KeyCode::Tab));
        assert_eq!(app.active_tab(), DetailTab::Tools);
        app.handle_key_event(key(KeyCode::Tab));
        assert_eq!(app.active_tab(), DetailTab::Raw);
        app.handle_key_event(key(KeyCode::Tab));
        assert_eq!(app.active_tab(), DetailTab::Metrics);
        app.handle_key_event(key(KeyCode::Tab));
        assert_eq!(app.active_tab(), DetailTab::Conversation);
        app.handle_key_event(key(KeyCode::BackTab));
        assert_eq!(app.active_tab(), DetailTab::Metrics);
        app.handle_key_event(key(KeyCode::BackTab));
        assert_eq!(app.active_tab(), DetailTab::Raw);
        app.handle_key_event(key(KeyCode::Char('1')));
        assert_eq!(app.active_tab(), DetailTab::Conversation);

        // 2. Trace list navigation: j, k, Up, Down, g, G, Home, End, and boundary clamping.
        // Order newest->oldest: t-hit (0), t-tool (1), t-route (2), t-err (3).
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-hit"));
        app.handle_key_event(key(KeyCode::Char('k')));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-hit"));
        app.handle_key_event(key(KeyCode::Up));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-hit"));

        app.handle_key_event(key(KeyCode::Down));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-tool"));
        app.handle_key_event(key(KeyCode::Char('j')));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-route"));
        app.handle_key_event(key(KeyCode::Char('k')));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-tool"));
        app.handle_key_event(key(KeyCode::Up));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-hit"));

        app.handle_key_event(key(KeyCode::Char('G')));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-err"));
        app.handle_key_event(key(KeyCode::Down));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-err"));

        app.handle_key_event(key(KeyCode::Char('g')));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-hit"));
        app.handle_key_event(key(KeyCode::End));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-err"));
        app.handle_key_event(key(KeyCode::Home));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-hit"));

        // 3. Detail scroll keys: 'J', 'K', Ctrl-d, Ctrl-u on Raw tab.
        app.handle_key_event(key(KeyCode::Char('3')));
        let _ = render_to_buffer(&app, 80, 16);
        assert_eq!(app.detail_scroll(), 0);
        app.handle_key_event(key(KeyCode::Char('J')));
        assert_eq!(app.detail_scroll(), 1);
        app.handle_key_event(key(KeyCode::Char('J')));
        assert_eq!(app.detail_scroll(), 2);
        app.handle_key_event(key(KeyCode::Char('K')));
        assert_eq!(app.detail_scroll(), 1);
        app.handle_key_event(ctrl_key('d'));
        assert_eq!(app.detail_scroll(), 11);
        app.handle_key_event(ctrl_key('u'));
        assert_eq!(app.detail_scroll(), 1);

        // 4. Search mode: '/', typing, Backspace, Up/Down in Search mode, Esc in Search mode.
        app.handle_key_event(key(KeyCode::Char('/')));
        assert_eq!(app.input_mode(), InputMode::Search);
        for ch in "qwen2.5x".chars() {
            app.handle_key_event(key(KeyCode::Char(ch)));
        }
        assert_eq!(app.search_query(), "qwen2.5x");
        assert_eq!(app.filtered_count(), 0);
        app.handle_key_event(key(KeyCode::Backspace));
        assert_eq!(app.search_query(), "qwen2.5");
        assert_eq!(app.filtered_count(), 3);
        app.handle_key_event(key(KeyCode::Down));
        let second_match = app.selected_trace().map(|t| t.id.clone());
        assert_eq!(second_match.as_deref(), Some("t-tool"));
        app.handle_key_event(key(KeyCode::Up));
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-hit"));
        app.handle_key_event(key(KeyCode::Esc));
        assert_eq!(app.input_mode(), InputMode::Normal);
        assert!(app.search_query().is_empty());
        assert_eq!(app.filtered_count(), 4);

        // 5. Replay modal: Up/'k' navigation, Backspace clearing custom model -> fallback, Esc cancel.
        app.handle_key_event(key(KeyCode::Char('r')));
        app.handle_key_event(key(KeyCode::Down));
        app.handle_key_event(key(KeyCode::Up));
        app.handle_key_event(key(KeyCode::Char('j')));
        app.handle_key_event(key(KeyCode::Char('k')));
        match app.active_modal() {
            Some(ActiveModal::ReplayPicker { selected, .. }) => assert_eq!(*selected, 0),
            other => panic!("expected ReplayPicker at index 0, got {other:?}"),
        }
        // Cancel via Esc without emitting action.
        assert!(app.handle_key_event(key(KeyCode::Esc)).is_none());
        assert!(app.active_modal().is_none());

        // Enter edit mode, Backspace all chars to empty, verify Enter falls back to option model.
        app.handle_key_event(key(KeyCode::Char('r')));
        app.handle_key_event(key(KeyCode::Char('m')));
        for _ in 0..32 {
            app.handle_key_event(key(KeyCode::Backspace));
        }
        match app.active_modal() {
            Some(ActiveModal::ReplayPicker {
                editing_model,
                custom_model,
                ..
            }) => {
                assert!(*editing_model);
                assert!(custom_model.is_empty());
            }
            other => panic!("expected ReplayPicker editing empty model, got {other:?}"),
        }
        match app.handle_key_event(key(KeyCode::Enter)) {
            Some(TuiAction::Replay { model, .. }) => {
                assert_eq!(model, "qwen2.5:1.5b");
            }
            other => panic!("expected fallback Replay action, got {other:?}"),
        }

        // 6. Export modal: j/k/Up/Down/Enter/Esc.
        app.handle_key_event(key(KeyCode::Char('e')));
        assert!(app.handle_key_event(key(KeyCode::Esc)).is_none());
        assert!(app.active_modal().is_none());

        app.handle_key_event(key(KeyCode::Char('e')));
        app.handle_key_event(key(KeyCode::Char('j')));
        app.handle_key_event(key(KeyCode::Down));
        app.handle_key_event(key(KeyCode::Up));
        app.handle_key_event(key(KeyCode::Char('k')));
        app.handle_key_event(key(KeyCode::Down)); // index 1 -> Json
        match app.handle_key_event(key(KeyCode::Enter)) {
            Some(TuiAction::Export { format, .. }) => assert_eq!(format, ExportFormat::Json),
            other => panic!("expected ExportFormat::Json, got {other:?}"),
        }
    }

    #[test]
    fn renders_rich_traces_and_modals_across_extreme_terminal_sizes() {
        let mut app = build_rich_app();
        let extreme_sizes = [(1, 1), (10, 5), (20, 8), (40, 12), (240, 80), (300, 100)];

        for tab in DetailTab::ALL {
            app.set_active_tab(tab);
            for &(w, h) in &extreme_sizes {
                let buf = render_to_buffer(&app, w, h);
                let text = buffer_to_string(&buf);
                if tab == DetailTab::Metrics && w >= 40 && h >= 12 {
                    assert!(
                        text.contains("GLOBAL TELEMETRY"),
                        "Metrics tab GLOBAL TELEMETRY must not clip at {w}x{h}:\n{text}"
                    );
                }
            }
        }

        // Modals across all extreme sizes including tiny fallback at (10, 5).
        app.set_active_tab(DetailTab::Conversation);
        app.handle_key_event(key(KeyCode::Char('r')));
        for &(w, h) in &extreme_sizes {
            let text = buffer_to_string(&render_to_buffer(&app, w, h));
            if w == 10 && h == 5 {
                assert!(
                    text.contains("[Replay"),
                    "tiny modal fallback should be visible at 10x5:\n{text}"
                );
            } else if w >= 40 {
                assert!(
                    text.contains("Replay Trace"),
                    "Replay modal should render at {w}x{h}:\n{text}"
                );
            }
        }
        app.handle_key_event(key(KeyCode::Esc));

        app.handle_key_event(key(KeyCode::Char('e')));
        for &(w, h) in &extreme_sizes {
            let text = buffer_to_string(&render_to_buffer(&app, w, h));
            if w == 10 && h == 5 {
                assert!(
                    text.contains("[Export"),
                    "tiny export fallback should be visible at 10x5:\n{text}"
                );
            } else if w >= 40 {
                assert!(
                    text.contains("Export Trace"),
                    "Export modal should render at {w}x{h}:\n{text}"
                );
            }
        }
        app.handle_key_event(key(KeyCode::Esc));
    }

    #[test]
    fn empty_db_keystrokes_and_stale_scroll_reset_behave_safely() {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );

        for code in [
            KeyCode::Char('j'),
            KeyCode::Char('k'),
            KeyCode::Up,
            KeyCode::Down,
            KeyCode::PageDown,
            KeyCode::Char('J'),
        ] {
            assert!(app.handle_key_event(key(code)).is_none());
            assert_eq!(app.detail_scroll(), 0);
            assert!(app.selected_trace().is_none());
        }

        // 'r' and 'e' on empty app show error toast without opening modal.
        app.handle_key_event(key(KeyCode::Char('r')));
        assert!(app.active_modal().is_none());
        let r_toast = app.toast().expect("replay empty toast");
        assert!(r_toast.is_error);
        assert_eq!(r_toast.message, "No trace selected to replay");

        app.handle_key_event(key(KeyCode::Char('e')));
        assert!(app.active_modal().is_none());
        let e_toast = app.toast().expect("export empty toast");
        assert!(e_toast.is_error);
        assert_eq!(e_toast.message, "No trace selected to export");

        // '/' and 'c' on empty app.
        assert!(matches!(
            app.handle_key_event(key(KeyCode::Char('c'))),
            Some(TuiAction::CycleCacheMode(CacheMode::All))
        ));
        app.handle_key_event(key(KeyCode::Char('/')));
        assert_eq!(app.input_mode(), InputMode::Search);
        app.handle_key_event(key(KeyCode::Esc));
        assert_eq!(app.input_mode(), InputMode::Normal);

        for tab in DetailTab::ALL {
            app.set_active_tab(tab);
            let _ = render_to_buffer(&app, 40, 12);
        }

        // Defect 8: stale detail_scroll resets when search yields 0 matches on Tabs 1-3.
        let mut rich = build_rich_app();
        rich.set_active_tab(DetailTab::Raw);
        let _ = render_to_buffer(&rich, 80, 20);
        rich.scroll_detail_down(5);
        assert_eq!(rich.detail_scroll(), 5);
        rich.set_search_query("no_such_trace_xyz");
        assert_eq!(rich.filtered_count(), 0);
        assert_eq!(rich.detail_scroll(), 0);
    }

    #[test]
    fn long_unbroken_cjk_emoji_ascii_wrapping_reaches_final_line() {
        // Defect 3 unit check: "日本語日本語" at width=3 wraps to 6 rows, width=1 never loops.
        let cjk_lines = vec![Line::from("日本語日本語")];
        assert_eq!(wrapped_line_count(&cjk_lines, 3), 6);
        assert_eq!(wrapped_line_count(&cjk_lines, 1), 1);

        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        let unbroken_prompt = format!("{}{}", "日本語".repeat(80), "x".repeat(200));
        let unbroken_output = format!("{}\nEND_MARKER_VISIBLE", "🚀".repeat(120));
        let trace = make_trace(
            "t-wrap",
            "2026-12-28T01:20:00Z",
            "ollama",
            "qwen2.5:7b",
            false,
            200,
            json!({
                "model": "qwen2.5:7b",
                "messages": [{"role": "user", "content": unbroken_prompt}]
            })
            .to_string(),
            &unbroken_output,
            Vec::new(),
        );
        app.push_trace(trace);
        app.set_active_tab(DetailTab::Conversation);

        for &(w, h) in &[(40, 12), (80, 24)] {
            app.reset_detail_scroll();
            let _ = render_to_buffer(&app, w, h);
            for _ in 0..40 {
                app.handle_key_event(key(KeyCode::PageDown));
            }
            let text = buffer_to_string(&render_to_buffer(&app, w, h));
            assert!(
                text.contains("END_MARKER_VISIBLE"),
                "scrolling to bottom on unbroken CJK/emoji trace must reach END_MARKER_VISIBLE at {w}x{h}:\n{text}"
            );
        }
    }

    #[test]
    fn highlights_empty_args_flagged_invalid_and_tab1_red_indicator() {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        let empty_tc = AssembledToolCall::from_parts(
            0,
            "call_empty".to_string(),
            "function".to_string(),
            "empty_tool".to_string(),
            String::new(),
        );
        let mut flagged_tc = AssembledToolCall::from_parts(
            1,
            "call_flagged".to_string(),
            "function".to_string(),
            "flagged_tool".to_string(),
            r#"{"ok":true}"#.to_string(),
        );
        flagged_tc.arguments_valid_json = false;

        let trace = make_trace(
            "t-invalid-variants",
            "2026-12-28T01:25:00Z",
            "ollama",
            "qwen2.5:1.5b",
            false,
            200,
            json!({"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            "",
            vec![empty_tc, flagged_tc],
        );
        app.push_trace(trace);

        // Tab 1: Conversation renders [INVALID JSON] in Color::Red.
        app.set_active_tab(DetailTab::Conversation);
        let buf1 = render_to_buffer(&app, 100, 24);
        let mut found_tab1_red = false;
        for y in 0..buf1.area.height {
            let row_text: String = (0..buf1.area.width)
                .map(|x| buf1[(x, y)].symbol())
                .collect();
            if let Some(byte_idx) = row_text.find("[INVALID JSON]") {
                let col = row_text[..byte_idx].chars().count() as u16;
                if buf1[(col, y)].fg == Color::Red {
                    found_tab1_red = true;
                }
            }
        }
        assert!(
            found_tab1_red,
            "Tab 1 Conversation must highlight [INVALID JSON] in Color::Red"
        );

        // Tab 2: Tools renders "(empty arguments)" and flagged invalid JSON message in Color::Red.
        app.set_active_tab(DetailTab::Tools);
        let buf2 = render_to_buffer(&app, 100, 30);
        let mut found_empty_red = false;
        let mut found_flagged_red = false;
        for y in 0..buf2.area.height {
            let row_text: String = (0..buf2.area.width)
                .map(|x| buf2[(x, y)].symbol())
                .collect();
            if let Some(byte_idx) = row_text.find("(empty arguments)") {
                let col = row_text[..byte_idx].chars().count() as u16;
                if buf2[(col, y)].fg == Color::Red {
                    found_empty_red = true;
                }
            }
            if let Some(byte_idx) = row_text.find("flagged invalid JSON") {
                let col = row_text[..byte_idx].chars().count() as u16;
                if buf2[(col, y)].fg == Color::Red {
                    found_flagged_red = true;
                }
            }
        }
        assert!(
            found_empty_red,
            "expected '(empty arguments)' in Color::Red"
        );
        assert!(
            found_flagged_red,
            "expected 'flagged invalid JSON' in Color::Red"
        );
    }

    #[test]
    fn sparkline_renders_newest_trailing_samples_instead_of_freezing() {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        // Push 45 traces: first 25 have tiny TTFT (10ms), last 20 ramp up so newest is 950ms.
        for i in 0..45usize {
            let mut tr = make_trace(
                &format!("sp-{i}"),
                "2026-12-28T01:30:00Z",
                "ollama",
                "spark-model",
                false,
                200,
                json!({"model": "spark-model", "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
                "ok",
                Vec::new(),
            );
            tr.ttft_ms = Some(if i < 25 {
                10.0
            } else {
                50.0 + ((i - 25) as f64) * 45.0
            });
            app.push_trace(tr);
        }

        app.set_active_tab(DetailTab::Metrics);
        let buf = render_to_buffer(&app, 80, 24);
        // Locate the "TTFT (ms)" panel header row; the sparkline bars sit on the next 2 rows.
        let mut spark_row = None;
        let mut spark_x_start = 0u16;
        for y in 0..buf.area.height {
            let row: String = (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect();
            if let Some(byte_idx) = row.find("TTFT (ms)") {
                spark_x_start = row[..byte_idx].chars().count() as u16;
                spark_row = Some(y + 1);
                break;
            }
        }
        let sy = spark_row.expect("TTFT sparkline panel visible");
        // Collect bar symbols in the TTFT sparkline inner area (up to the next border).
        let mut bars = Vec::new();
        for x in spark_x_start..buf.area.width {
            let sym = buf[(x, sy)].symbol();
            if sym == "│" || sym == "┐" || sym == "┤" {
                break;
            }
            if matches!(sym, "▁" | "▂" | "▃" | "▄" | "▅" | "▆" | "▇" | "█" | " ") {
                bars.push(sym.to_string());
            }
        }
        assert!(
            bars.len() >= 10,
            "expected at least 10 sparkline columns, got {bars:?}"
        );
        assert_eq!(
            bars.last().map(String::as_str),
            Some("█"),
            "rightmost sparkline bar must reflect the newest 950ms sample, got {bars:?}"
        );
    }

    #[test]
    fn list_state_scroll_up_unpins_from_bottom_and_metrics_tab_preserves_scroll() {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        for i in 0..30usize {
            app.push_trace(make_trace(
                &format!("l-{i:02}"),
                "2026-12-28T01:35:00Z",
                "ollama",
                &format!("m-{i:02}"),
                false,
                200,
                json!({"model": format!("m-{i:02}"), "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
                "ok",
                Vec::new(),
            ));
        }

        // Jump to bottom ('G'), render, then press 'k' -> offset stays at bottom viewport,
        // so the highlighted "> " row moves UP one row instead of staying pinned at the bottom.
        app.handle_key_event(key(KeyCode::Char('G')));
        let buf_bottom = render_to_buffer(&app, 80, 24);
        let offset_at_bottom = app.trace_list_offset.get();
        assert!(offset_at_bottom > 0);
        let find_cursor_row = |buf: &Buffer| -> Option<u16> {
            (0..buf.area.height).find(|&y| {
                let row: String = (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect();
                row.contains("│> ")
            })
        };
        let y_bottom = find_cursor_row(&buf_bottom).expect("cursor row at bottom");

        app.handle_key_event(key(KeyCode::Char('k')));
        let buf_up = render_to_buffer(&app, 80, 24);
        let y_up = find_cursor_row(&buf_up).expect("cursor row after k");
        assert_eq!(
            app.trace_list_offset.get(),
            offset_at_bottom,
            "scrolling up from bottom must not reset ListState offset"
        );
        assert_eq!(
            y_up,
            y_bottom - 1,
            "highlight cursor must move up one row instead of pinning at bottom"
        );

        // Defect 7: Metrics tab detail_scroll is preserved across push_trace / select_next / select_prev.
        app.set_active_tab(DetailTab::Metrics);
        let _ = render_to_buffer(&app, 80, 24);
        app.scroll_detail_down(2);
        let saved_scroll = app.detail_scroll();
        assert!(saved_scroll > 0);
        app.select_next();
        assert_eq!(app.detail_scroll(), saved_scroll);
        app.select_prev();
        assert_eq!(app.detail_scroll(), saved_scroll);
        app.push_trace(make_trace(
            "l-new",
            "2026-12-28T01:36:00Z",
            "ollama",
            "m-new",
            false,
            200,
            json!({"model": "m-new", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
            "ok",
            Vec::new(),
        ));
        assert_eq!(app.detail_scroll(), saved_scroll);
    }

    #[test]
    fn toast_visible_on_short_terminals_and_cjk_route_does_not_clip_badges() {
        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        // Empty app toast at 40x12 and 80x10.
        app.handle_key_event(key(KeyCode::Char('r')));
        for &(w, h) in &[(40, 12), (80, 10)] {
            let text = buffer_to_string(&render_to_buffer(&app, w, h));
            assert!(
                text.contains("No trace selected"),
                "toast must be visible on short terminal {w}x{h}:\n{text}"
            );
        }

        // CJK/emoji route name with [TOOL] at 40x12 and 50x15 must not clip MISS/HIT badge.
        let cjk_trace = make_trace(
            "t-cjk",
            "2026-12-28T01:40:00Z",
            "ollama",
            "日本語モデル🚀長い名前",
            false,
            200,
            json!({
                "model": "日本語ルート",
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string(),
            "ok",
            vec![AssembledToolCall::from_parts(
                0,
                "c1".to_string(),
                "function".to_string(),
                "fn".to_string(),
                "{}".to_string(),
            )],
        );
        app.push_trace(cjk_trace);
        for &(w, h) in &[(40, 12), (50, 15)] {
            let text = buffer_to_string(&render_to_buffer(&app, w, h));
            assert!(
                text.contains("MISS"),
                "narrow {w}x{h} trace list must preserve MISS badge despite wide CJK route:\n{text}"
            );
        }
    }

    #[test]
    fn preload_merge_handles_over_200_traces_and_caps_huge_message_count() {
        // Defect 8: > 200 in-memory traces merged with 200 SQLite traces must keep newest at index 0.
        let mut recent: Vec<Arc<CompletedTrace>> = Vec::with_capacity(256);
        for i in 1..=256usize {
            recent.push(Arc::new(make_trace(
                &format!("t-{i:03}"),
                "2026-12-28T01:45:00Z",
                "ollama",
                "qwen2.5:1.5b",
                false,
                200,
                json!({"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
                "ok",
                Vec::new(),
            )));
        }
        // SQLite PRELOAD_TRACE_LIMIT = 200 newest: t-256 down to t-057.
        let preloaded: Vec<CompletedTrace> =
            recent[56..].iter().rev().map(|t| (**t).clone()).collect();
        let merged = merge_preloaded_and_recent(preloaded, recent);
        assert_eq!(merged.len(), 256);
        assert_eq!(merged.first().map(|t| t.id.as_str()), Some("t-256"));
        assert_eq!(merged.last().map(|t| t.id.as_str()), Some("t-001"));

        let mut app = TuiApp::new(
            "127.0.0.1:8080",
            CacheMode::Deterministic,
            sample_backends(),
        );
        app.preload_traces(merged);
        assert_eq!(app.selected_trace().map(|t| t.id.as_str()), Some("t-256"));

        // U-3 & M-1: push_trace strips raw_sse_chunks and caps > MAX_RENDERED_LINES messages.
        let msgs: Vec<Value> = (0..6000)
            .map(|i| json!({"role": "user", "content": format!("msg-{i}")}))
            .collect();
        let mut many_msg_trace = make_trace(
            "t-many-msgs",
            "2026-12-28T01:46:00Z",
            "ollama",
            "qwen2.5:1.5b",
            false,
            200,
            json!({"model": "qwen2.5:1.5b", "messages": msgs}).to_string(),
            "ok",
            Vec::new(),
        );
        many_msg_trace.raw_sse_chunks = vec![bytes::Bytes::from_static(b"data: chunk\n\n")];
        app.push_trace(many_msg_trace);
        assert!(
            app.selected_trace()
                .expect("selected")
                .raw_sse_chunks
                .is_empty(),
            "M-1: TuiApp::push_trace must strip raw_sse_chunks"
        );
        app.set_active_tab(DetailTab::Conversation);
        let _ = render_to_buffer(&app, 80, 24);
        let cached = app.cached_detail.borrow();
        let line_count = cached.as_ref().map(|c| c.lines.len()).unwrap_or(0);
        assert!(
            line_count <= MAX_RENDERED_LINES,
            "U-3: rendered lines must be capped at {MAX_RENDERED_LINES}, got {line_count}"
        );
    }

    #[test]
    fn curl_export_sanitizes_malicious_or_non_v1_endpoints() {
        let mut trace = make_trace(
            "c05-1",
            "2026-12-28T01:50:00Z",
            "ollama",
            "qwen2.5:1.5b",
            false,
            200,
            json!({"model": "qwen2.5:1.5b", "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            "ok",
            Vec::new(),
        );

        for bad in [
            "/../../admin",
            "/v1/chat/completions?override=1",
            "/v1/chat/completions#frag",
            "/v1/%2e%2e/secret",
            "//evil.com/v1/chat/completions",
            "/v1/chat\\completions",
            "/custom/path",
        ] {
            trace.endpoint = bad.to_string();
            let curl = format_trace_export(&trace, "127.0.0.1:8080", ExportFormat::Curl);
            assert!(
                curl.contains("'http://127.0.0.1:8080/v1/chat/completions'"),
                "unsafe endpoint {bad:?} must fall back to /v1/chat/completions:\n{curl}"
            );
        }

        for good in ["/v1/completions", "/v1/embeddings"] {
            trace.endpoint = good.to_string();
            let curl = format_trace_export(&trace, "127.0.0.1:8080", ExportFormat::Curl);
            assert!(
                curl.contains(&format!("'http://127.0.0.1:8080{good}'")),
                "valid endpoint {good:?} should be preserved:\n{curl}"
            );
        }
    }
}

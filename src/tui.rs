use std::collections::{HashSet, VecDeque};
use std::io::Write;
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
use tokio::sync::{broadcast, mpsc};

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

static TUI_TERMINAL_ACTIVE: AtomicBool = AtomicBool::new(false);
static PANIC_HOOK_INSTALLED: Once = Once::new();

/// Restores raw mode, alternate screen, and cursor visibility if the TUI terminal is active.
///
/// Safe to invoke repeatedly from normal shutdown, error paths, or the panic hook.
pub fn restore_terminal() {
    if TUI_TERMINAL_ACTIVE.swap(false, Ordering::SeqCst) {
        let _ = crossterm::terminal::disable_raw_mode();
        let mut stdout = std::io::stdout();
        let _ = crossterm::execute!(stdout, LeaveAlternateScreen, crossterm::cursor::Show);
        let _ = stdout.flush();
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

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        TUI_TERMINAL_ACTIVE.store(true, Ordering::SeqCst);
        if let Err(err) = crossterm::terminal::enable_raw_mode() {
            restore_terminal();
            return Err(LlmtapError::Io(std::io::Error::new(
                err.kind(),
                format!(
                    "failed to initialize TUI terminal (pass --headless for non-interactive mode): {err}"
                ),
            )));
        }
        let mut stdout = std::io::stdout();
        if let Err(err) = crossterm::execute!(stdout, EnterAlternateScreen, crossterm::cursor::Hide)
        {
            restore_terminal();
            return Err(LlmtapError::Io(err));
        }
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
    available_backends: Vec<BackendConfig>,
    available_routes: Vec<RouteConfig>,
    traces: VecDeque<TraceEntry>,
    seen_ids: HashSet<String>,
    metrics: MetricsTracker,
    active_tab: DetailTab,
    input_mode: InputMode,
    modal: Option<ActiveModal>,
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
            available_backends: Vec::new(),
            available_routes: Vec::new(),
            traces: VecDeque::with_capacity(MAX_TUI_TRACES),
            seen_ids: HashSet::new(),
            metrics: MetricsTracker::new(),
            active_tab: DetailTab::Conversation,
            input_mode: InputMode::Normal,
            modal: None,
            search_query: String::new(),
            selected_filtered_idx: 0,
            selected_trace_id: None,
            detail_scroll: 0,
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
                    KeyCode::Esc => None,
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
                    KeyCode::Enter => {
                        self.confirm_replay_selection(&trace_id, &options, selected, None)
                    }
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
                KeyCode::Esc => None,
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
        let opt = options.get(selected)?;
        let trace = self.find_trace_by_id(trace_id).cloned()?;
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
        let trace = self.find_trace_by_id(trace_id).cloned()?;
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
        self.modal = Some(ActiveModal::ReplayPicker {
            trace_id: trace.id,
            options,
            selected: 0,
            editing_model: false,
            custom_model: initial_model,
        });
    }

    fn open_export_picker(&mut self) {
        let Some(trace) = self.selected_trace() else {
            self.set_toast("No trace selected to export", true);
            return;
        };
        self.modal = Some(ActiveModal::ExportPicker {
            trace_id: trace.id.clone(),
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
                self.scroll_detail_down(10);
                None
            }
            KeyCode::PageUp => {
                self.scroll_detail_up(10);
                None
            }
            KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.scroll_detail_down(10);
                None
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.scroll_detail_up(10);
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
        if area.width < 12 || area.height < 6 {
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
                let desired_height = (options.len() as u16 + 6).clamp(7, 18);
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
                let mut list_state = ListState::default();
                if !options.is_empty() {
                    list_state.select(Some((*selected).min(options.len() - 1)));
                }
                frame.render_stateful_widget(list, rows[0], &mut list_state);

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
            lines.push(Line::raw(""));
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
                        format!("  #{} {}", tc.index, tc.function.name),
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    ),
                    header_badge,
                ]));
                if !tc.id.is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("    id: {}", tc.id),
                        Style::default().fg(Color::DarkGray),
                    )));
                }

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

fn centered_rect(percent_x: u16, height: u16, area: Rect) -> Rect {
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

/// Formats a captured trace as a reproducible `curl` command, structured JSON, or Markdown report.
pub fn format_trace_export(
    trace: &CompletedTrace,
    bind_addr: &str,
    format: ExportFormat,
) -> String {
    match format {
        ExportFormat::Curl => {
            let endpoint = if trace.endpoint.starts_with('/') {
                trace.endpoint.as_str()
            } else {
                "/v1/chat/completions"
            };
            let url = format!("http://{bind_addr}{endpoint}");
            let stream_flag = if trace.stream { " -N" } else { "" };
            let quoted_url = shell_single_quote(&url);
            let quoted_body = shell_single_quote(&trace.request_json);
            format!(
                "#!/usr/bin/env bash\n# llmtap trace {} ({} / {})\ncurl -sS{stream_flag} -X POST {quoted_url} \\\n  -H 'Content-Type: application/json' \\\n  -d {quoted_body}\n",
                trace.id, trace.backend, trace.model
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
            md.push_str(&format!(
                "| Cache | `{}` |\n",
                if trace.cache_hit { "HIT" } else { "MISS" }
            ));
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
                for tc in &tool_calls {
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
    let filename = format!("llmtap-trace-{safe_id}-{stamp}.{ext}");
    let path = dir.join(filename);
    let content = format_trace_export(trace, bind_addr, format);
    std::fs::write(&path, content)?;
    Ok(path)
}

struct AsyncNotice {
    message: String,
    is_error: bool,
}

/// Launches the live `ratatui` inspector attached to `state`, preloading recent traces from
/// SQLite, subscribing to live trace broadcasts, and polling keyboard input on a dedicated OS
/// thread so Tokio worker threads never block.
pub async fn run_tui(state: Arc<ProxyState>, bind_addr: SocketAddr) -> Result<()> {
    install_terminal_panic_hook();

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
    app.preload_traces(
        preloaded_stored
            .into_iter()
            .map(CompletedTrace::from)
            .collect(),
    );
    for recent in state.recent_traces() {
        app.push_trace(recent);
    }

    let guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(std::io::stdout());
    let mut terminal = Terminal::new(backend).map_err(LlmtapError::Io)?;
    terminal.clear().map_err(LlmtapError::Io)?;

    // Dedicated OS thread polls crossterm events so Tokio worker threads never block.
    let (input_tx, mut input_rx) = mpsc::unbounded_channel::<Event>();
    let stop_input = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop_input);
    let input_thread = std::thread::Builder::new()
        .name("llmtap-tui-input".to_string())
        .spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match crossterm::event::poll(Duration::from_millis(50)) {
                    Ok(true) => match crossterm::event::read() {
                        Ok(ev) => {
                            if input_tx.send(ev).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    },
                    Ok(false) => {}
                    Err(_) => break,
                }
            }
        })
        .map_err(LlmtapError::Io)?;

    let (notice_tx, mut notice_rx) = mpsc::unbounded_channel::<AsyncNotice>();
    let mut tick = tokio::time::interval(Duration::from_millis(200));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);

    let run_result: Result<()> = loop {
        if let Err(err) = terminal.draw(|frame| app.render(frame)) {
            break Err(LlmtapError::Io(err));
        }

        if app.should_quit() {
            break Ok(());
        }

        tokio::select! {
            maybe_ev = input_rx.recv() => {
                let Some(ev) = maybe_ev else {
                    break Ok(());
                };
                if let Event::Key(key) = ev {
                    if let Some(action) = app.handle_key_event(key) {
                        match action {
                            TuiAction::Quit => break Ok(()),
                            TuiAction::CycleCacheMode(mode) => {
                                state.set_cache_mode(mode);
                            }
                            TuiAction::Replay { trace, backend, model } => {
                                let replay_state = Arc::clone(&state);
                                let tx = notice_tx.clone();
                                tokio::spawn(async move {
                                    let notice = match replay_state
                                        .replay_trace(&trace, Some(&backend), Some(&model))
                                        .await
                                    {
                                        Ok(done) => AsyncNotice {
                                            message: format!(
                                                "Replay complete: {}/{} (HTTP {}, {})",
                                                done.backend,
                                                done.model,
                                                done.status_code,
                                                format_latency(done.total_ms)
                                            ),
                                            is_error: done.status_code >= 400
                                                || done.error_msg.is_some(),
                                        },
                                        Err(err) => AsyncNotice {
                                            message: format!("Replay failed: {err}"),
                                            is_error: true,
                                        },
                                    };
                                    let _ = tx.send(notice);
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
                                    let _ = tx.send(notice);
                                });
                            }
                        }
                    }
                }
            }
            trace_res = trace_rx.recv() => {
                match trace_res {
                    Ok(trace) => app.push_trace(trace),
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        for recent in state.recent_traces() {
                            app.push_trace(recent);
                        }
                        app.set_toast(
                            format!("Trace stream lagged ({skipped} skipped); synced recent"),
                            false,
                        );
                    }
                    Err(broadcast::error::RecvError::Closed) => break Ok(()),
                }
            }
            maybe_notice = notice_rx.recv() => {
                if let Some(notice) = maybe_notice {
                    app.set_toast(notice.message, notice.is_error);
                }
            }
            _ = tick.tick() => {
                app.set_backends(state.router().health_snapshot());
                app.set_cache_mode(state.cache_mode());
                app.expire_toast();
            }
            _ = &mut ctrl_c => {
                break Ok(());
            }
        }
    };

    stop_input.store(true, Ordering::Relaxed);
    drop(input_rx);
    drop(terminal);
    drop(guard);
    let _ = input_thread.join();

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
}

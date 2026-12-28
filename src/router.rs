use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::config::{BackendConfig, RouteConfig, RouteTarget};
use crate::error::{LlmtapError, Result};

/// Default interval between background backend health probes.
pub const DEFAULT_HEALTH_INTERVAL: Duration = Duration::from_secs(10);

/// Live health state of a configured backend server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HealthStatus {
    Unknown,
    Healthy,
    Unhealthy,
}

impl HealthStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Healthy => "healthy",
            Self::Unhealthy => "unhealthy",
        }
    }
}

/// Snapshot of a single backend's health probe status and latency.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendHealth {
    pub name: String,
    pub base_url: String,
    pub status: HealthStatus,
    pub latency_ms: Option<u64>,
    pub last_checked_epoch_ms: Option<u64>,
}

impl BackendHealth {
    pub fn is_healthy(&self) -> bool {
        self.status == HealthStatus::Healthy
    }
}

/// Concrete upstream target resolved by [`SmartRouter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCandidate {
    pub backend: BackendConfig,
    pub model: String,
    pub route_alias: Option<String>,
}

/// Joins a backend base URL and path with exactly one separating slash.
pub fn join_url(base_url: &str, path: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let suffix = path.trim_start_matches('/');
    format!("{base}/{suffix}")
}

/// Computes the prompt character length across `messages`, `prompt`, or `input` fields.
pub fn compute_prompt_chars(payload: &Value) -> usize {
    if let Some(messages) = payload.get("messages").and_then(Value::as_array) {
        return messages.iter().map(message_value_chars).sum();
    }
    if let Some(prompt) = payload.get("prompt") {
        return match prompt {
            Value::String(s) => s.chars().count(),
            Value::Array(items) => items
                .iter()
                .filter_map(Value::as_str)
                .map(|s| s.chars().count())
                .sum(),
            _ => 0,
        };
    }
    if let Some(input) = payload.get("input") {
        return match input {
            Value::String(s) => s.chars().count(),
            Value::Array(items) => items
                .iter()
                .filter_map(Value::as_str)
                .map(|s| s.chars().count())
                .sum(),
            _ => 0,
        };
    }
    0
}

/// Computes the UTF-8 byte length of the prompt across `messages`, `prompt`, or `input` fields.
pub fn compute_prompt_bytes(payload: &Value) -> usize {
    if let Some(messages) = payload.get("messages").and_then(Value::as_array) {
        return messages.iter().map(message_value_bytes).sum();
    }
    if let Some(prompt) = payload.get("prompt") {
        return match prompt {
            Value::String(s) => s.len(),
            Value::Array(items) => items.iter().filter_map(Value::as_str).map(str::len).sum(),
            _ => 0,
        };
    }
    if let Some(input) = payload.get("input") {
        return match input {
            Value::String(s) => s.len(),
            Value::Array(items) => items.iter().filter_map(Value::as_str).map(str::len).sum(),
            _ => 0,
        };
    }
    0
}

fn message_value_chars(message: &Value) -> usize {
    let content = message.get("content").map(content_value_chars).unwrap_or(0);
    let tool_calls = message
        .get("tool_calls")
        .and_then(|tc| serde_json::to_string(tc).ok())
        .map(|s| s.chars().count())
        .unwrap_or(0);
    content + tool_calls
}

fn message_value_bytes(message: &Value) -> usize {
    let content = message.get("content").map(content_value_bytes).unwrap_or(0);
    let tool_calls = message
        .get("tool_calls")
        .and_then(|tc| serde_json::to_string(tc).ok())
        .map(|s| s.len())
        .unwrap_or(0);
    content + tool_calls
}

fn content_value_chars(value: &Value) -> usize {
    match value {
        Value::String(s) => s.chars().count(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .map(|t| t.chars().count())
            .sum(),
        _ => 0,
    }
}

fn content_value_bytes(value: &Value) -> usize {
    match value {
        Value::String(s) => s.len(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .map(str::len)
            .sum(),
        _ => 0,
    }
}

#[derive(Debug, Clone)]
struct BackendHealthRecord {
    snapshot: BackendHealth,
    seq: u64,
}

/// Backend registry, alias & prompt-length router, and health-aware candidate selector.
pub struct SmartRouter {
    backends: Vec<BackendConfig>,
    routes: Vec<RouteConfig>,
    health: Arc<RwLock<HashMap<String, BackendHealthRecord>>>,
    state_seq: AtomicU64,
    client: reqwest::Client,
    probe_timeout: Duration,
}

impl SmartRouter {
    pub fn new(
        backends: Vec<BackendConfig>,
        routes: Vec<RouteConfig>,
        client: reqwest::Client,
    ) -> Self {
        let mut initial_health = HashMap::with_capacity(backends.len());
        for backend in &backends {
            initial_health.insert(
                backend.name.clone(),
                BackendHealthRecord {
                    snapshot: BackendHealth {
                        name: backend.name.clone(),
                        base_url: backend.base_url.clone(),
                        status: HealthStatus::Unknown,
                        latency_ms: None,
                        last_checked_epoch_ms: None,
                    },
                    seq: 0,
                },
            );
        }

        Self {
            backends,
            routes,
            health: Arc::new(RwLock::new(initial_health)),
            state_seq: AtomicU64::new(0),
            client,
            probe_timeout: Duration::from_secs(2),
        }
    }

    pub fn backends(&self) -> &[BackendConfig] {
        &self.backends
    }

    pub fn routes(&self) -> &[RouteConfig] {
        &self.routes
    }

    pub fn find_backend(&self, name: &str) -> Option<&BackendConfig> {
        self.backends.iter().find(|b| b.name == name)
    }

    pub fn probe_timeout(&self) -> Duration {
        self.probe_timeout
    }

    pub fn http_client(&self) -> &reqwest::Client {
        &self.client
    }

    pub fn backend_status(&self, name: &str) -> HealthStatus {
        let guard = self
            .health
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .get(name)
            .map(|r| r.snapshot.status)
            .unwrap_or(HealthStatus::Unknown)
    }

    /// Returns a snapshot of all configured backends' health states in config order.
    pub fn health_snapshot(&self) -> Vec<BackendHealth> {
        let guard = self
            .health
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.backends
            .iter()
            .map(|b| {
                guard
                    .get(&b.name)
                    .map(|r| r.snapshot.clone())
                    .unwrap_or_else(|| BackendHealth {
                        name: b.name.clone(),
                        base_url: b.base_url.clone(),
                        status: HealthStatus::Unknown,
                        latency_ms: None,
                        last_checked_epoch_ms: None,
                    })
            })
            .collect()
    }

    /// Records a backend as unhealthy after a transport error, timeout, or retryable 5xx.
    pub fn mark_unhealthy(&self, name: &str) {
        let now_ms = current_epoch_ms();
        let mut guard = self
            .health
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(record) = guard.get_mut(name) {
            record.snapshot.status = HealthStatus::Unhealthy;
            record.snapshot.latency_ms = None;
            record.snapshot.last_checked_epoch_ms = Some(now_ms);
            record.seq = self.state_seq.fetch_add(1, Ordering::AcqRel) + 1;
        }
    }

    /// Records a backend as healthy with an observed latency sample.
    pub fn mark_healthy(&self, name: &str, latency_ms: u64) {
        let now_ms = current_epoch_ms();
        let mut guard = self
            .health
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(record) = guard.get_mut(name) {
            record.snapshot.status = HealthStatus::Healthy;
            record.snapshot.latency_ms = Some(latency_ms);
            record.snapshot.last_checked_epoch_ms = Some(now_ms);
            record.seq = self.state_seq.fetch_add(1, Ordering::AcqRel) + 1;
        }
    }

    /// Probes a single backend's configured `health_path`, updates stored health (unless a newer
    /// live-traffic health transition occurred while this probe was in flight), and returns it.
    pub async fn probe_backend(&self, backend: &BackendConfig) -> BackendHealth {
        let probe_start_seq = self.state_seq.load(Ordering::Acquire);
        let url = join_url(&backend.base_url, &backend.health_path);
        let start = Instant::now();
        let result = self
            .client
            .get(&url)
            .timeout(self.probe_timeout)
            .send()
            .await;
        let now_ms = current_epoch_ms();
        let (status, latency_ms) = match result {
            Ok(resp) if resp.status().is_success() => (
                HealthStatus::Healthy,
                Some(start.elapsed().as_millis() as u64),
            ),
            _ => (HealthStatus::Unhealthy, None),
        };
        let snapshot = BackendHealth {
            name: backend.name.clone(),
            base_url: backend.base_url.clone(),
            status,
            latency_ms,
            last_checked_epoch_ms: Some(now_ms),
        };

        let mut guard = self
            .health
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = guard.get(&backend.name) {
            if existing.seq > probe_start_seq {
                return existing.snapshot.clone();
            }
        }
        let next_seq = self.state_seq.fetch_add(1, Ordering::AcqRel) + 1;
        guard.insert(
            backend.name.clone(),
            BackendHealthRecord {
                snapshot: snapshot.clone(),
                seq: next_seq,
            },
        );
        snapshot
    }

    /// Probes all configured backends concurrently.
    pub async fn probe_all(&self) -> Vec<BackendHealth> {
        let futures = self.backends.iter().map(|b| self.probe_backend(b));
        join_all(futures).await
    }

    /// Probes backends whose state is `Unknown`, or `Unhealthy` and older than `min_stale`.
    pub async fn probe_unhealthy_or_unknown(&self, min_stale: Duration) {
        let now_ms = current_epoch_ms();
        let stale_ms = u64::try_from(min_stale.as_millis()).unwrap_or(u64::MAX);
        let targets: Vec<BackendConfig> = {
            let guard = self
                .health
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.backends
                .iter()
                .filter(|b| match guard.get(&b.name).map(|r| &r.snapshot) {
                    None => true,
                    Some(h) if h.status == HealthStatus::Unknown => true,
                    Some(h) if h.status == HealthStatus::Unhealthy => h
                        .last_checked_epoch_ms
                        .is_none_or(|checked| now_ms.saturating_sub(checked) >= stale_ms),
                    Some(_) => false,
                })
                .cloned()
                .collect()
        };

        if !targets.is_empty() {
            let futures = targets.iter().map(|b| self.probe_backend(b));
            let _ = join_all(futures).await;
        }
    }

    /// Spawns a lightweight background task that probes all backends immediately and then every
    /// `interval` until `shutdown_rx` becomes `true`, cancelling any in-flight probe on shutdown.
    pub fn spawn_health_prober(
        self: &Arc<Self>,
        interval: Duration,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        let router = Arc::clone(self);
        let probe_interval = interval.max(Duration::from_millis(20));
        tokio::spawn(async move {
            if *shutdown_rx.borrow() {
                return;
            }
            // Immediate initial probe so health state is populated right after startup, while
            // still cancelling promptly if shutdown fires while a backend is blackholed.
            tokio::select! {
                biased;
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        return;
                    }
                }
                _ = router.probe_all() => {}
            }
            loop {
                if *shutdown_rx.borrow() {
                    break;
                }
                tokio::select! {
                    biased;
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = tokio::time::sleep(probe_interval) => {
                        tokio::select! {
                            biased;
                            changed = shutdown_rx.changed() => {
                                if changed.is_err() || *shutdown_rx.borrow() {
                                    break;
                                }
                            }
                            _ = router.probe_all() => {}
                        }
                    }
                }
            }
        })
    }

    /// Resolves a requested model name (or alias) into an ordered candidate chain.
    ///
    /// - Exact alias matches expand to `[primary, ...fallback]` or `[short/long_target, ...fallback]`.
    /// - Unknown model names pass through to the first configured backend.
    pub fn resolve_candidates(
        &self,
        requested_model: Option<&str>,
        prompt_chars: usize,
    ) -> Result<Vec<ResolvedCandidate>> {
        let normalized_model = requested_model.map(str::trim).filter(|s| !s.is_empty());
        if let Some(model_name) = normalized_model {
            if let Some(route) = self.routes.iter().find(|r| r.alias == model_name) {
                let first_target = if let (Some(max_chars), Some(short_t), Some(long_t)) = (
                    route.max_prompt_chars,
                    route.short_target.as_ref(),
                    route.long_target.as_ref(),
                ) {
                    if prompt_chars <= max_chars {
                        short_t
                    } else {
                        long_t
                    }
                } else if let Some(primary) = route.primary.as_ref() {
                    primary
                } else {
                    return Err(LlmtapError::Config(format!(
                        "route '{}' has no resolvable target",
                        route.alias
                    )));
                };

                let mut seen = HashSet::new();
                let mut candidates = Vec::with_capacity(1 + route.fallback.len());
                self.push_route_target(route, first_target, &mut seen, &mut candidates)?;
                for fb in &route.fallback {
                    self.push_route_target(route, fb, &mut seen, &mut candidates)?;
                }
                return Ok(candidates);
            }
        }

        let default_backend = self
            .backends
            .first()
            .ok_or_else(|| LlmtapError::NoHealthyBackends("no backends configured".to_string()))?;
        let model = normalized_model.unwrap_or("default").to_string();
        Ok(vec![ResolvedCandidate {
            backend: default_backend.clone(),
            model,
            route_alias: None,
        }])
    }

    fn push_route_target(
        &self,
        route: &RouteConfig,
        target: &RouteTarget,
        seen: &mut HashSet<(String, String)>,
        out: &mut Vec<ResolvedCandidate>,
    ) -> Result<()> {
        let key = (target.backend.clone(), target.model.clone());
        if !seen.insert(key) {
            return Ok(());
        }
        let backend = self.find_backend(&target.backend).ok_or_else(|| {
            LlmtapError::NoHealthyBackends(format!(
                "backend '{}' referenced by route '{}' is not configured",
                target.backend, route.alias
            ))
        })?;
        out.push(ResolvedCandidate {
            backend: backend.clone(),
            model: target.model.clone(),
            route_alias: Some(route.alias.clone()),
        });
        Ok(())
    }

    /// Stable-partitions candidates so `Healthy` and `Unknown` backends precede `Unhealthy`
    /// backends while keeping declared priority order within each partition.
    pub fn order_candidates_by_health(
        &self,
        candidates: Vec<ResolvedCandidate>,
    ) -> Vec<ResolvedCandidate> {
        let guard = self
            .health
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut preferred = Vec::with_capacity(candidates.len());
        let mut unhealthy = Vec::new();
        for candidate in candidates {
            let status = guard
                .get(&candidate.backend.name)
                .map(|r| r.snapshot.status)
                .unwrap_or(HealthStatus::Unknown);
            if status == HealthStatus::Unhealthy {
                unhealthy.push(candidate);
            } else {
                preferred.push(candidate);
            }
        }
        preferred.extend(unhealthy);
        preferred
    }

    #[cfg(test)]
    fn set_status_for_test(&self, name: &str, status: HealthStatus) {
        let mut guard = self
            .health
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(record) = guard.get_mut(name) {
            record.snapshot.status = status;
            record.seq = self.state_seq.fetch_add(1, Ordering::AcqRel) + 1;
        }
    }
}

fn current_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn test_backends() -> Vec<BackendConfig> {
        vec![
            BackendConfig {
                name: "primary".to_string(),
                base_url: "http://127.0.0.1:11434".to_string(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "fallback".to_string(),
                base_url: "http://127.0.0.1:11435".to_string(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "large".to_string(),
                base_url: "http://127.0.0.1:11436".to_string(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ]
    }

    fn test_routes() -> Vec<RouteConfig> {
        vec![
            RouteConfig {
                alias: "fast".to_string(),
                primary: Some(RouteTarget {
                    backend: "primary".to_string(),
                    model: "small-m".to_string(),
                }),
                fallback: vec![
                    RouteTarget {
                        backend: "fallback".to_string(),
                        model: "backup-m".to_string(),
                    },
                    RouteTarget {
                        backend: "primary".to_string(),
                        model: "small-m".to_string(),
                    },
                ],
                max_prompt_chars: None,
                short_target: None,
                long_target: None,
            },
            RouteConfig {
                alias: "auto".to_string(),
                primary: None,
                fallback: Vec::new(),
                max_prompt_chars: Some(10),
                short_target: Some(RouteTarget {
                    backend: "primary".to_string(),
                    model: "small-m".to_string(),
                }),
                long_target: Some(RouteTarget {
                    backend: "large".to_string(),
                    model: "large-m".to_string(),
                }),
            },
        ]
    }

    #[test]
    fn resolves_alias_chain_length_rules_and_unknown_passthrough() {
        let router = SmartRouter::new(test_backends(), test_routes(), reqwest::Client::new());

        let fast = router
            .resolve_candidates(Some("fast"), 5)
            .expect("fast resolves");
        assert_eq!(fast.len(), 2, "duplicate fallback entry must be deduped");
        assert_eq!(fast[0].backend.name, "primary");
        assert_eq!(fast[0].model, "small-m");
        assert_eq!(fast[0].route_alias.as_deref(), Some("fast"));
        assert_eq!(fast[1].backend.name, "fallback");
        assert_eq!(fast[1].model, "backup-m");

        // Boundary check: <= max_prompt_chars => short_target, > max_prompt_chars => long_target
        let short = router
            .resolve_candidates(Some("auto"), 10)
            .expect("auto short");
        assert_eq!(short[0].backend.name, "primary");
        assert_eq!(short[0].model, "small-m");

        let long = router
            .resolve_candidates(Some("auto"), 11)
            .expect("auto long");
        assert_eq!(long[0].backend.name, "large");
        assert_eq!(long[0].model, "large-m");

        // Unknown model passes through to the first configured backend.
        let passthrough = router
            .resolve_candidates(Some("qwen2.5:custom"), 100)
            .expect("passthrough");
        assert_eq!(passthrough.len(), 1);
        assert_eq!(passthrough[0].backend.name, "primary");
        assert_eq!(passthrough[0].model, "qwen2.5:custom");
        assert_eq!(passthrough[0].route_alias, None);

        // Missing or blank model normalizes cleanly to "default".
        for blank in [None, Some(""), Some("   ")] {
            let resolved = router
                .resolve_candidates(blank, 0)
                .expect("blank model resolves to default");
            assert_eq!(resolved.len(), 1);
            assert_eq!(resolved[0].backend.name, "primary");
            assert_eq!(resolved[0].model, "default");
        }
    }

    #[test]
    fn prompt_chars_handles_unicode_messages_and_legacy_prompt() {
        let unicode = json!({
            "messages": [
                {"role": "system", "content": "مرحبا"},
                {"role": "user", "content": [{"type": "text", "text": "🌍!"}]}
            ]
        });
        assert_eq!(compute_prompt_chars(&unicode), 7);
        assert!(compute_prompt_bytes(&unicode) > 7);

        let legacy = json!({"prompt": ["abc", "defg"]});
        assert_eq!(compute_prompt_chars(&legacy), 7);
        assert_eq!(compute_prompt_bytes(&legacy), 7);
    }

    #[test]
    fn order_candidates_by_health_prefers_healthy_and_keeps_unhealthy_as_last_resort() {
        let router = SmartRouter::new(test_backends(), test_routes(), reqwest::Client::new());
        let candidates = router
            .resolve_candidates(Some("fast"), 0)
            .expect("fast resolves");

        // Unknown states keep declared priority.
        let ordered_unknown = router.order_candidates_by_health(candidates.clone());
        assert_eq!(ordered_unknown[0].backend.name, "primary");
        assert_eq!(ordered_unknown[1].backend.name, "fallback");

        // Unhealthy primary moves behind healthy fallback.
        router.set_status_for_test("primary", HealthStatus::Unhealthy);
        router.set_status_for_test("fallback", HealthStatus::Healthy);
        let ordered = router.order_candidates_by_health(candidates.clone());
        assert_eq!(ordered[0].backend.name, "fallback");
        assert_eq!(ordered[1].backend.name, "primary");

        // All unhealthy still retains declared order as last-resort recovery attempt.
        router.set_status_for_test("fallback", HealthStatus::Unhealthy);
        let ordered_all_down = router.order_candidates_by_health(candidates);
        assert_eq!(ordered_all_down[0].backend.name, "primary");
        assert_eq!(ordered_all_down[1].backend.name, "fallback");
    }

    #[tokio::test]
    async fn health_prober_runs_initial_probe_detects_shutdown_and_exits_cleanly() {
        use crate::mock_server::{spawn_mock_server, MockServerConfig};

        let mock = spawn_mock_server(MockServerConfig {
            bind: "127.0.0.1:0".to_string(),
            model: "probe-model".to_string(),
            ttft_ms: 0,
            tok_per_sec: 1000,
            fail_every: 0,
            emit_tool_call: false,
            allow_lan: false,
        })
        .await
        .expect("mock starts");

        let closed_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind port");
        let closed_port = closed_listener.local_addr().expect("addr").port();
        drop(closed_listener);

        let backends = vec![
            BackendConfig {
                name: "live".to_string(),
                base_url: mock.base_url(),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
            BackendConfig {
                name: "dead".to_string(),
                base_url: format!("http://127.0.0.1:{closed_port}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            },
        ];

        let router = Arc::new(SmartRouter::new(
            backends,
            Vec::new(),
            reqwest::Client::new(),
        ));
        let (tx, rx) = watch::channel(false);
        let handle = router.spawn_health_prober(Duration::from_millis(40), rx);

        // Wait for initial probe to settle.
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if router.backend_status("live") == HealthStatus::Healthy
                    && router.backend_status("dead") == HealthStatus::Unhealthy
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        })
        .await
        .expect("initial probe marks live healthy and dead unhealthy");

        let snap = router.health_snapshot();
        assert!(snap[0].latency_ms.is_some());
        assert_eq!(snap[1].latency_ms, None);

        // Kill live backend and verify periodic probe detects outage.
        mock.shutdown().await.expect("mock shutdown");
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if router.backend_status("live") == HealthStatus::Unhealthy {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        })
        .await
        .expect("periodic probe detects stopped backend");

        // Clean shutdown stops the background task promptly.
        let _ = tx.send(true);
        tokio::time::timeout(Duration::from_secs(1), handle)
            .await
            .expect("prober exits promptly")
            .expect("prober join ok");
    }

    #[tokio::test]
    async fn stale_in_flight_health_probe_never_clobbers_newer_mark_unhealthy() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server_task = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut buf = [0u8; 1024];
            let _ = socket.read(&mut buf).await;
            // Delay health response so a concurrent request failure (`mark_unhealthy`) lands
            // while this probe is still in flight.
            tokio::time::sleep(Duration::from_millis(80)).await;
            let _ = socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}",
                )
                .await;
            let _ = socket.flush().await;
        });

        let backend = BackendConfig {
            name: "slow-health".to_string(),
            base_url: format!("http://{addr}"),
            health_path: "/health".to_string(),
            timeout_ms: 5000,
        };
        let router = Arc::new(SmartRouter::new(
            vec![backend.clone()],
            Vec::new(),
            reqwest::Client::new(),
        ));
        router.mark_healthy("slow-health", 2);

        let r_probe = Arc::clone(&router);
        let probe_handle = tokio::spawn(async move { r_probe.probe_backend(&backend).await });

        // Wait until the probe is definitely in flight, then fail a live request.
        tokio::time::sleep(Duration::from_millis(20)).await;
        router.mark_unhealthy("slow-health");
        assert_eq!(
            router.backend_status("slow-health"),
            HealthStatus::Unhealthy
        );

        let _ = probe_handle.await.expect("probe join");
        assert_eq!(
            router.backend_status("slow-health"),
            HealthStatus::Unhealthy,
            "stale health probe started before mark_unhealthy must not clobber Unhealthy back to Healthy"
        );
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn health_prober_shutdown_cancels_in_flight_blackholed_probe_promptly() {
        use tokio::net::TcpListener;

        // Accept TCP connections on `/health` and hold them open forever (blackhole).
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let blackhole = tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((sock, _)) = listener.accept().await {
                held.push(sock);
            }
        });

        let router = Arc::new(SmartRouter::new(
            vec![BackendConfig {
                name: "blackhole".to_string(),
                base_url: format!("http://{addr}"),
                health_path: "/health".to_string(),
                timeout_ms: 5000,
            }],
            Vec::new(),
            reqwest::Client::new(),
        ));
        let (tx, rx) = watch::channel(false);
        let handle = router.spawn_health_prober(Duration::from_secs(10), rx);

        // Give the initial probe a moment to connect and stall on the blackhole socket.
        tokio::time::sleep(Duration::from_millis(30)).await;

        let start = Instant::now();
        let _ = tx.send(true);
        tokio::time::timeout(Duration::from_millis(250), handle)
            .await
            .expect("shutdown must cancel in-flight blackholed probe without waiting 2s")
            .expect("prober join ok");
        assert!(
            start.elapsed() < Duration::from_millis(250),
            "shutdown took {:?}",
            start.elapsed()
        );
        blackhole.abort();
    }
}

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{BackendConfig, RouteConfig, RouteTarget};
use crate::error::{LlmtapError, Result};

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

/// Backend registry, alias & prompt-length router, and health-aware candidate selector.
pub struct SmartRouter {
    backends: Vec<BackendConfig>,
    routes: Vec<RouteConfig>,
    health: Arc<RwLock<HashMap<String, BackendHealth>>>,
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
                BackendHealth {
                    name: backend.name.clone(),
                    base_url: backend.base_url.clone(),
                    status: HealthStatus::Unknown,
                    latency_ms: None,
                    last_checked_epoch_ms: None,
                },
            );
        }

        Self {
            backends,
            routes,
            health: Arc::new(RwLock::new(initial_health)),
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
            .map(|h| h.status)
            .unwrap_or(HealthStatus::Unknown)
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
        if let Some(model_name) = requested_model {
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
        let model = requested_model.unwrap_or("default").to_string();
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
                .map(|h| h.status)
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
        if let Some(entry) = guard.get_mut(name) {
            entry.status = status;
        }
    }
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
}

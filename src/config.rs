use std::collections::HashSet;
use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::error::{LlmtapError, Result};

pub const DEFAULT_BIND: &str = "127.0.0.1:8080";
pub const DEFAULT_DB_PATH: &str = "./llmtap.db";
pub const DEFAULT_MAX_ENTRIES: usize = 5000;
pub const DEFAULT_TTL_SECS: u64 = 604_800;
pub const DEFAULT_HEALTH_PATH: &str = "/health";
pub const DEFAULT_TIMEOUT_MS: u64 = 60_000;
pub const MAX_BACKEND_TIMEOUT_MS: u64 = 86_400_000;
pub const DEFAULT_CONFIG_FILE: &str = "./llmtap.toml";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum CacheMode {
    #[default]
    Deterministic,
    All,
    Off,
}

impl CacheMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deterministic => "deterministic",
            Self::All => "all",
            Self::Off => "off",
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            Self::Deterministic => 0,
            Self::All => 1,
            Self::Off => 2,
        }
    }

    pub fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::All,
            2 => Self::Off,
            _ => Self::Deterministic,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Deterministic => Self::All,
            Self::All => Self::Off,
            Self::Off => Self::Deterministic,
        }
    }
}

impl fmt::Display for CacheMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ServerConfig {
    pub bind: String,
    pub allow_lan: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: DEFAULT_BIND.to_string(),
            allow_lan: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct CacheConfig {
    pub mode: CacheMode,
    pub db_path: PathBuf,
    pub max_entries: usize,
    pub ttl_secs: u64,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            mode: CacheMode::default(),
            db_path: PathBuf::from(DEFAULT_DB_PATH),
            max_entries: DEFAULT_MAX_ENTRIES,
            ttl_secs: DEFAULT_TTL_SECS,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendConfig {
    pub name: String,
    pub base_url: String,
    #[serde(default = "default_health_path")]
    pub health_path: String,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

fn default_health_path() -> String {
    DEFAULT_HEALTH_PATH.to_string()
}

fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RouteTarget {
    pub backend: String,
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RouteConfig {
    pub alias: String,
    #[serde(default)]
    pub primary: Option<RouteTarget>,
    #[serde(default)]
    pub fallback: Vec<RouteTarget>,
    #[serde(default)]
    pub max_prompt_chars: Option<usize>,
    #[serde(default)]
    pub short_target: Option<RouteTarget>,
    #[serde(default)]
    pub long_target: Option<RouteTarget>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct Config {
    pub server: ServerConfig,
    pub cache: CacheConfig,
    pub backends: Vec<BackendConfig>,
    pub routes: Vec<RouteConfig>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            cache: CacheConfig::default(),
            backends: vec![BackendConfig {
                name: "ollama".to_string(),
                base_url: "http://127.0.0.1:11434".to_string(),
                health_path: "/api/tags".to_string(),
                timeout_ms: DEFAULT_TIMEOUT_MS,
            }],
            routes: Vec::new(),
        }
    }
}

pub fn validate_bind_addr(bind: &str, allow_lan: bool) -> Result<SocketAddr> {
    let addr: SocketAddr = bind
        .parse()
        .map_err(|err| LlmtapError::Config(format!("invalid bind address '{bind}': {err}")))?;
    if !addr.ip().is_loopback() && !allow_lan {
        return Err(LlmtapError::UnsafeBindAddress {
            bind: bind.to_string(),
        });
    }
    Ok(addr)
}

fn has_non_empty_http_host(base_url: &str) -> bool {
    let Some(rest) = base_url
        .strip_prefix("http://")
        .or_else(|| base_url.strip_prefix("https://"))
    else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    if host_port.starts_with('[') {
        if let Some(close) = host_port.find(']') {
            let inner = &host_port[1..close];
            let after = &host_port[close + 1..];
            return !inner.trim().is_empty() && (after.is_empty() || after.starts_with(':'));
        }
        return false;
    }
    let host = host_port.split(':').next().unwrap_or("");
    !host.trim().is_empty() && !host.chars().any(char::is_whitespace)
}

impl Config {
    pub fn from_toml_str(s: &str) -> Result<Self> {
        toml::from_str(s).map_err(|err| LlmtapError::Config(format!("invalid TOML config: {err}")))
    }

    pub fn load(path: Option<&Path>) -> Result<Self> {
        match path {
            Some(explicit) => {
                let raw = std::fs::read_to_string(explicit).map_err(|err| {
                    LlmtapError::Config(format!(
                        "failed to read config '{}': {err}",
                        explicit.display()
                    ))
                })?;
                Self::from_toml_str(&raw)
            }
            None => {
                let default_path = Path::new(DEFAULT_CONFIG_FILE);
                if default_path.exists() {
                    let raw = std::fs::read_to_string(default_path).map_err(|err| {
                        LlmtapError::Config(format!(
                            "failed to read config '{}': {err}",
                            default_path.display()
                        ))
                    })?;
                    Self::from_toml_str(&raw)
                } else {
                    Ok(Self::default())
                }
            }
        }
    }

    pub fn apply_cli_overrides(
        &mut self,
        bind: Option<String>,
        cache: Option<CacheMode>,
        allow_lan: bool,
        db_path: Option<PathBuf>,
    ) {
        if let Some(bind) = bind {
            self.server.bind = bind;
        }
        if let Some(mode) = cache {
            self.cache.mode = mode;
        }
        if allow_lan {
            self.server.allow_lan = true;
        }
        if let Some(db_path) = db_path {
            self.cache.db_path = db_path;
        }
    }

    pub fn validate(&self) -> Result<SocketAddr> {
        let addr = validate_bind_addr(&self.server.bind, self.server.allow_lan)?;
        self.validate_backends_and_routes()?;
        Ok(addr)
    }

    pub fn validate_backends_and_routes(&self) -> Result<()> {
        if self.backends.is_empty() {
            return Err(LlmtapError::Config(
                "at least one backend must be configured".to_string(),
            ));
        }

        let mut backend_names = HashSet::new();
        for backend in &self.backends {
            if backend.name.trim().is_empty() {
                return Err(LlmtapError::Config(
                    "backend name must not be empty".to_string(),
                ));
            }
            if !backend_names.insert(backend.name.as_str()) {
                return Err(LlmtapError::Config(format!(
                    "duplicate backend name '{}'",
                    backend.name
                )));
            }
            if !backend.base_url.starts_with("http://") && !backend.base_url.starts_with("https://")
            {
                return Err(LlmtapError::Config(format!(
                    "backend '{}' base_url '{}' must start with http:// or https://",
                    backend.name, backend.base_url
                )));
            }
            if !has_non_empty_http_host(&backend.base_url) {
                return Err(LlmtapError::Config(format!(
                    "backend '{}' base_url '{}' must include a non-empty host",
                    backend.name, backend.base_url
                )));
            }
            if backend.timeout_ms == 0 || backend.timeout_ms > MAX_BACKEND_TIMEOUT_MS {
                return Err(LlmtapError::Config(format!(
                    "backend '{}' timeout_ms {} must be between 1 and {MAX_BACKEND_TIMEOUT_MS}",
                    backend.name, backend.timeout_ms
                )));
            }
        }

        let mut aliases = HashSet::new();
        for route in &self.routes {
            if route.alias.trim().is_empty() {
                return Err(LlmtapError::Config(
                    "route alias must not be empty".to_string(),
                ));
            }
            if !aliases.insert(route.alias.as_str()) {
                return Err(LlmtapError::Config(format!(
                    "duplicate route alias '{}'",
                    route.alias
                )));
            }

            let has_primary = route.primary.is_some();
            let has_length_rule = route.max_prompt_chars.is_some()
                && route.short_target.is_some()
                && route.long_target.is_some();
            let has_partial_length_rule = route.max_prompt_chars.is_some()
                || route.short_target.is_some()
                || route.long_target.is_some();

            if has_primary && has_partial_length_rule {
                return Err(LlmtapError::Config(format!(
                    "route '{}' cannot mix primary with max_prompt_chars/short_target/long_target",
                    route.alias
                )));
            }
            if !has_primary && !has_length_rule {
                return Err(LlmtapError::Config(format!(
                    "route '{}' must define either primary or all of max_prompt_chars, short_target, and long_target",
                    route.alias
                )));
            }

            let validate_target = |target: &RouteTarget| -> Result<()> {
                if !backend_names.contains(target.backend.as_str()) {
                    return Err(LlmtapError::Config(format!(
                        "route '{}' references unknown backend '{}'",
                        route.alias, target.backend
                    )));
                }
                Ok(())
            };

            if let Some(primary) = &route.primary {
                validate_target(primary)?;
            }
            for fb in &route.fallback {
                validate_target(fb)?;
            }
            if let Some(short) = &route.short_target {
                validate_target(short)?;
            }
            if let Some(long) = &route.long_target {
                validate_target(long)?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_toml_verbatim() {
        let raw = include_str!("../llmtap.example.toml");
        let cfg = Config::from_toml_str(raw).expect("example config parses");
        let addr = cfg.validate().expect("example config validates");

        assert_eq!(addr.to_string(), "127.0.0.1:8080");
        assert!(!cfg.server.allow_lan);
        assert_eq!(cfg.cache.mode, CacheMode::Deterministic);
        assert_eq!(cfg.cache.db_path, PathBuf::from("./llmtap.db"));
        assert_eq!(cfg.cache.max_entries, 5000);
        assert_eq!(cfg.cache.ttl_secs, 604_800);
        assert_eq!(cfg.backends.len(), 2);
        assert_eq!(cfg.backends[0].name, "ollama");
        assert_eq!(cfg.backends[0].health_path, "/api/tags");
        assert_eq!(cfg.backends[1].name, "llamacpp");
        assert_eq!(cfg.backends[1].health_path, "/health");
        assert_eq!(cfg.routes.len(), 2);
        assert_eq!(cfg.routes[0].alias, "fast");
        assert_eq!(cfg.routes[0].fallback.len(), 1);
        assert_eq!(cfg.routes[1].alias, "auto");
        assert_eq!(cfg.routes[1].max_prompt_chars, Some(600));
    }

    #[test]
    fn default_config_is_valid() {
        let cfg = Config::default();
        let addr = cfg.validate().expect("default config validates");
        assert_eq!(addr.to_string(), "127.0.0.1:8080");
        assert_eq!(cfg.backends.len(), 1);
        assert_eq!(cfg.backends[0].name, "ollama");
    }

    #[test]
    fn loopback_guard_rejects_non_loopback_unless_allow_lan() {
        for bad in ["0.0.0.0:8080", "[::]:8080", "192.168.1.50:8080"] {
            let err = validate_bind_addr(bad, false).expect_err("should reject non-loopback");
            assert!(
                matches!(err, LlmtapError::UnsafeBindAddress { .. }),
                "expected UnsafeBindAddress for {bad}, got {err:?}"
            );
            assert!(
                validate_bind_addr(bad, true).is_ok(),
                "should allow {bad} with allow_lan=true"
            );
        }

        for good in ["127.0.0.1:8080", "127.0.0.1:0", "[::1]:8080"] {
            assert!(
                validate_bind_addr(good, false).is_ok(),
                "should allow loopback {good}"
            );
        }
    }

    #[test]
    fn cli_overrides_update_config_fields() {
        let mut cfg = Config::default();
        cfg.apply_cli_overrides(
            Some("127.0.0.1:9090".to_string()),
            Some(CacheMode::Off),
            true,
            Some(PathBuf::from("/tmp/custom.db")),
        );
        assert_eq!(cfg.server.bind, "127.0.0.1:9090");
        assert_eq!(cfg.cache.mode, CacheMode::Off);
        assert!(cfg.server.allow_lan);
        assert_eq!(cfg.cache.db_path, PathBuf::from("/tmp/custom.db"));
    }

    #[test]
    fn validation_rejects_unknown_backend_and_empty_backends() {
        let mut empty = Config::default();
        empty.backends.clear();
        assert!(empty.validate().is_err());

        let bad_route = r#"
[[backends]]
name = "ollama"
base_url = "http://127.0.0.1:11434"

[[routes]]
alias = "broken"
primary = { backend = "missing", model = "qwen2.5:1.5b" }
"#;
        let cfg = Config::from_toml_str(bad_route).expect("toml syntax valid");
        let err = cfg.validate().expect_err("unknown backend must fail");
        assert!(err.to_string().contains("missing"));
    }

    #[test]
    fn validation_rejects_duplicate_and_malformed_entries() {
        let bad_url = r#"
[[backends]]
name = "ollama"
base_url = "ftp://127.0.0.1:11434"
"#;
        assert!(Config::from_toml_str(bad_url)
            .expect("parses")
            .validate()
            .is_err());

        let dup_backend = r#"
[[backends]]
name = "a"
base_url = "http://127.0.0.1:11434"

[[backends]]
name = "a"
base_url = "http://127.0.0.1:11435"
"#;
        assert!(Config::from_toml_str(dup_backend)
            .expect("parses")
            .validate()
            .is_err());

        let partial_route = r#"
[[backends]]
name = "a"
base_url = "http://127.0.0.1:11434"

[[routes]]
alias = "auto"
max_prompt_chars = 600
"#;
        assert!(Config::from_toml_str(partial_route)
            .expect("parses")
            .validate()
            .is_err());
    }

    #[test]
    fn validation_rejects_invalid_timeouts_and_empty_host_urls() {
        let mut zero_timeout = Config::default();
        zero_timeout.backends[0].timeout_ms = 0;
        assert!(zero_timeout.validate().is_err());
        assert!(zero_timeout.validate_backends_and_routes().is_err());

        let mut excessive_timeout = Config::default();
        excessive_timeout.backends[0].timeout_ms = MAX_BACKEND_TIMEOUT_MS + 1;
        assert!(excessive_timeout.validate().is_err());
        assert!(excessive_timeout.validate_backends_and_routes().is_err());

        let mut boundary_timeout = Config::default();
        boundary_timeout.backends[0].timeout_ms = MAX_BACKEND_TIMEOUT_MS;
        assert!(boundary_timeout.validate().is_ok());

        for bad_url in [
            "http://",
            "https://",
            "http:///path",
            "https:///v1",
            "http://:8080",
            "http://[]",
        ] {
            let mut cfg = Config::default();
            cfg.backends[0].base_url = bad_url.to_string();
            assert!(
                cfg.validate().is_err(),
                "expected validate() to reject {bad_url}"
            );
            assert!(
                cfg.validate_backends_and_routes().is_err(),
                "expected validate_backends_and_routes() to reject {bad_url}"
            );
        }

        let mut ipv6_cfg = Config::default();
        ipv6_cfg.backends[0].base_url = "http://[::1]:11434".to_string();
        assert!(ipv6_cfg.validate_backends_and_routes().is_ok());

        // validate_backends_and_routes works independently of bind address guard.
        let mut non_loopback_bind = Config::default();
        non_loopback_bind.server.bind = "0.0.0.0:8080".to_string();
        assert!(non_loopback_bind.validate().is_err());
        assert!(non_loopback_bind.validate_backends_and_routes().is_ok());
    }
}

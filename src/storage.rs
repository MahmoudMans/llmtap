use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, Row, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::config::CacheMode;
use crate::error::{LlmtapError, Result};
use crate::proxy::CompletedTrace;

pub const HEADER_CACHE_FORCE: &str = "x-llmtap-cache-force";
pub const HEADER_CACHE_BYPASS: &str = "x-llmtap-cache-bypass";
pub const MAX_TRACE_LIST_LIMIT: usize = 10_000;

const CACHE_KEY_FIELDS: &[&str] = &[
    "messages",
    "prompt",
    "input",
    "tools",
    "tool_choice",
    "response_format",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "seed",
    "stop",
    "stream_options",
    "encoding_format",
    "dimensions",
];

/// Decision produced by evaluating the active cache mode and per-request headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheDecision {
    UseCache,
    Bypass { header: &'static str },
}

/// Metadata stored alongside cached response bytes in `cache.response_headers_json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedResponseMeta {
    pub content_type: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub usage_estimated: bool,
    pub assembled_text: String,
    pub tool_calls_json: Option<String>,
    pub has_tool_calls: bool,
}

/// Cached entry matching the `cache` SQLite table schema in `SPEC.md` Section 4.3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheEntry {
    pub cache_key: String,
    pub model: String,
    pub is_stream: bool,
    pub response_headers_json: String,
    pub payload_blob: Vec<u8>,
    pub created_at: i64,
    pub last_hit_at: i64,
    pub hit_count: u64,
}

/// Aggregate cache and database statistics returned by `Storage::cache_stats`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStats {
    pub entries: u64,
    pub stream_entries: u64,
    pub total_hits: u64,
    pub total_bytes: u64,
    pub trace_count: u64,
    pub db_size_bytes: u64,
}

/// Recursively serializes a JSON value with lexicographically sorted object keys and normalized
/// integral numbers (`0.0` / `-0.0` -> `0`).
pub fn canonical_json_string(value: &Value) -> String {
    let mut out = String::new();
    write_canonical_json(value, &mut out);
    out
}

fn write_canonical_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = num.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = num.as_f64() {
                // `(1u64 << 63) as f64` is 2^63 (9223372036854775808.0), which is strictly greater
                // than `i64::MAX`, so use `<` to avoid saturating 2^63 down to `i64::MAX`.
                const TWO_POW_63: f64 = (1u64 << 63) as f64;
                if f.is_finite() && f.fract() == 0.0 && f >= i64::MIN as f64 && f < TWO_POW_63 {
                    let normalized = if f == 0.0 { 0i64 } else { f as i64 };
                    out.push_str(&normalized.to_string());
                } else {
                    out.push_str(&num.to_string());
                }
            } else {
                out.push_str(&num.to_string());
            }
        }
        Value::String(s) => {
            if let Ok(encoded) = serde_json::to_string(s) {
                out.push_str(&encoded);
            } else {
                out.push_str("\"\"");
            }
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let sorted: BTreeMap<&str, &Value> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            out.push('{');
            for (idx, (key, val)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Ok(encoded_key) = serde_json::to_string(key) {
                    out.push_str(&encoded_key);
                } else {
                    out.push_str("\"\"");
                }
                out.push(':');
                write_canonical_json(val, out);
            }
            out.push('}');
        }
    }
}

/// Computes the deterministic SHA-256 cache key specified in `SPEC.md` Section 4.3:
/// `SHA-256(backend_or_alias || "\0" || resolved_model || "\0" || is_stream || "\0" || canonical_sorted_json(subset))`.
pub fn compute_cache_key(
    backend_or_alias: &str,
    resolved_model: &str,
    is_stream: bool,
    payload: &Value,
) -> String {
    let mut subset = Map::new();
    if let Some(obj) = payload.as_object() {
        for &field in CACHE_KEY_FIELDS {
            if let Some(val) = obj.get(field) {
                subset.insert(field.to_string(), val.clone());
            }
        }
    }
    let canonical = canonical_json_string(&Value::Object(subset));

    let mut hasher = Sha256::new();
    hasher.update(backend_or_alias.as_bytes());
    hasher.update(b"\0");
    hasher.update(resolved_model.as_bytes());
    hasher.update(b"\0");
    hasher.update(if is_stream {
        b"true".as_slice()
    } else {
        b"false".as_slice()
    });
    hasher.update(b"\0");
    hasher.update(canonical.as_bytes());
    hex::encode(hasher.finalize())
}

fn header_is_truthy(headers: &HeaderMap, name: &str) -> bool {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| {
            let trimmed = raw.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
}

/// Evaluates whether a request is eligible for cache lookup/write under `mode` and inbound headers.
pub fn evaluate_cache_policy(
    mode: CacheMode,
    payload: &Value,
    headers: &HeaderMap,
) -> CacheDecision {
    if mode == CacheMode::Off || header_is_truthy(headers, HEADER_CACHE_BYPASS) {
        return CacheDecision::Bypass { header: "BYPASS" };
    }

    if mode == CacheMode::All {
        return CacheDecision::UseCache;
    }

    let forced = header_is_truthy(headers, HEADER_CACHE_FORCE);
    let zero_temp = payload
        .get("temperature")
        .and_then(Value::as_f64)
        .is_some_and(|t| t == 0.0);
    let has_seed = payload.get("seed").is_some_and(|s| !s.is_null());

    if forced || zero_temp || has_seed {
        CacheDecision::UseCache
    } else {
        CacheDecision::Bypass { header: "MISS" }
    }
}

/// Full 22-column trace record matching the `traces` SQLite schema in `SPEC.md` Section 4.3.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredTrace {
    pub id: String,
    pub ts: String,
    pub backend: String,
    pub model: String,
    pub endpoint: String,
    pub stream: bool,
    pub cache_hit: bool,
    pub status_code: u16,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub usage_estimated: bool,
    pub tok_per_sec: Option<f64>,
    pub has_tool_calls: bool,
    pub request_json: String,
    pub response_json: Option<String>,
    pub assembled_text: String,
    pub tool_calls_json: Option<String>,
    pub error_msg: Option<String>,
}

impl From<&CompletedTrace> for StoredTrace {
    fn from(trace: &CompletedTrace) -> Self {
        Self {
            id: trace.id.clone(),
            ts: trace.ts.clone(),
            backend: trace.backend.clone(),
            model: trace.model.clone(),
            endpoint: trace.endpoint.clone(),
            stream: trace.stream,
            cache_hit: trace.cache_hit,
            status_code: trace.status_code,
            ttft_ms: trace.ttft_ms,
            total_ms: trace.total_ms,
            itl_p50_ms: trace.itl_p50_ms,
            itl_p95_ms: trace.itl_p95_ms,
            prompt_tokens: trace.prompt_tokens,
            completion_tokens: trace.completion_tokens,
            usage_estimated: trace.usage_estimated,
            tok_per_sec: trace.tok_per_sec,
            has_tool_calls: trace.has_tool_calls,
            request_json: trace.request_json.clone(),
            response_json: trace.response_json.clone(),
            assembled_text: trace.assembled_text.clone(),
            tool_calls_json: trace.tool_calls_json.clone(),
            error_msg: trace.error_msg.clone(),
        }
    }
}

/// Filter parameters for listing stored traces.
#[derive(Debug, Clone)]
pub struct TraceQuery {
    pub limit: usize,
    pub model: Option<String>,
    pub tools_only: bool,
}

impl Default for TraceQuery {
    fn default() -> Self {
        Self {
            limit: 25,
            model: None,
            tools_only: false,
        }
    }
}

/// Process-wide monotonic microsecond clock shared across all `Storage` handles so concurrent
/// handles never tie on timestamps within the same microsecond.
static GLOBAL_LAST_TS_US: AtomicI64 = AtomicI64::new(0);

/// Embedded SQLite WAL-mode persistence layer for request traces and deterministic cache entries.
///
/// All blocking SQLite operations are executed inside `tokio::task::spawn_blocking` so Tokio
/// worker threads never block.
#[derive(Clone)]
pub struct Storage {
    path: PathBuf,
    conn: Arc<Mutex<Connection>>,
    read_conn: Option<Arc<Mutex<Connection>>>,
}

impl Storage {
    /// Opens (or initializes) the SQLite store synchronously with WAL mode and schema setup.
    pub fn open_sync(path: &Path) -> Result<Self> {
        let is_memory = path == Path::new(":memory:");
        let conn = if is_memory {
            Connection::open_in_memory().map_err(|err| {
                LlmtapError::Storage(format!("failed to open in-memory DB: {err}"))
            })?
        } else {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            Connection::open(path).map_err(|err| {
                LlmtapError::Storage(format!("failed to open SQLite '{}': {err}", path.display()))
            })?
        };

        conn.busy_timeout(std::time::Duration::from_millis(5000))
            .map_err(|err| LlmtapError::Storage(format!("failed to set busy_timeout: {err}")))?;

        configure_wal_and_schema(&conn)?;

        let read_conn = if is_memory {
            None
        } else {
            let rc = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(
                |err| {
                    LlmtapError::Storage(format!(
                        "failed to open read-only SQLite '{}': {err}",
                        path.display()
                    ))
                },
            )?;
            rc.execute_batch(
                "PRAGMA busy_timeout=5000;
                 PRAGMA query_only=ON;",
            )
            .map_err(|err| {
                LlmtapError::Storage(format!("failed to configure read-only PRAGMAs: {err}"))
            })?;
            Some(Arc::new(Mutex::new(rc)))
        };

        Ok(Self {
            path: path.to_path_buf(),
            conn: Arc::new(Mutex::new(conn)),
            read_conn,
        })
    }

    /// Opens (or initializes) the SQLite store on a blocking thread pool task.
    pub async fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        tokio::task::spawn_blocking(move || Self::open_sync(&path))
            .await
            .map_err(|err| LlmtapError::Storage(format!("storage open task failed: {err}")))?
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns a strictly monotonic UTC microsecond timestamp so rapid cache inserts/hits never
    /// tie on `last_hit_at`.
    pub fn next_timestamp_us(&self) -> i64 {
        monotonic_timestamp_us(&GLOBAL_LAST_TS_US)
    }

    async fn run_blocking<T, F>(&self, op: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        tokio::task::spawn_blocking(move || {
            let mut guard = conn
                .lock()
                .map_err(|_| LlmtapError::Storage("SQLite connection mutex poisoned".into()))?;
            op(&mut guard)
        })
        .await
        .map_err(|err| LlmtapError::Storage(format!("SQLite blocking task failed: {err}")))?
    }

    async fn run_read_blocking<T, F>(&self, op: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    {
        let conn = Arc::clone(self.read_conn.as_ref().unwrap_or(&self.conn));
        tokio::task::spawn_blocking(move || {
            let mut guard = conn.lock().map_err(|_| {
                LlmtapError::Storage("SQLite read connection mutex poisoned".into())
            })?;
            op(&mut guard)
        })
        .await
        .map_err(|err| LlmtapError::Storage(format!("SQLite blocking task failed: {err}")))?
    }

    /// Queries the active SQLite `journal_mode` pragma (e.g. `"wal"` for on-disk databases).
    pub async fn journal_mode(&self) -> Result<String> {
        self.run_blocking(|conn| {
            conn.query_row("PRAGMA journal_mode", [], |row| row.get::<_, String>(0))
                .map_err(|err| LlmtapError::Storage(format!("failed to read journal_mode: {err}")))
        })
        .await
    }

    /// Inserts or replaces a completed trace row in `traces`.
    pub async fn insert_trace(&self, trace: StoredTrace) -> Result<()> {
        self.run_blocking(move |conn| {
            conn.execute(
                "INSERT OR REPLACE INTO traces (
                     id, ts, backend, model, endpoint, stream, cache_hit, status_code,
                     ttft_ms, total_ms, itl_p50_ms, itl_p95_ms,
                     prompt_tokens, completion_tokens, usage_estimated, tok_per_sec,
                     has_tool_calls, request_json, response_json, assembled_text,
                     tool_calls_json, error_msg
                 ) VALUES (
                     ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                     ?9, ?10, ?11, ?12,
                     ?13, ?14, ?15, ?16,
                     ?17, ?18, ?19, ?20,
                     ?21, ?22
                 )",
                params![
                    trace.id,
                    trace.ts,
                    trace.backend,
                    trace.model,
                    trace.endpoint,
                    i64::from(trace.stream),
                    i64::from(trace.cache_hit),
                    i64::from(trace.status_code),
                    trace.ttft_ms,
                    trace.total_ms,
                    trace.itl_p50_ms,
                    trace.itl_p95_ms,
                    i64::try_from(trace.prompt_tokens).unwrap_or(i64::MAX),
                    i64::try_from(trace.completion_tokens).unwrap_or(i64::MAX),
                    i64::from(trace.usage_estimated),
                    trace.tok_per_sec,
                    i64::from(trace.has_tool_calls),
                    trace.request_json,
                    trace.response_json,
                    trace.assembled_text,
                    trace.tool_calls_json,
                    trace.error_msg,
                ],
            )
            .map_err(|err| LlmtapError::Storage(format!("failed to insert trace: {err}")))?;
            Ok(())
        })
        .await
    }

    /// Fetches a single trace by ID.
    pub async fn get_trace(&self, trace_id: &str) -> Result<Option<StoredTrace>> {
        let trace_id = trace_id.to_string();
        self.run_read_blocking(move |conn| {
            conn.query_row(
                "SELECT id, ts, backend, model, endpoint, stream, cache_hit, status_code,
                        ttft_ms, total_ms, itl_p50_ms, itl_p95_ms,
                        prompt_tokens, completion_tokens, usage_estimated, tok_per_sec,
                        has_tool_calls, request_json, response_json, assembled_text,
                        tool_calls_json, error_msg
                 FROM traces WHERE id = ?1",
                params![trace_id],
                row_to_stored_trace,
            )
            .optional()
            .map_err(|err| LlmtapError::Storage(format!("failed to fetch trace: {err}")))
        })
        .await
    }

    /// Lists traces ordered newest-first with optional model and tool-call filters.
    pub async fn list_traces(&self, query: TraceQuery) -> Result<Vec<StoredTrace>> {
        self.run_read_blocking(move |conn| {
            let clamped_limit = query.limit.min(MAX_TRACE_LIST_LIMIT);
            let limit = i64::try_from(clamped_limit).unwrap_or(MAX_TRACE_LIST_LIMIT as i64);
            let sql = match (&query.model, query.tools_only) {
                (Some(_), true) => {
                    "SELECT id, ts, backend, model, endpoint, stream, cache_hit, status_code,
                            ttft_ms, total_ms, itl_p50_ms, itl_p95_ms,
                            prompt_tokens, completion_tokens, usage_estimated, tok_per_sec,
                            has_tool_calls, request_json, response_json, assembled_text,
                            tool_calls_json, error_msg
                     FROM traces
                     WHERE model = ?1 AND has_tool_calls = 1
                     ORDER BY ts DESC, rowid DESC
                     LIMIT ?2"
                }
                (Some(_), false) => {
                    "SELECT id, ts, backend, model, endpoint, stream, cache_hit, status_code,
                            ttft_ms, total_ms, itl_p50_ms, itl_p95_ms,
                            prompt_tokens, completion_tokens, usage_estimated, tok_per_sec,
                            has_tool_calls, request_json, response_json, assembled_text,
                            tool_calls_json, error_msg
                     FROM traces
                     WHERE model = ?1
                     ORDER BY ts DESC, rowid DESC
                     LIMIT ?2"
                }
                (None, true) => {
                    "SELECT id, ts, backend, model, endpoint, stream, cache_hit, status_code,
                            ttft_ms, total_ms, itl_p50_ms, itl_p95_ms,
                            prompt_tokens, completion_tokens, usage_estimated, tok_per_sec,
                            has_tool_calls, request_json, response_json, assembled_text,
                            tool_calls_json, error_msg
                     FROM traces
                     WHERE has_tool_calls = 1
                     ORDER BY ts DESC, rowid DESC
                     LIMIT ?1"
                }
                (None, false) => {
                    "SELECT id, ts, backend, model, endpoint, stream, cache_hit, status_code,
                            ttft_ms, total_ms, itl_p50_ms, itl_p95_ms,
                            prompt_tokens, completion_tokens, usage_estimated, tok_per_sec,
                            has_tool_calls, request_json, response_json, assembled_text,
                            tool_calls_json, error_msg
                     FROM traces
                     ORDER BY ts DESC, rowid DESC
                     LIMIT ?1"
                }
            };

            let mut stmt = conn.prepare(sql).map_err(|err| {
                LlmtapError::Storage(format!("failed to prepare trace list: {err}"))
            })?;
            let rows = match &query.model {
                Some(model) => stmt.query_map(params![model, limit], row_to_stored_trace),
                None => stmt.query_map(params![limit], row_to_stored_trace),
            }
            .map_err(|err| LlmtapError::Storage(format!("failed to query traces: {err}")))?;

            let mut results = Vec::new();
            for row in rows {
                results.push(row.map_err(|err| {
                    LlmtapError::Storage(format!("failed to decode trace: {err}"))
                })?);
            }
            Ok(results)
        })
        .await
    }

    /// Looks up a cached entry by key, enforcing `ttl_secs` expiry and updating `last_hit_at` /
    /// `hit_count` atomically on a hit.
    ///
    /// Keeps cache misses lock-free (pure WAL `SELECT`), then atomically updates and returns the
    /// live row via `UPDATE ... WHERE created_at > cutoff RETURNING ...` so rows concurrently
    /// deleted, evicted, or expired between read and update never produce phantom cache hits.
    pub async fn cache_get(&self, cache_key: &str, ttl_secs: u64) -> Result<Option<CacheEntry>> {
        let key = cache_key.to_string();
        let ttl_us = secs_to_micros_clamped(ttl_secs);

        if self.read_conn.is_some() {
            let key_for_read = key.clone();
            let exists: Option<i64> = self
                .run_read_blocking(move |conn| {
                    conn.query_row(
                        "SELECT created_at FROM cache WHERE cache_key = ?1",
                        params![key_for_read],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(|err| LlmtapError::Storage(format!("failed to query cache: {err}")))
                })
                .await?;
            if exists.is_none() {
                return Ok(None);
            }
        }

        self.run_blocking(move |conn| {
            let created_at: Option<i64> = conn
                .query_row(
                    "SELECT created_at FROM cache WHERE cache_key = ?1",
                    params![key],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| LlmtapError::Storage(format!("failed to query cache: {err}")))?;

            let Some(created_at) = created_at else {
                return Ok(None);
            };

            let now_us = monotonic_timestamp_us(&GLOBAL_LAST_TS_US);
            if ttl_secs == 0 {
                conn.execute("DELETE FROM cache WHERE cache_key = ?1", params![key])
                    .map_err(|err| {
                        LlmtapError::Storage(format!("failed to delete expired cache row: {err}"))
                    })?;
                return Ok(None);
            }

            let expired_cutoff = now_us.saturating_sub(ttl_us);
            if created_at <= expired_cutoff {
                conn.execute(
                    "DELETE FROM cache WHERE cache_key = ?1 AND created_at <= ?2",
                    params![key, expired_cutoff],
                )
                .map_err(|err| {
                    LlmtapError::Storage(format!("failed to delete expired cache row: {err}"))
                })?;
                return Ok(None);
            }

            let updated: Option<CacheEntry> = conn
                .query_row(
                    "UPDATE cache
                     SET last_hit_at = MAX(
                             last_hit_at,
                             ?1,
                             COALESCE((SELECT MAX(last_hit_at) FROM cache), 0) + 1
                         ),
                         hit_count = hit_count + 1
                     WHERE cache_key = ?2 AND created_at > ?3
                     RETURNING cache_key, model, is_stream, response_headers_json, payload_blob,
                               created_at, last_hit_at, hit_count",
                    params![now_us, key, expired_cutoff],
                    row_to_cache_entry,
                )
                .optional()
                .map_err(|err| {
                    LlmtapError::Storage(format!("failed to update cache hit stats: {err}"))
                })?;

            if updated.is_none() {
                let _ = conn.execute(
                    "DELETE FROM cache WHERE cache_key = ?1 AND created_at <= ?2",
                    params![key, expired_cutoff],
                );
            }
            Ok(updated)
        })
        .await
    }

    /// Inserts or updates a cache entry, purges expired rows, and evicts least-recently-hit rows
    /// (`last_hit_at ASC`) when total entries exceed `max_entries`.
    ///
    /// Expired entries are purged before the upsert so a post-expiry write starts fresh with
    /// `hit_count = 0`, whereas concurrent stampede writes to an already-live entry preserve
    /// accumulated `hit_count` and never move `last_hit_at` backwards. Timestamps are computed
    /// *after* acquiring SQLite's `IMMEDIATE` write lock so a writer waiting on contention never
    /// commits with a stale timestamp and self-evicts.
    #[allow(clippy::too_many_arguments)]
    pub async fn cache_put(
        &self,
        cache_key: String,
        model: String,
        is_stream: bool,
        response_headers_json: String,
        payload_blob: Vec<u8>,
        max_entries: usize,
        ttl_secs: u64,
    ) -> Result<()> {
        if max_entries == 0 || ttl_secs == 0 {
            return Ok(());
        }
        let ttl_us = secs_to_micros_clamped(ttl_secs);

        self.run_blocking(move |conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|err| LlmtapError::Storage(format!("failed to begin cache tx: {err}")))?;

            let now_us = monotonic_timestamp_us(&GLOBAL_LAST_TS_US);
            let expired_cutoff = now_us.saturating_sub(ttl_us);
            tx.execute(
                "DELETE FROM cache WHERE created_at <= ?1",
                params![expired_cutoff],
            )
            .map_err(|err| LlmtapError::Storage(format!("failed to purge expired cache: {err}")))?;

            let max_last_hit: i64 = tx
                .query_row(
                    "SELECT COALESCE(MAX(last_hit_at), 0) FROM cache",
                    [],
                    |row| row.get(0),
                )
                .map_err(|err| {
                    LlmtapError::Storage(format!("failed to read max last_hit_at: {err}"))
                })?;
            let last_hit_us = now_us.max(max_last_hit.saturating_add(1));

            tx.execute(
                "INSERT INTO cache (
                     cache_key, model, is_stream, response_headers_json, payload_blob,
                     created_at, last_hit_at, hit_count
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0)
                 ON CONFLICT(cache_key) DO UPDATE SET
                     model = excluded.model,
                     is_stream = excluded.is_stream,
                     response_headers_json = excluded.response_headers_json,
                     payload_blob = excluded.payload_blob,
                     created_at = excluded.created_at,
                     last_hit_at = MAX(cache.last_hit_at, excluded.last_hit_at)",
                params![
                    cache_key,
                    model,
                    i64::from(is_stream),
                    response_headers_json,
                    payload_blob,
                    now_us,
                    last_hit_us,
                ],
            )
            .map_err(|err| LlmtapError::Storage(format!("failed to insert cache entry: {err}")))?;

            let count: i64 = tx
                .query_row("SELECT COUNT(*) FROM cache", [], |row| row.get(0))
                .map_err(|err| {
                    LlmtapError::Storage(format!("failed to count cache rows: {err}"))
                })?;
            let max_i64 = i64::try_from(max_entries).unwrap_or(i64::MAX);
            if count > max_i64 {
                let to_evict = count - max_i64;
                tx.execute(
                    "DELETE FROM cache
                     WHERE cache_key IN (
                         SELECT cache_key FROM cache
                         ORDER BY last_hit_at ASC, created_at ASC, rowid ASC
                         LIMIT ?1
                     )",
                    params![to_evict],
                )
                .map_err(|err| {
                    LlmtapError::Storage(format!("failed to evict LRU cache rows: {err}"))
                })?;
            }

            tx.commit()
                .map_err(|err| LlmtapError::Storage(format!("failed to commit cache tx: {err}")))?;
            Ok(())
        })
        .await
    }

    /// Aggregates cache and trace statistics directly from SQLite.
    pub async fn cache_stats(&self) -> Result<CacheStats> {
        let db_path = self.path.clone();
        self.run_read_blocking(move |conn| {
            let (entries, stream_entries, total_hits, total_bytes): (i64, i64, i64, i64) = conn
                .query_row(
                    "SELECT
                         COUNT(*),
                         COALESCE(SUM(CASE WHEN is_stream != 0 THEN 1 ELSE 0 END), 0),
                         COALESCE(SUM(hit_count), 0),
                         COALESCE(SUM(LENGTH(payload_blob)), 0)
                     FROM cache",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )
                .map_err(|err| {
                    LlmtapError::Storage(format!("failed to read cache stats: {err}"))
                })?;

            let trace_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM traces", [], |row| row.get(0))
                .map_err(|err| LlmtapError::Storage(format!("failed to count traces: {err}")))?;

            let db_size_bytes = sqlite_total_disk_bytes(&db_path);

            Ok(CacheStats {
                entries: u64::try_from(entries).unwrap_or(0),
                stream_entries: u64::try_from(stream_entries).unwrap_or(0),
                total_hits: u64::try_from(total_hits).unwrap_or(0),
                total_bytes: u64::try_from(total_bytes).unwrap_or(0),
                trace_count: u64::try_from(trace_count).unwrap_or(0),
                db_size_bytes,
            })
        })
        .await
    }

    /// Deletes all cache entries (when `older_than_days` is `None`) or entries created at or before
    /// `now - older_than_days * 86_400s`. Returns the number of deleted entries.
    pub async fn cache_clear(&self, older_than_days: Option<u64>) -> Result<u64> {
        self.run_blocking(move |conn| {
            let now_us = monotonic_timestamp_us(&GLOBAL_LAST_TS_US);
            let deleted = match older_than_days {
                None => conn.execute("DELETE FROM cache", []),
                Some(days) => {
                    let window_secs = days.saturating_mul(86_400);
                    let window_us = secs_to_micros_clamped(window_secs);
                    let cutoff_us = now_us.saturating_sub(window_us);
                    conn.execute(
                        "DELETE FROM cache WHERE created_at <= ?1",
                        params![cutoff_us],
                    )
                }
            }
            .map_err(|err| LlmtapError::Storage(format!("failed to clear cache: {err}")))?;
            Ok(deleted as u64)
        })
        .await
    }
}

fn is_sqlite_busy_or_locked(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error {
                code: rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked,
                ..
            },
            _
        )
    )
}

fn configure_wal_and_schema(conn: &Connection) -> Result<()> {
    const MAX_INIT_ATTEMPTS: usize = 20;
    for attempt in 0..MAX_INIT_ATTEMPTS {
        let pragma_res = conn.execute_batch(
            "PRAGMA busy_timeout=5000;
             PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;",
        );
        match pragma_res {
            Ok(()) => break,
            Err(err) if is_sqlite_busy_or_locked(&err) && attempt + 1 < MAX_INIT_ATTEMPTS => {
                std::thread::sleep(std::time::Duration::from_millis(10 * (attempt as u64 + 1)));
            }
            Err(err) => {
                return Err(LlmtapError::Storage(format!(
                    "failed to configure WAL PRAGMAs: {err}"
                )));
            }
        }
    }

    for attempt in 0..MAX_INIT_ATTEMPTS {
        let schema_res = conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS traces (
                 id TEXT PRIMARY KEY,
                 ts TEXT NOT NULL,
                 backend TEXT NOT NULL,
                 model TEXT NOT NULL,
                 endpoint TEXT NOT NULL,
                 stream INTEGER NOT NULL,
                 cache_hit INTEGER NOT NULL,
                 status_code INTEGER NOT NULL,
                 ttft_ms REAL,
                 total_ms REAL NOT NULL,
                 itl_p50_ms REAL,
                 itl_p95_ms REAL,
                 prompt_tokens INTEGER NOT NULL,
                 completion_tokens INTEGER NOT NULL,
                 usage_estimated INTEGER NOT NULL,
                 tok_per_sec REAL,
                 has_tool_calls INTEGER NOT NULL,
                 request_json TEXT NOT NULL,
                 response_json TEXT,
                 assembled_text TEXT NOT NULL,
                 tool_calls_json TEXT,
                 error_msg TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces (ts DESC);
             CREATE INDEX IF NOT EXISTS idx_traces_model ON traces (model);
             CREATE INDEX IF NOT EXISTS idx_traces_model_ts ON traces (model, ts DESC);

             CREATE TABLE IF NOT EXISTS cache (
                 cache_key TEXT PRIMARY KEY,
                 model TEXT NOT NULL,
                 is_stream INTEGER NOT NULL,
                 response_headers_json TEXT NOT NULL,
                 payload_blob BLOB NOT NULL,
                 created_at INTEGER NOT NULL,
                 last_hit_at INTEGER NOT NULL,
                 hit_count INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_cache_last_hit_at ON cache (last_hit_at ASC);
             CREATE INDEX IF NOT EXISTS idx_cache_created_at ON cache (created_at ASC);",
        );
        match schema_res {
            Ok(()) => return Ok(()),
            Err(err) if is_sqlite_busy_or_locked(&err) && attempt + 1 < MAX_INIT_ATTEMPTS => {
                std::thread::sleep(std::time::Duration::from_millis(10 * (attempt as u64 + 1)));
            }
            Err(err) => {
                return Err(LlmtapError::Storage(format!(
                    "failed to initialize schema: {err}"
                )));
            }
        }
    }

    Ok(())
}

fn sqlite_total_disk_bytes(db_path: &Path) -> u64 {
    if db_path == Path::new(":memory:") {
        return 0;
    }
    let mut total = std::fs::metadata(db_path).map(|m| m.len()).unwrap_or(0);
    for suffix in ["-wal", "-shm"] {
        let mut sidecar = db_path.as_os_str().to_os_string();
        sidecar.push(suffix);
        total = total.saturating_add(
            std::fs::metadata(Path::new(&sidecar))
                .map(|m| m.len())
                .unwrap_or(0),
        );
    }
    total
}

fn row_to_stored_trace(row: &Row<'_>) -> rusqlite::Result<StoredTrace> {
    let status_i64: i64 = row.get(7)?;
    let prompt_tokens_i64: i64 = row.get(12)?;
    let completion_tokens_i64: i64 = row.get(13)?;

    Ok(StoredTrace {
        id: row.get(0)?,
        ts: row.get(1)?,
        backend: row.get(2)?,
        model: row.get(3)?,
        endpoint: row.get(4)?,
        stream: row.get::<_, i64>(5)? != 0,
        cache_hit: row.get::<_, i64>(6)? != 0,
        status_code: u16::try_from(status_i64).unwrap_or(0),
        ttft_ms: row.get(8)?,
        total_ms: row.get(9)?,
        itl_p50_ms: row.get(10)?,
        itl_p95_ms: row.get(11)?,
        prompt_tokens: u64::try_from(prompt_tokens_i64).unwrap_or(0),
        completion_tokens: u64::try_from(completion_tokens_i64).unwrap_or(0),
        usage_estimated: row.get::<_, i64>(14)? != 0,
        tok_per_sec: row.get(15)?,
        has_tool_calls: row.get::<_, i64>(16)? != 0,
        request_json: row.get(17)?,
        response_json: row.get(18)?,
        assembled_text: row.get(19)?,
        tool_calls_json: row.get(20)?,
        error_msg: row.get(21)?,
    })
}

fn row_to_cache_entry(row: &Row<'_>) -> rusqlite::Result<CacheEntry> {
    let hit_count_i64: i64 = row.get(7)?;
    Ok(CacheEntry {
        cache_key: row.get(0)?,
        model: row.get(1)?,
        is_stream: row.get::<_, i64>(2)? != 0,
        response_headers_json: row.get(3)?,
        payload_blob: row.get(4)?,
        created_at: row.get(5)?,
        last_hit_at: row.get(6)?,
        hit_count: u64::try_from(hit_count_i64).unwrap_or(0),
    })
}

fn secs_to_micros_clamped(secs: u64) -> i64 {
    i64::try_from(secs.saturating_mul(1_000_000)).unwrap_or(i64::MAX)
}

fn monotonic_timestamp_us(last_ts_us: &AtomicI64) -> i64 {
    let now_us = current_unix_micros();
    let mut prev = last_ts_us.load(Ordering::Relaxed);
    loop {
        let next = now_us.max(prev.saturating_add(1));
        match last_ts_us.compare_exchange_weak(prev, next, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(actual) => prev = actual,
        }
    }
}

fn current_unix_micros() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_micros()).ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_trace(id: &str, ts: &str, model: &str, has_tool_calls: bool) -> StoredTrace {
        StoredTrace {
            id: id.to_string(),
            ts: ts.to_string(),
            backend: "mock".to_string(),
            model: model.to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            stream: true,
            cache_hit: false,
            status_code: 200,
            ttft_ms: Some(82.5),
            total_ms: 210.25,
            itl_p50_ms: Some(24.0),
            itl_p95_ms: Some(31.5),
            prompt_tokens: 12,
            completion_tokens: 18,
            usage_estimated: true,
            tok_per_sec: Some(55.4),
            has_tool_calls,
            request_json: r#"{"model":"mock"}"#.to_string(),
            response_json: None,
            assembled_text: "hello world".to_string(),
            tool_calls_json: has_tool_calls.then(|| r#"[{"name":"get_weather"}]"#.to_string()),
            error_msg: None,
        }
    }

    #[tokio::test]
    async fn file_db_uses_wal_mode_and_round_trips_all_trace_columns() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("llmtap.db");
        let storage = Storage::open(&db_path).await.expect("open storage");

        let mode = storage.journal_mode().await.expect("journal_mode");
        assert_eq!(mode.to_lowercase(), "wal");

        let mut trace = sample_trace("t-1", "2026-12-27T12:00:01Z", "qwen2.5:1.5b", true);
        trace.response_json = Some(r#"{"id":"resp-1"}"#.to_string());
        trace.error_msg = Some("partial warning".to_string());
        storage.insert_trace(trace.clone()).await.expect("insert");

        let loaded = storage
            .get_trace("t-1")
            .await
            .expect("get")
            .expect("trace exists");
        assert_eq!(loaded, trace);
        assert!(storage.get_trace("missing").await.expect("get").is_none());

        let t2 = sample_trace("t-2", "2026-12-27T12:00:02Z", "qwen2.5:7b", false);
        storage.insert_trace(t2).await.expect("insert t2");

        let all = storage
            .list_traces(TraceQuery {
                limit: 10,
                model: None,
                tools_only: false,
            })
            .await
            .expect("list all");
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, "t-2");
        assert_eq!(all[1].id, "t-1");

        let filtered_model = storage
            .list_traces(TraceQuery {
                limit: 10,
                model: Some("qwen2.5:1.5b".to_string()),
                tools_only: false,
            })
            .await
            .expect("list model");
        assert_eq!(filtered_model.len(), 1);
        assert_eq!(filtered_model[0].id, "t-1");

        let filtered_tools = storage
            .list_traces(TraceQuery {
                limit: 10,
                model: None,
                tools_only: true,
            })
            .await
            .expect("list tools");
        assert_eq!(filtered_tools.len(), 1);
        assert_eq!(filtered_tools[0].id, "t-1");
    }

    #[tokio::test]
    async fn concurrent_trace_inserts_succeed_without_busy_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open(dir.path().join("concurrent.db"))
            .await
            .expect("open storage");

        let mut handles = Vec::new();
        for i in 0..20usize {
            let st = storage.clone();
            handles.push(tokio::spawn(async move {
                let trace = sample_trace(
                    &format!("trace-{i:02}"),
                    &format!("2026-12-27T12:00:{i:02}Z"),
                    "mock-fast",
                    i % 2 == 0,
                );
                st.insert_trace(trace).await.expect("concurrent insert");
            }));
        }
        for handle in handles {
            handle.await.expect("join");
        }

        let listed = storage
            .list_traces(TraceQuery {
                limit: 50,
                model: None,
                tools_only: false,
            })
            .await
            .expect("list");
        assert_eq!(listed.len(), 20);
    }

    #[test]
    fn canonical_json_and_cache_key_ignore_key_order_and_normalize_zero() {
        let a: Value = serde_json::from_str(
            r#"{"temperature": 0.0, "model": "alias-a", "messages": [{"content": "hi", "role": "user"}], "tools": [{"function": {"parameters": {"b": 2, "a": 1}, "name": "fn"}, "type": "function"}]}"#,
        )
        .expect("json a");
        let b: Value = serde_json::from_str(
            r#"{"tools": [{"type": "function", "function": {"name": "fn", "parameters": {"a": 1, "b": 2}}}], "messages": [{"role": "user", "content": "hi"}], "model": "alias-b", "temperature": 0}"#,
        )
        .expect("json b");

        assert_eq!(
            compute_cache_key("mock", "qwen2.5:1.5b", false, &a),
            compute_cache_key("mock", "qwen2.5:1.5b", false, &b),
        );
        // Changing stream flag, backend, model, or seed must produce distinct keys.
        assert_ne!(
            compute_cache_key("mock", "qwen2.5:1.5b", false, &a),
            compute_cache_key("mock", "qwen2.5:1.5b", true, &a),
        );
        assert_ne!(
            compute_cache_key("mock", "qwen2.5:1.5b", false, &a),
            compute_cache_key("other", "qwen2.5:1.5b", false, &a),
        );
        assert_ne!(
            compute_cache_key("mock", "qwen2.5:1.5b", false, &a),
            compute_cache_key("mock", "qwen2.5:7b", false, &a),
        );
        let c: Value = serde_json::from_str(r#"{"temperature": 0.0, "seed": 42, "messages": []}"#)
            .expect("json c");
        assert_ne!(
            compute_cache_key("mock", "qwen2.5:1.5b", false, &a),
            compute_cache_key("mock", "qwen2.5:1.5b", false, &c),
        );
    }

    #[test]
    fn cache_policy_matrix_respects_modes_temperature_seed_and_headers() {
        let mut empty = HeaderMap::new();
        let zero_temp: Value = serde_json::json!({"temperature": 0.0});
        let high_temp: Value = serde_json::json!({"temperature": 0.9});
        let seeded: Value = serde_json::json!({"temperature": 0.9, "seed": 7});

        assert_eq!(
            evaluate_cache_policy(CacheMode::Deterministic, &zero_temp, &empty),
            CacheDecision::UseCache
        );
        assert_eq!(
            evaluate_cache_policy(CacheMode::Deterministic, &seeded, &empty),
            CacheDecision::UseCache
        );
        assert_eq!(
            evaluate_cache_policy(CacheMode::Deterministic, &high_temp, &empty),
            CacheDecision::Bypass { header: "MISS" }
        );
        assert_eq!(
            evaluate_cache_policy(CacheMode::All, &high_temp, &empty),
            CacheDecision::UseCache
        );
        assert_eq!(
            evaluate_cache_policy(CacheMode::Off, &zero_temp, &empty),
            CacheDecision::Bypass { header: "BYPASS" }
        );

        empty.insert(HEADER_CACHE_FORCE, "1".parse().expect("header"));
        assert_eq!(
            evaluate_cache_policy(CacheMode::Deterministic, &high_temp, &empty),
            CacheDecision::UseCache
        );
        assert_eq!(
            evaluate_cache_policy(CacheMode::Off, &high_temp, &empty),
            CacheDecision::Bypass { header: "BYPASS" }
        );

        empty.insert(HEADER_CACHE_BYPASS, "1".parse().expect("header"));
        assert_eq!(
            evaluate_cache_policy(CacheMode::All, &zero_temp, &empty),
            CacheDecision::Bypass { header: "BYPASS" }
        );
        assert_eq!(
            evaluate_cache_policy(CacheMode::Deterministic, &zero_temp, &empty),
            CacheDecision::Bypass { header: "BYPASS" }
        );
    }

    #[tokio::test]
    async fn cache_ttl_lru_eviction_stats_and_clear_work_correctly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open(dir.path().join("cache.db"))
            .await
            .expect("open storage");

        // Insert A, B -> hit A -> insert C with max_entries=2 => evicts B, keeps A & C.
        storage
            .cache_put(
                "k-a".into(),
                "m1".into(),
                false,
                "{}".into(),
                b"aaa".to_vec(),
                2,
                3600,
            )
            .await
            .expect("put a");
        storage
            .cache_put(
                "k-b".into(),
                "m1".into(),
                true,
                "{}".into(),
                b"bbbb".to_vec(),
                2,
                3600,
            )
            .await
            .expect("put b");

        let hit_a = storage
            .cache_get("k-a", 3600)
            .await
            .expect("get a")
            .expect("hit a");
        assert_eq!(hit_a.hit_count, 1);
        assert_eq!(hit_a.payload_blob, b"aaa");

        storage
            .cache_put(
                "k-c".into(),
                "m1".into(),
                false,
                "{}".into(),
                b"ccccc".to_vec(),
                2,
                3600,
            )
            .await
            .expect("put c");

        assert!(storage
            .cache_get("k-b", 3600)
            .await
            .expect("get b")
            .is_none());
        assert!(storage
            .cache_get("k-a", 3600)
            .await
            .expect("get a")
            .is_some());
        assert!(storage
            .cache_get("k-c", 3600)
            .await
            .expect("get c")
            .is_some());

        let stats = storage.cache_stats().await.expect("stats");
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.total_hits, 3);
        assert_eq!(stats.total_bytes, 8);

        // Backdate k-a by 10 days and clear older than 7 days.
        let ten_days_us = 10i64 * 86_400 * 1_000_000;
        storage
            .run_blocking(move |conn| {
                conn.execute(
                    "UPDATE cache SET created_at = created_at - ?1 WHERE cache_key = 'k-a'",
                    params![ten_days_us],
                )
                .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                Ok(())
            })
            .await
            .expect("backdate k-a");

        // Confirm TTL expiry drops k-a on read when ttl is 1 hour.
        let cleared_old = storage.cache_clear(Some(7)).await.expect("clear old");
        assert_eq!(cleared_old, 1);
        assert!(storage
            .cache_get("k-a", 3600)
            .await
            .expect("get a")
            .is_none());
        assert!(storage
            .cache_get("k-c", 3600)
            .await
            .expect("get c")
            .is_some());

        let cleared_all = storage.cache_clear(None).await.expect("clear all");
        assert_eq!(cleared_all, 1);
        let after = storage.cache_stats().await.expect("stats after");
        assert_eq!(after.entries, 0);
    }

    #[tokio::test]
    async fn sqlite_schema_matches_spec_columns_verbatim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open(dir.path().join("schema.db"))
            .await
            .expect("open storage");

        let (trace_cols, cache_cols) = storage
            .run_blocking(|conn| {
                let mut t_stmt = conn
                    .prepare("PRAGMA table_info(traces)")
                    .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                let traces: Vec<String> = t_stmt
                    .query_map([], |row| row.get::<_, String>(1))
                    .map_err(|e| LlmtapError::Storage(e.to_string()))?
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|e| LlmtapError::Storage(e.to_string()))?;

                let mut c_stmt = conn
                    .prepare("PRAGMA table_info(cache)")
                    .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                let cache: Vec<String> = c_stmt
                    .query_map([], |row| row.get::<_, String>(1))
                    .map_err(|e| LlmtapError::Storage(e.to_string()))?
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|e| LlmtapError::Storage(e.to_string()))?;

                Ok((traces, cache))
            })
            .await
            .expect("pragma table_info");

        assert_eq!(
            trace_cols,
            vec![
                "id",
                "ts",
                "backend",
                "model",
                "endpoint",
                "stream",
                "cache_hit",
                "status_code",
                "ttft_ms",
                "total_ms",
                "itl_p50_ms",
                "itl_p95_ms",
                "prompt_tokens",
                "completion_tokens",
                "usage_estimated",
                "tok_per_sec",
                "has_tool_calls",
                "request_json",
                "response_json",
                "assembled_text",
                "tool_calls_json",
                "error_msg",
            ]
        );
        assert_eq!(
            cache_cols,
            vec![
                "cache_key",
                "model",
                "is_stream",
                "response_headers_json",
                "payload_blob",
                "created_at",
                "last_hit_at",
                "hit_count",
            ]
        );
    }

    #[test]
    fn embedding_cache_keys_isolate_dimensions_and_encoding_format() {
        let base = serde_json::json!({"input": "hello", "dimensions": 256});
        let diff_dim = serde_json::json!({"input": "hello", "dimensions": 512});
        let diff_fmt =
            serde_json::json!({"input": "hello", "dimensions": 256, "encoding_format": "base64"});

        let k_base = compute_cache_key("mock", "emb-m", false, &base);
        let k_dim = compute_cache_key("mock", "emb-m", false, &diff_dim);
        let k_fmt = compute_cache_key("mock", "emb-m", false, &diff_fmt);

        assert_ne!(k_base, k_dim);
        assert_ne!(k_base, k_fmt);
        assert_ne!(k_dim, k_fmt);
    }

    #[tokio::test]
    async fn concurrent_multi_connection_open_and_io_never_returns_sqlite_busy() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("multi_open.db");

        let mut handles = Vec::new();
        for i in 0..16usize {
            let path = db_path.clone();
            handles.push(tokio::spawn(async move {
                let st = Storage::open(&path)
                    .await
                    .unwrap_or_else(|e| panic!("open #{i} failed: {e}"));
                let trace = sample_trace(
                    &format!("multi-{i:02}"),
                    &format!("2026-12-28T00:00:{i:02}Z"),
                    "mock-fast",
                    false,
                );
                st.insert_trace(trace)
                    .await
                    .unwrap_or_else(|e| panic!("insert #{i} failed: {e}"));
                st.cache_put(
                    format!("key-{i}"),
                    "mock-fast".to_string(),
                    false,
                    "{}".to_string(),
                    b"val".to_vec(),
                    64,
                    3600,
                )
                .await
                .unwrap_or_else(|e| panic!("put #{i} failed: {e}"));
                let hit = st
                    .cache_get(&format!("key-{i}"), 3600)
                    .await
                    .unwrap_or_else(|e| panic!("get #{i} failed: {e}"))
                    .expect("hit exists");
                assert_eq!(hit.hit_count, 1);
            }));
        }
        for h in handles {
            h.await.expect("join");
        }

        let verifier = Storage::open(&db_path).await.expect("reopen");
        assert_eq!(
            verifier.journal_mode().await.expect("wal").to_lowercase(),
            "wal"
        );
        let stats = verifier.cache_stats().await.expect("stats");
        assert_eq!(stats.trace_count, 16);
        assert_eq!(stats.entries, 16);
        assert_eq!(stats.total_hits, 16);
    }

    #[tokio::test]
    async fn cache_put_preserves_hit_count_on_unexpired_upsert_and_resets_after_expiry() {
        let dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open(dir.path().join("stampede.db"))
            .await
            .expect("open storage");

        storage
            .cache_put(
                "k-hot".into(),
                "m1".into(),
                false,
                "{}".into(),
                b"v1".to_vec(),
                10,
                3600,
            )
            .await
            .expect("initial put");

        for expected in 1..=5u64 {
            let hit = storage
                .cache_get("k-hot", 3600)
                .await
                .expect("get")
                .expect("present");
            assert_eq!(hit.hit_count, expected);
        }

        // Simulate a concurrent in-flight miss finishing after 5 cache hits already landed.
        storage
            .cache_put(
                "k-hot".into(),
                "m1".into(),
                false,
                "{}".into(),
                b"v2".to_vec(),
                10,
                3600,
            )
            .await
            .expect("stampede upsert");

        let stats = storage.cache_stats().await.expect("stats after upsert");
        assert_eq!(stats.entries, 1);
        assert_eq!(
            stats.total_hits, 5,
            "concurrent upsert on unexpired entry must preserve accumulated hit_count"
        );
        let after = storage
            .cache_get("k-hot", 3600)
            .await
            .expect("get after upsert")
            .expect("present");
        assert_eq!(after.hit_count, 6);
        assert_eq!(after.payload_blob, b"v2");

        // Backdate entry past TTL and put again -> expired row is purged first so hit_count resets to 0.
        let two_hours_us = 2i64 * 3600 * 1_000_000;
        storage
            .run_blocking(move |conn| {
                conn.execute(
                    "UPDATE cache SET created_at = created_at - ?1 WHERE cache_key = 'k-hot'",
                    params![two_hours_us],
                )
                .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                Ok(())
            })
            .await
            .expect("backdate");

        storage
            .cache_put(
                "k-hot".into(),
                "m1".into(),
                false,
                "{}".into(),
                b"v3".to_vec(),
                10,
                3600,
            )
            .await
            .expect("post-expiry put");

        let stats_post_expiry = storage.cache_stats().await.expect("stats post expiry");
        assert_eq!(stats_post_expiry.entries, 1);
        assert_eq!(
            stats_post_expiry.total_hits, 0,
            "re-inserting after TTL expiry must start fresh with hit_count = 0"
        );
    }

    #[tokio::test]
    async fn cache_get_never_returns_phantom_hit_when_deleted_between_select_and_update() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("phantom_hit.db");
        let reader = Storage::open(&db_path).await.expect("open reader");
        let writer = Storage::open(&db_path).await.expect("open writer");

        writer
            .cache_put(
                "k-delete-race".into(),
                "m1".into(),
                false,
                "{}".into(),
                b"v1".to_vec(),
                10,
                3600,
            )
            .await
            .expect("seed");

        // Hold an IMMEDIATE write transaction deleting `k-delete-race` while WAL reader `SELECT`
        // still sees the pre-commit snapshot, then commit so reader's `UPDATE` runs after delete.
        let (locked_tx, locked_rx) = tokio::sync::oneshot::channel::<()>();
        let writer_task = tokio::spawn(async move {
            writer
                .run_blocking(move |conn| {
                    let tx = conn
                        .transaction_with_behavior(TransactionBehavior::Immediate)
                        .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                    tx.execute("DELETE FROM cache WHERE cache_key = 'k-delete-race'", [])
                        .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                    let _ = locked_tx.send(());
                    std::thread::sleep(std::time::Duration::from_millis(80));
                    tx.commit()
                        .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                    Ok(())
                })
                .await
                .expect("writer tx commits");
        });

        locked_rx.await.expect("writer acquired write lock");
        let res = reader
            .cache_get("k-delete-race", 3600)
            .await
            .expect("cache_get ok");
        writer_task.await.expect("writer join");

        assert!(
            res.is_none(),
            "cache_get must return None (MISS) when row was concurrently deleted before UPDATE, got {res:?}"
        );
    }

    #[tokio::test]
    async fn cache_put_computes_timestamp_after_lock_so_writer_never_self_evicts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("self_evict.db");
        let conn_a = Storage::open(&db_path).await.expect("open conn_a");
        let conn_b = Storage::open(&db_path).await.expect("open conn_b");

        // Hold an IMMEDIATE write transaction on conn_b, wait 60ms so conn_a enters cache_put
        // and blocks on BEGIN IMMEDIATE, then insert `k-older` with a fresh timestamp and commit.
        // Because conn_a commits AFTER conn_b with max_entries=1, `k-newer` MUST win and NOT
        // self-evict due to a stale pre-lock timestamp.
        let (locked_tx, locked_rx) = tokio::sync::oneshot::channel::<()>();
        let conn_b_task = tokio::spawn(async move {
            conn_b
                .run_blocking(move |conn| {
                    let tx = conn
                        .transaction_with_behavior(TransactionBehavior::Immediate)
                        .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                    let _ = locked_tx.send(());
                    std::thread::sleep(std::time::Duration::from_millis(60));
                    let ts_b = current_unix_micros();
                    tx.execute(
                        "INSERT INTO cache (
                             cache_key, model, is_stream, response_headers_json, payload_blob,
                             created_at, last_hit_at, hit_count
                         ) VALUES ('k-older', 'm1', 0, '{}', X'01', ?1, ?1, 0)",
                        params![ts_b],
                    )
                    .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                    tx.commit()
                        .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                    Ok(())
                })
                .await
                .expect("conn_b commit");
        });

        locked_rx.await.expect("conn_b holds write lock");
        conn_a
            .cache_put(
                "k-newer".into(),
                "m1".into(),
                false,
                "{}".into(),
                b"new".to_vec(),
                1,
                3600,
            )
            .await
            .expect("conn_a put succeeds");
        conn_b_task.await.expect("conn_b join");

        let newer = conn_a
            .cache_get("k-newer", 3600)
            .await
            .expect("get k-newer");
        assert!(
            newer.is_some(),
            "later-committing cache_put must not evict its own freshly written key due to stale pre-lock timestamp"
        );
    }

    #[test]
    fn canonical_json_does_not_collide_at_i64_max_f64_boundary() {
        let max_i64: Value = serde_json::from_str("9223372036854775807").expect("i64 max");
        let two_pow_63_float: Value =
            serde_json::from_str("9223372036854775808.0").expect("2^63 float");
        assert_ne!(
            canonical_json_string(&max_i64),
            canonical_json_string(&two_pow_63_float),
            "2^63 float must not saturate to i64::MAX in canonical JSON"
        );
    }

    #[tokio::test]
    async fn wal_reads_succeed_without_blocking_while_writer_mutex_is_held() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("wal_read_split.db");
        let storage = Storage::open(&db_path).await.expect("open storage");

        let trace = sample_trace("t-wal", "2026-12-28T01:00:00Z", "mock-fast", false);
        storage.insert_trace(trace.clone()).await.expect("insert");
        storage
            .cache_put(
                "k-wal".into(),
                "mock-fast".into(),
                false,
                "{}".into(),
                b"hello".to_vec(),
                10,
                3600,
            )
            .await
            .expect("cache_put");

        // Hold the writer mutex on a separate OS thread while running concurrent reads.
        let writer_conn = Arc::clone(&storage.conn);
        let (locked_tx, locked_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let _guard = writer_conn.lock().expect("lock writer mutex");
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
        locked_rx.recv().expect("writer mutex acquired");

        let read_res = tokio::time::timeout(std::time::Duration::from_secs(1), async {
            let loaded = storage.get_trace("t-wal").await?.expect("trace exists");
            assert_eq!(loaded.id, trace.id);

            let listed = storage
                .list_traces(TraceQuery {
                    limit: usize::MAX,
                    model: Some("mock-fast".to_string()),
                    tools_only: false,
                })
                .await?;
            assert_eq!(listed.len(), 1);

            let stats = storage.cache_stats().await?;
            assert_eq!(stats.trace_count, 1);
            assert_eq!(stats.entries, 1);

            let miss = storage.cache_get("missing-key", 3600).await?;
            assert!(miss.is_none());
            Ok::<(), LlmtapError>(())
        })
        .await;

        let _ = release_tx.send(());
        holder.join().expect("holder thread joined");

        read_res
            .expect("WAL reads must not block behind writer mutex")
            .expect("WAL reads succeeded");
    }

    #[tokio::test]
    async fn schema_creates_composite_model_ts_index() {
        let dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open(dir.path().join("idx.db"))
            .await
            .expect("open");
        let has_idx: bool = storage
            .run_read_blocking(|conn| {
                let count: i64 = conn
                    .query_row(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_traces_model_ts'",
                        [],
                        |row| row.get(0),
                    )
                    .map_err(|e| LlmtapError::Storage(e.to_string()))?;
                Ok(count == 1)
            })
            .await
            .expect("query sqlite_master");
        assert!(has_idx, "expected idx_traces_model_ts index to exist");
    }
}

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};

use crate::error::{LlmtapError, Result};
use crate::proxy::CompletedTrace;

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

/// Embedded SQLite WAL-mode persistence layer for request traces and deterministic cache entries.
///
/// All blocking SQLite operations are executed inside `tokio::task::spawn_blocking` so Tokio
/// worker threads never block.
#[derive(Clone)]
pub struct Storage {
    path: PathBuf,
    conn: Arc<Mutex<Connection>>,
    last_ts_us: Arc<AtomicI64>,
}

impl Storage {
    /// Opens (or initializes) the SQLite store synchronously with WAL mode and schema setup.
    pub fn open_sync(path: &Path) -> Result<Self> {
        let conn = if path == Path::new(":memory:") {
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

        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA busy_timeout=5000;
             PRAGMA synchronous=NORMAL;",
        )
        .map_err(|err| LlmtapError::Storage(format!("failed to configure WAL PRAGMAs: {err}")))?;

        conn.execute_batch(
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
        )
        .map_err(|err| LlmtapError::Storage(format!("failed to initialize schema: {err}")))?;

        Ok(Self {
            path: path.to_path_buf(),
            conn: Arc::new(Mutex::new(conn)),
            last_ts_us: Arc::new(AtomicI64::new(0)),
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
        let now_us = current_unix_micros();
        let mut prev = self.last_ts_us.load(Ordering::Relaxed);
        loop {
            let next = now_us.max(prev.saturating_add(1));
            match self.last_ts_us.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return next,
                Err(actual) => prev = actual,
            }
        }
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
        self.run_blocking(move |conn| {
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
        self.run_blocking(move |conn| {
            let limit = i64::try_from(query.limit).unwrap_or(i64::MAX);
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
}

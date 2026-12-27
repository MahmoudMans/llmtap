# AGENTS.md — `llmtap` Autonomous Engineering Rules

## 1. Zero-Interaction Autonomy
- Never ask the user clarifying questions, never pause for plan confirmation, and never invoke interactive Q&A or brainstorming interviews.
- If a detail in `SPEC.md` is underspecified, pick the cleanest spec-compliant default, document the choice concisely in code comments or the commit message, and proceed immediately.

## 2. Git & Commit Discipline
- Commit locally after every completed feature or sub-feature using Conventional Commits (`feat(scope): ...`, `fix(scope): ...`, `test(scope): ...`, `docs(scope): ...`, `chore(scope): ...`).
- Never run `git push`.
- Never leave uncommitted changes at the end of a milestone.

## 3. Mandatory Pre-Commit Quality Gate
Before every git commit (once Rust code compiles), run and ensure all three pass with zero errors and zero warnings:
```bash
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## 4. Toolchain Environment
- Rust (`rustc`, `cargo`, `clippy`, `rustfmt`) is installed via Homebrew rustup at `/opt/homebrew/opt/rustup/bin`. Prefix shell commands invoking `cargo`/`rustc` with `export PATH="/opt/homebrew/opt/rustup/bin:$PATH" && ...`.

## 5. Rust & Architecture Guardrails
- Use `edition = "2021"` and license `"MIT OR Apache-2.0"` per `SPEC.md` Section 2.
- Declare modules only in `src/lib.rs` and import from `llmtap::...` in `src/main.rs` (never duplicate `mod` declarations).
- SQLite (`rusqlite`, bundled) MUST run in WAL mode (`PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000; PRAGMA synchronous=NORMAL;`) with all DB I/O offloaded via `tokio::task::spawn_blocking` (or a dedicated actor thread) so Tokio worker threads never block.
- Zero-buffering SSE streaming: inspect upstream HTTP status first (for pre-byte failover), then stream chunks immediately downstream via `axum::body::Body::from_stream` while teeing a copy to the incremental UTF-8/line-safe SSE parser. Never buffer the full SSE stream before sending bytes to the client.
- Canonical cache keys must recursively sort JSON object keys explicitly before SHA-256 hashing.
- In TUI mode (`ratatui`), never log to stdout/stderr, never block Tokio worker threads with `crossterm::event::poll/read`, and always install a panic hook that restores terminal state.
- Loopback guard: refuse any non-loopback bind IP (`!addr.ip().is_loopback()`, including `0.0.0.0` and `::`) unless `--allow-lan` is explicitly passed.
- Avoid `.unwrap()` / `.expect()` panics on untrusted inputs and use safe UTF-8 char-boundary slicing everywhere.

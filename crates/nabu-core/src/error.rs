//! Crate error type and `Result` alias.

use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("validation error: {0}")]
    Validation(String),
    /// A resource addressed by an exact key was absent. Carries the resource
    /// kind and the key so downstream crates classify not-found by matching the
    /// variant rather than by sniffing message text.
    #[error("{0}")]
    NotFound(NotFound),
    #[error("home directory could not be resolved; set --home or NABU_HOME")]
    HomeUnavailable,
    #[error("filesystem error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("sqlite error at {path}: {source}")]
    Sqlite {
        path: PathBuf,
        #[source]
        source: rusqlite::Error,
    },
    /// A maintenance step needs more free disk space than the volume has.
    /// Raised before the step changes anything.
    #[error(
        "not enough free disk space at {path}: reclaim needs {required_bytes} bytes, {available_bytes} are available"
    )]
    InsufficientDiskSpace {
        path: PathBuf,
        required_bytes: u64,
        available_bytes: u64,
    },
    /// Another nabu process held the schema setup lock longer than callers
    /// wait, for example while it migrates a large store. Nothing was
    /// changed; a later call can succeed.
    #[error(
        "index at {path} is busy: another nabu process is setting up its schema (waited {waited:?})"
    )]
    IndexBusy {
        path: PathBuf,
        waited: std::time::Duration,
    },
    #[error("semantic search unavailable: {0}")]
    SemanticUnavailable(String),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("time formatting error: {0}")]
    TimeFormat(#[from] time::error::Format),
}

/// What was looked up, and by which key, when a not-found lookup failed. Each
/// variant's `Display` reproduces the exact human-facing message the lookup
/// sites previously built inline, so CLI/text output is byte-for-byte unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotFound {
    /// No `sessions` row for `tool`/`session_id`.
    Session { tool: String, session_id: String },
    /// No indexed event for `tool`/`session_id`.
    Event { tool: String, session_id: String },
    /// No raw JSONL line `line` in the capture file at `path`.
    RawLine { line: i64, path: PathBuf },
    /// No captured memory file for `tool` under `project` with `name`.
    Memory {
        tool: String,
        project: Option<String>,
        name: String,
    },
}

impl std::fmt::Display for NotFound {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotFound::Session { tool, session_id } => {
                write!(formatter, "session not found for {tool}:{session_id}")
            }
            NotFound::Event { tool, session_id } => {
                write!(formatter, "event not found for {tool}:{session_id}")
            }
            NotFound::RawLine { line, path } => {
                write!(formatter, "raw line {line} not found in {}", path.display())
            }
            NotFound::Memory {
                tool,
                project,
                name,
            } => match project {
                Some(project) => write!(
                    formatter,
                    "memory file not found for {tool}:{project}:{name}"
                ),
                None => write!(formatter, "memory file not found for {tool}:{name}"),
            },
        }
    }
}

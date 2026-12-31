//! SQLite database lifecycle: schema initialization and migration, connection
//! opening, FTS (re)build, and the single process-global sqlite-vec extension
//! registration (hard constraint: registered in exactly one place).

use crate::document::MAX_STORED_PATH_BYTES;
use crate::provenance::extract_refs;
use crate::{
    chmod, payload_for_raw_pointer, set_if_exists, CanonicalType, Error, IndexedDocuments, Result,
    SQLITE_SCHEMA,
};
use fs2::FileExt;
use rusqlite::{Connection, OptionalExtension, Transaction};
use std::fs::{File, OpenOptions};
use std::path::Path;
use std::str::FromStr;
use std::time::{Duration, Instant};

pub(crate) const EVENTS_FTS_SCHEMA: &str = r#"
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
  user_text,
  assistant_text,
  tool_intent,
  tool_output,
  metadata_text,
  tool UNINDEXED,
  session_id UNINDEXED,
  canonical_type UNINDEXED,
  raw_file UNINDEXED,
  raw_line UNINDEXED,
  raw_offset UNINDEXED,
  content=''
);
"#;
#[cfg(feature = "semantic")]
const SEMANTIC_VECTOR_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS vector_units (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  unit_kind TEXT NOT NULL CHECK (unit_kind IN ('user_text', 'assistant_text', 'tool_intent', 'metadata_text')),
  unit_index INTEGER NOT NULL DEFAULT 0,
  text_hash TEXT NOT NULL,
  raw_file TEXT NOT NULL,
  raw_line INTEGER,
  raw_offset INTEGER,
  created_at TEXT NOT NULL,
  UNIQUE (event_id, unit_kind, unit_index, text_hash),
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS vector_unit_texts (
  text_hash TEXT PRIMARY KEY,
  text TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS vector_unit_embeddings USING vec0(
  unit_id INTEGER PRIMARY KEY,
  embedding FLOAT[256] distance_metric=cosine
);

CREATE INDEX IF NOT EXISTS idx_vector_units_event ON vector_units(event_id);
CREATE INDEX IF NOT EXISTS idx_vector_units_tool_session ON vector_units(tool, session_id);
"#;

pub(crate) fn table_count(conn: &Connection, db_path: &Path, table: &str) -> Result<i64> {
    let table = checked_sql_identifier(table)?;
    conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
        row.get(0)
    })
    .map_err(|source| Error::Sqlite {
        path: db_path.to_path_buf(),
        source,
    })
}

pub(crate) fn table_exists(conn: &Connection, db_path: &Path, table: &str) -> Result<bool> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?1)",
        [table],
        |row| row.get::<_, i64>(0),
    )
    .map(|value| value != 0)
    .map_err(|source| Error::Sqlite {
        path: db_path.to_path_buf(),
        source,
    })
}

/// How long SQLite waits on a busy/locked `harness.db` before failing. Must
/// cover a concurrent `index --once` write transaction (hook-triggered
/// background index holds a write txn for the whole pass). 5s was too short
/// and made wizard backfill scans fail with "database is locked".
const INDEX_BUSY_TIMEOUT_MS: u32 = 30_000;

/// Apply connection PRAGMAs shared by init and open. `busy_timeout` is set via
/// the rusqlite API (milliseconds) so it is not lost if the batch is split.
fn configure_index_connection(conn: &Connection, path: &Path) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_millis(
        INDEX_BUSY_TIMEOUT_MS as u64,
    ))
    .map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })?;
    conn.execute_batch(
        "PRAGMA foreign_keys = ON;
         PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;",
    )
    .map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

fn is_sqlite_busy(error: &rusqlite::Error) -> bool {
    matches!(
        error,
        rusqlite::Error::SqliteFailure(code, _) if matches!(
            code.code,
            rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
        )
    )
}

/// File next to `harness.db` whose exclusive lock serializes the schema
/// setup of [`initialize_database`] across processes.
const INIT_LOCK_FILE_NAME: &str = ".init.lock";

/// Longest time [`initialize_database`] waits for another process's schema
/// setup, for example the first-open migration of a large store. Equal to the
/// SQLite busy timeout: a caller waits as long for setup as for a write.
const INIT_LOCK_WAIT: Duration = Duration::from_millis(INDEX_BUSY_TIMEOUT_MS as u64);

/// Interval between attempts to take the init lock.
const INIT_LOCK_POLL: Duration = Duration::from_millis(100);

/// `PRAGMA user_version` that [`initialize_database`] writes as its last step.
/// A store with this value has every setup step of this version, so later
/// calls only read it. Raise it when a setup step is added that existing
/// stores must run. Versions before 0.1.12 wrote 1; 2 is 0.1.12 and 0.1.13;
/// 3 adds `batch_renders`, `batch_render_calls`, and
/// `idx_events_tool_invocation` (`schema.sql`); 4 adds the `checkpoints`
/// columns `last_line_start_offset` and `last_line_number`.
pub(crate) const SCHEMA_GENERATION: i64 = 4;

/// Create or upgrade the schema of the database at `path`.
///
/// A store whose `user_version` is [`SCHEMA_GENERATION`] needs no setup: the
/// call reads that value and does not take the init lock or write, so it never
/// waits for another writer. Otherwise it takes the exclusive init lock
/// ([`INIT_LOCK_FILE_NAME`]), waits for it at most [`INIT_LOCK_WAIT`], and runs
/// the full setup. Processes that start on one home at once (a Codex `Stop`
/// hook starts `index --once` and a rollout import together) then run the
/// setup one after another: interleaved schema writes made SQLite answer one of
/// them with an immediate `database is locked`.
///
/// Fails with [`Error::IndexBusy`] when another process holds the init lock
/// longer than [`INIT_LOCK_WAIT`]; nothing was changed. Callers run it before
/// they open another connection to the database, so the file lock cannot wait
/// on a SQLite lock of the same process.
pub(crate) fn initialize_database(path: &Path) -> Result<()> {
    initialize_database_with_lock_wait(path, INIT_LOCK_WAIT)
}

/// [`initialize_database`] with the init lock wait as a parameter.
fn initialize_database_with_lock_wait(path: &Path, lock_wait: Duration) -> Result<()> {
    if store_is_current(path)? {
        return finish_current_store(path);
    }
    let _init_lock = lock_initialization(path, lock_wait)?;
    if store_is_current(path)? {
        return finish_current_store(path);
    }
    initialize_database_locked(path)
}

/// Whether the database at `path` exists and its `user_version` is
/// [`SCHEMA_GENERATION`]. Reads only; a missing file is not current.
fn store_is_current(path: &Path) -> Result<bool> {
    if !path.exists() {
        return Ok(false);
    }
    let conn = Connection::open(path).map_err(sqlite_error(path))?;
    conn.busy_timeout(Duration::from_millis(INDEX_BUSY_TIMEOUT_MS as u64))
        .map_err(sqlite_error(path))?;
    let user_version: i64 = conn
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .map_err(sqlite_error(path))?;
    Ok(user_version == SCHEMA_GENERATION)
}

/// The steps a current store still runs: the vector schema, which depends on
/// the build (a store set up by a build without `semantic` has no vector
/// tables), and the file modes. Neither writes to a store that has them.
fn finish_current_store(path: &Path) -> Result<()> {
    register_semantic_extension_if_enabled();
    let conn = Connection::open(path).map_err(sqlite_error(path))?;
    configure_index_connection(&conn, path)?;
    ensure_semantic_vector_schema(&conn, path)?;
    drop(conn);
    restrict_database_file_modes(path)
}

/// Set mode 0600 on `harness.db` and its WAL and shared-memory files.
fn restrict_database_file_modes(path: &Path) -> Result<()> {
    chmod(path, 0o600)?;
    set_if_exists(&path.with_file_name("harness.db-wal"), 0o600)?;
    set_if_exists(&path.with_file_name("harness.db-shm"), 0o600)
}

/// Open the init lock file next to `db_path` and take its exclusive lock,
/// trying every [`INIT_LOCK_POLL`] for at most `lock_wait`. The lock is
/// released when the returned file drops. Fails with [`Error::IndexBusy`]
/// when the wait ends without the lock.
fn lock_initialization(db_path: &Path, lock_wait: Duration) -> Result<File> {
    let lock_path = db_path.with_file_name(INIT_LOCK_FILE_NAME);
    let io_error = |source| Error::Io {
        path: lock_path.clone(),
        source,
    };
    let lock_file = OpenOptions::new()
        .create(true)
        // Lock sentinel: content is never written, so do not truncate.
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(io_error)?;
    chmod(&lock_path, 0o600)?;
    let started = Instant::now();
    loop {
        match lock_file.try_lock_exclusive() {
            Ok(()) => return Ok(lock_file),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                let waited = started.elapsed();
                if waited >= lock_wait {
                    return Err(Error::IndexBusy {
                        path: lock_path,
                        waited,
                    });
                }
                std::thread::sleep(INIT_LOCK_POLL.min(lock_wait - waited));
            }
            Err(source) => return Err(io_error(source)),
        }
    }
}

fn initialize_database_locked(path: &Path) -> Result<()> {
    register_semantic_extension_if_enabled();
    let mut conn = Connection::open(path).map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })?;

    configure_index_connection(&conn, path)?;

    conn.execute_batch(SQLITE_SCHEMA)
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    ensure_checkpoint_schema(&conn, path)?;
    ensure_events_schema(&mut conn, path)?;
    ensure_memory_event_schema(&mut conn, path)?;
    ensure_tool_pi_schema(&mut conn, path)?;
    ensure_unclassified_event_schema(&mut conn, path)?;
    ensure_events_fts_schema(&mut conn, path)?;
    ensure_all_schema_indexes(&conn, path)?;
    ensure_event_refs_schema(&mut conn, path)?;
    ensure_user_only_message_text_schema(&mut conn, path)?;
    ensure_bounded_file_paths(&mut conn, path)?;
    ensure_commit_refs_without_uuid_parts(&mut conn, path)?;
    ensure_memories_schema(&conn, path)?;
    ensure_semantic_vector_schema(&conn, path)?;
    conn.execute_batch(&format!(
        "INSERT OR IGNORE INTO schema_migrations(version, name, applied_at)
         VALUES (1, 'initial_schema', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));
         PRAGMA user_version = {SCHEMA_GENERATION};"
    ))
    .map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })?;

    drop(conn);

    restrict_database_file_modes(path)
}

pub(crate) fn open_index(path: &Path) -> Result<Connection> {
    register_semantic_extension_if_enabled();
    // Retry a few times when another nabu process (usually background
    // `index --once --single-flight` after a hook) holds a write transaction.
    // busy_timeout covers short waits inside SQLite; outer retries cover the
    // case where open/migrate itself loses the race after the timeout window.
    const ATTEMPTS: u32 = 4;
    let mut last_error = None;
    for attempt in 0..ATTEMPTS {
        match try_open_index(path) {
            Ok(conn) => return Ok(conn),
            Err(Error::Sqlite { path, source }) if is_sqlite_busy(&source) => {
                last_error = Some(Error::Sqlite { path, source });
                if attempt + 1 < ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(
                        250 * u64::from(attempt + 1),
                    ));
                    continue;
                }
            }
            Err(error) => return Err(error),
        }
    }
    Err(last_error.expect("ATTEMPTS >= 1"))
}

fn try_open_index(path: &Path) -> Result<Connection> {
    let mut conn = Connection::open(path).map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })?;
    configure_index_connection(&conn, path)?;
    ensure_checkpoint_schema(&conn, path)?;
    ensure_events_schema(&mut conn, path)?;
    ensure_memory_event_schema(&mut conn, path)?;
    ensure_tool_pi_schema(&mut conn, path)?;
    ensure_unclassified_event_schema(&mut conn, path)?;
    ensure_events_fts_schema(&mut conn, path)?;
    ensure_all_schema_indexes(&conn, path)?;
    ensure_event_refs_schema(&mut conn, path)?;
    // Migrations 5-7 can take minutes on a large store, so they run only in
    // initialize_database, under the init lock with a bounded wait. A read
    // path that opens an older store reads it in its older shape.
    ensure_memories_schema(&conn, path)?;
    Ok(conn)
}

fn ensure_events_schema(conn: &mut Connection, path: &Path) -> Result<()> {
    ensure_table_column(conn, path, "events", "tool_invocation_id", "TEXT")
}

/// The events-table definition the memory migration (v2) rebuilds into. This
/// is the post-memory, **pre-pi** shape: the pi migration (v3) rebuilds events
/// again from [`EVENTS_TABLE_WITH_PI`], so a pre-memory DB upgrading now runs
/// v2 then v3 in sequence and each leaves its exact version's state. The CHECK
/// constraints must match `schema.sql` minus pi; keep both in sync.
const EVENTS_TABLE_WITH_MEMORY: &str = r#"
CREATE TABLE events_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode')),
  session_id TEXT NOT NULL,
  dedupe_key TEXT NOT NULL UNIQUE,
  schema_version INTEGER NOT NULL,
  captured_at TEXT NOT NULL,
  tool_version TEXT,
  turn_id TEXT,
  message_id TEXT,
  project_root TEXT,
  cwd TEXT,
  source TEXT NOT NULL CHECK (
    source IN (
      'hook',
      'event_stream',
      'transcript_tail',
      'sdk_session_store',
      'backfill',
      'exec_json',
      'app_server',
      'memory_sync'
    )
  ),
  source_event_type TEXT NOT NULL,
  source_event_id TEXT,
  tool_invocation_id TEXT,
  canonical_type TEXT NOT NULL CHECK (
    canonical_type IN (
      'session.started',
      'session.resumed',
      'session.ended',
      'user.message',
      'assistant.delta',
      'assistant.message',
      'tool.call',
      'tool.result',
      'permission.requested',
      'permission.replied',
      'file.changed',
      'compaction.before',
      'compaction.after',
      'source.discontinuity',
      'error',
      'memory.file'
    )
  ),
  sequence INTEGER,
  raw_file TEXT NOT NULL,
  raw_line INTEGER,
  raw_offset INTEGER,
  payload_json TEXT,
  payload_ref TEXT,
  searchable_text TEXT NOT NULL DEFAULT '',
  compaction_state TEXT NOT NULL DEFAULT 'unknown' CHECK (
    compaction_state IN ('pre_compaction', 'post_compaction', 'none', 'unknown')
  ),
  FOREIGN KEY (tool, session_id) REFERENCES sessions(tool, session_id)
);
"#;

/// SQLite cannot alter a CHECK constraint in place, so admitting the
/// `memory_sync` source and `memory.file` canonical type requires rebuilding
/// the events table once. Runs on first open of a pre-memory database; the
/// rebuild preserves every row id, so all foreign keys (messages, tool_events,
/// compactions, event_files, event_refs, vector_units, memories) and the
/// contentless events_fts rowids keep pointing at the same events.
///
/// Foreign-key enforcement is toggled off for the duration (a connection-level
/// pragma that cannot change inside a transaction), then back on; nothing in
/// the copy changes referential relationships.
fn ensure_memory_event_schema(conn: &mut Connection, path: &Path) -> Result<()> {
    let sql: String = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'events'",
            [],
            |row| row.get(0),
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    if sql.contains("'memory.file'") {
        return Ok(());
    }

    conn.execute_batch("PRAGMA foreign_keys = OFF;")
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    let rebuild = conn.execute_batch(&format!(
        r#"BEGIN;
{E}
INSERT INTO events_rebuilt (
  id, tool, session_id, dedupe_key, schema_version, captured_at, tool_version,
  turn_id, message_id, project_root, cwd, source, source_event_type,
  source_event_id, tool_invocation_id, canonical_type, sequence, raw_file,
  raw_line, raw_offset, payload_json, payload_ref, searchable_text, compaction_state
) SELECT
  id, tool, session_id, dedupe_key, schema_version, captured_at, tool_version,
  turn_id, message_id, project_root, cwd, source, source_event_type,
  source_event_id, tool_invocation_id, canonical_type, sequence, raw_file,
  raw_line, raw_offset, payload_json, payload_ref, searchable_text, compaction_state
FROM events;
DROP TABLE events;
ALTER TABLE events_rebuilt RENAME TO events;
INSERT INTO schema_migrations(version, name, applied_at)
VALUES (2, 'memory_events', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));
COMMIT;
"#,
        E = EVENTS_TABLE_WITH_MEMORY
    ));
    let foreign_keys = conn.execute_batch("PRAGMA foreign_keys = ON;");
    match (rebuild, foreign_keys) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(source), _) => Err(Error::Sqlite {
            path: path.to_path_buf(),
            source,
        }),
        (Ok(()), Err(source)) => Err(Error::Sqlite {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// The events-table definition the tool-pi migration (v3) rebuilds into: the
/// events DDL including `memory.file`, `memory_sync`, and `pi`, before
/// `unclassified` (v4) existed.
const EVENTS_TABLE_WITH_PI: &str = r#"
CREATE TABLE events_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  dedupe_key TEXT NOT NULL UNIQUE,
  schema_version INTEGER NOT NULL,
  captured_at TEXT NOT NULL,
  tool_version TEXT,
  turn_id TEXT,
  message_id TEXT,
  project_root TEXT,
  cwd TEXT,
  source TEXT NOT NULL CHECK (
    source IN (
      'hook',
      'event_stream',
      'transcript_tail',
      'sdk_session_store',
      'backfill',
      'exec_json',
      'app_server',
      'memory_sync'
    )
  ),
  source_event_type TEXT NOT NULL,
  source_event_id TEXT,
  tool_invocation_id TEXT,
  canonical_type TEXT NOT NULL CHECK (
    canonical_type IN (
      'session.started',
      'session.resumed',
      'session.ended',
      'user.message',
      'assistant.delta',
      'assistant.message',
      'tool.call',
      'tool.result',
      'permission.requested',
      'permission.replied',
      'file.changed',
      'compaction.before',
      'compaction.after',
      'source.discontinuity',
      'error',
      'memory.file'
    )
  ),
  sequence INTEGER,
  raw_file TEXT NOT NULL,
  raw_line INTEGER,
  raw_offset INTEGER,
  payload_json TEXT,
  payload_ref TEXT,
  searchable_text TEXT NOT NULL DEFAULT '',
  compaction_state TEXT NOT NULL DEFAULT 'unknown' CHECK (
    compaction_state IN ('pre_compaction', 'post_compaction', 'none', 'unknown')
  ),
  FOREIGN KEY (tool, session_id) REFERENCES sessions(tool, session_id)
);
"#;

/// Table definitions used by the tool-pi migration (schema v3): every table
/// whose CREATE constrains `tool`/`source_tool` to the known harnesses,
/// rebuilt with `pi` admitted. Must match `schema.sql` exactly; keep both in
/// sync. Each entry carries the table name, its rebuilt DDL (the `_rebuilt`
/// table is renamed into place), and the explicit column list for the copy.
const PI_REBUILD_TABLES: &[(&str, &str, &str)] = &[
    (
        "sessions",
        r#"CREATE TABLE sessions_rebuilt (
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  filename_session_id TEXT NOT NULL,
  project_root TEXT,
  cwd TEXT,
  started_at TEXT,
  updated_at TEXT,
  raw_file TEXT NOT NULL,
  event_count INTEGER NOT NULL DEFAULT 0,
  message_count INTEGER NOT NULL DEFAULT 0,
  tool_event_count INTEGER NOT NULL DEFAULT 0,
  compaction_count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (tool, session_id)
);"#,
        "tool, session_id, filename_session_id, project_root, cwd, started_at, updated_at, raw_file, event_count, message_count, tool_event_count, compaction_count",
    ),
    (
        "messages",
        r#"CREATE TABLE messages_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
  text TEXT NOT NULL,
  is_delta INTEGER NOT NULL DEFAULT 0 CHECK (is_delta IN (0, 1)),
  sequence INTEGER,
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);"#,
        "id, event_id, tool, session_id, role, text, is_delta, sequence",
    ),
    (
        "tool_events",
        r#"CREATE TABLE tool_events_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  tool_name TEXT,
  command TEXT,
  status TEXT CHECK (status IS NULL OR status IN ('started', 'completed', 'failed', 'denied')),
  duration_ms INTEGER,
  input_text TEXT,
  output_text TEXT,
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);"#,
        "id, event_id, tool, session_id, tool_name, command, status, duration_ms, input_text, output_text",
    ),
    (
        "compactions",
        r#"CREATE TABLE compactions_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  trigger TEXT,
  raw_file TEXT NOT NULL,
  raw_line INTEGER,
  raw_offset INTEGER,
  created_at TEXT NOT NULL,
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);"#,
        "id, event_id, tool, session_id, trigger, raw_file, raw_line, raw_offset, created_at",
    ),
    (
        "memories",
        r#"CREATE TABLE memories_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  project TEXT,
  name TEXT NOT NULL,
  native_path TEXT NOT NULL,
  size INTEGER NOT NULL DEFAULT 0,
  modified_at TEXT,
  captured_at TEXT NOT NULL,
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);"#,
        "id, event_id, tool, session_id, project, name, native_path, size, modified_at, captured_at",
    ),
    (
        "checkpoints",
        r#"CREATE TABLE checkpoints_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_tool TEXT NOT NULL CHECK (source_tool IN ('codex', 'claude', 'opencode', 'pi')),
  source_kind TEXT NOT NULL CHECK (source_kind IN ('transcript', 'event_stream', 'api_export', 'raw_jsonl')),
  source_path TEXT NOT NULL,
  source_identity TEXT,
  session_id TEXT,
  byte_offset INTEGER NOT NULL DEFAULT 0,
  source_size INTEGER NOT NULL DEFAULT 0,
  source_mtime INTEGER,
  last_line_hash TEXT,
  last_successful_import_timestamp TEXT,
  updated_at TEXT NOT NULL,
  UNIQUE (source_tool, source_kind, source_path)
);"#,
        "id, source_tool, source_kind, source_path, source_identity, session_id, byte_offset, source_size, source_mtime, last_line_hash, last_successful_import_timestamp, updated_at",
    ),
];

#[cfg(feature = "semantic")]
const VECTOR_UNITS_REBUILT_DDL: &str = r#"
CREATE TABLE vector_units_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  unit_kind TEXT NOT NULL CHECK (unit_kind IN ('user_text', 'assistant_text', 'tool_intent', 'metadata_text')),
  unit_index INTEGER NOT NULL DEFAULT 0,
  text_hash TEXT NOT NULL,
  raw_file TEXT NOT NULL,
  raw_line INTEGER,
  raw_offset INTEGER,
  created_at TEXT NOT NULL,
  UNIQUE (event_id, unit_kind, unit_index, text_hash),
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);
"#;

/// SQLite cannot alter a CHECK constraint in place, so admitting `pi` as a
/// tool requires rebuilding every tool-constrained table once (schema v3).
/// Runs on first open of a pre-pi database; the rebuild preserves every row
/// id, so foreign keys and the contentless events_fts rowids keep pointing at
/// the same rows. Indexes on the rebuilt tables are recreated afterwards from
/// the full schema.sql index set.
fn ensure_tool_pi_schema(conn: &mut Connection, path: &Path) -> Result<()> {
    let sql: String = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'events'",
            [],
            |row| row.get(0),
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    if sql.contains("'pi'") {
        return Ok(());
    }

    conn.execute_batch("PRAGMA foreign_keys = OFF;")
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    let rebuild = (|| -> Result<()> {
        let tx = conn.transaction().map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        // events first: every other rebuilt table references it by id.
        if table_exists(&tx, path, "events")? {
            tx.execute_batch(&format!(
                "{E}
                 INSERT INTO events_rebuilt (
                   id, tool, session_id, dedupe_key, schema_version, captured_at, tool_version,
                   turn_id, message_id, project_root, cwd, source, source_event_type,
                   source_event_id, tool_invocation_id, canonical_type, sequence, raw_file,
                   raw_line, raw_offset, payload_json, payload_ref, searchable_text, compaction_state
                 ) SELECT
                   id, tool, session_id, dedupe_key, schema_version, captured_at, tool_version,
                   turn_id, message_id, project_root, cwd, source, source_event_type,
                   source_event_id, tool_invocation_id, canonical_type, sequence, raw_file,
                   raw_line, raw_offset, payload_json, payload_ref, searchable_text, compaction_state
                 FROM events;
                 DROP TABLE events;
                 ALTER TABLE events_rebuilt RENAME TO events;",
                E = EVENTS_TABLE_WITH_PI
            ))
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        }
        for (table, ddl, columns) in PI_REBUILD_TABLES {
            if !table_exists(&tx, path, table)? {
                continue;
            }
            tx.execute_batch(&format!(
                "{ddl}
                 INSERT INTO {table}_rebuilt ({columns}) SELECT {columns} FROM {table};
                 DROP TABLE {table};
                 ALTER TABLE {table}_rebuilt RENAME TO {table};",
            ))
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        }
        #[cfg(feature = "semantic")]
        if table_exists(&tx, path, "vector_units")? {
            tx.execute_batch(&format!(
                "{ddl}
                 INSERT INTO vector_units_rebuilt (
                   id, event_id, tool, session_id, unit_kind, unit_index, text_hash,
                   raw_file, raw_line, raw_offset, created_at
                 ) SELECT
                   id, event_id, tool, session_id, unit_kind, unit_index, text_hash,
                   raw_file, raw_line, raw_offset, created_at
                 FROM vector_units;
                 DROP TABLE vector_units;
                 ALTER TABLE vector_units_rebuilt RENAME TO vector_units;",
                ddl = VECTOR_UNITS_REBUILT_DDL
            ))
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        }
        // DROP TABLE destroyed every index on the rebuilt tables; recreate the
        // full schema.sql index set.
        ensure_all_schema_indexes(&tx, path)?;
        tx.execute_batch(
            "INSERT INTO schema_migrations(version, name, applied_at)
             VALUES (3, 'tool_pi', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));",
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        tx.commit().map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })
    })();
    let foreign_keys = conn.execute_batch("PRAGMA foreign_keys = ON;");
    match (rebuild, foreign_keys) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), _) => Err(error),
        (Ok(()), Err(source)) => Err(Error::Sqlite {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// The events-table definition the unclassified migration (v4) rebuilds into:
/// the full current events DDL, `unclassified` included. Must match
/// `schema.sql` exactly; keep both in sync.
const EVENTS_TABLE_WITH_UNCLASSIFIED: &str = r#"
CREATE TABLE events_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  dedupe_key TEXT NOT NULL UNIQUE,
  schema_version INTEGER NOT NULL,
  captured_at TEXT NOT NULL,
  tool_version TEXT,
  turn_id TEXT,
  message_id TEXT,
  project_root TEXT,
  cwd TEXT,
  source TEXT NOT NULL CHECK (
    source IN (
      'hook',
      'event_stream',
      'transcript_tail',
      'sdk_session_store',
      'backfill',
      'exec_json',
      'app_server',
      'memory_sync'
    )
  ),
  source_event_type TEXT NOT NULL,
  source_event_id TEXT,
  tool_invocation_id TEXT,
  canonical_type TEXT NOT NULL CHECK (
    canonical_type IN (
      'session.started',
      'session.resumed',
      'session.ended',
      'user.message',
      'assistant.delta',
      'assistant.message',
      'tool.call',
      'tool.result',
      'permission.requested',
      'permission.replied',
      'file.changed',
      'compaction.before',
      'compaction.after',
      'source.discontinuity',
      'error',
      'unclassified',
      'memory.file'
    )
  ),
  sequence INTEGER,
  raw_file TEXT NOT NULL,
  raw_line INTEGER,
  raw_offset INTEGER,
  payload_json TEXT,
  payload_ref TEXT,
  searchable_text TEXT NOT NULL DEFAULT '',
  compaction_state TEXT NOT NULL DEFAULT 'unknown' CHECK (
    compaction_state IN ('pre_compaction', 'post_compaction', 'none', 'unknown')
  ),
  FOREIGN KEY (tool, session_id) REFERENCES sessions(tool, session_id)
);
"#;

/// The events CHECK list before and after `unclassified` (schema v4). Every
/// events DDL nabu wrote (schema.sql, the v2 and v3 rebuilds) spells the list
/// tail exactly like this.
const CANONICAL_CHECK_TAIL_BEFORE_UNCLASSIFIED: &str = "'error',\n      'memory.file'";
const CANONICAL_CHECK_TAIL_WITH_UNCLASSIFIED: &str =
    "'error',\n      'unclassified',\n      'memory.file'";

/// Admit the `unclassified` canonical type in the events CHECK list (schema
/// v4). Existing rows already satisfy the wider list, so the stored table
/// SQL is edited in place, as SQLite documents for schema changes that do
/// not affect on-disk content: constant time, no copy, no extra disk space.
/// A store whose CHECK text has an unexpected form falls back to a full
/// table rebuild.
fn ensure_unclassified_event_schema(conn: &mut Connection, path: &Path) -> Result<()> {
    let sql: String = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'events'",
            [],
            |row| row.get(0),
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    if sql.contains("'unclassified'") {
        return Ok(());
    }
    match sql
        .matches(CANONICAL_CHECK_TAIL_BEFORE_UNCLASSIFIED)
        .count()
    {
        1 => widen_events_check_in_place(
            conn,
            path,
            &sql.replacen(
                CANONICAL_CHECK_TAIL_BEFORE_UNCLASSIFIED,
                CANONICAL_CHECK_TAIL_WITH_UNCLASSIFIED,
                1,
            ),
        ),
        _ => rebuild_events_with_unclassified(conn, path),
    }
}

/// Replace the stored `events` SQL with `widened_sql` and bump
/// `schema_version` so every connection reloads the schema. `widened_sql`
/// differs from the stored SQL only in a wider CHECK list. On an error the
/// transaction rolls back and the schema is unchanged.
fn widen_events_check_in_place(
    conn: &mut Connection,
    path: &Path,
    widened_sql: &str,
) -> Result<()> {
    let sqlite = |source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    };
    let tx = conn.transaction().map_err(sqlite)?;
    let schema_version: i64 = tx
        .query_row("PRAGMA schema_version", [], |row| row.get(0))
        .map_err(sqlite)?;
    tx.execute_batch("PRAGMA writable_schema = ON;")
        .map_err(sqlite)?;
    let updated = tx
        .execute(
            "UPDATE sqlite_master SET sql = ?1 WHERE type = 'table' AND name = 'events'",
            [widened_sql],
        )
        .map_err(sqlite)?;
    assert_eq!(updated, 1, "events table row must exist in sqlite_master");
    tx.execute_batch(&format!(
        "PRAGMA schema_version = {};
         PRAGMA writable_schema = OFF;
         INSERT INTO schema_migrations(version, name, applied_at)
         VALUES (4, 'unclassified_events', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));",
        schema_version + 1
    ))
    .map_err(sqlite)?;
    tx.commit().map_err(sqlite)
}

/// Fallback for [`ensure_unclassified_event_schema`]: rebuild the events
/// table from [`EVENTS_TABLE_WITH_UNCLASSIFIED`]. Keeps every row id, so
/// foreign keys and the contentless events_fts rowids keep pointing at the
/// same events. Needs free disk space about the size of the events table.
fn rebuild_events_with_unclassified(conn: &mut Connection, path: &Path) -> Result<()> {
    conn.execute_batch("PRAGMA foreign_keys = OFF;")
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    let rebuild = (|| -> Result<()> {
        let tx = conn.transaction().map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        tx.execute_batch(&format!(
            "{E}
             INSERT INTO events_rebuilt (
               id, tool, session_id, dedupe_key, schema_version, captured_at, tool_version,
               turn_id, message_id, project_root, cwd, source, source_event_type,
               source_event_id, tool_invocation_id, canonical_type, sequence, raw_file,
               raw_line, raw_offset, payload_json, payload_ref, searchable_text, compaction_state
             ) SELECT
               id, tool, session_id, dedupe_key, schema_version, captured_at, tool_version,
               turn_id, message_id, project_root, cwd, source, source_event_type,
               source_event_id, tool_invocation_id, canonical_type, sequence, raw_file,
               raw_line, raw_offset, payload_json, payload_ref, searchable_text, compaction_state
             FROM events;
             DROP TABLE events;
             ALTER TABLE events_rebuilt RENAME TO events;",
            E = EVENTS_TABLE_WITH_UNCLASSIFIED
        ))
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        // DROP TABLE destroyed the events indexes; recreate the full set.
        ensure_all_schema_indexes(&tx, path)?;
        tx.execute_batch(
            "INSERT INTO schema_migrations(version, name, applied_at)
             VALUES (4, 'unclassified_events', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));",
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        tx.commit().map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })
    })();
    let foreign_keys = conn.execute_batch("PRAGMA foreign_keys = ON;");
    match (rebuild, foreign_keys) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), _) => Err(error),
        (Ok(()), Err(source)) => Err(Error::Sqlite {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// Marker of the pre-migration-5 `messages` definition, where every row
/// stores its text.
const OLD_MESSAGES_TEXT_TOKEN: &str = "text TEXT NOT NULL";

/// The `messages` definition of migration 5, created under a temporary name.
/// Equal to the `messages` definition in `schema.sql`.
const MESSAGES_USER_ONLY_TEXT_DDL: &str = r#"
CREATE TABLE messages_rebuilt (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
  text TEXT,
  is_delta INTEGER NOT NULL DEFAULT 0 CHECK (is_delta IN (0, 1)),
  sequence INTEGER,
  CHECK ((role = 'user') = (text IS NOT NULL)),
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);
"#;

const COPY_MESSAGES_USER_ONLY_TEXT: &str = "
INSERT INTO messages_rebuilt (id, event_id, tool, session_id, role, text, is_delta, sequence)
SELECT id, event_id, tool, session_id, role,
       CASE WHEN role = 'user' THEN text END,
       is_delta, sequence
FROM messages;
DROP TABLE messages;
ALTER TABLE messages_rebuilt RENAME TO messages;";

const RECORD_USER_ONLY_MESSAGE_TEXT: &str =
    "INSERT INTO schema_migrations(version, name, applied_at)
     VALUES (5, 'user_only_message_text', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));";

const RECORD_BOUNDED_FILE_PATHS: &str = "INSERT INTO schema_migrations(version, name, applied_at)
     VALUES (6, 'bounded_file_paths', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));";

const RECORD_COMMIT_REFS_WITHOUT_UUID_PARTS: &str =
    "INSERT INTO schema_migrations(version, name, applied_at)
     VALUES (7, 'commit_refs_without_uuid_parts', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));";

const BOUNDED_FILE_PATHS_VERSION: i64 = 6;
const COMMIT_REFS_WITHOUT_UUID_PARTS_VERSION: i64 = 7;

/// SQL form of `!is_storable_path`; `?1` is `MAX_STORED_PATH_BYTES`.
const UNSTORABLE_FILE_PATH_PREDICATE: &str =
    "instr(path, char(10)) > 0 OR instr(path, char(13)) > 0 OR length(CAST(path AS BLOB)) > ?1";

fn sqlite_error(path: &Path) -> impl Fn(rusqlite::Error) -> Error + '_ {
    move |source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    }
}

/// Stored SQL of the `messages` table.
fn messages_table_sql(conn: &Connection, path: &Path) -> Result<String> {
    conn.query_row(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages'",
        [],
        |row| row.get(0),
    )
    .map_err(sqlite_error(path))
}

/// Whether `schema_migrations` records `version`.
fn migration_applied(conn: &Connection, path: &Path, version: i64) -> Result<bool> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM schema_migrations WHERE version = ?1)",
        [version],
        |row| row.get(0),
    )
    .map_err(sqlite_error(path))
}

/// Migration 5: rebuild `messages` so only user rows keep `text`.
///
/// No-op when there is no `messages` table (a partial legacy store) or its
/// stored SQL lacks [`OLD_MESSAGES_TEXT_TOKEN`] (fresh database or already
/// migrated). Otherwise one immediate transaction
/// re-reads the SQL (a concurrent opener may have migrated), copies every row
/// with its `id`, stores NULL text for non-user roles, and recreates the
/// `messages` index. Foreign keys stay on: `messages` is a child table only.
/// Needs free disk space about the size of the `messages` table. On an error
/// the transaction rolls back and `messages` is unchanged.
fn ensure_user_only_message_text_schema(conn: &mut Connection, path: &Path) -> Result<()> {
    if !table_exists(conn, path, "messages")? {
        return Ok(());
    }
    if !messages_table_sql(conn, path)?.contains(OLD_MESSAGES_TEXT_TOKEN) {
        return Ok(());
    }
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(sqlite_error(path))?;
    if !messages_table_sql(&tx, path)?.contains(OLD_MESSAGES_TEXT_TOKEN) {
        return Ok(());
    }
    tx.execute_batch(&format!(
        "{MESSAGES_USER_ONLY_TEXT_DDL}{COPY_MESSAGES_USER_ONLY_TEXT}"
    ))
    .map_err(sqlite_error(path))?;
    // DROP TABLE destroyed the messages index; recreate the full set.
    ensure_all_schema_indexes(&tx, path)?;
    tx.execute_batch(RECORD_USER_ONLY_MESSAGE_TEXT)
        .map_err(sqlite_error(path))?;
    tx.commit().map_err(sqlite_error(path))
}

/// Migration 6: delete `files` rows whose path is not storable (see
/// `is_storable_path`) together with their `event_files` rows.
///
/// No-op when `schema_migrations` records version 6, or when `files` or
/// `event_files` is missing (a partial legacy store; nothing is recorded).
/// Foreign keys are off
/// outside the transaction: with them on, each deleted `files` row scans
/// `event_files`, which has no `file_id` index. They are always switched back
/// on. On an error the transaction rolls back and no row is deleted.
fn ensure_bounded_file_paths(conn: &mut Connection, path: &Path) -> Result<()> {
    if migration_applied(conn, path, BOUNDED_FILE_PATHS_VERSION)? {
        return Ok(());
    }
    if !table_exists(conn, path, "files")? || !table_exists(conn, path, "event_files")? {
        return Ok(());
    }
    conn.execute_batch("PRAGMA foreign_keys = OFF;")
        .map_err(sqlite_error(path))?;
    let prune = delete_unstorable_file_paths(conn, path);
    let foreign_keys = conn.execute_batch("PRAGMA foreign_keys = ON;");
    match (prune, foreign_keys) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), _) => Err(error),
        (Ok(()), Err(source)) => Err(Error::Sqlite {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// The transaction of migration 6. Re-checks the version inside the
/// transaction. Requires foreign keys to be off.
fn delete_unstorable_file_paths(conn: &mut Connection, path: &Path) -> Result<()> {
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(sqlite_error(path))?;
    if migration_applied(&tx, path, BOUNDED_FILE_PATHS_VERSION)? {
        return Ok(());
    }
    let max_bytes = i64::try_from(MAX_STORED_PATH_BYTES).expect("path bound fits in i64");
    tx.execute(
        &format!(
            "DELETE FROM event_files WHERE file_id IN
             (SELECT id FROM files WHERE {UNSTORABLE_FILE_PATH_PREDICATE})"
        ),
        [max_bytes],
    )
    .map_err(sqlite_error(path))?;
    tx.execute(
        &format!("DELETE FROM files WHERE {UNSTORABLE_FILE_PATH_PREDICATE}"),
        [max_bytes],
    )
    .map_err(sqlite_error(path))?;
    tx.execute_batch(RECORD_BOUNDED_FILE_PATHS)
        .map_err(sqlite_error(path))?;
    tx.commit().map_err(sqlite_error(path))
}

/// Migration 7: replace every `commit` row in `event_refs` with the rows the
/// current extractor produces, which skips UUID parts.
///
/// No-op when `schema_migrations` records version 7. `pr` rows are kept. One
/// immediate transaction re-checks the version, deletes the commit rows,
/// re-extracts from `events.searchable_text`, and records the version. On an
/// error the transaction rolls back and `event_refs` is unchanged.
fn ensure_commit_refs_without_uuid_parts(conn: &mut Connection, path: &Path) -> Result<()> {
    if migration_applied(conn, path, COMMIT_REFS_WITHOUT_UUID_PARTS_VERSION)? {
        return Ok(());
    }
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(sqlite_error(path))?;
    if migration_applied(&tx, path, COMMIT_REFS_WITHOUT_UUID_PARTS_VERSION)? {
        return Ok(());
    }
    tx.execute("DELETE FROM event_refs WHERE ref_kind = 'commit'", [])
        .map_err(sqlite_error(path))?;
    insert_refs_from_searchable_text(&tx, path)?;
    tx.execute_batch(RECORD_COMMIT_REFS_WITHOUT_UUID_PARTS)
        .map_err(sqlite_error(path))?;
    tx.commit().map_err(sqlite_error(path))
}

const MEMORIES_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL CHECK (tool IN ('codex', 'claude', 'opencode', 'pi')),
  session_id TEXT NOT NULL,
  project TEXT,
  name TEXT NOT NULL,
  native_path TEXT NOT NULL,
  size INTEGER NOT NULL DEFAULT 0,
  modified_at TEXT,
  captured_at TEXT NOT NULL,
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_memories_tool_project ON memories(tool, project);
CREATE INDEX IF NOT EXISTS idx_memories_tool_name_project ON memories(tool, name, project);
CREATE INDEX IF NOT EXISTS idx_memories_native_path ON memories(native_path);
"#;

/// Create the derived `memories` metadata table on open (mirrors the
/// event_refs pattern: `IF NOT EXISTS`, so it is a no-op on databases that
/// already carry it; rows are populated at index time like tool_events).
fn ensure_memories_schema(conn: &Connection, path: &Path) -> Result<()> {
    conn.execute_batch(MEMORIES_SCHEMA)
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(())
}

fn register_semantic_extension_if_enabled() {
    #[cfg(feature = "semantic")]
    {
        static SQLITE_VEC_REGISTER: std::sync::Once = std::sync::Once::new();
        SQLITE_VEC_REGISTER.call_once(|| unsafe {
            rusqlite::ffi::sqlite3_auto_extension(Some(sqlite_vec_auto_extension()));
        });
    }
}

#[cfg(feature = "semantic")]
type SqliteAutoExtensionFn = unsafe extern "C" fn(
    *mut rusqlite::ffi::sqlite3,
    *mut *mut std::os::raw::c_char,
    *const rusqlite::ffi::sqlite3_api_routines,
) -> std::os::raw::c_int;

#[cfg(feature = "semantic")]
pub(crate) fn sqlite_vec_auto_extension() -> SqliteAutoExtensionFn {
    unsafe {
        std::mem::transmute::<*const (), SqliteAutoExtensionFn>(
            sqlite_vec::sqlite3_vec_init as *const (),
        )
    }
}

#[cfg(feature = "semantic")]
pub(crate) fn ensure_semantic_vector_schema(conn: &Connection, path: &Path) -> Result<()> {
    conn.execute_batch(SEMANTIC_VECTOR_SCHEMA)
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(())
}

#[cfg(not(feature = "semantic"))]
pub(crate) fn ensure_semantic_vector_schema(_conn: &Connection, _path: &Path) -> Result<()> {
    Ok(())
}

fn ensure_checkpoint_schema(conn: &Connection, path: &Path) -> Result<()> {
    for (column, definition) in [
        ("session_id", "TEXT"),
        ("source_size", "INTEGER NOT NULL DEFAULT 0"),
        ("source_mtime", "INTEGER"),
        ("last_successful_import_timestamp", "TEXT"),
        ("last_line_start_offset", "INTEGER"),
        ("last_line_number", "INTEGER"),
    ] {
        ensure_table_column(conn, path, "checkpoints", column, definition)?;
    }
    Ok(())
}

pub(crate) fn ensure_table_column(
    conn: &Connection,
    path: &Path,
    table: &str,
    column: &str,
    definition: &str,
) -> Result<()> {
    let table = checked_sql_identifier(table)?;
    let column = checked_sql_identifier(column)?;
    let exists = {
        let mut statement = conn
            .prepare(&format!("PRAGMA table_info({table})"))
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        let rows = statement
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        let mut exists = false;
        for row in rows {
            if row.map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })? == column
            {
                exists = true;
            }
        }
        exists
    };
    if !exists {
        conn.execute_batch(&format!(
            "ALTER TABLE {table} ADD COLUMN {column} {definition};"
        ))
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    }
    Ok(())
}

fn checked_sql_identifier(identifier: &str) -> Result<&str> {
    let mut chars = identifier.chars();
    let Some(first) = chars.next() else {
        return Err(Error::Validation(
            "SQL identifier must not be empty".to_string(),
        ));
    };
    if !(first == '_' || first.is_ascii_alphabetic()) {
        return Err(Error::Validation(format!(
            "invalid SQL identifier: {identifier}"
        )));
    }
    if !chars.all(|character| character == '_' || character.is_ascii_alphanumeric()) {
        return Err(Error::Validation(format!(
            "invalid SQL identifier: {identifier}"
        )));
    }
    Ok(identifier)
}

fn ensure_events_fts_schema(conn: &mut Connection, path: &Path) -> Result<()> {
    let columns = {
        let mut statement = conn
            .prepare("PRAGMA table_info(events_fts)")
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        let rows = statement
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        let mut columns = Vec::new();
        for row in rows {
            columns.push(row.map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?);
        }
        columns
    };

    let fts_sql: Option<String> = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'events_fts'",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    let contentless = fts_sql
        .as_deref()
        .map(|sql| sql.contains("content=''") || sql.contains("content=\"\""))
        .unwrap_or(false);

    let legacy_fts = columns.iter().any(|column| column == "searchable_text") || !contentless;
    let incomplete_fts =
        contentless && !legacy_fts && events_fts_missing_boundary_rows(conn, path)?;

    if legacy_fts || incomplete_fts {
        let tx = conn.transaction().map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        tx.execute_batch("DROP TABLE IF EXISTS events_fts;")
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        tx.execute_batch(EVENTS_FTS_SCHEMA)
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        rebuild_events_fts(&tx, path)?;
        tx.commit().map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    }

    Ok(())
}

/// The lowest and the highest `events.id`, both NULL on an empty table.
///
/// One subquery per bound: SQLite reads a lone `MIN` or `MAX` from one end of
/// the primary key, but `SELECT MIN(id), MAX(id)` scans a whole index. Every
/// `open_index` runs this query.
const EVENT_ID_BOUNDS_SQL: &str =
    "SELECT (SELECT MIN(id) FROM events), (SELECT MAX(id) FROM events)";

fn events_fts_missing_boundary_rows(conn: &Connection, path: &Path) -> Result<bool> {
    // Legacy crash-window recovery heuristic, not a full FTS integrity scan.
    let (min_id, max_id): (Option<i64>, Option<i64>) = conn
        .query_row(EVENT_ID_BOUNDS_SQL, [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    let Some(min_id) = min_id else {
        return Ok(false);
    };
    let max_id = max_id.expect("MAX(id) exists when MIN(id) exists");

    for event_id in [min_id, max_id] {
        let exists = conn
            .query_row(
                "SELECT rowid FROM events_fts WHERE rowid = ?1 LIMIT 1",
                [event_id],
                |row| row.get::<_, i64>(0),
            )
            .optional()
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?
            .is_some();
        if !exists {
            return Ok(true);
        }
    }

    Ok(false)
}

fn ensure_all_schema_indexes(conn: &Connection, path: &Path) -> Result<()> {
    // Full index set from schema.sql. Must be complete: DROP TABLE during the
    // memory/pi migrations destroys every index on the rebuilt tables, and this
    // is the only open-path recreation for existing installs. Table-scoped
    // index groups are guarded by table existence (memories on pre-memory
    // DBs, vector_units only in semantic builds).
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions(updated_at);
         CREATE INDEX IF NOT EXISTS idx_events_tool_session_raw ON events(tool, session_id, raw_line, raw_offset);
         CREATE INDEX IF NOT EXISTS idx_events_canonical_captured ON events(canonical_type, captured_at);
         CREATE INDEX IF NOT EXISTS idx_events_session_captured ON events(tool, session_id, captured_at);
         CREATE INDEX IF NOT EXISTS idx_events_tool_captured ON events(tool, captured_at);
         CREATE INDEX IF NOT EXISTS idx_tool_events_session ON tool_events(tool, session_id);
         CREATE INDEX IF NOT EXISTS idx_tool_events_name ON tool_events(tool_name);
         CREATE INDEX IF NOT EXISTS idx_compactions_session ON compactions(tool, session_id);",
    )
    .map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })?;
    if table_exists(conn, path, "messages")? {
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_messages_session_sequence ON messages(tool, session_id, sequence);",
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    }
    if table_exists(conn, path, "memories")? {
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_memories_tool_project ON memories(tool, project);
             CREATE INDEX IF NOT EXISTS idx_memories_tool_name_project ON memories(tool, name, project);
             CREATE INDEX IF NOT EXISTS idx_memories_native_path ON memories(native_path);",
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    }
    #[cfg(feature = "semantic")]
    if table_exists(conn, path, "vector_units")? {
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_vector_units_event ON vector_units(event_id);
             CREATE INDEX IF NOT EXISTS idx_vector_units_tool_session ON vector_units(tool, session_id);",
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    }
    Ok(())
}

const EVENT_REFS_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS event_refs (
  event_id INTEGER NOT NULL,
  ref_kind TEXT NOT NULL CHECK (ref_kind IN ('pr', 'commit')),
  ref_value TEXT NOT NULL,
  PRIMARY KEY (event_id, ref_kind, ref_value),
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_event_refs_kind_value ON event_refs(ref_kind, ref_value);
"#;

/// Create the `event_refs` provenance table on open and backfill it from the
/// already-indexed events the first time it appears, so existing indexes gain
/// ref rows without a full reindex.
///
/// The table is created with `IF NOT EXISTS`, so this is a no-op on databases
/// that already carry it. The backfill runs only when the table was absent
/// before this call (a pre-provenance index), iterating every event's stored
/// `searchable_text` - the same rendered string the index pipeline extracts
/// from - and inserting the extracted refs. Newly created databases have no
/// events yet, so their backfill pass is empty and the live index pipeline
/// populates `event_refs` going forward.
fn ensure_event_refs_schema(conn: &mut Connection, path: &Path) -> Result<()> {
    let already_present = table_exists(conn, path, "event_refs")?;
    conn.execute_batch(EVENT_REFS_SCHEMA)
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    if already_present {
        return Ok(());
    }
    backfill_event_refs(conn, path)
}

fn backfill_event_refs(conn: &mut Connection, path: &Path) -> Result<()> {
    let tx = conn.transaction().map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })?;
    insert_refs_from_searchable_text(&tx, path)?;
    tx.commit().map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })
}

/// Insert the refs `extract_refs` finds in every event's `searchable_text`
/// into `event_refs`, ignoring rows that already exist. Runs inside the
/// caller's transaction; it does not commit.
fn insert_refs_from_searchable_text(tx: &Transaction, path: &Path) -> Result<()> {
    {
        let mut select = tx
            .prepare("SELECT id, searchable_text FROM events ORDER BY id")
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        let mut insert = tx
            .prepare(
                "INSERT OR IGNORE INTO event_refs(event_id, ref_kind, ref_value)
                 VALUES (?1, ?2, ?3)",
            )
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        let mut rows = select.query([]).map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        while let Some(row) = rows.next().map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })? {
            let event_id = row.get::<_, i64>(0).map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
            let searchable_text = row
                .get::<_, Option<String>>(1)
                .map_err(|source| Error::Sqlite {
                    path: path.to_path_buf(),
                    source,
                })?
                .unwrap_or_default();
            for reference in extract_refs(&searchable_text) {
                insert
                    .execute((event_id, reference.kind.as_str(), reference.value))
                    .map_err(|source| Error::Sqlite {
                        path: path.to_path_buf(),
                        source,
                    })?;
            }
        }
    }
    Ok(())
}

fn rebuild_events_fts(conn: &Connection, path: &Path) -> Result<()> {
    // Batch events render through their stored decision, so the rebuilt
    // rows equal the rows a purge later deletes.
    let mut documents = IndexedDocuments::new(conn, path)?;
    let mut select = conn
        .prepare(
            "SELECT id, payload_json, tool, session_id, canonical_type, raw_file, raw_line, raw_offset
             FROM events
             ORDER BY id",
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    let mut insert = conn
        .prepare(
            "INSERT INTO events_fts(rowid, user_text, assistant_text, tool_intent, tool_output, metadata_text, tool, session_id, canonical_type, raw_file, raw_line, raw_offset)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )
        .map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
    let mut rows = select.query([]).map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })?;

    while let Some(row) = rows.next().map_err(|source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    })? {
        let event_id = row.get::<_, i64>(0).map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        let payload_json = row
            .get::<_, Option<String>>(1)
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        let tool = row.get::<_, String>(2).map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        let session_id = row.get::<_, String>(3).map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        let canonical_type = row.get::<_, String>(4).map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        let raw_file = row.get::<_, String>(5).map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        let raw_line = row.get::<_, i64>(6).map_err(|source| Error::Sqlite {
            path: path.to_path_buf(),
            source,
        })?;
        let raw_offset = row
            .get::<_, Option<i64>>(7)
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
        let canonical_type = CanonicalType::from_str(&canonical_type)?;
        let payload = match payload_json.as_deref() {
            Some(payload_json) => serde_json::from_str(payload_json)?,
            None => payload_for_raw_pointer(&raw_file, raw_line, raw_offset)?,
        };
        let document = documents.document(event_id, canonical_type, &payload)?;
        insert
            .execute((
                event_id,
                &document.user_text,
                &document.assistant_text,
                &document.tool_intent,
                &document.tool_output,
                &document.metadata_text,
                &tool,
                &session_id,
                canonical_type.as_str(),
                &raw_file,
                raw_line,
                raw_offset,
            ))
            .map_err(|source| Error::Sqlite {
                path: path.to_path_buf(),
                source,
            })?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::OptionalExtension;
    use tempfile::tempdir;

    /// The post-memory, pre-pi events table: `EVENTS_TABLE_WITH_MEMORY` (the
    /// current rebuilt DDL) with `pi` removed from the tool CHECK. Renames the
    /// table back to `events`.
    fn legacy_events_ddl() -> String {
        EVENTS_TABLE_WITH_MEMORY
            .replace(", 'pi'", "")
            .replace("events_rebuilt", "events")
    }

    /// Sibling tables in their post-memory, pre-pi shape: tool-constrained
    /// CHECKs without pi, plus the bookkeeping tables the open path touches.
    /// A call that must not wait finishes well inside this bound; the waits
    /// it must avoid (INIT_LOCK_WAIT and the SQLite busy timeout) are 30 s.
    const NO_WAIT_BOUND: Duration = Duration::from_secs(2);

    fn hold_init_lock(db_path: &Path) -> File {
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(db_path.with_file_name(INIT_LOCK_FILE_NAME))
            .unwrap();
        lock.lock_exclusive().unwrap();
        lock
    }

    #[test]
    fn current_store_initializes_without_the_init_lock_or_a_write() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        initialize_database(&db_path).unwrap();
        let _init_lock = hold_init_lock(&db_path);
        let writer = Connection::open(&db_path).unwrap();
        writer.execute_batch("BEGIN IMMEDIATE;").unwrap();

        let started = Instant::now();
        initialize_database(&db_path).unwrap();
        assert!(started.elapsed() < NO_WAIT_BOUND);
        writer.execute_batch("ROLLBACK;").unwrap();
    }

    #[test]
    fn setup_fails_with_index_busy_when_the_init_lock_stays_held() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        let _init_lock = hold_init_lock(&db_path);
        let lock_wait = Duration::from_millis(300);

        match initialize_database_with_lock_wait(&db_path, lock_wait) {
            Err(Error::IndexBusy { waited, .. }) => assert!(waited >= lock_wait),
            other => panic!("expected IndexBusy, got {other:?}"),
        }
        assert!(
            !db_path.exists(),
            "a failed setup must not create the database"
        );
    }

    #[test]
    fn store_of_an_older_generation_runs_setup_and_records_the_current_one() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        initialize_database(&db_path).unwrap();
        Connection::open(&db_path)
            .unwrap()
            .execute_batch("PRAGMA user_version = 1;")
            .unwrap();

        initialize_database(&db_path).unwrap();
        let user_version: i64 = Connection::open(&db_path)
            .unwrap()
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(user_version, SCHEMA_GENERATION);
    }

    #[test]
    fn open_index_leaves_the_message_migration_to_initialize_database() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        build_pre_message_migration_store(&db_path);

        let conn = open_index(&db_path).unwrap();
        assert!(messages_table_sql(&conn, &db_path)
            .unwrap()
            .contains(OLD_MESSAGES_TEXT_TOKEN));
        drop(conn);

        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        assert!(!messages_table_sql(&conn, &db_path)
            .unwrap()
            .contains(OLD_MESSAGES_TEXT_TOKEN));
    }

    /// Rounds of concurrent first initialization; before the init lock, most
    /// rounds of four threads ended in `database is locked`.
    const CONCURRENT_INIT_ROUNDS: usize = 20;
    const CONCURRENT_INIT_THREADS: usize = 4;

    #[test]
    fn concurrent_first_initialization_of_one_database_succeeds() {
        for _ in 0..CONCURRENT_INIT_ROUNDS {
            let temp = tempdir().unwrap();
            let db_path = temp.path().join("harness.db");
            let results: Vec<Result<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..CONCURRENT_INIT_THREADS)
                    .map(|_| scope.spawn(|| initialize_database(&db_path)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().unwrap())
                    .collect()
            });
            for result in results {
                result.unwrap();
            }
        }
    }

    fn legacy_sibling_tables() -> &'static str {
        r#"
CREATE TABLE sessions (
  tool TEXT NOT NULL,
  session_id TEXT NOT NULL,
  filename_session_id TEXT NOT NULL,
  project_root TEXT,
  cwd TEXT,
  started_at TEXT,
  updated_at TEXT,
  raw_file TEXT NOT NULL,
  event_count INTEGER NOT NULL DEFAULT 0,
  message_count INTEGER NOT NULL DEFAULT 0,
  tool_event_count INTEGER NOT NULL DEFAULT 0,
  compaction_count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (tool, session_id)
);
CREATE TABLE messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL,
  session_id TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
  text TEXT NOT NULL,
  is_delta INTEGER NOT NULL DEFAULT 0 CHECK (is_delta IN (0, 1)),
  sequence INTEGER,
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);
CREATE TABLE tool_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL,
  session_id TEXT NOT NULL,
  tool_name TEXT,
  command TEXT,
  status TEXT,
  duration_ms INTEGER,
  input_text TEXT,
  output_text TEXT
);
CREATE TABLE files (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  path TEXT NOT NULL UNIQUE
);
CREATE TABLE event_files (
  event_id INTEGER NOT NULL,
  file_id INTEGER NOT NULL,
  relationship TEXT NOT NULL,
  PRIMARY KEY (event_id, file_id, relationship),
  FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE,
  FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
);
CREATE TABLE compactions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL,
  session_id TEXT NOT NULL,
  trigger TEXT,
  raw_file TEXT NOT NULL,
  raw_line INTEGER,
  raw_offset INTEGER,
  created_at TEXT NOT NULL
);
CREATE TABLE memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  tool TEXT NOT NULL,
  session_id TEXT NOT NULL,
  project TEXT,
  name TEXT NOT NULL,
  native_path TEXT NOT NULL,
  size INTEGER NOT NULL DEFAULT 0,
  modified_at TEXT,
  captured_at TEXT NOT NULL
);
CREATE TABLE checkpoints (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_tool TEXT NOT NULL,
  source_kind TEXT NOT NULL,
  source_path TEXT NOT NULL,
  source_identity TEXT,
  session_id TEXT,
  byte_offset INTEGER NOT NULL DEFAULT 0,
  source_size INTEGER NOT NULL DEFAULT 0,
  source_mtime INTEGER,
  last_line_hash TEXT,
  last_successful_import_timestamp TEXT,
  updated_at TEXT NOT NULL,
  UNIQUE (source_tool, source_kind, source_path)
);
CREATE TABLE schema_migrations (
  version INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  applied_at TEXT NOT NULL
);
CREATE TABLE metadata (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"#
    }

    /// Insert one codex user.message event plus its sessions row, with the
    /// payload inline so FTS rebuilds never touch raw files.
    fn seed_codex_event(conn: &rusqlite::Connection) {
        conn.execute_batch(
            r#"INSERT INTO sessions(tool, session_id, filename_session_id, started_at, updated_at, raw_file)
               VALUES ('codex', 'session-1', 'session-1', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'raw/codex/codex_session-1.jsonl');
               INSERT INTO events(
                 tool, session_id, dedupe_key, schema_version, captured_at, source,
                 source_event_type, canonical_type, raw_file, raw_line, searchable_text, compaction_state,
                 payload_json
               ) VALUES (
                 'codex', 'session-1', 'sha256:legacy', 1, '2026-01-01T00:00:00Z', 'hook',
                 'UserPromptSubmit', 'user.message', 'raw/codex/codex_session-1.jsonl', 1, 'legacy prompt', 'none',
                 '{"prompt": "legacy prompt"}'
               );"#,
        )
        .unwrap();
    }

    fn build_legacy_store(db_path: &std::path::Path, events_ddl: &str, seed: bool) {
        let conn = rusqlite::Connection::open(db_path).unwrap();
        conn.execute_batch("PRAGMA foreign_keys = ON;").unwrap();
        conn.execute_batch(legacy_sibling_tables()).unwrap();
        conn.execute_batch(events_ddl).unwrap();
        conn.execute_batch(
            "CREATE INDEX idx_events_tool_session_raw ON events(tool, session_id, raw_line, raw_offset);
             CREATE INDEX idx_events_canonical_captured ON events(canonical_type, captured_at);
             CREATE INDEX idx_events_session_captured ON events(tool, session_id, captured_at);
             CREATE INDEX idx_events_tool_captured ON events(tool, captured_at);
             CREATE INDEX idx_messages_session_sequence ON messages(tool, session_id, sequence);
             CREATE INDEX idx_tool_events_session ON tool_events(tool, session_id);
             CREATE INDEX idx_compactions_session ON compactions(tool, session_id);
             CREATE INDEX idx_memories_tool_project ON memories(tool, project);
             CREATE INDEX idx_memories_native_path ON memories(native_path);",
        )
        .unwrap();
        if seed {
            seed_codex_event(&conn);
        }
        drop(conn);
    }

    fn table_sql(conn: &rusqlite::Connection, table: &str) -> String {
        conn.query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?1",
            [table],
            |row| row.get(0),
        )
        .unwrap()
    }

    #[test]
    fn legacy_index_admits_pi_tool_without_losing_rows() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");

        // Post-memory, pre-pi store with one codex event, one memory row, and
        // one checkpoint row, plus the pre-migration indexes.
        build_legacy_store(&db_path, &legacy_events_ddl(), true);
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "INSERT INTO memories(event_id, tool, session_id, project, name, native_path, size, captured_at)
                 VALUES (1, 'codex', 'memory:global', NULL, 'prefs.md', '/x/prefs.md', 3, '2026-01-01T00:00:00Z');
                 INSERT INTO checkpoints(source_tool, source_kind, source_path, source_size, updated_at)
                 VALUES ('codex', 'raw_jsonl', 'raw/codex/codex_session-1.jsonl', 10, '2026-01-01T00:00:00Z');",
            )
            .unwrap();
            drop(conn);
        }

        // First open runs the v3 migration (tool CHECK gains pi on every
        // tool-constrained table).
        let conn = open_index(&db_path).unwrap();
        let events_sql = table_sql(&conn, "events");
        assert!(events_sql.contains("'pi'"), "{events_sql}");
        for table in [
            "sessions",
            "messages",
            "tool_events",
            "compactions",
            "memories",
            "checkpoints",
        ] {
            let sql = table_sql(&conn, table);
            assert!(sql.contains("'pi'"), "{table}: {sql}");
        }
        assert!(table_sql(&conn, "events").contains("'memory.file'"));

        // The legacy row survived with its id.
        let (count, max_id): (i64, i64) = conn
            .query_row("SELECT COUNT(*), MAX(id) FROM events", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .unwrap();
        assert_eq!((count, max_id), (1, 1));
        let memory_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
            .unwrap();
        assert_eq!(memory_count, 1);
        let checkpoint_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM checkpoints", [], |row| row.get(0))
            .unwrap();
        assert_eq!(checkpoint_count, 1);

        // Migration recorded once.
        let version: Option<i64> = conn
            .query_row(
                "SELECT version FROM schema_migrations WHERE version = 3",
                [],
                |row| row.get(0),
            )
            .optional()
            .unwrap();
        assert_eq!(version, Some(3));

        // A pi event now inserts cleanly through the widened CHECK.
        conn.execute_batch(
            "INSERT INTO sessions(tool, session_id, filename_session_id, started_at, updated_at, raw_file)
             VALUES ('pi', 'pi-session-1', 'pi-session-1', '2026-01-02T00:00:00Z', '2026-01-02T00:00:00Z', 'raw/pi/pi_pi-session-1.jsonl');
             INSERT INTO events(
               tool, session_id, dedupe_key, schema_version, captured_at, source,
               source_event_type, canonical_type, raw_file, raw_line, searchable_text, compaction_state,
               payload_json
             ) VALUES (
               'pi', 'pi-session-1', 'sha256:pi-event', 1, '2026-01-02T00:00:00Z', 'backfill',
               'message.user', 'user.message', 'raw/pi/pi_pi-session-1.jsonl', 1, 'pi prompt', 'none',
               '{\"text\": \"pi prompt\"}'
             );",
        )
        .unwrap();
        let id: i64 = conn
            .query_row(
                "SELECT id FROM events WHERE dedupe_key = 'sha256:pi-event'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(id, 2);

        // All schema.sql indexes were recreated after the DROP TABLEs.
        for index in [
            "idx_events_tool_session_raw",
            "idx_events_canonical_captured",
            "idx_events_session_captured",
            "idx_events_tool_captured",
            "idx_messages_session_sequence",
            "idx_tool_events_session",
            "idx_tool_events_name",
            "idx_compactions_session",
            "idx_memories_tool_project",
            "idx_memories_tool_name_project",
            "idx_memories_native_path",
        ] {
            let exists: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = ?1",
                    [index],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(exists, 1, "missing index {index}");
        }
        drop(conn);

        // Reopening is a no-op: the migration does not run twice.
        let conn = open_index(&db_path).unwrap();
        let migration_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM schema_migrations WHERE version = 3",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(migration_count, 1);
    }

    #[test]
    fn pre_memory_index_runs_v2_then_v3_and_keeps_both_checks() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");

        // Pre-memory, pre-pi store: strip memory.file/memory_sync and pi from
        // the current events DDL.
        let ddl = legacy_events_ddl()
            .replace(
                "'source.discontinuity',\n      'error',\n      'memory.file'",
                "'source.discontinuity',\n      'error'",
            )
            .replace("'app_server',\n      'memory_sync'", "'app_server'");
        build_legacy_store(&db_path, &ddl, true);

        let conn = open_index(&db_path).unwrap();
        let events_sql = table_sql(&conn, "events");
        assert!(events_sql.contains("'memory.file'"), "{events_sql}");
        assert!(events_sql.contains("'memory_sync'"), "{events_sql}");
        assert!(events_sql.contains("'pi'"), "{events_sql}");
        let (count, max_id): (i64, i64) = conn
            .query_row("SELECT COUNT(*), MAX(id) FROM events", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .unwrap();
        assert_eq!((count, max_id), (1, 1));
        let v2: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM schema_migrations WHERE version = 2",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let v3: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM schema_migrations WHERE version = 3",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!((v2, v3), (1, 1));
    }

    #[test]
    fn pre_unclassified_index_admits_unclassified_without_losing_rows() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        build_legacy_store(&db_path, &legacy_events_ddl(), true);

        let conn = open_index(&db_path).unwrap();
        let events_sql = table_sql(&conn, "events");
        assert!(events_sql.contains("'unclassified'"), "{events_sql}");
        assert!(events_sql.contains("'error'"), "{events_sql}");
        let (count, max_id, canonical_type): (i64, i64, String) = conn
            .query_row(
                "SELECT COUNT(*), MAX(id), MAX(canonical_type) FROM events",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!((count, max_id), (1, 1));
        assert_eq!(canonical_type, "user.message");
        conn.execute_batch(
            "INSERT INTO events(
               tool, session_id, dedupe_key, schema_version, captured_at, source,
               source_event_type, canonical_type, raw_file, raw_line, searchable_text, compaction_state,
               payload_json
             ) VALUES (
               'codex', 'session-1', 'sha256:unclassified', 1, '2026-01-01T00:00:01Z', 'backfill',
               'event_msg', 'unclassified', 'raw/codex/codex_session-1.jsonl', 2, '', 'none',
               '{\"type\": \"event_msg\"}'
             );",
        )
        .unwrap();
        let index_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'index' AND name = 'idx_events_canonical_captured'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(index_count, 1);
        drop(conn);

        let conn = open_index(&db_path).unwrap();
        let v4: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM schema_migrations WHERE version = 4",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(v4, 1);
    }

    /// The events insert is `INSERT OR IGNORE`, which also ignores CHECK
    /// violations: a canonical type missing from the CHECK list is dropped
    /// from the index without an error. Every variant must be admitted.
    #[test]
    fn events_check_admits_every_canonical_type() {
        fn listed(canonical_type: CanonicalType) -> &'static str {
            match canonical_type {
                CanonicalType::SessionStarted
                | CanonicalType::SessionResumed
                | CanonicalType::SessionEnded
                | CanonicalType::UserMessage
                | CanonicalType::AssistantDelta
                | CanonicalType::AssistantMessage
                | CanonicalType::ToolCall
                | CanonicalType::ToolResult
                | CanonicalType::PermissionRequested
                | CanonicalType::PermissionReplied
                | CanonicalType::FileChanged
                | CanonicalType::CompactionBefore
                | CanonicalType::CompactionAfter
                | CanonicalType::SourceDiscontinuity
                | CanonicalType::Error
                | CanonicalType::Unclassified
                | CanonicalType::MemoryFile => canonical_type.as_str(),
            }
        }
        let every = [
            CanonicalType::SessionStarted,
            CanonicalType::SessionResumed,
            CanonicalType::SessionEnded,
            CanonicalType::UserMessage,
            CanonicalType::AssistantDelta,
            CanonicalType::AssistantMessage,
            CanonicalType::ToolCall,
            CanonicalType::ToolResult,
            CanonicalType::PermissionRequested,
            CanonicalType::PermissionReplied,
            CanonicalType::FileChanged,
            CanonicalType::CompactionBefore,
            CanonicalType::CompactionAfter,
            CanonicalType::SourceDiscontinuity,
            CanonicalType::Error,
            CanonicalType::Unclassified,
            CanonicalType::MemoryFile,
        ];
        for canonical_type in every {
            let quoted = format!("'{}'", listed(canonical_type));
            assert!(SQLITE_SCHEMA.contains(&quoted), "schema.sql lacks {quoted}");
            assert!(
                EVENTS_TABLE_WITH_UNCLASSIFIED.contains(&quoted),
                "v4 events DDL lacks {quoted}"
            );
        }
    }

    fn events_rootpage(db_path: &std::path::Path) -> i64 {
        rusqlite::Connection::open(db_path)
            .unwrap()
            .query_row(
                "SELECT rootpage FROM sqlite_master WHERE type = 'table' AND name = 'events'",
                [],
                |row| row.get(0),
            )
            .unwrap()
    }

    #[test]
    fn unclassified_migration_widens_the_check_without_rebuilding() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        let v3_events = EVENTS_TABLE_WITH_PI.replace("events_rebuilt", "events");
        build_legacy_store(&db_path, &v3_events, true);
        let rootpage_before = events_rootpage(&db_path);

        let conn = open_index(&db_path).unwrap();
        assert!(table_sql(&conn, "events").contains("'unclassified'"));
        let integrity: String = conn
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))
            .unwrap();
        assert_eq!(integrity, "ok");
        conn.execute_batch(
            "INSERT INTO events(
               tool, session_id, dedupe_key, schema_version, captured_at, source,
               source_event_type, canonical_type, raw_file, raw_line, searchable_text,
               compaction_state, payload_json
             ) VALUES (
               'codex', 'session-1', 'sha256:in-place', 1, '2026-01-01T00:00:01Z', 'backfill',
               'event_msg', 'unclassified', 'raw/codex/codex_session-1.jsonl', 2, '', 'none', '{}'
             );",
        )
        .unwrap();
        drop(conn);

        assert_eq!(events_rootpage(&db_path), rootpage_before);
    }

    #[test]
    fn unclassified_migration_rebuilds_a_check_with_unexpected_text() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        let odd_events = EVENTS_TABLE_WITH_PI
            .replace("events_rebuilt", "events")
            .replace(
                CANONICAL_CHECK_TAIL_BEFORE_UNCLASSIFIED,
                "'error', 'memory.file'",
            );
        build_legacy_store(&db_path, &odd_events, true);

        let conn = open_index(&db_path).unwrap();
        assert!(table_sql(&conn, "events").contains("'unclassified'"));
        let (count, max_id): (i64, i64) = conn
            .query_row("SELECT COUNT(*), MAX(id) FROM events", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .unwrap();
        assert_eq!((count, max_id), (1, 1));
        let v4: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM schema_migrations WHERE version = 4",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(v4, 1);
    }

    const SEEDED_UUID: &str = "3f2b8c1d-9a4e-4b7f-8c2d-1e5f6a7b8c9d";

    /// A store at the shape before migration 5, with event 1 (user.message)
    /// from `seed_codex_event`.
    fn build_pre_message_migration_store(db_path: &std::path::Path) {
        let current_events = EVENTS_TABLE_WITH_UNCLASSIFIED.replace("events_rebuilt", "events");
        build_legacy_store(db_path, &current_events, true);
    }

    fn insert_codex_event(conn: &rusqlite::Connection, id: i64, canonical_type: &str) {
        conn.execute(
            "INSERT INTO events(
               id, tool, session_id, dedupe_key, schema_version, captured_at, source,
               source_event_type, canonical_type, raw_file, raw_line, searchable_text,
               compaction_state, payload_json
             ) VALUES (?1, 'codex', 'session-1', ?2, 1, '2026-01-01T00:00:00Z', 'hook',
               'x', ?3, 'raw/codex/codex_session-1.jsonl', ?1, '', 'none', '{}')",
            rusqlite::params![id, format!("sha256:event-{id}"), canonical_type],
        )
        .unwrap();
    }

    #[test]
    fn event_id_bounds_read_only_the_two_ends_of_the_primary_key() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        initialize_database(&db_path).unwrap();
        let conn = Connection::open(&db_path).unwrap();
        conn.execute(
            "INSERT INTO sessions(tool, session_id, filename_session_id, started_at, updated_at, raw_file)
             VALUES ('codex', 'session-1', 'session-1', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'raw/codex/codex_session-1.jsonl')",
            [],
        )
        .unwrap();
        for id in 1..=200 {
            insert_codex_event(&conn, id, "tool.result");
        }

        let mut statement = conn.prepare(EVENT_ID_BOUNDS_SQL).unwrap();
        let bounds: (Option<i64>, Option<i64>) = statement
            .query_row([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap();

        assert_eq!(bounds, (Some(1), Some(200)));
        // Every open runs this query: a scan would read every event row.
        assert_eq!(
            statement.get_status(rusqlite::StatementStatus::FullscanStep),
            0
        );
    }

    fn count_where(conn: &rusqlite::Connection, table: &str, condition: &str) -> i64 {
        conn.query_row(
            &format!("SELECT COUNT(*) FROM {table} WHERE {condition}"),
            [],
            |row| row.get(0),
        )
        .unwrap()
    }

    fn message_rows(conn: &rusqlite::Connection) -> Vec<(i64, String, Option<String>)> {
        let mut statement = conn
            .prepare("SELECT id, role, text FROM messages ORDER BY id")
            .unwrap();
        let rows = statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap();
        rows.map(|row| row.unwrap()).collect()
    }

    #[test]
    fn user_only_message_text_migration_nulls_other_roles_and_keeps_ids() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        build_pre_message_migration_store(&db_path);
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        insert_codex_event(&conn, 2, "assistant.message");
        insert_codex_event(&conn, 3, "tool.result");
        conn.execute_batch(
            "INSERT INTO messages(id, event_id, tool, session_id, role, text, sequence) VALUES
               (10, 1, 'codex', 'session-1', 'user', 'legacy prompt', 1),
               (11, 2, 'codex', 'session-1', 'assistant', 'answer', 2),
               (12, 3, 'codex', 'session-1', 'tool', 'output', 3);",
        )
        .unwrap();
        drop(conn);

        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        assert_eq!(
            message_rows(&conn),
            vec![
                (10, "user".to_string(), Some("legacy prompt".to_string())),
                (11, "assistant".to_string(), None),
                (12, "tool".to_string(), None),
            ]
        );
        assert_eq!(
            count_where(
                &conn,
                "sqlite_master",
                "type = 'index' AND name = 'idx_messages_session_sequence'"
            ),
            1
        );
        assert_eq!(count_where(&conn, "schema_migrations", "version = 5"), 1);
        drop(conn);

        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        assert_eq!(message_rows(&conn).len(), 3);
        assert_eq!(count_where(&conn, "schema_migrations", "version = 5"), 1);
    }

    #[test]
    fn messages_check_rejects_assistant_text_and_user_without_text() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        conn.execute_batch(
            "INSERT INTO sessions(tool, session_id, filename_session_id, raw_file)
             VALUES ('codex', 'session-1', 'session-1', 'raw');",
        )
        .unwrap();
        insert_codex_event(&conn, 1, "assistant.message");
        insert_codex_event(&conn, 2, "user.message");
        let insert = |event_id: i64, role: &str, text: Option<&str>| {
            conn.execute(
                "INSERT INTO messages(event_id, tool, session_id, role, text)
                 VALUES (?1, 'codex', 'session-1', ?2, ?3)",
                rusqlite::params![event_id, role, text],
            )
        };
        assert!(insert(1, "assistant", Some("text")).is_err());
        assert!(insert(2, "user", None).is_err());
        assert!(insert(1, "assistant", None).is_ok());
        assert!(insert(2, "user", Some("text")).is_ok());
    }

    #[test]
    fn fresh_database_records_bounded_paths_and_commit_refs_but_not_message_rebuild() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        assert_eq!(count_where(&conn, "schema_migrations", "version = 5"), 0);
        assert_eq!(count_where(&conn, "schema_migrations", "version = 6"), 1);
        assert_eq!(count_where(&conn, "schema_migrations", "version = 7"), 1);
    }

    #[test]
    fn indexing_stores_text_for_user_events_and_null_for_assistant_events() {
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        crate::init_home(&home).unwrap();
        crate::ingest_hook_event(
            &home,
            crate::Tool::Claude,
            serde_json::json!({
                "session_id": "roles-session",
                "hook_event_name": "UserPromptSubmit",
                "message_id": "roles-1",
                "prompt": "user wording"
            }),
        )
        .unwrap();
        crate::ingest_hook_event(
            &home,
            crate::Tool::Claude,
            serde_json::json!({
                "session_id": "roles-session",
                "hook_event_name": "MessageDisplay",
                "message_id": "roles-2",
                "final": true,
                "text": "assistant wording"
            }),
        )
        .unwrap();
        crate::index_once(&home).unwrap();

        let db_path = home.join("index").join("harness.db");
        let conn = open_index(&db_path).unwrap();
        let rows: Vec<(String, Option<String>)> = message_rows(&conn)
            .into_iter()
            .map(|(_, role, text)| (role, text))
            .collect();
        assert_eq!(
            rows,
            vec![
                ("user".to_string(), Some("user wording".to_string())),
                ("assistant".to_string(), None),
            ]
        );
    }

    #[test]
    fn bounded_file_paths_migration_keeps_only_storable_paths() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        build_pre_message_migration_store(&db_path);
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let at_bound = format!("/{}", "a".repeat(MAX_STORED_PATH_BYTES - 1));
        let over_bound = format!("/{}", "a".repeat(MAX_STORED_PATH_BYTES));
        let multibyte_over_bound = "\u{e9}".repeat(MAX_STORED_PATH_BYTES / 2 + 1);
        let paths = [
            "/ok/file.rs".to_string(),
            "line\nbreak".to_string(),
            "carriage\rreturn".to_string(),
            over_bound,
            at_bound.clone(),
            multibyte_over_bound,
        ];
        for (index, file_path) in paths.iter().enumerate() {
            let file_id = i64::try_from(index).unwrap() + 1;
            conn.execute(
                "INSERT INTO files(id, path) VALUES (?1, ?2)",
                rusqlite::params![file_id, file_path],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO event_files(event_id, file_id, relationship) VALUES (1, ?1, 'read')",
                [file_id],
            )
            .unwrap();
        }
        drop(conn);

        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        let remaining: Vec<String> = conn
            .prepare("SELECT path FROM files ORDER BY id")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(|row| row.unwrap())
            .collect();
        assert_eq!(remaining, vec!["/ok/file.rs".to_string(), at_bound]);
        let linked: Vec<i64> = conn
            .prepare("SELECT file_id FROM event_files ORDER BY file_id")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(|row| row.unwrap())
            .collect();
        assert_eq!(linked, vec![1, 5]);
        let foreign_keys: i64 = conn
            .query_row("PRAGMA foreign_keys", [], |row| row.get(0))
            .unwrap();
        assert_eq!(foreign_keys, 1);
        assert_eq!(count_where(&conn, "schema_migrations", "version = 6"), 1);
        drop(conn);

        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        assert_eq!(count_where(&conn, "schema_migrations", "version = 6"), 1);
        assert_eq!(count_where(&conn, "files", "1 = 1"), 2);
    }

    #[test]
    fn commit_refs_migration_drops_uuid_parts_and_keeps_real_refs() {
        let temp = tempdir().unwrap();
        let db_path = temp.path().join("harness.db");
        build_pre_message_migration_store(&db_path);
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(EVENT_REFS_SCHEMA).unwrap();
        conn.execute(
            "UPDATE events SET searchable_text = ?1 WHERE id = 1",
            [format!(
                "run {SEEDED_UUID} fixed in 1a2b3c4d5e6f via PR #54"
            )],
        )
        .unwrap();
        conn.execute_batch(
            "INSERT INTO event_refs(event_id, ref_kind, ref_value) VALUES
               (1, 'commit', '3f2b8c1d'),
               (1, 'commit', '1e5f6a7b8c9d'),
               (1, 'commit', '1a2b3c4d5e6f'),
               (1, 'pr', '#54');",
        )
        .unwrap();
        drop(conn);

        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        let refs: Vec<(String, String)> = conn
            .prepare("SELECT ref_kind, ref_value FROM event_refs ORDER BY ref_kind, ref_value")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(|row| row.unwrap())
            .collect();
        assert_eq!(
            refs,
            vec![
                ("commit".to_string(), "1a2b3c4d5e6f".to_string()),
                ("pr".to_string(), "#54".to_string()),
            ]
        );
        assert_eq!(count_where(&conn, "schema_migrations", "version = 7"), 1);
        drop(conn);

        initialize_database(&db_path).unwrap();
        let conn = open_index(&db_path).unwrap();
        assert_eq!(count_where(&conn, "event_refs", "1 = 1"), 2);
        assert_eq!(count_where(&conn, "schema_migrations", "version = 7"), 1);
    }
}

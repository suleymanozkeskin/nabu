//! Search documents of Claude `PostToolBatch` events.
//!
//! A `PostToolBatch` event carries every tool call of a batch, and Claude
//! usually also reports each call as its own `PostToolUse` event with the same
//! `tool_use_id`. The index renders a batch from its calls: a call whose
//! output a `tool.result` twin already holds contributes only its tool name;
//! every other call contributes the document its own `PostToolUse` would have.
//!
//! The full-text index is contentless, so a row is deleted by rendering its
//! document again with exactly the values it was inserted with. The decision
//! which calls were kept in full is therefore stored per event
//! (`batch_renders`, `batch_render_calls`), and every path that renders an
//! indexed event (index, purge, FTS rebuild, reclaim) reads it. A batch event
//! without a stored decision was indexed before this module existed and was
//! rendered by [`search_document_for_event`].
//!
//! Capture identity does not use this module: dedupe keys keep hashing the
//! document of [`search_document_for_event`].

use crate::{
    extract_refs, payload_for_raw_pointer, search_document_for_event, string_field, table_exists,
    CanonicalType, Error, Result, SearchDocument, Tool,
};
use rusqlite::{params, Connection, OptionalExtension, Statement, TransactionBehavior};
use serde::Serialize;
use serde_json::Value;
use sha2::Digest;
use std::collections::HashSet;
use std::path::Path;
use std::str::FromStr;

/// `hook_event_name` of a Claude batch event.
const BATCH_HOOK_EVENT: &str = "PostToolBatch";

/// Batch events rendered again per transaction by
/// [`rerender_legacy_batch_events`], so the write-ahead log stays bounded.
const BATCH_RERENDER_CHUNK: usize = 1_000;

/// What [`rerender_legacy_batch_events`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BatchRerenderReport {
    /// Batch events indexed before stored render decisions, rendered again.
    pub events_rerendered: u64,
    /// Calls of those events whose output stays in the batch row: no
    /// `tool.result` twin holds it.
    pub calls_kept: u64,
    /// Calls whose output left the batch row: a `tool.result` twin holds it.
    pub calls_covered_by_twin: u64,
}

/// The calls of a batch payload (`tool_calls`), or None when `payload` is not
/// a `PostToolBatch` payload with a `tool_calls` array.
pub(crate) fn batch_tool_calls(payload: &Value) -> Option<&[Value]> {
    match string_field(payload, "hook_event_name") {
        Some(BATCH_HOOK_EVENT) => payload.get("tool_calls")?.as_array().map(Vec::as_slice),
        _ => None,
    }
}

/// Search document of a batch event from its calls. A call contributes its
/// full document (as its own `PostToolUse` would) when it has no
/// `tool_use_id` or its id is in `full_calls`; any other call contributes
/// its tool name only. Pure: the same inputs give the same document.
pub(crate) fn batch_search_document(
    payload: &Value,
    full_calls: &HashSet<String>,
) -> SearchDocument {
    let mut intents = Vec::new();
    let mut outputs = Vec::new();
    let mut metadata = Vec::new();
    for call in batch_tool_calls(payload).unwrap_or_default() {
        let keep_in_full = match string_field(call, "tool_use_id") {
            Some(tool_use_id) => full_calls.contains(tool_use_id),
            None => true,
        };
        match keep_in_full {
            true => {
                let document = search_document_for_event(CanonicalType::ToolResult, call);
                intents.push(document.tool_intent);
                outputs.push(document.tool_output);
                metadata.push(document.metadata_text);
            }
            false => intents.push(
                string_field(call, "tool_name")
                    .unwrap_or_default()
                    .to_string(),
            ),
        }
    }
    SearchDocument {
        tool_intent: join_non_empty(intents),
        tool_output: join_non_empty(outputs),
        metadata_text: join_non_empty(metadata),
        ..SearchDocument::default()
    }
}

fn join_non_empty(values: Vec<String>) -> String {
    values
        .into_iter()
        .filter(|value| !value.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The `tool_use_id`s of `calls` that no indexed `tool.result` event of the
/// same tool and session carries as `tool_invocation_id`: the calls to keep
/// in full. Uses `idx_events_tool_invocation`.
pub(crate) fn uncovered_batch_calls(
    conn: &Connection,
    db_path: &Path,
    tool: Tool,
    session_id: &str,
    calls: &[Value],
) -> Result<HashSet<String>> {
    let mut twin = conn
        .prepare_cached(
            "SELECT 1 FROM events
              WHERE tool_invocation_id = ?1 AND tool = ?2 AND session_id = ?3
                AND canonical_type = 'tool.result'
              LIMIT 1",
        )
        .map_err(sqlite_error(db_path))?;
    let mut uncovered = HashSet::new();
    for tool_use_id in calls
        .iter()
        .filter_map(|call| string_field(call, "tool_use_id"))
    {
        let has_twin = twin
            .query_row(params![tool_use_id, tool.as_str(), session_id], |_| Ok(()))
            .optional()
            .map_err(sqlite_error(db_path))?
            .is_some();
        if !has_twin {
            uncovered.insert(tool_use_id.to_string());
        }
    }
    Ok(uncovered)
}

/// Store that batch event `event_id` is rendered by [`batch_search_document`]
/// with `full_calls`. Run in the transaction that inserts its FTS row.
pub(crate) fn record_batch_render(
    conn: &Connection,
    db_path: &Path,
    event_id: i64,
    full_calls: &HashSet<String>,
) -> Result<()> {
    conn.execute(
        "INSERT INTO batch_renders(event_id) VALUES (?1)",
        [event_id],
    )
    .map_err(sqlite_error(db_path))?;
    let mut insert = conn
        .prepare_cached("INSERT INTO batch_render_calls(event_id, tool_use_id) VALUES (?1, ?2)")
        .map_err(sqlite_error(db_path))?;
    for tool_use_id in full_calls {
        insert
            .execute(params![event_id, tool_use_id])
            .map_err(sqlite_error(db_path))?;
    }
    Ok(())
}

/// Reads stored render decisions to give the document an indexed event's FTS
/// row was written with. On a store whose setup has not created
/// `batch_renders` yet, every event uses [`search_document_for_event`].
pub(crate) struct IndexedDocuments<'conn> {
    decision: Option<Statement<'conn>>,
    calls: Option<Statement<'conn>>,
    db_path: &'conn Path,
}

impl<'conn> IndexedDocuments<'conn> {
    pub(crate) fn new(conn: &'conn Connection, db_path: &'conn Path) -> Result<Self> {
        if !table_exists(conn, db_path, "batch_renders")? {
            return Ok(Self {
                decision: None,
                calls: None,
                db_path,
            });
        }
        let prepare = |sql| conn.prepare(sql).map_err(sqlite_error(db_path));
        Ok(Self {
            decision: Some(prepare("SELECT 1 FROM batch_renders WHERE event_id = ?1")?),
            calls: Some(prepare(
                "SELECT tool_use_id FROM batch_render_calls WHERE event_id = ?1",
            )?),
            db_path,
        })
    }

    /// The document event `event_id` was indexed with.
    pub(crate) fn document(
        &mut self,
        event_id: i64,
        canonical_type: CanonicalType,
        payload: &Value,
    ) -> Result<SearchDocument> {
        match self.full_calls(event_id)? {
            Some(full_calls) => Ok(batch_search_document(payload, &full_calls)),
            None => Ok(search_document_for_event(canonical_type, payload)),
        }
    }

    /// The stored `full_calls` of a batch event, or None when it has no
    /// stored decision.
    fn full_calls(&mut self, event_id: i64) -> Result<Option<HashSet<String>>> {
        let (Some(decision), Some(calls)) = (self.decision.as_mut(), self.calls.as_mut()) else {
            return Ok(None);
        };
        let db_path = self.db_path;
        let has_decision = decision
            .query_row([event_id], |_| Ok(()))
            .optional()
            .map_err(sqlite_error(db_path))?
            .is_some();
        if !has_decision {
            return Ok(None);
        }
        let ids = calls
            .query_map([event_id], |row| row.get::<_, String>(0))
            .map_err(sqlite_error(db_path))?
            .collect::<std::result::Result<HashSet<_>, _>>()
            .map_err(sqlite_error(db_path))?;
        Ok(Some(ids))
    }
}

/// Every indexed `tool.result` event's `(tool, session_id,
/// tool_invocation_id)`, as 128-bit SHA-256 prefixes. Read in one pass over
/// `idx_events_tool_invocation`, so re-rendering many batch events needs no
/// lookup per call: on a large store those random lookups made each batch
/// event wait on disk reads. Gives the decisions [`uncovered_batch_calls`]
/// gives while no event is added (the caller holds the index lock).
struct TwinSet(HashSet<u128>);

impl TwinSet {
    fn load(conn: &Connection, db_path: &Path) -> Result<Self> {
        let mut statement = conn
            .prepare(
                "SELECT tool, session_id, tool_invocation_id FROM events
                   INDEXED BY idx_events_tool_invocation
                  WHERE tool_invocation_id IS NOT NULL AND canonical_type = 'tool.result'",
            )
            .map_err(sqlite_error(db_path))?;
        let mut rows = statement.query([]).map_err(sqlite_error(db_path))?;
        let mut keys = HashSet::new();
        while let Some(row) = rows.next().map_err(sqlite_error(db_path))? {
            let tool: String = row.get(0).map_err(sqlite_error(db_path))?;
            let session_id: String = row.get(1).map_err(sqlite_error(db_path))?;
            let tool_use_id: String = row.get(2).map_err(sqlite_error(db_path))?;
            keys.insert(twin_key(&tool, &session_id, &tool_use_id));
        }
        Ok(Self(keys))
    }

    /// The `tool_use_id`s of `calls` that no twin in the set carries.
    fn uncovered(&self, tool: &str, session_id: &str, calls: &[Value]) -> HashSet<String> {
        calls
            .iter()
            .filter_map(|call| string_field(call, "tool_use_id"))
            .filter(|tool_use_id| !self.0.contains(&twin_key(tool, session_id, tool_use_id)))
            .map(str::to_string)
            .collect()
    }
}

/// 128-bit SHA-256 prefix of a twin's identity; the NUL separators keep
/// `("a", "bc")` and `("ab", "c")` apart.
fn twin_key(tool: &str, session_id: &str, tool_use_id: &str) -> u128 {
    let digest = sha2::Sha256::digest(format!("{tool}\0{session_id}\0{tool_use_id}").as_bytes());
    let mut prefix = [0u8; 16];
    prefix.copy_from_slice(&digest[..16]);
    u128::from_be_bytes(prefix)
}

/// One batch event indexed before stored render decisions.
struct LegacyBatchEvent {
    id: i64,
    tool: String,
    session_id: String,
    canonical_type: String,
    raw_file: String,
    raw_line: i64,
    raw_offset: Option<i64>,
    payload_json: Option<String>,
}

/// Render every batch event that has no stored decision again: delete its FTS
/// row with the old document, store the decision, insert the new document,
/// and update `searchable_text` and its `event_refs`. Commits every
/// [`BATCH_RERENDER_CHUNK`] events. The caller holds the index lock, so no
/// index pass adds events meanwhile. After an error, the chunks committed
/// before it stay rendered; running it again continues with the rest.
pub(crate) fn rerender_legacy_batch_events(
    conn: &mut Connection,
    db_path: &Path,
) -> Result<BatchRerenderReport> {
    let ids = legacy_batch_event_ids(conn, db_path)?;
    if ids.is_empty() {
        return Ok(BatchRerenderReport {
            events_rerendered: 0,
            calls_kept: 0,
            calls_covered_by_twin: 0,
        });
    }
    let twins = TwinSet::load(conn, db_path)?;
    let mut report = BatchRerenderReport {
        events_rerendered: 0,
        calls_kept: 0,
        calls_covered_by_twin: 0,
    };
    for chunk in ids.chunks(BATCH_RERENDER_CHUNK) {
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(sqlite_error(db_path))?;
        for event_id in chunk {
            let event = load_legacy_batch_event(&tx, db_path, *event_id)?;
            match rerender_legacy_batch_event(&tx, db_path, &twins, &event)? {
                LegacyRerender::Rerendered { kept, covered } => {
                    report.events_rerendered += 1;
                    report.calls_kept += kept;
                    report.calls_covered_by_twin += covered;
                }
                LegacyRerender::NotABatchPayload => {}
            }
        }
        tx.commit().map_err(sqlite_error(db_path))?;
    }
    Ok(report)
}

fn legacy_batch_event_ids(conn: &Connection, db_path: &Path) -> Result<Vec<i64>> {
    let mut statement = conn
        .prepare(
            "SELECT id FROM events
              WHERE source_event_type = ?1
                AND NOT EXISTS (SELECT 1 FROM batch_renders WHERE batch_renders.event_id = events.id)
              ORDER BY id",
        )
        .map_err(sqlite_error(db_path))?;
    let ids = statement
        .query_map([BATCH_HOOK_EVENT], |row| row.get::<_, i64>(0))
        .map_err(sqlite_error(db_path))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(sqlite_error(db_path))?;
    Ok(ids)
}

fn load_legacy_batch_event(conn: &Connection, db_path: &Path, id: i64) -> Result<LegacyBatchEvent> {
    conn.query_row(
        "SELECT tool, session_id, canonical_type, raw_file, raw_line, raw_offset, payload_json
           FROM events WHERE id = ?1",
        [id],
        |row| {
            Ok(LegacyBatchEvent {
                id,
                tool: row.get(0)?,
                session_id: row.get(1)?,
                canonical_type: row.get(2)?,
                raw_file: row.get(3)?,
                raw_line: row.get(4)?,
                raw_offset: row.get(5)?,
                payload_json: row.get(6)?,
            })
        },
    )
    .map_err(sqlite_error(db_path))
}

/// Outcome of rendering one legacy batch event again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LegacyRerender {
    /// Rendered from its calls: `kept` calls in full, `covered` by a twin.
    Rerendered { kept: u64, covered: u64 },
    /// Its payload has no `tool_calls` array; its row stays as it is.
    NotABatchPayload,
}

/// Render one legacy batch event again from its calls.
fn rerender_legacy_batch_event(
    conn: &Connection,
    db_path: &Path,
    twins: &TwinSet,
    event: &LegacyBatchEvent,
) -> Result<LegacyRerender> {
    let canonical_type = CanonicalType::from_str(&event.canonical_type)?;
    let payload = match event.payload_json.as_deref() {
        Some(payload_json) => serde_json::from_str(payload_json)?,
        None => payload_for_raw_pointer(&event.raw_file, event.raw_line, event.raw_offset)?,
    };
    let Some(calls) = batch_tool_calls(&payload) else {
        return Ok(LegacyRerender::NotABatchPayload);
    };
    let full_calls = twins.uncovered(&event.tool, &event.session_id, calls);
    let covered = calls
        .iter()
        .filter(|call| string_field(call, "tool_use_id").is_some_and(|id| !full_calls.contains(id)))
        .count() as u64;
    let old_document = search_document_for_event(canonical_type, &payload);
    let new_document = batch_search_document(&payload, &full_calls);
    write_fts_row(conn, db_path, event, &old_document, FtsWrite::Delete)?;
    record_batch_render(conn, db_path, event.id, &full_calls)?;
    write_fts_row(conn, db_path, event, &new_document, FtsWrite::Insert)?;
    replace_searchable_text(conn, db_path, event.id, &new_document.render())?;
    Ok(LegacyRerender::Rerendered {
        kept: calls.len() as u64 - covered,
        covered,
    })
}

/// An FTS row write: the contentless `delete` command or a plain insert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FtsWrite {
    Delete,
    Insert,
}

fn write_fts_row(
    conn: &Connection,
    db_path: &Path,
    event: &LegacyBatchEvent,
    document: &SearchDocument,
    write: FtsWrite,
) -> Result<()> {
    let sql = match write {
        FtsWrite::Delete => {
            "INSERT INTO events_fts(events_fts, rowid, user_text, assistant_text, tool_intent, tool_output, metadata_text, tool, session_id, canonical_type, raw_file, raw_line, raw_offset)
             VALUES ('delete', ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)"
        }
        FtsWrite::Insert => {
            "INSERT INTO events_fts(rowid, user_text, assistant_text, tool_intent, tool_output, metadata_text, tool, session_id, canonical_type, raw_file, raw_line, raw_offset)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)"
        }
    };
    conn.execute(
        sql,
        params![
            event.id,
            &document.user_text,
            &document.assistant_text,
            &document.tool_intent,
            &document.tool_output,
            &document.metadata_text,
            &event.tool,
            &event.session_id,
            &event.canonical_type,
            &event.raw_file,
            event.raw_line,
            event.raw_offset,
        ],
    )
    .map_err(sqlite_error(db_path))?;
    Ok(())
}

/// Set the event's `searchable_text` and rebuild its `event_refs` from it.
fn replace_searchable_text(
    conn: &Connection,
    db_path: &Path,
    event_id: i64,
    searchable_text: &str,
) -> Result<()> {
    conn.execute(
        "UPDATE events SET searchable_text = ?2 WHERE id = ?1",
        params![event_id, searchable_text],
    )
    .map_err(sqlite_error(db_path))?;
    conn.execute("DELETE FROM event_refs WHERE event_id = ?1", [event_id])
        .map_err(sqlite_error(db_path))?;
    let mut insert = conn
        .prepare_cached(
            "INSERT OR IGNORE INTO event_refs(event_id, ref_kind, ref_value) VALUES (?1, ?2, ?3)",
        )
        .map_err(sqlite_error(db_path))?;
    for reference in extract_refs(searchable_text) {
        insert
            .execute(params![event_id, reference.kind.as_str(), reference.value])
            .map_err(sqlite_error(db_path))?;
    }
    Ok(())
}

fn sqlite_error(path: &Path) -> impl Fn(rusqlite::Error) -> Error + '_ {
    move |source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{index_once, ingest_hook_event, init_home, open_index};
    use serde_json::json;

    fn post_tool_use(session_id: &str, tool_use_id: &str) -> Value {
        json!({
            "session_id": session_id,
            "hook_event_name": "PostToolUse",
            "tool_name": "Bash",
            "tool_use_id": tool_use_id,
            "tool_input": { "command": "echo twin" },
            "tool_response": { "stdout": "twin output" }
        })
    }

    #[test]
    fn twin_set_decides_like_the_per_call_lookup() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        init_home(&home).unwrap();
        ingest_hook_event(&home, Tool::Claude, post_tool_use("session-a", "toolu_a")).unwrap();
        // Same id in another session: not a twin of a session-a batch.
        ingest_hook_event(&home, Tool::Claude, post_tool_use("session-b", "toolu_c")).unwrap();
        index_once(&home).unwrap();
        let db_path = home.join("index").join("harness.db");
        let conn = open_index(&db_path).unwrap();
        let calls = vec![
            json!({ "tool_use_id": "toolu_a" }),
            json!({ "tool_use_id": "toolu_b" }),
            json!({ "tool_use_id": "toolu_c" }),
            json!({ "tool_name": "Read" }),
        ];
        let expected =
            uncovered_batch_calls(&conn, &db_path, Tool::Claude, "session-a", &calls).unwrap();
        assert_eq!(
            expected,
            HashSet::from(["toolu_b".to_string(), "toolu_c".to_string()])
        );
        let twins = TwinSet::load(&conn, &db_path).unwrap();
        assert_eq!(twins.uncovered("claude", "session-a", &calls), expected);
    }

    #[test]
    fn twin_key_separates_its_parts() {
        assert_ne!(twin_key("a", "bc", "d"), twin_key("ab", "c", "d"));
    }
}

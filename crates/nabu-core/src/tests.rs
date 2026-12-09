//! Unit and integration tests for nabu-core.
//!
//! Swept verbatim from the lib.rs `mod tests` block during the module split;
//! kept as a sibling test module so lib.rs stays a thin facade.

use super::*;
#[cfg(feature = "semantic")]
use rusqlite::params;
use rusqlite::Connection;
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use tempfile::tempdir;

const SEMANTIC_RETRIEVAL_FIXTURE_JSON: &str =
    include_str!("../../../fixtures/semantic/retrieval.json");

#[derive(Debug, Deserialize)]
struct SemanticRetrievalFixture {
    schema_version: u32,
    tool: Tool,
    session_id: String,
    cwd: String,
    project_root: String,
    events: Vec<SemanticRetrievalEvent>,
    queries: Vec<SemanticRetrievalQuery>,
}

#[derive(Debug, Deserialize)]
struct SemanticRetrievalEvent {
    event_id: String,
    role: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct SemanticRetrievalQuery {
    query: String,
    relevant_event_ids: Vec<String>,
}

#[cfg(feature = "semantic")]
struct FakeEmbedder {
    batch_size: usize,
    intra_threads: usize,
    fail_on_call: Option<usize>,
    calls: std::cell::Cell<usize>,
}

#[cfg(feature = "semantic")]
impl FakeEmbedder {
    fn new(batch_size: usize, intra_threads: usize, fail_on_call: Option<usize>) -> Self {
        Self {
            batch_size,
            intra_threads,
            fail_on_call,
            calls: std::cell::Cell::new(0),
        }
    }
}

#[cfg(feature = "semantic")]
impl Embedder for FakeEmbedder {
    fn embed_documents(&self, documents: &[String]) -> Result<Vec<Vec<f32>>> {
        let call = self.calls.get().saturating_add(1);
        self.calls.set(call);
        if self.fail_on_call == Some(call) {
            return Err(Error::SemanticUnavailable(format!(
                "fake embed failure on call {call}"
            )));
        }
        Ok(documents
            .iter()
            .map(|document| {
                let mut vector = vec![0.0; SEMANTIC_VECTOR_DIMENSIONS];
                vector[0] = document.len().max(1) as f32;
                vector
            })
            .collect())
    }

    fn embed_query(&self, _query: &str) -> Result<Vec<f32>> {
        let mut vector = vec![0.0; SEMANTIC_VECTOR_DIMENSIONS];
        vector[0] = 1.0;
        Ok(vector)
    }

    fn document_batch_size(&self) -> usize {
        self.batch_size
    }

    fn intra_threads(&self) -> usize {
        self.intra_threads
    }
}

#[test]
fn envelope_validation_rejects_invalid_enum_values() {
    for (field, value) in [
        ("tool", "bad-tool"),
        ("source", "bad-source"),
        ("canonical_type", "bad.type"),
    ] {
        let mut envelope = valid_envelope_json();
        envelope[field] = json!(value);

        let result = serde_json::from_value::<EventEnvelope>(envelope);
        assert!(result.is_err(), "{field} should reject {value}");
    }
}

#[test]
fn envelope_validation_rejects_mismatched_filename_session_id() {
    let mut envelope: EventEnvelope = serde_json::from_value(valid_envelope_json()).unwrap();
    envelope.filename_session_id = "wrong".to_string();

    assert!(envelope.validate().is_err());
}

fn purge_opts(keep_model: bool, keep_config: bool, dry_run: bool) -> PurgeAllOptions {
    PurgeAllOptions {
        keep_model,
        keep_config,
        dry_run,
    }
}

#[test]
fn purge_all_dry_run_removes_nothing() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    fs::write(home.join("raw/claude/x.jsonl"), b"{}\n").unwrap();

    let report = purge_all(&home, purge_opts(false, false, true)).unwrap();

    assert!(report.dry_run);
    assert!(home.join("raw").is_dir(), "dry run must not delete raw");
    assert!(home.join("index").is_dir());
    assert!(home.join("config.toml").is_file());
    assert!(report.authoritative_in_scope);
    assert_eq!(report.bytes_reclaimed, 0);
    assert!(report.bytes_in_scope > 0);
    let raw = report.artifacts.iter().find(|a| a.name == "raw").unwrap();
    assert_eq!(raw.action, PurgeAction::WouldRemove);
    assert_eq!(raw.tier, PurgeTier::Authoritative);
}

#[test]
fn purge_all_removes_known_artifacts_but_keeps_home_and_foreign_files() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    fs::write(home.join("NOTES.txt"), b"keep me").unwrap();

    let report = purge_all(&home, purge_opts(false, false, false)).unwrap();

    assert!(home.is_dir(), "home directory itself must remain");
    for gone in crate::purge::PURGE_KNOWN_ENTRIES {
        assert!(!home.join(gone).exists(), "{gone} should be removed");
    }
    assert!(
        home.join("NOTES.txt").is_file(),
        "foreign files must be left untouched"
    );
    assert!(report
        .unknown_entries
        .iter()
        .any(|p| p.ends_with("NOTES.txt")));
    assert!(report.authoritative_in_scope);
    assert_eq!(
        report
            .artifacts
            .iter()
            .find(|a| a.name == "raw")
            .unwrap()
            .action,
        PurgeAction::Removed
    );
    assert!(report.bytes_reclaimed > 0);
}

#[test]
fn purge_all_keep_model_and_config_preserves_them() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    fs::write(home.join("models/model.bin"), b"weights").unwrap();

    let report = purge_all(&home, purge_opts(true, true, false)).unwrap();

    assert!(home.join("models").is_dir(), "models kept");
    assert!(home.join("models/model.bin").is_file());
    assert!(home.join("config.toml").is_file(), "config kept");
    assert!(!home.join("raw").exists());
    assert!(!home.join("index").exists());
    assert_eq!(
        report
            .artifacts
            .iter()
            .find(|a| a.name == "models")
            .unwrap()
            .action,
        PurgeAction::Preserved
    );
    assert_eq!(
        report
            .artifacts
            .iter()
            .find(|a| a.name == "config.toml")
            .unwrap()
            .action,
        PurgeAction::Preserved
    );
}

#[test]
fn purge_all_refuses_non_store_directory() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("not-a-store");
    fs::create_dir_all(&home).unwrap();
    fs::write(home.join("random.txt"), b"x").unwrap();

    let err = purge_all(&home, purge_opts(false, false, true)).unwrap_err();
    assert!(matches!(err, Error::Validation(_)));
    assert!(
        home.join("random.txt").is_file(),
        "nothing removed on refusal"
    );
}

#[test]
fn purge_all_missing_home_is_idempotent_noop() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("never-created");

    let report = purge_all(&home, purge_opts(false, false, false)).unwrap();
    assert!(report.artifacts.is_empty());
    assert_eq!(report.bytes_reclaimed, 0);
    assert!(!report.authoritative_in_scope);
}

#[cfg(unix)]
#[test]
fn purge_all_removes_model_symlink_not_its_target() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let external = temp.path().join("external-models");
    fs::create_dir_all(&external).unwrap();
    fs::write(external.join("weights.bin"), b"important").unwrap();
    fs::remove_dir_all(home.join("models")).unwrap();
    std::os::unix::fs::symlink(&external, home.join("models")).unwrap();

    let report = purge_all(&home, purge_opts(false, false, false)).unwrap();

    assert!(!home.join("models").exists(), "symlink unlinked");
    assert!(external.is_dir(), "symlink target preserved");
    assert!(
        external.join("weights.bin").is_file(),
        "target contents preserved"
    );
    assert_eq!(
        report
            .artifacts
            .iter()
            .find(|a| a.name == "models")
            .unwrap()
            .action,
        PurgeAction::Removed
    );
}

#[test]
fn init_home_creates_required_layout_and_valid_sqlite_database() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");

    let report = init_home(&home).unwrap();

    for relative in [
        ".",
        "raw",
        "raw/codex",
        "raw/claude",
        "raw/opencode",
        "spool",
        "spool/dedupe",
        "checkpoints",
        "blobs/sha256",
        "models",
        "logs",
        "backups",
    ] {
        assert!(home.join(relative).is_dir(), "{relative} should exist");
        assert_private_dir_mode(&home.join(relative));
    }
    assert_private_file_mode(&home.join("config.toml"));
    assert!(report.db_path.is_file());
    assert_private_file_mode(&report.db_path);
    if report.db_path.with_file_name("harness.db-wal").exists() {
        assert_private_file_mode(&report.db_path.with_file_name("harness.db-wal"));
    }
    if report.db_path.with_file_name("harness.db-shm").exists() {
        assert_private_file_mode(&report.db_path.with_file_name("harness.db-shm"));
    }

    let conn = Connection::open(&report.db_path).unwrap();
    let integrity: String = conn
        .query_row("PRAGMA integrity_check;", [], |row| row.get(0))
        .unwrap();
    let user_version: i64 = conn
        .query_row("PRAGMA user_version;", [], |row| row.get(0))
        .unwrap();

    assert_eq!(integrity, "ok");
    assert_eq!(user_version, crate::db::SCHEMA_GENERATION);
    assert_eq!(opencode_server_url(&home).unwrap(), None);
}

#[test]
fn open_index_rebuilds_current_shaped_but_empty_fts_table() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "fts-recovery-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "fts-recovery-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "interrupted fts rebuild recovery marker"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let db_path = home.join("index").join("harness.db");
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch("DROP TABLE IF EXISTS events_fts;")
            .unwrap();
        conn.execute_batch(crate::db::EVENTS_FTS_SCHEMA).unwrap();
    }

    open_index(&db_path).unwrap();

    let results = search_history(&home, "interrupted fts rebuild recovery", 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, "fts-recovery-session");
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_feature_loads_sqlite_vec_with_bundled_rusqlite() {
    unsafe {
        rusqlite::ffi::sqlite3_auto_extension(Some(crate::db::sqlite_vec_auto_extension()));
    }

    let conn = Connection::open_in_memory().unwrap();
    let version: String = conn
        .query_row("select vec_version()", [], |row| row.get(0))
        .unwrap();
    assert!(version.starts_with('v'), "{version}");

    conn.execute(
        "create virtual table vectors using vec0(embedding float[4])",
        [],
    )
    .unwrap();
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_feature_initializes_derived_vector_schema() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();

    assert!(table_exists(&conn, &db_path, "vector_units").unwrap());
    assert!(table_exists(&conn, &db_path, "vector_unit_texts").unwrap());
    assert!(table_exists(&conn, &db_path, "vector_unit_embeddings").unwrap());
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_embeddings").unwrap(),
        0
    );
    let version: String = conn
        .query_row("select vec_version()", [], |row| row.get(0))
        .unwrap();
    assert!(version.starts_with('v'), "{version}");

    let footprint = storage_footprint(&home);
    assert_eq!(footprint.vectors_bytes, 0);
    assert!(footprint.index_bytes > 0);
}

#[test]
fn embeddinggemma_prompt_prefixes_are_pinned() {
    assert_eq!(
        query_embedding_input("  auth bug  "),
        "task: search result | query: auth bug"
    );
    assert_eq!(
        document_embedding_input("  fixed login timeout  "),
        "title: none | text: fixed login timeout"
    );
    assert_ne!(
        query_embedding_input("same text"),
        document_embedding_input("same text")
    );
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_vectors_persist_in_sqlite_vec() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();
    ensure_semantic_vector_schema(&conn, &db_path).unwrap();

    let mut vector = vec![0.0_f32; SEMANTIC_VECTOR_DIMENSIONS];
    vector[0] = 1.0;
    let vector_blob = vector_to_blob(&vector).unwrap();
    conn.execute(
        "INSERT INTO vector_unit_embeddings(unit_id, embedding) VALUES (?1, ?2)",
        params![1_i64, vector_blob.clone()],
    )
    .unwrap();

    let unit_id: i64 = conn
        .query_row(
            "SELECT unit_id FROM vector_unit_embeddings
                 WHERE embedding MATCH ?1 AND k = 1
                 ORDER BY distance",
            params![vector_blob],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(unit_id, 1);
    assert_eq!(storage_footprint(&home).vectors_bytes, 1024);
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_index_materializes_units_without_model_or_payload_duplication() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "semantic-units",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "semantic-units-1",
            "prompt": "remember the fuzzy auth regression fix",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture"
        }),
    )
    .unwrap();

    index_once(&home).unwrap();
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();

    assert_eq!(table_count(&conn, &db_path, "vector_units").unwrap(), 1);
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_texts").unwrap(),
        1
    );
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_embeddings").unwrap(),
        0
    );
    let payload_json: Option<String> = conn
        .query_row("SELECT payload_json FROM events LIMIT 1", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert!(payload_json.is_none());
    assert!(!embedding_model_status(&home).semantic_available);
}

#[test]
fn opencode_hook_resolves_session_id_from_native_event_shapes() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    // Message/part/tool/etc. events carry top-level `sessionID`; live plugin
    // payloads may nest the object under `info`/`part`.
    let by_session_id = ingest_hook_event(
        &home,
        Tool::Opencode,
        json!({
            "hook_event_name": "message.updated",
            "id": "msg_abc",
            "sessionID": "ses_top_level",
            "role": "assistant"
        }),
    )
    .unwrap();
    assert!(by_session_id.appended);
    assert!(by_session_id
        .raw_file
        .to_string_lossy()
        .contains("ses_top_level"));

    let nested_part = ingest_hook_event(
        &home,
        Tool::Opencode,
        json!({
            "hook_event_name": "message.part.updated",
            "part": { "id": "prt_1", "sessionID": "ses_nested_part", "type": "text" }
        }),
    )
    .unwrap();
    assert!(nested_part
        .raw_file
        .to_string_lossy()
        .contains("ses_nested_part"));

    // `session.*` events have no `sessionID`; the session id is `id`.
    let session_created = ingest_hook_event(
        &home,
        Tool::Opencode,
        json!({
            "hook_event_name": "session.created",
            "id": "ses_from_id",
            "directory": "/tmp/project"
        }),
    )
    .unwrap();
    assert!(session_created
        .raw_file
        .to_string_lossy()
        .contains("ses_from_id"));
}

#[test]
fn opencode_hook_does_not_mistake_message_id_for_session_id() {
    // A non-session event with `id` but no `sessionID` must NOT fall back to
    // `id` (that would be the message id, not the session id).
    let payload = json!({
        "hook_event_name": "message.updated",
        "id": "msg_no_session"
    });
    let result = opencode_hook_session_id(&payload, "message.updated");
    assert!(matches!(result, Err(Error::Validation(_))));
}

#[test]
fn opencode_hook_rejects_event_without_resolvable_session_id() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let result = ingest_hook_event(
        &home,
        Tool::Opencode,
        json!({ "hook_event_name": "file.edited", "filename": "src/lib.rs" }),
    );
    assert!(matches!(result, Err(Error::Validation(_))));
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_index_no_embed_skips_fake_model_and_leaves_vectors_empty() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    write_fake_semantic_model_files(&home);
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "semantic-no-embed",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "semantic-no-embed-1",
            "prompt": "deferred semantic fake model marker",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture"
        }),
    )
    .unwrap();

    let report = index_once_with_options(
        &home,
        IndexOptions {
            embed: false,
            sync_memory: false,
        },
    )
    .unwrap();
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();

    assert_eq!(report.indexed_events, 1);
    assert_eq!(
        search_history(&home, "deferred semantic fake model", 10)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(table_count(&conn, &db_path, "vector_units").unwrap(), 1);
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_embeddings").unwrap(),
        0
    );
    assert!(!embedding_model_status(&home).semantic_available);
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_index_discloses_unembedded_count_before_model_load() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    write_fake_semantic_model_files(&home);
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "semantic-plan",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "semantic-plan-1",
            "prompt": "semantic plan progress marker",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture"
        }),
    )
    .unwrap();

    let mut progress = Vec::new();
    let result = index_once_with_options_and_progress(&home, IndexOptions::default(), |event| {
        progress.push(event)
    });

    assert!(
        result.is_err(),
        "fake model files should make model loading fail after the plan is emitted"
    );
    assert_eq!(progress.first().unwrap().phase, "embedding_plan");
    assert_eq!(progress.first().unwrap().status, "ready");
    assert_eq!(progress.first().unwrap().total_units, 1);
    assert!(progress
        .iter()
        .any(|event| event.phase == "loading_model" && event.status == "started"));
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_collect_uses_compact_unit_texts_and_backfills_legacy_rows() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "semantic-texts",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "semantic-texts-1",
            "prompt": "compact vector unit text marker",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_texts").unwrap(),
        1
    );
    conn.execute("DELETE FROM vector_unit_texts", []).unwrap();
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_texts").unwrap(),
        0
    );

    let units = collect_unembedded_units(&conn, &db_path).unwrap();
    assert_eq!(units.len(), 1);
    assert!(units[0].text.contains("compact vector unit text marker"));
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_texts").unwrap(),
        1
    );
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_index_does_not_load_fake_model_when_no_units_need_embedding() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    write_fake_semantic_model_files(&home);

    let mut progress = Vec::new();
    let embedded =
        embed_index_if_available_with_progress(&home, |event| progress.push(event)).unwrap();

    assert_eq!(embedded, 0);
    assert!(progress.is_empty());
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_model_download_is_noop_when_cache_is_complete() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    write_fake_semantic_model_files(&home);

    let mut progress = Vec::new();
    let report = download_embedding_model_with_progress(&home, SEMANTIC_MODEL_ID, |event| {
        progress.push(event)
    })
    .unwrap();

    assert!(progress.is_empty());
    assert_eq!(report.downloaded_files, 0);
    assert_eq!(report.total_files, SEMANTIC_MODEL_REMOTE_FILES.len());
    assert!(report.on_disk_bytes > 0);
}

// verify_file_sha256 and the pinned digest table are exercised without the
// network: no HTTP call is made, only local temp-file hashing.

#[test]
fn verify_file_sha256_accepts_matching_digest() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("model-file.bin");
    fs::write(&path, b"integrity-check-fixture").unwrap();
    let expected = sha256_hex_of_file(&path).unwrap();

    assert!(verify_file_sha256("model-file.bin", &path, &expected).is_ok());
    // Digest comparison is case-insensitive.
    assert!(verify_file_sha256("model-file.bin", &path, &expected.to_uppercase()).is_ok());
}

#[test]
fn verify_file_sha256_rejects_mismatched_digest() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("model-file.bin");
    fs::write(&path, b"integrity-check-fixture").unwrap();
    let wrong_digest = "0".repeat(64);

    let err = verify_file_sha256("model-file.bin", &path, &wrong_digest).unwrap_err();
    let message = err.to_string();
    assert!(message.contains("model-file.bin"));
    assert!(message.contains(&wrong_digest));
}

#[test]
fn verify_file_sha256_rejects_truncated_file() {
    // A file truncated mid-copy hashes differently from the full file's
    // pinned digest, so it is caught the same way a corrupted download is.
    let temp = tempdir().unwrap();
    let full_path = temp.path().join("full.bin");
    let truncated_path = temp.path().join("truncated.bin");
    let content = b"integrity-check-fixture-with-more-bytes-than-a-truncated-copy-would-have";
    fs::write(&full_path, content).unwrap();
    fs::write(&truncated_path, &content[..content.len() / 2]).unwrap();
    let expected = sha256_hex_of_file(&full_path).unwrap();

    assert!(verify_file_sha256("truncated.bin", &truncated_path, &expected).is_err());
}

#[test]
fn install_verified_file_renames_verified_temp_and_leaves_no_remnants() {
    let temp = tempdir().unwrap();
    let source_path = temp.path().join("source.bin");
    let content = b"installed-model-file-fixture";
    fs::write(&source_path, content).unwrap();
    let expected = sha256_hex_of_file(&source_path).unwrap();
    let target_dir = temp.path().join("models");
    let target_path = target_dir.join("model.onnx");

    let bytes = install_verified_file("model.onnx", &source_path, &target_path, &expected).unwrap();

    assert_eq!(bytes, content.len() as u64);
    assert_eq!(fs::read(&target_path).unwrap(), content);
    // Install goes through a temp name plus rename: after success only the
    // final file remains, with no *.tmp remnants in the target directory.
    let entries: Vec<_> = fs::read_dir(&target_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(entries, vec![std::ffi::OsString::from("model.onnx")]);
}

#[test]
fn install_verified_file_mismatch_leaves_no_target_or_temp() {
    let temp = tempdir().unwrap();
    let source_path = temp.path().join("source.bin");
    fs::write(&source_path, b"installed-model-file-fixture").unwrap();
    let wrong_digest = "0".repeat(64);
    let target_dir = temp.path().join("models");
    let target_path = target_dir.join("model.onnx");

    let err =
        install_verified_file("model.onnx", &source_path, &target_path, &wrong_digest).unwrap_err();

    assert!(err.to_string().contains("model.onnx"));
    // Neither the final path nor a temp remnant may exist after a failed
    // install; the directory stays empty.
    assert_eq!(fs::read_dir(&target_dir).unwrap().count(), 0);
}

#[test]
fn semantic_model_file_sha256_table_covers_every_remote_file() {
    for (remote, _) in SEMANTIC_MODEL_REMOTE_FILES {
        let digest = model_file_expected_sha256(remote)
            .unwrap_or_else(|| panic!("missing pinned sha256 digest for {remote}"));
        assert_eq!(digest.len(), 64, "digest for {remote} is not 64 hex chars");
        assert!(
            digest.chars().all(|c| c.is_ascii_hexdigit()),
            "digest for {remote} is not hex"
        );
    }
    assert_eq!(
        SEMANTIC_MODEL_FILE_SHA256.len(),
        SEMANTIC_MODEL_REMOTE_FILES.len(),
        "digest table and remote file list must stay in lockstep"
    );
    assert_eq!(
        SEMANTIC_MODEL_REVISION.len(),
        40,
        "revision must be a full git sha"
    );
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_embedding_batches_by_length_and_streams_progress() {
    let mut units = vec![
        UnembeddedUnit {
            unit_id: 2,
            text: "x ".repeat(200),
            estimated_tokens: 200,
        },
        UnembeddedUnit {
            unit_id: 3,
            text: "tiny".to_string(),
            estimated_tokens: estimated_embedding_token_count("tiny"),
        },
        UnembeddedUnit {
            unit_id: 1,
            text: "short unit".to_string(),
            estimated_tokens: estimated_embedding_token_count("short unit"),
        },
    ];
    bucket_unembedded_units(&mut units);
    assert_eq!(
        units.iter().map(|unit| unit.unit_id).collect::<Vec<_>>(),
        vec![1, 3, 2]
    );

    let progress = embedding_index_progress(
        "embedding",
        "running",
        50,
        100,
        Instant::now() - StdDuration::from_secs(2),
        &FakeEmbedder::new(64, 8, None),
        2048,
    );
    assert_eq!(progress.batch_size, 64);
    assert_eq!(progress.write_chunk_size, 2048);
    assert_eq!(progress.intra_threads, 8);
    assert!(progress.units_per_second > 0.0);
    assert!(progress.eta_seconds.is_some());
}

#[cfg(feature = "semantic")]
#[test]
fn semantic_embedding_writes_commit_in_resumable_chunks() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    for index in 0..3 {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": "semantic-resume",
                "hook_event_name": "UserPromptSubmit",
                "message_id": format!("semantic-resume-{index}"),
                "sequence": index,
                "prompt": format!("semantic resumable embedding unit {index}"),
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture"
            }),
        )
        .unwrap();
    }
    index_once(&home).unwrap();

    let db_path = home.join("index").join("harness.db");
    let mut conn = open_index(&db_path).unwrap();
    assert_eq!(table_count(&conn, &db_path, "vector_units").unwrap(), 3);

    let failing = FakeEmbedder::new(1, 4, Some(3));
    let mut failed_progress = Vec::new();
    let result = embed_unembedded_units_with_config(
        &mut conn,
        &db_path,
        &failing,
        EmbeddingWriteConfig {
            write_chunk_size: 2,
        },
        |event| failed_progress.push(event),
    );
    assert!(result.is_err());
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_embeddings").unwrap(),
        2
    );
    assert_eq!(failed_progress.first().unwrap().status, "started");

    let succeeding = FakeEmbedder::new(1, 4, None);
    let mut resumed_progress = Vec::new();
    let embedded = embed_unembedded_units_with_config(
        &mut conn,
        &db_path,
        &succeeding,
        EmbeddingWriteConfig {
            write_chunk_size: 2,
        },
        |event| resumed_progress.push(event),
    )
    .unwrap();
    assert_eq!(embedded, 1);
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_embeddings").unwrap(),
        3
    );
    assert_eq!(resumed_progress.first().unwrap().status, "started");
    assert_eq!(resumed_progress.last().unwrap().status, "completed");
    assert_eq!(resumed_progress.last().unwrap().embedded_units, 1);
    assert_eq!(resumed_progress.last().unwrap().total_units, 1);
}

#[cfg(feature = "semantic")]
#[test]
#[ignore = "semantic acceptance requires a local embedding model cache"]
fn semantic_acceptance_no_embed_defers_vectors_until_later_default_index() {
    let model_home = required_semantic_test_model_home();
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    attach_semantic_model_cache(&home, &model_home);
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "semantic-deferred-real-model",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "semantic-deferred-real-model-1",
            "prompt": "defer semantic embedding until the later default index pass",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture"
        }),
    )
    .unwrap();

    let first = index_once_with_options(
        &home,
        IndexOptions {
            embed: false,
            sync_memory: false,
        },
    )
    .unwrap();
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();
    assert_eq!(first.indexed_events, 1);
    assert_eq!(table_count(&conn, &db_path, "vector_units").unwrap(), 1);
    assert_eq!(
        table_count(&conn, &db_path, "vector_unit_embeddings").unwrap(),
        0
    );
    assert!(!embedding_model_status(&home).semantic_available);

    let mut progress = Vec::new();
    let second = index_once_with_options_and_progress(&home, IndexOptions::default(), |event| {
        progress.push(event)
    })
    .unwrap();
    assert_eq!(second.indexed_events, 0);
    assert!(
        table_count(&conn, &db_path, "vector_unit_embeddings").unwrap() > 0,
        "default index should embed units deferred by --no-embed"
    );
    assert!(embedding_model_status(&home).semantic_available);
    assert_eq!(progress.first().unwrap().phase, "embedding_plan");
    assert_eq!(progress.first().unwrap().total_units, 1);
}

#[cfg(feature = "semantic")]
#[test]
#[ignore = "semantic acceptance requires a local embedding model cache"]
fn semantic_acceptance_hybrid_beats_lexical_on_labeled_retrieval_fixture() {
    let model_home = required_semantic_test_model_home();
    let fixture = semantic_retrieval_fixture();
    assert!(!fixture.events.is_empty());
    assert!(!fixture.queries.is_empty());

    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    attach_semantic_model_cache(&home, &model_home);
    seed_semantic_retrieval_fixture(&home, &fixture);
    index_once(&home).unwrap();
    assert!(embedding_model_status(&home).semantic_available);

    let k = 3usize;
    let first_results = hybrid_result_ids_by_query(&home, &fixture, k);
    let first_vectors = vector_snapshot(&home);
    assert!(!first_vectors.is_empty());

    let mut strict_wins = 0usize;
    let mut aggregate_lexical_precision = 0.0;
    let mut aggregate_hybrid_precision = 0.0;
    let mut aggregate_lexical_recall = 0.0;
    let mut aggregate_hybrid_recall = 0.0;
    for query in &fixture.queries {
        let relevant = query
            .relevant_event_ids
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        let lexical = result_event_ids(
            &home,
            search_history_page(
                &home,
                &query.query,
                SearchOptions {
                    mode: SearchMode::Lexical,
                    limit: k,
                    dedupe: false,
                    ..SearchOptions::default()
                },
            )
            .unwrap()
            .results,
        );
        let hybrid = result_event_ids(
            &home,
            search_history_page(
                &home,
                &query.query,
                SearchOptions {
                    mode: SearchMode::Hybrid,
                    limit: k,
                    dedupe: false,
                    ..SearchOptions::default()
                },
            )
            .unwrap()
            .results,
        );
        let lexical_precision = precision_at_k(&lexical, &relevant, k);
        let hybrid_precision = precision_at_k(&hybrid, &relevant, k);
        let lexical_recall = recall_at_k(&lexical, &relevant, k);
        let hybrid_recall = recall_at_k(&hybrid, &relevant, k);
        aggregate_lexical_precision += lexical_precision;
        aggregate_hybrid_precision += hybrid_precision;
        aggregate_lexical_recall += lexical_recall;
        aggregate_hybrid_recall += hybrid_recall;

        eprintln!(
                "semantic fixture query={:?} lexical_ids={:?} hybrid_ids={:?} precision@{} lexical={:.3} hybrid={:.3} recall@{} lexical={:.3} hybrid={:.3}",
                query.query,
                lexical,
                hybrid,
                k,
                lexical_precision,
                hybrid_precision,
                k,
                lexical_recall,
                hybrid_recall
            );
        assert!(
            hybrid_precision >= lexical_precision,
            "hybrid precision regressed for query {:?}: lexical {:?} ({:.3}), hybrid {:?} ({:.3})",
            query.query,
            lexical,
            lexical_precision,
            hybrid,
            hybrid_precision
        );
        assert!(
            hybrid_recall >= lexical_recall,
            "hybrid recall regressed for query {:?}: lexical {:?} ({:.3}), hybrid {:?} ({:.3})",
            query.query,
            lexical,
            lexical_recall,
            hybrid,
            hybrid_recall
        );
        if hybrid_precision > lexical_precision || hybrid_recall > lexical_recall {
            strict_wins += 1;
        }
    }
    let query_count = fixture.queries.len() as f64;
    eprintln!(
            "semantic fixture aggregate precision@{} lexical={:.3} hybrid={:.3} recall@{} lexical={:.3} hybrid={:.3} strict_wins={}/{}",
            k,
            aggregate_lexical_precision / query_count,
            aggregate_hybrid_precision / query_count,
            k,
            aggregate_lexical_recall / query_count,
            aggregate_hybrid_recall / query_count,
            strict_wins,
            fixture.queries.len()
        );
    assert!(
            strict_wins > 0,
            "hybrid tied lexical on every labeled semantic query; this does not prove the M5 retrieval-quality win"
        );

    remove_index_database(&home);
    index_once(&home).unwrap();
    let second_vectors = vector_snapshot(&home);
    let second_results = hybrid_result_ids_by_query(&home, &fixture, k);

    assert_eq!(first_vectors, second_vectors);
    assert_eq!(first_results, second_results);
}

fn semantic_retrieval_fixture() -> SemanticRetrievalFixture {
    serde_json::from_str(SEMANTIC_RETRIEVAL_FIXTURE_JSON)
        .expect("semantic retrieval fixture must be valid JSON")
}

#[cfg(feature = "semantic")]
fn write_fake_semantic_model_files(home: &Path) {
    let model_root = semantic_model_cache_path(home);
    for (_, local) in SEMANTIC_MODEL_REMOTE_FILES {
        let path = model_root.join(local);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"not a real model").unwrap();
    }
}

#[cfg(feature = "semantic")]
fn required_semantic_test_model_home() -> PathBuf {
    semantic_test_model_home().expect(
        "semantic acceptance tests require NABU_SEMANTIC_MODEL_DIR or \
             NABU_SEMANTIC_TEST_HOME to point at a downloaded embeddinggemma-300m-q4 cache",
    )
}

#[cfg(feature = "semantic")]
fn semantic_test_model_home() -> Option<PathBuf> {
    if let Ok(model_dir) = std::env::var("NABU_SEMANTIC_MODEL_DIR") {
        let model_dir = PathBuf::from(model_dir);
        if semantic_model_files_present_at(&model_dir) {
            return Some(model_dir);
        }
    }

    let mut candidates = Vec::new();
    if let Ok(home) = std::env::var("NABU_SEMANTIC_TEST_HOME") {
        candidates.push(PathBuf::from(home));
    }
    if let Ok(home) = std::env::var("NABU_HOME") {
        candidates.push(PathBuf::from(home));
    }
    if let Ok(home) = resolve_home(None) {
        candidates.push(home);
    }

    candidates.into_iter().find_map(|home| {
        let cache_path = semantic_model_cache_path(&home);
        semantic_model_files_present_at(&cache_path).then_some(cache_path)
    })
}

#[cfg(feature = "semantic")]
fn semantic_model_files_present_at(cache_path: &Path) -> bool {
    SEMANTIC_MODEL_REMOTE_FILES
        .iter()
        .all(|(_, local)| cache_path.join(local).is_file())
}

#[cfg(feature = "semantic")]
fn attach_semantic_model_cache(home: &Path, source_cache_path: &Path) {
    let model_root = home.join("models");
    fs::create_dir_all(&model_root).unwrap();
    let target = semantic_model_cache_path(home);
    if target.exists() {
        return;
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(source_cache_path, &target).unwrap();
    }
    #[cfg(not(unix))]
    {
        let _ = source_cache_path;
        panic!("semantic model cache symlink test requires a Unix platform");
    }
}

#[cfg(feature = "semantic")]
fn seed_semantic_retrieval_fixture(home: &Path, fixture: &SemanticRetrievalFixture) {
    for (index, event) in fixture.events.iter().enumerate() {
        let mut payload = json!({
            "session_id": fixture.session_id,
            "message_id": event.event_id,
            "cwd": fixture.cwd,
            "project_root": fixture.project_root,
        });
        match event.role.as_str() {
            "user" => {
                payload["hook_event_name"] = json!("UserPromptSubmit");
                payload["prompt"] = json!(event.text);
            }
            "assistant" => {
                payload["hook_event_name"] = json!("MessageDisplay");
                payload["text"] = json!(event.text);
                payload["index"] = json!(index as i64);
                payload["final"] = json!(true);
            }
            role => panic!("unsupported semantic fixture role: {role}"),
        }
        ingest_hook_event(home, Tool::Claude, payload).unwrap();
    }
}

#[cfg(feature = "semantic")]
fn result_event_ids(home: &Path, results: Vec<SearchResult>) -> Vec<String> {
    results
        .iter()
        .map(|result| result_event_id(home, result))
        .collect()
}

#[cfg(feature = "semantic")]
fn result_event_id(home: &Path, result: &SearchResult) -> String {
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();
    conn.query_row(
        "SELECT COALESCE(message_id, source_event_id, CAST(id AS TEXT))
             FROM events
             WHERE tool = ?1
               AND session_id = ?2
               AND raw_file = ?3
               AND raw_line = ?4
             ORDER BY id
             LIMIT 1",
        params![
            result.tool.as_str(),
            &result.session_id,
            &result.raw_file,
            result.raw_line,
        ],
        |row| row.get(0),
    )
    .unwrap()
}

#[cfg(feature = "semantic")]
fn precision_at_k(ids: &[String], relevant: &BTreeSet<String>, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    relevant_hits_at_k(ids, relevant, k) as f64 / k as f64
}

#[cfg(feature = "semantic")]
fn recall_at_k(ids: &[String], relevant: &BTreeSet<String>, k: usize) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    relevant_hits_at_k(ids, relevant, k) as f64 / relevant.len() as f64
}

#[cfg(feature = "semantic")]
fn relevant_hits_at_k(ids: &[String], relevant: &BTreeSet<String>, k: usize) -> usize {
    ids.iter()
        .take(k)
        .filter(|event_id| relevant.contains(*event_id))
        .count()
}

#[cfg(feature = "semantic")]
fn hybrid_result_ids_by_query(
    home: &Path,
    fixture: &SemanticRetrievalFixture,
    k: usize,
) -> Vec<Vec<String>> {
    fixture
        .queries
        .iter()
        .map(|query| {
            result_event_ids(
                home,
                search_history_page(
                    home,
                    &query.query,
                    SearchOptions {
                        mode: SearchMode::Hybrid,
                        limit: k,
                        dedupe: false,
                        ..SearchOptions::default()
                    },
                )
                .unwrap()
                .results,
            )
        })
        .collect()
}

#[cfg(feature = "semantic")]
fn vector_snapshot(home: &Path) -> Vec<(i64, Vec<u8>)> {
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();
    let mut statement = conn
        .prepare("SELECT unit_id, embedding FROM vector_unit_embeddings ORDER BY unit_id")
        .unwrap();
    let rows = statement
        .query_map([], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
        })
        .unwrap();
    rows.map(|row| row.unwrap()).collect()
}

#[cfg(feature = "semantic")]
fn remove_index_database(home: &Path) {
    let db_path = home.join("index").join("harness.db");
    for path in [
        db_path.clone(),
        db_path.with_file_name("harness.db-wal"),
        db_path.with_file_name("harness.db-shm"),
    ] {
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("failed to remove {}: {error}", path.display()),
        }
    }
}

#[test]
fn opencode_server_url_reads_config_toml_key() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    fs::write(
        home.join("config.toml"),
        "schema_version = 1\n\n[opencode]\nserver_url = \"http://127.0.0.1:4096\"\n",
    )
    .unwrap();

    assert_eq!(
        opencode_server_url(&home).unwrap(),
        Some("http://127.0.0.1:4096".to_string())
    );
}

#[cfg(unix)]
fn assert_private_dir_mode(path: &Path) {
    use std::os::unix::fs::PermissionsExt;

    let mode = fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o700, "{} should be 0700", path.display());
}

#[cfg(not(unix))]
fn assert_private_dir_mode(_path: &Path) {}

#[cfg(unix)]
fn assert_private_file_mode(path: &Path) {
    use std::os::unix::fs::PermissionsExt;

    let mode = fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "{} should be 0600", path.display());
}

#[cfg(not(unix))]
fn assert_private_file_mode(_path: &Path) {}

#[test]
fn redaction_rules_match_contract_and_preserve_safe_text() {
    let fixture = include_str!("../../../fixtures/redaction/secrets.txt");
    let redacted = redact_export_text(fixture);

    for expected in [
        "[REDACTED:PRIVATE_KEY]",
        "Bearer [REDACTED:BEARER_TOKEN]",
        "[REDACTED:API_KEY]",
        "DATABASE_PASSWORD=[REDACTED:ENV_VALUE]",
    ] {
        assert!(redacted.contains(expected), "{expected}");
    }
    for secret in [
        "private-key-material",
        "abcdefghijklmnopqrstuvwxyz123456",
        "supersecretvalue",
        "AKIA1234567890ABCDEF",
    ] {
        assert!(!redacted.contains(secret), "{secret}");
    }
    assert!(redacted.contains("redaction fixture marker keeps safe surrounding text"));
    assert!(redacted.contains("redaction fixture marker keeps trailing safe text"));
}

#[test]
fn env_assignment_regex_matches_export_prefix_and_midline_and_preserves_url_params() {
    // `export FOO=` is the dominant real-world form; the old `^`-anchored
    // regex never matched it because it is preceded by "export ".
    let export_form = redact_export_text("export DB_PASSWORD=supersecret123");
    assert_eq!(export_form, "export DB_PASSWORD=[REDACTED:ENV_VALUE]");

    // Mid-line assignment prefixing a command, e.g. `FOO=1 KEY=... cmd`. The
    // leading non-sensitive `FOO=1` assignment must be left untouched.
    let midline = redact_export_text("FOO=1 KEY=supersecretvalue1 cmd");
    assert_eq!(midline, "FOO=1 KEY=[REDACTED:ENV_VALUE] cmd");

    // A non-sensitive query parameter must not be touched: the sensitive-name
    // filter is the sole precision guard, and "query" does not match
    // API|TOKEN|SECRET|KEY|PASSWORD.
    let url = "https://example.com/search?query=nonsecretlongvalue123";
    assert_eq!(redact_export_text(url), url);
}

#[test]
fn jsonl_export_redacts_env_assignment_embedded_inside_json_string() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "env-embed-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "env-embed-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "run: export DB_PASSWORD=supersecret123 then deploy"
        }),
    )
    .unwrap();

    let redacted =
        export_session_jsonl_with_options(&home, Tool::Claude, "env-embed-session", true).unwrap();

    assert!(!redacted.contains("supersecret123"));
    assert!(redacted.contains("DB_PASSWORD=[REDACTED:ENV_VALUE]"));
    for line in redacted.lines().filter(|line| !line.trim().is_empty()) {
        serde_json::from_str::<Value>(line).expect("redacted jsonl line stays valid JSON");
    }
}

#[test]
fn jsonl_export_redacts_sensitive_json_keys_via_key_based_redaction() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "key-redact-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "key-redact-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "configure the client",
            "api_key": "hunter2hunter2"
        }),
    )
    .unwrap();

    let full = export_session_jsonl_with_options(&home, Tool::Claude, "key-redact-session", false)
        .unwrap();
    assert!(full.contains("hunter2hunter2"));

    let redacted =
        export_session_jsonl_with_options(&home, Tool::Claude, "key-redact-session", true).unwrap();
    assert!(!redacted.contains("hunter2hunter2"));
    assert!(redacted.contains("\"api_key\":\"[REDACTED:ENV_VALUE]\""));
    for line in redacted.lines().filter(|line| !line.trim().is_empty()) {
        serde_json::from_str::<Value>(line).expect("redacted jsonl line stays valid JSON");
    }
}

#[test]
fn jsonl_export_falls_back_to_text_redaction_for_malformed_lines() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let raw_path = canonical_raw_path(&home, Tool::Claude, "malformed-session");
    fs::write(
        &raw_path,
        "{not valid json export DB_PASSWORD=supersecret123\n{\"ok\":true,\"note\":\"fine\"}\n",
    )
    .unwrap();

    let redacted =
        export_session_jsonl_with_options(&home, Tool::Claude, "malformed-session", true).unwrap();

    assert!(!redacted.contains("supersecret123"));
    assert!(redacted.contains("DB_PASSWORD=[REDACTED:ENV_VALUE]"));
    // The well-formed second line round-trips through serde_json (key order
    // is not preserved without the `preserve_order` feature, so check parsed
    // content rather than exact text).
    let second_line = redacted.lines().nth(1).expect("second line present");
    let parsed: Value = serde_json::from_str(second_line).expect("second line stays valid JSON");
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(parsed["note"], json!("fine"));
}

#[test]
fn oversized_payloads_are_spilled_and_indexed_from_blob() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let prompt =
        "oversized payload fixture marker ".repeat((MAX_INLINE_ENVELOPE_BYTES / 32) + 1024);

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "fixture-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "oversized-payload-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": prompt
        }),
    )
    .unwrap();

    let raw_path = canonical_raw_path(&home, Tool::Claude, "fixture-session");
    let raw = fs::read_to_string(&raw_path).unwrap();
    let envelope: EventEnvelope = serde_json::from_str(raw.trim_end()).unwrap();
    let payload_ref = envelope.payload_ref.as_deref().unwrap();
    assert!(payload_ref.starts_with("sha256:"));
    assert!(envelope.payload.is_null());
    let hash = payload_ref.trim_start_matches("sha256:");
    assert!(home
        .join("blobs")
        .join("sha256")
        .join(format!("{hash}.json"))
        .is_file());
    assert!(raw.len() < MAX_INLINE_ENVELOPE_BYTES);

    index_once(&home).unwrap();
    let page = search_history_page(
        &home,
        "oversized payload fixture marker",
        SearchOptions {
            limit: 1,
            include_payload: true,
            dedupe: false,
            max_snippet_chars: 80,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(page.results.len(), 1);
    assert_eq!(page.results[0].session_id, "fixture-session");
    assert!(page.results[0]
        .payload
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap()
        .contains("oversized payload fixture marker"));
}

#[test]
fn purge_session_deletes_exclusive_spilled_blob_but_keeps_shared_blob() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    let oversized = |marker: &str| marker.repeat((MAX_INLINE_ENVELOPE_BYTES / marker.len()) + 1024);

    // Two oversized events in the session to purge spill to two distinct blobs.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "purge-me",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "purge-me-exclusive",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": oversized("exclusive blob marker ")
        }),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "purge-me",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "purge-me-shared",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": oversized("shared blob marker ")
        }),
    )
    .unwrap();

    let raw_path = canonical_raw_path(&home, Tool::Claude, "purge-me");
    let raw = fs::read_to_string(&raw_path).unwrap();
    let hashes: Vec<String> = raw
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let value: Value = serde_json::from_str(line).unwrap();
            value
                .get("payload_ref")
                .and_then(Value::as_str)
                .unwrap()
                .strip_prefix("sha256:")
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(hashes.len(), 2);
    let exclusive_hash = hashes[0].clone();
    let shared_hash = hashes[1].clone();
    assert_ne!(exclusive_hash, shared_hash);

    let blob = |hash: &str| {
        home.join("blobs")
            .join("sha256")
            .join(format!("{hash}.json"))
    };
    assert!(blob(&exclusive_hash).is_file());
    assert!(blob(&shared_hash).is_file());

    // A surviving session references the shared, content-addressed blob.
    let keep_path = canonical_raw_path(&home, Tool::Claude, "keep-me");
    fs::write(
        &keep_path,
        format!(
            "{}\n",
            json!({ "payload_ref": format!("sha256:{shared_hash}") })
        ),
    )
    .unwrap();

    purge_session(&home, Tool::Claude, "purge-me").unwrap();

    assert!(!raw_path.exists());
    assert!(
        !blob(&exclusive_hash).exists(),
        "blob referenced only by the purged session must be reclaimed"
    );
    assert!(
        blob(&shared_hash).is_file(),
        "blob shared with a surviving session must be kept"
    );
}

#[test]
fn purge_before_deletes_orphaned_blob_but_keeps_shared_blob() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    let orphan_hash = "a".repeat(64);
    let shared_hash = "b".repeat(64);
    let blob_dir = home.join("blobs").join("sha256");
    fs::create_dir_all(&blob_dir).unwrap();
    fs::write(blob_dir.join(format!("{orphan_hash}.json")), b"{}").unwrap();
    fs::write(blob_dir.join(format!("{shared_hash}.json")), b"{}").unwrap();

    let line = |captured_at: &str, message_id: &str, hash: &str| {
        let mut env = valid_envelope_json();
        env["tool"] = json!("claude");
        env["session_id"] = json!("before-session");
        env["filename_session_id"] = json!("before-session");
        env["captured_at"] = json!(captured_at);
        env["message_id"] = json!(message_id);
        env["canonical_type"] = json!("user.message");
        env["source_event_type"] = json!("UserPromptSubmit");
        env["payload"] = Value::Null;
        env["payload_ref"] = json!(format!("sha256:{hash}"));
        serde_json::to_string(&env).unwrap()
    };

    let raw_path = canonical_raw_path(&home, Tool::Claude, "before-session");
    let contents = format!(
        "{}\n{}\n{}\n",
        line("2020-01-01T00:00:00Z", "old-orphan", &orphan_hash),
        line("2020-01-01T00:00:00Z", "old-shared", &shared_hash),
        line("2099-01-01T00:00:00Z", "recent-shared", &shared_hash),
    );
    fs::write(&raw_path, contents).unwrap();

    purge_before(&home, "2021-01-01").unwrap();

    assert!(
        !blob_dir.join(format!("{orphan_hash}.json")).exists(),
        "blob referenced only by purged lines must be reclaimed"
    );
    assert!(
        blob_dir.join(format!("{shared_hash}.json")).is_file(),
        "blob still referenced by a surviving line must be kept"
    );
}

#[cfg(feature = "semantic")]
#[test]
fn purge_session_removes_purged_vector_rows_but_keeps_shared_ones() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    // The same prompt text in two sessions maps to one shared, content-addressed
    // vector_unit_texts row referenced by both sessions' units.
    for (session, message) in [
        ("keep-session", "keep-1"),
        ("purge-session", "purge-shared"),
    ] {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": session,
                "hook_event_name": "UserPromptSubmit",
                "message_id": message,
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": "shared vector unit marker text"
            }),
        )
        .unwrap();
    }
    // A unit unique to the purged session.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "purge-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "purge-unique",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "unique purged vector unit secret"
        }),
    )
    .unwrap();

    index_once(&home).unwrap();

    let db_path = home.join("index").join("harness.db");
    let mut conn = open_index(&db_path).unwrap();

    // Embed every materialized unit with the fake embedder.
    embed_unembedded_units_with_config(
        &mut conn,
        &db_path,
        &FakeEmbedder::new(8, 1, None),
        EmbeddingWriteConfig {
            write_chunk_size: 8,
        },
        |_| {},
    )
    .unwrap();

    let text_rows = |conn: &Connection, marker: &str| -> i64 {
        conn.query_row(
            "SELECT COUNT(*) FROM vector_unit_texts WHERE text LIKE ?1",
            params![format!("%{marker}%")],
            |row| row.get(0),
        )
        .unwrap()
    };

    // Pre-state: shared text present and backing units in both sessions.
    assert_eq!(text_rows(&conn, "shared vector unit marker"), 1);
    assert_eq!(text_rows(&conn, "unique purged vector unit secret"), 1);
    let shared_refs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vector_units vu
             JOIN vector_unit_texts t ON t.text_hash = vu.text_hash
             WHERE t.text LIKE '%shared vector unit marker%'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        shared_refs, 2,
        "shared text must back units in both sessions"
    );
    let embeddings_before = table_count(&conn, &db_path, "vector_unit_embeddings").unwrap();
    let units_before = table_count(&conn, &db_path, "vector_units").unwrap();
    assert!(embeddings_before > 0);
    assert_eq!(embeddings_before, units_before, "every unit embedded");

    drop(conn);
    purge_session(&home, Tool::Claude, "purge-session").unwrap();
    let conn = open_index(&db_path).unwrap();

    // Purged session's units gone; the surviving session's remain.
    assert_eq!(
        conn.query_row(
            "SELECT COUNT(*) FROM vector_units WHERE session_id = 'purge-session'",
            [],
            |row| row.get::<_, i64>(0)
        )
        .unwrap(),
        0
    );
    assert!(
        conn.query_row(
            "SELECT COUNT(*) FROM vector_units WHERE session_id = 'keep-session'",
            [],
            |row| row.get::<_, i64>(0)
        )
        .unwrap()
            > 0
    );

    // Plaintext leak closed: unique purged text removed; shared text kept
    // because the surviving session still references it.
    assert_eq!(text_rows(&conn, "unique purged vector unit secret"), 0);
    assert_eq!(text_rows(&conn, "shared vector unit marker"), 1);

    // No orphan embeddings: embeddings match remaining units, but fewer than
    // before, and the survivor's embeddings are retained.
    let embeddings_after = table_count(&conn, &db_path, "vector_unit_embeddings").unwrap();
    let units_after = table_count(&conn, &db_path, "vector_units").unwrap();
    assert_eq!(embeddings_after, units_after);
    assert!(
        embeddings_after < embeddings_before,
        "purged units' embeddings must be reclaimed"
    );
    assert!(
        embeddings_after > 0,
        "surviving session's embeddings must be kept"
    );
}

#[test]
fn markdown_export_includes_sensitivity_warning() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "warning-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "warning-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "markdown warning marker"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let full = export_session_markdown_with_options(&home, Tool::Claude, "warning-session", false)
        .unwrap();
    let redacted =
        export_session_markdown_with_options(&home, Tool::Claude, "warning-session", true).unwrap();

    assert!(full.contains("Sensitivity: this export is not redacted."));
    assert!(redacted.contains("Sensitivity: redacted export."));
}

#[test]
fn raw_append_and_index_dedupe_same_native_event_across_sources() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let payload = json!({
        "session_id": "fixture-session",
        "hook_event_name": "UserPromptSubmit",
        "event_id": "same-native-event-1",
        "cwd": "/tmp/nabu-fixture",
        "project_root": "/tmp/nabu-fixture",
        "prompt": "cross source dedupe fixture marker"
    });

    let first = ingest_hook_event(&home, Tool::Codex, payload.clone()).unwrap();
    let backfill_event = envelope_from_backfill_payload(
        Tool::Codex,
        Path::new("/tmp/codex.jsonl"),
        0,
        payload,
        &BackfillParseContext::default(),
    )
    .unwrap();
    let second = append_prepared_event(&home, backfill_event).unwrap();

    let raw =
        fs::read_to_string(canonical_raw_path(&home, Tool::Codex, "fixture-session")).unwrap();
    assert!(first.appended);
    assert!(!second.appended);
    assert_eq!(raw.lines().count(), 1);
    index_once(&home).unwrap();
    let results = search_history(&home, "cross source dedupe fixture marker", 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, "fixture-session");
}

#[test]
fn raw_append_dedupes_unsequenced_event_across_observation_time_and_route() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let hook_payload = json!({
        "session_id": "fixture-session",
        "hook_event_name": "UserPromptSubmit",
        "captured_at": "2026-06-17T12:00:59Z",
        "cwd": "/tmp/nabu-fixture",
        "project_root": "/tmp/nabu-fixture",
        "prompt": "unsequenced duplicate marker"
    });
    let backfill_payload = json!({
        "session_id": "fixture-session",
        "hook_event_name": "UserPromptSubmit",
        "captured_at": "2026-06-17T12:01:01Z",
        "cwd": "/tmp/nabu-fixture",
        "project_root": "/tmp/nabu-fixture",
        "prompt": "unsequenced duplicate marker"
    });

    let first = ingest_hook_event(&home, Tool::Claude, hook_payload).unwrap();
    let mut event = envelope_from_backfill_payload(
        Tool::Claude,
        Path::new("/tmp/claude-transcript.jsonl"),
        42,
        backfill_payload,
        &BackfillParseContext::default(),
    )
    .unwrap();
    event.sequence = None;
    let second = append_prepared_event(&home, event).unwrap();

    let raw =
        fs::read_to_string(canonical_raw_path(&home, Tool::Claude, "fixture-session")).unwrap();
    assert!(first.appended);
    assert!(!second.appended);
    assert_eq!(raw.lines().count(), 1);

    index_once(&home).unwrap();
    let results = search_history(&home, "unsequenced duplicate marker", 10).unwrap();
    assert_eq!(results.len(), 1);
}

#[test]
fn dedupe_sidecar_covers_large_session_and_self_heals() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let session_id = "large-sidecar-session";
    let seed_events = (0..10_000)
        .map(|index| {
            envelope_from_backfill_payload(
                Tool::Claude,
                Path::new("/tmp/large-sidecar.jsonl"),
                index as u64,
                json!({
                    "session_id": session_id,
                    "hook_event_name": "UserPromptSubmit",
                    "message_id": format!("large-sidecar-{index}"),
                    "sequence": index as i64,
                    "cwd": "/tmp/nabu-fixture",
                    "project_root": "/tmp/nabu-fixture",
                    "prompt": format!("large sidecar marker {index}")
                }),
                &BackfillParseContext::default(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();

    append_prepared_events(&home, seed_events).unwrap();

    let raw_path = canonical_raw_path(&home, Tool::Claude, session_id);
    let sidecar = DedupeSidecarFiles::for_raw_file(&home, &raw_path);
    assert_eq!(raw_line_count(&raw_path), 10_000);
    assert_eq!(dedupe_sidecar_entry_count(&sidecar), 10_000);

    let duplicate = ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "message_id": "large-sidecar-1234",
            "sequence": 1234,
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "large sidecar marker 1234"
        }),
    )
    .unwrap();
    assert!(!duplicate.appended);
    assert_eq!(duplicate.raw_offset, raw_offset_for_line(&raw_path, 1234));
    assert_eq!(raw_line_count(&raw_path), 10_000);

    fs::remove_dir_all(&sidecar.buckets_dir).unwrap();
    let duplicate_after_delete = ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "message_id": "large-sidecar-4321",
            "sequence": 4321,
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "large sidecar marker 4321"
        }),
    )
    .unwrap();
    assert!(!duplicate_after_delete.appended);
    assert_eq!(raw_line_count(&raw_path), 10_000);
    assert_eq!(dedupe_sidecar_entry_count(&sidecar), 10_000);

    let corrupt_payload = json!({
        "session_id": session_id,
        "hook_event_name": "UserPromptSubmit",
        "message_id": "large-sidecar-9876",
        "sequence": 9876,
        "cwd": "/tmp/nabu-fixture",
        "project_root": "/tmp/nabu-fixture",
        "prompt": "large sidecar marker 9876"
    });
    let corrupt_event = envelope_from_backfill_payload(
        Tool::Claude,
        Path::new("/tmp/large-sidecar.jsonl"),
        9876,
        corrupt_payload.clone(),
        &BackfillParseContext::default(),
    )
    .unwrap();
    let corrupt_key = dedupe_key(DedupeParts {
        tool: corrupt_event.tool,
        session_id: &corrupt_event.session_id,
        canonical_type: corrupt_event.canonical_type,
        source_event_id: corrupt_event.source_event_id.as_deref(),
        sequence: corrupt_event.sequence,
        payload: &corrupt_event.payload,
    })
    .unwrap();
    let corrupt_bucket =
        crate::ingest::dedupe_bucket_for_key(&raw_path, &sidecar, &corrupt_key).unwrap();
    fs::write(sidecar.bucket_path(corrupt_bucket), b"sha256:truncated").unwrap();
    let duplicate_after_corruption =
        ingest_hook_event(&home, Tool::Claude, corrupt_payload).unwrap();
    assert!(!duplicate_after_corruption.appended);
    assert_eq!(raw_line_count(&raw_path), 10_000);
    assert_eq!(dedupe_sidecar_entry_count(&sidecar), 10_000);

    index_once(&home).unwrap();
    // Under OR semantics the shared "large sidecar marker" terms match every
    // seeded event; the unique "1234" term is rare, so bm25 ranks that event
    // first. Assert the targeted event is the top hit rather than the sole one.
    let results = search_history(&home, "large sidecar marker 1234", 10).unwrap();
    assert!(results[0].snippet.contains("large sidecar marker 1234"));
}

#[test]
fn concurrent_appends_keep_raw_and_sidecar_consistent() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let session_id = "concurrent-sidecar-session";
    let mut handles = Vec::new();

    for index in 0..64 {
        let home = home.clone();
        handles.push(std::thread::spawn(move || {
            ingest_hook_event(
                &home,
                Tool::Codex,
                json!({
                    "session_id": session_id,
                    "hook_event_name": "UserPromptSubmit",
                    "message_id": format!("concurrent-sidecar-{index}"),
                    "sequence": index as i64,
                    "cwd": "/tmp/nabu-fixture",
                    "project_root": "/tmp/nabu-fixture",
                    "prompt": format!("concurrent sidecar marker {index}")
                }),
            )
            .unwrap()
        }));
    }

    for handle in handles {
        assert!(handle.join().unwrap().appended);
    }

    let raw_path = canonical_raw_path(&home, Tool::Codex, session_id);
    let sidecar = DedupeSidecarFiles::for_raw_file(&home, &raw_path);
    assert_eq!(raw_line_count(&raw_path), 64);
    assert_eq!(dedupe_sidecar_entry_count(&sidecar), 64);
}

#[test]
fn native_order_preserves_identical_content_and_unordered_still_collapses() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    for sequence in [1, 2] {
        let report = ingest_hook_event(
            &home,
            Tool::Codex,
            json!({
                "session_id": "ordered-identical-session",
                "hook_event_name": "UserPromptSubmit",
                "sequence": sequence,
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": "identical ordered content marker"
            }),
        )
        .unwrap();
        assert!(report.appended);
    }
    assert_eq!(
        raw_line_count(&canonical_raw_path(
            &home,
            Tool::Codex,
            "ordered-identical-session"
        )),
        2
    );

    let first = ingest_hook_event(
        &home,
        Tool::Codex,
        json!({
            "session_id": "unordered-identical-session",
            "hook_event_name": "UserPromptSubmit",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "identical unordered content marker"
        }),
    )
    .unwrap();
    let second = ingest_hook_event(
        &home,
        Tool::Codex,
        json!({
            "session_id": "unordered-identical-session",
            "hook_event_name": "UserPromptSubmit",
            "captured_at": "2099-01-01T00:00:00Z",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "identical unordered content marker"
        }),
    )
    .unwrap();
    assert!(first.appended);
    assert!(!second.appended);
    assert_eq!(
        raw_line_count(&canonical_raw_path(
            &home,
            Tool::Codex,
            "unordered-identical-session"
        )),
        1
    );
}

#[test]
fn source_specific_ordering_fields_are_mapped_to_sequence() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    for part_index in [7, 8] {
        let report = ingest_hook_event(
            &home,
            Tool::Opencode,
            json!({
                "session_id": "opencode-part-order-session",
                "hook_event_name": "message.part.updated",
                "message_id": "shared-opencode-message",
                "part": {
                    "index": part_index,
                    "text": "same opencode part text marker"
                },
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "delta": "same opencode part text marker"
            }),
        )
        .unwrap();
        assert!(report.appended);
    }

    for item_index in [3, 4] {
        let report = ingest_hook_event(
            &home,
            Tool::Codex,
            json!({
                "session_id": "codex-item-order-session",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "item_index": item_index,
                    "content": [{"type": "output_text", "text": "same codex item text marker"}]
                },
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture"
            }),
        )
        .unwrap();
        assert!(report.appended);
    }

    let first = envelope_from_backfill_payload(
        Tool::Claude,
        Path::new("/tmp/transcript.jsonl"),
        10,
        json!({
            "session_id": "backfill-offset-order-session",
            "hook_event_name": "UserPromptSubmit",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "same backfill offset text marker"
        }),
        &BackfillParseContext::default(),
    )
    .unwrap();
    let second = envelope_from_backfill_payload(
        Tool::Claude,
        Path::new("/tmp/transcript.jsonl"),
        20,
        json!({
            "session_id": "backfill-offset-order-session",
            "hook_event_name": "UserPromptSubmit",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "same backfill offset text marker"
        }),
        &BackfillParseContext::default(),
    )
    .unwrap();
    assert!(append_prepared_event(&home, first).unwrap().appended);
    assert!(append_prepared_event(&home, second).unwrap().appended);

    assert_eq!(
        raw_line_count(&canonical_raw_path(
            &home,
            Tool::Opencode,
            "opencode-part-order-session"
        )),
        2
    );
    assert_eq!(
        raw_line_count(&canonical_raw_path(
            &home,
            Tool::Codex,
            "codex-item-order-session"
        )),
        2
    );
    assert_eq!(
        raw_line_count(&canonical_raw_path(
            &home,
            Tool::Claude,
            "backfill-offset-order-session"
        )),
        2
    );
}

#[test]
fn codex_native_transcript_backfill_derives_session_id_from_metadata() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();

    let session_id = "019a4b44-cc3b-7c51-8944-a7d7ebb9e6fe";
    fs::write(
            source.join(format!("rollout-2025-11-03T20-49-51-{session_id}.jsonl")),
            format!(
                "{{\"timestamp\":\"2025-11-03T19:49:51.304Z\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\",\"cwd\":\"/tmp/native-codex\"}}}}\n\
                 {{\"timestamp\":\"2025-11-03T19:50:01.966Z\",\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"native codex backfill marker\"}}]}}}}\n"
            ),
        )
        .unwrap();

    let report = backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    assert_eq!(report.source_files, 1);
    assert_eq!(report.appended_events, 2);
    assert_eq!(report.checkpoint_files, 1);

    index_once(&home).unwrap();
    let results = search_history(&home, "native codex backfill marker", 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].tool, Tool::Codex);
    assert_eq!(results[0].session_id, session_id);
    assert_eq!(results[0].canonical_type, "user.message");
}

#[cfg(unix)]
#[test]
fn backfill_skips_source_file_that_vanishes_before_read() {
    // A session file discovered during the scan can be deleted/rotated by the
    // live tool before backfill reads it (os error 2). One vanished file must
    // not abort the whole backfill. A dangling symlink reproduces a candidate
    // that passes discovery but fails with NotFound on read.
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();

    let session_id = "019a4f57-3d5f-7f52-96cc-cb2e1eacb7a9";
    fs::write(
            source.join(format!("rollout-2025-11-04T15-48-28-{session_id}.jsonl")),
            "{\"timestamp\":\"2025-11-04T14:48:28.000Z\",\"type\":\"response_item\",\"payload\":{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"surviving codex marker\"}]}}\n",
        )
        .unwrap();
    // Discovered by extension, but reading it yields NotFound.
    std::os::unix::fs::symlink(
        temp.path().join("does-not-exist.jsonl"),
        source.join("rollout-2025-11-04T16-00-00-vanished.jsonl"),
    )
    .unwrap();

    // Dry run (the wizard's "Scanning past sessions…") must not fail.
    let dry = backfill_dry_run(&home, Some(Tool::Codex), &source, None).unwrap();
    assert_eq!(dry.source_files, 1);

    // The real backfill must skip the vanished file and import the valid one.
    let report = backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    assert_eq!(report.source_files, 1);
    assert_eq!(report.appended_events, 1);

    index_once(&home).unwrap();
    let results = search_history(&home, "surviving codex marker", 10).unwrap();
    assert_eq!(results.len(), 1);
}

#[test]
fn codex_native_transcript_backfill_derives_session_id_from_filename() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();

    let session_id = "019a4f57-3d5f-7f52-96cc-cb2e1eacb7a9";
    fs::write(
            source.join(format!("rollout-2025-11-04T15-48-28-{session_id}.jsonl")),
            "{\"timestamp\":\"2025-11-04T14:48:28.000Z\",\"type\":\"response_item\",\"payload\":{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"filename derived codex marker\"}]}}\n",
        )
        .unwrap();

    let report = backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    assert_eq!(report.appended_events, 1);

    index_once(&home).unwrap();
    let results = search_history(&home, "filename derived codex marker", 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, session_id);
}

#[test]
fn claude_native_backfill_ignores_project_sidecars() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("claude-projects");
    init_home(&home).unwrap();
    fs::create_dir_all(source.join("session/subagents")).unwrap();

    let session_id = "15a53bfd-c382-488d-b890-687021285e49";
    fs::write(
            source.join(format!("{session_id}.jsonl")),
            format!(
                "{{\"session_id\":\"{session_id}\",\"cwd\":\"/tmp/native-claude\",\"project_root\":\"/tmp/native-claude\",\"type\":\"claude.transcript.user\",\"canonical_type\":\"user.message\",\"event_id\":\"claude-native-1\",\"message\":\"native claude marker\"}}\n"
            ),
        )
        .unwrap();
    fs::write(source.join("sessions-index.json"), "{\"sessions\":[]}").unwrap();
    fs::write(
        source.join("session/subagents/agent-a676598cc8f883f73.meta.json"),
        "{\"agent_id\":\"agent-a676598cc8f883f73\"}",
    )
    .unwrap();
    fs::write(
        source.join("session/subagents/skill-injections.jsonl"),
        "{\"kind\":\"plugin-config\",\"type\":\"skill-injection\"}\n",
    )
    .unwrap();

    let report = backfill_since(&home, Some(Tool::Claude), &source, None).unwrap();
    assert_eq!(report.source_files, 1);
    assert_eq!(report.appended_events, 1);
    assert_eq!(report.checkpoint_files, 1);

    index_once(&home).unwrap();
    let results = search_history(&home, "native claude marker", 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, session_id);
}

#[test]
fn sanitized_real_native_fixtures_import_defensively_for_all_tools() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    init_home(&home).unwrap();

    let claude_report = backfill_since(
        &home,
        Some(Tool::Claude),
        &repo.join("fixtures/native/claude/projects"),
        None,
    )
    .unwrap();
    let codex_report = backfill_since(
        &home,
        Some(Tool::Codex),
        &repo.join("fixtures/native/codex/sessions"),
        None,
    )
    .unwrap();
    let opencode_report = backfill_since(
        &home,
        Some(Tool::Opencode),
        &repo.join("fixtures/native/opencode"),
        None,
    )
    .unwrap();

    assert_eq!(claude_report.source_files, 1);
    assert_eq!(claude_report.appended_events, 5);
    assert_eq!(codex_report.source_files, 1);
    assert_eq!(codex_report.appended_events, 4);
    assert_eq!(opencode_report.source_files, 5);
    assert_eq!(opencode_report.appended_events, 8);
    assert_eq!(checkpoint_row_count(&home), 7);

    index_once(&home).unwrap();
    assert_eq!(
        search_history(&home, "sanitized native claude user marker", 10).unwrap()[0].session_id,
        "11111111-1111-4111-8111-111111111111"
    );
    assert_eq!(
        search_history(&home, "sanitized native codex assistant marker", 10).unwrap()[0].session_id,
        "22222222-2222-4222-8222-222222222222"
    );
    assert_eq!(
        search_history(&home, "sanitized native opencode assistant marker", 10).unwrap()[0]
            .session_id,
        "33333333-3333-4333-8333-333333333333"
    );

    let claude_raw =
        canonical_raw_path(&home, Tool::Claude, "11111111-1111-4111-8111-111111111111");
    let envelopes = raw_envelopes(&claude_raw);
    let parse_error = envelopes
        .iter()
        .find(|event| event.canonical_type == CanonicalType::Error)
        .expect("malformed native line should import as error");
    assert_eq!(
        parse_error.payload.get("type").and_then(Value::as_str),
        Some("parse_error")
    );
    assert!(parse_error.payload.get("raw_line").is_some());
}

#[test]
fn opencode_native_fixture_maps_m8_types_worktree_and_metadata_session() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture = repo.join("fixtures/native/opencode");
    let session_id = "33333333-3333-4333-8333-333333333333";
    init_home(&home).unwrap();

    let first = backfill_since(&home, Some(Tool::Opencode), &fixture, None).unwrap();
    let second = backfill_since(&home, Some(Tool::Opencode), &fixture, None).unwrap();

    assert_eq!(first.source_files, 5);
    assert_eq!(first.appended_events, 8);
    assert_eq!(second.appended_events, 0);

    let raw_path = canonical_raw_path(&home, Tool::Opencode, session_id);
    let envelopes = raw_envelopes(&raw_path);
    assert_eq!(envelopes.len(), 8);
    let error_count = envelopes
        .iter()
        .filter(|event| event.canonical_type == CanonicalType::Error)
        .count();
    assert_eq!(error_count, 0);

    assert!(envelopes.iter().any(|event| {
        event.source_event_type == "reasoning"
            && event.canonical_type == CanonicalType::AssistantDelta
    }));
    assert!(envelopes.iter().any(|event| {
        event.source_event_type == "step-start"
            && event.canonical_type == CanonicalType::AssistantDelta
    }));
    assert!(envelopes.iter().any(|event| {
        event.source_event_type == "step-finish"
            && event.canonical_type == CanonicalType::AssistantDelta
    }));
    assert!(envelopes.iter().any(|event| {
        event.source_event_type == "patch" && event.canonical_type == CanonicalType::FileChanged
    }));
    assert!(envelopes.iter().any(|event| {
        event.source_event_type == "session.created"
            && event.canonical_type == CanonicalType::SessionStarted
    }));
    assert!(envelopes
        .iter()
        .all(|event| event.project_root.is_some() && event.cwd.is_some()));
    assert!(envelopes.iter().any(|event| {
        event.source_event_type == "reasoning"
            && event.project_root.as_deref() == Some("/Users/example/opencode-project")
            && event.cwd.as_deref() == Some("/Users/example/opencode-project")
    }));
    assert!(!canonical_raw_path(&home, Tool::Opencode, "project_meta").exists());
}

#[test]
fn backfill_uses_sqlite_checkpoints_and_incremental_rerun_is_noop() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    let session_id = "44444444-4444-4444-8444-444444444444";
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();
    fs::write(
            source.join(format!("rollout-2026-06-18T10-00-00-{session_id}.jsonl")),
            format!(
                "{{\"timestamp\":\"2026-06-18T10:00:00.000Z\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\",\"cwd\":\"/tmp/native-codex\"}}}}\n\
                 {{\"timestamp\":\"2026-06-18T10:00:01.000Z\",\"type\":\"response_item\",\"payload\":{{\"id\":\"checkpoint-user-1\",\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"checkpoint native marker\"}}]}}}}\n"
            ),
        )
        .unwrap();

    let first = backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    let second = backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();

    assert_eq!(first.appended_events, 2);
    assert_eq!(first.checkpoint_files, 1);
    assert_eq!(second.appended_events, 0);
    assert_eq!(checkpoint_row_count(&home), 1);
    assert_eq!(checkpoint_sidecar_count(&home), 0);
    assert_eq!(
        raw_line_count(&canonical_raw_path(&home, Tool::Codex, session_id)),
        2
    );
}

#[test]
fn raw_index_checkpoints_skip_unchanged_canonical_files_and_refresh_on_append() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let session_id = "raw-index-checkpoint-session";
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "message_id": "raw-index-checkpoint-1",
            "prompt": "raw checkpoint first marker"
        }),
    )
    .unwrap();

    let raw_path = canonical_raw_path(&home, Tool::Claude, session_id);
    let first = index_once(&home).unwrap();
    let second = index_once(&home).unwrap();
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();
    let source_meta = source_file_metadata(&raw_path).unwrap();

    assert_eq!(first.indexed_events, 1);
    assert_eq!(second.indexed_events, 0);
    assert!(raw_index_checkpoint_is_current(
        &conn,
        &db_path,
        Tool::Claude,
        &raw_path,
        &source_meta
    )
    .unwrap());
    let raw_checkpoint_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM checkpoints WHERE source_kind = 'raw_jsonl'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(raw_checkpoint_count, 1);

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "message_id": "raw-index-checkpoint-2",
            "prompt": "raw checkpoint second marker"
        }),
    )
    .unwrap();
    let changed_meta = source_file_metadata(&raw_path).unwrap();
    assert!(!raw_index_checkpoint_is_current(
        &conn,
        &db_path,
        Tool::Claude,
        &raw_path,
        &changed_meta
    )
    .unwrap());

    let third = index_once(&home).unwrap();
    assert_eq!(third.indexed_events, 1);
}

#[test]
fn incremental_index_resumes_from_checkpoint_and_reads_only_the_tail() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let session_id = "tail-resume-session";
    init_home(&home).unwrap();

    for (message_id, prompt) in [
        ("tail-1", "first tail marker"),
        ("tail-2", "second tail marker"),
    ] {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": session_id,
                "hook_event_name": "UserPromptSubmit",
                "message_id": message_id,
                "prompt": prompt
            }),
        )
        .unwrap();
    }
    assert_eq!(index_once(&home).unwrap().indexed_events, 2);

    let db_path = home.join("index").join("harness.db");
    let raw_path = canonical_raw_path(&home, Tool::Claude, session_id);

    // Corrupt the already-indexed head line (line 1) into invalid JSON in place,
    // preserving its byte length so the checkpoint's anchor offset (end of line
    // 2) still lands on a line boundary and line 2's hash still verifies. A full
    // re-read would parse this corrupted line and fail; a tail-only resume reads
    // the head as raw bytes for verification only, never parsing it — so a
    // successful index proves the head was not re-parsed.
    let contents = fs::read_to_string(&raw_path).unwrap();
    let first_newline = contents.find('\n').unwrap();
    let corrupted = "x".repeat(first_newline) + &contents[first_newline..];
    assert_eq!(
        corrupted.len(),
        contents.len(),
        "corruption must preserve byte length"
    );
    fs::write(&raw_path, &corrupted).unwrap();

    // Append a third event in place (same file/inode) → raw_line 3.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "message_id": "tail-3",
            "prompt": "third tail marker"
        }),
    )
    .unwrap();

    // Would return a JSON parse error if the corrupted head line were re-read.
    let report = index_once(&home).unwrap();
    assert_eq!(
        report.indexed_events, 1,
        "only the appended tail line is parsed and inserted"
    );

    let conn = open_index(&db_path).unwrap();
    let total_rows: i64 = conn
        .query_row("SELECT COUNT(*) FROM events", [], |row| row.get(0))
        .unwrap();
    assert_eq!(
        total_rows, 3,
        "two original events plus the appended tail event"
    );
    let max_line: i64 = conn
        .query_row("SELECT MAX(raw_line) FROM events", [], |row| row.get(0))
        .unwrap();
    assert_eq!(
        max_line, 3,
        "the appended event keeps its true 1-based raw_line after a seek"
    );
}

#[test]
fn incremental_index_falls_back_to_full_reindex_after_truncation() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let session_id = "truncate-resume-session";
    init_home(&home).unwrap();

    for (message_id, prompt) in [("trunc-1", "first marker"), ("trunc-2", "second marker")] {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": session_id,
                "hook_event_name": "UserPromptSubmit",
                "message_id": message_id,
                "prompt": prompt
            }),
        )
        .unwrap();
    }
    index_once(&home).unwrap();

    // Truncate the raw file back to only its first line. The checkpoint now
    // records a byte_offset past the new EOF; a self-healing pass must discard
    // it and re-read from byte 0 rather than seek to the stale offset.
    let raw_path = canonical_raw_path(&home, Tool::Claude, session_id);
    let contents = fs::read_to_string(&raw_path).unwrap();
    let first_line = contents.lines().next().unwrap().to_string();
    let truncated = format!("{first_line}\n");
    fs::write(&raw_path, &truncated).unwrap();

    let report = index_once(&home).unwrap();
    // Line 1 is unchanged, so it is a duplicate on the full re-read and inserts
    // nothing new — the correctness proof is in the checkpoint below, not here.
    assert_eq!(report.indexed_events, 0);

    // A full re-read starts raw_offset at 0 and accumulates the real bytes, so
    // the checkpoint reflects the truncated file exactly. A stale-offset seek
    // would carry the old, larger byte_offset forward instead.
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();
    let (byte_offset, last_line_hash): (i64, Option<String>) = conn
        .query_row(
            "SELECT byte_offset, last_line_hash FROM checkpoints WHERE source_kind = 'raw_jsonl'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        byte_offset as u64,
        truncated.len() as u64,
        "checkpoint reflects a full re-read of the truncated file, not the stale offset"
    );
    assert_eq!(
        last_line_hash.as_deref(),
        Some(hash_line(&first_line).as_str()),
        "the surviving first line is the checkpoint anchor after self-heal"
    );

    // The surviving line stays correctly indexed and no phantom rows appear.
    let rows: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM events WHERE raw_line = 1",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(rows, 1, "line 1 remains indexed at its true raw_line");
}

#[test]
fn fts_schema_migration_rebuilds_without_reindexing_raw_files() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "fts-migration-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "fts-migration-1",
            "prompt": "streaming fts rebuild marker"
        }),
    )
    .unwrap();

    assert_eq!(index_once(&home).unwrap().indexed_events, 1);
    let db_path = home.join("index").join("harness.db");
    Connection::open(&db_path)
        .unwrap()
        .execute_batch(
            "DROP TABLE IF EXISTS events_fts;
                 CREATE VIRTUAL TABLE events_fts USING fts5(searchable_text);",
        )
        .unwrap();

    assert_eq!(index_once(&home).unwrap().indexed_events, 0);
    let results = search_history(&home, "streaming fts rebuild marker", 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, "fts-migration-session");
}

#[test]
fn discontinuities_emit_once_for_truncation_rotation_and_deletion() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let root = temp.path().join("claude-projects");
    init_home(&home).unwrap();
    fs::create_dir_all(&root).unwrap();

    let truncated_session = "55555555-5555-4555-8555-555555555555";
    let truncated = root.join(format!("{truncated_session}.jsonl"));
    fs::write(
        &truncated,
        claude_user_line(truncated_session, "truncate-1", "truncation original one")
            + &claude_user_line(truncated_session, "truncate-2", "truncation original two"),
    )
    .unwrap();
    backfill_since(&home, Some(Tool::Claude), &root, None).unwrap();
    fs::write(
        &truncated,
        claude_user_line(truncated_session, "truncate-1", "truncation original one"),
    )
    .unwrap();
    assert_eq!(
        backfill_since(&home, Some(Tool::Claude), &root, None)
            .unwrap()
            .discontinuities,
        1
    );
    assert_eq!(
        backfill_since(&home, Some(Tool::Claude), &root, None)
            .unwrap()
            .discontinuities,
        0
    );
    assert_eq!(
        discontinuity_count(&home, Tool::Claude, truncated_session, "source.truncated"),
        1
    );

    let rotated_session = "66666666-6666-4666-8666-666666666666";
    let rotated = root.join(format!("{rotated_session}.jsonl"));
    fs::write(
        &rotated,
        claude_user_line(rotated_session, "rotate-1", "rotation original marker"),
    )
    .unwrap();
    backfill_since(&home, Some(Tool::Claude), &root, None).unwrap();
    fs::remove_file(&rotated).unwrap();
    fs::write(
        &rotated,
        claude_user_line(
            rotated_session,
            "rotate-2",
            "rotation replacement marker with enough bytes to avoid truncation precedence",
        ),
    )
    .unwrap();
    assert_eq!(
        backfill_since(&home, Some(Tool::Claude), &root, None)
            .unwrap()
            .discontinuities,
        1
    );
    assert_eq!(
        backfill_since(&home, Some(Tool::Claude), &root, None)
            .unwrap()
            .discontinuities,
        0
    );
    assert_eq!(
        discontinuity_count(&home, Tool::Claude, rotated_session, "source.rotated"),
        1
    );

    let deleted_session = "77777777-7777-4777-8777-777777777777";
    let deleted = root.join(format!("{deleted_session}.jsonl"));
    fs::write(
        &deleted,
        claude_user_line(deleted_session, "delete-1", "deletion original marker"),
    )
    .unwrap();
    backfill_since(&home, Some(Tool::Claude), &root, None).unwrap();
    fs::remove_file(&deleted).unwrap();
    assert_eq!(
        backfill_since(&home, Some(Tool::Claude), &root, None)
            .unwrap()
            .discontinuities,
        1
    );
    assert_eq!(
        backfill_since(&home, Some(Tool::Claude), &root, None)
            .unwrap()
            .discontinuities,
        0
    );
    assert_eq!(
        discontinuity_count(&home, Tool::Claude, deleted_session, "source.deleted"),
        1
    );
}

#[test]
fn dry_run_reports_missing_events_and_writes_nothing() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    let session_id = "88888888-8888-4888-8888-888888888888";
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();
    fs::write(
            source.join(format!("rollout-2026-06-18T11-00-00-{session_id}.jsonl")),
            "{\"timestamp\":\"2026-06-18T11:00:00.000Z\",\"type\":\"response_item\",\"payload\":{\"id\":\"dry-run-shared\",\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"dry run shared marker\"}]}}\n\
                 {\"timestamp\":\"2026-06-18T11:00:01.000Z\",\"type\":\"response_item\",\"payload\":{\"id\":\"dry-run-gap\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"dry run gap marker\"}]}}\n",
        )
        .unwrap();
    ingest_hook_event(
        &home,
        Tool::Codex,
        json!({
            "session_id": session_id,
            "type": "response_item",
            "payload": {
                "id": "dry-run-shared",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "dry run shared marker"}]
            }
        }),
    )
    .unwrap();

    let before_raw_lines = raw_line_count(&canonical_raw_path(&home, Tool::Codex, session_id));
    let report = backfill_dry_run(&home, Some(Tool::Codex), &source, None).unwrap();
    let after_raw_lines = raw_line_count(&canonical_raw_path(&home, Tool::Codex, session_id));

    assert_eq!(report.source_files, 1);
    assert_eq!(report.on_disk_events, 2);
    assert_eq!(report.captured_events, 1);
    assert_eq!(report.missing_events, 1);
    assert_eq!(report.partial_sessions, 1);
    assert_eq!(report.sessions[0].would_import.len(), 1);
    assert_eq!(
        report.sessions[0].would_import[0].canonical_type,
        "assistant.message"
    );
    assert_eq!(before_raw_lines, after_raw_lines);
    assert_eq!(checkpoint_row_count(&home), 0);
}

#[test]
fn partial_live_capture_then_backfill_reconciles_for_each_tool() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    assert_reconciles_claude(&home, temp.path());
    assert_reconciles_codex(&home, temp.path());
    assert_reconciles_opencode(&home, temp.path());
}

#[test]
fn doctor_reports_compact_coverage_summary() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("claude-projects");
    let session_id = "99999999-9999-4999-8999-999999999999";
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();
    fs::write(
        source.join(format!("{session_id}.jsonl")),
        claude_user_line(session_id, "doctor-coverage-1", "doctor coverage marker"),
    )
    .unwrap();
    backfill_since(&home, Some(Tool::Claude), &source, None).unwrap();
    index_once(&home).unwrap();

    let report = doctor_with_options(&home, false);

    assert_eq!(report.coverage.checkpointed_sources, 2);
    assert_eq!(report.coverage.captured_sessions, 1);
    assert_eq!(report.coverage.captured_events, 1);
    assert!(report.storage_footprint.raw_bytes > 0);
    assert!(report.storage_footprint.index_bytes > 0);
    assert_eq!(report.storage_footprint.vectors_bytes, 0);
    assert_eq!(report.storage_footprint.models_bytes, 0);
    assert_eq!(
        report.storage_footprint.canonical_total,
        report
            .storage_footprint
            .raw_bytes
            .saturating_add(report.storage_footprint.blobs_bytes)
    );
    assert_eq!(
        report.storage_footprint.derived_total,
        report
            .storage_footprint
            .index_bytes
            .saturating_add(report.storage_footprint.spool_bytes)
            .saturating_add(report.storage_footprint.models_bytes)
    );
    assert!(report.storage_footprint.total_bytes >= report.storage_footprint.raw_bytes);
}

#[cfg(not(feature = "semantic"))]
#[test]
fn default_build_reports_no_semantic_model_without_touching_network() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    let status = embedding_model_status(&home);

    assert!(!status.feature_enabled);
    assert_eq!(status.model_id, "embeddinggemma-300m-q4");
    assert_eq!(status.expected_dimensions, 256);
    assert!(!status.model_present);
    assert!(!status.semantic_available);
    assert!(status.message.contains("semantic feature is disabled"));
}

#[test]
fn embedding_model_disclosure_reports_terms_and_measured_local_footprint() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let cache_path = semantic_model_cache_path(&home);
    fs::create_dir_all(&cache_path).unwrap();
    fs::write(cache_path.join("partial-file.bin"), b"partial model bytes").unwrap();

    let disclosure = embedding_model_disclosure(&home, SEMANTIC_MODEL_ID).unwrap();

    assert_eq!(disclosure.model_id, SEMANTIC_MODEL_ID);
    assert_eq!(disclosure.repository, SEMANTIC_MODEL_REPO);
    assert_eq!(disclosure.total_files, SEMANTIC_MODEL_REMOTE_FILES.len());
    assert!(disclosure.current_on_disk_bytes >= "partial model bytes".len() as u64);
    assert!(!disclosure.model_present);
    assert!(disclosure.license_summary.contains("Gemma Terms of Use"));
    assert!(disclosure.cache_path.ends_with(SEMANTIC_MODEL_ID));
}

#[test]
fn semantic_retrieval_fixture_is_labeled_without_requiring_model() {
    let fixture = semantic_retrieval_fixture();
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.tool, Tool::Claude);
    assert!(!fixture.session_id.trim().is_empty());
    assert!(!fixture.cwd.trim().is_empty());
    assert!(!fixture.project_root.trim().is_empty());
    assert!(!fixture.events.is_empty());
    assert!(!fixture.queries.is_empty());

    let event_ids = fixture
        .events
        .iter()
        .map(|event| {
            assert!(!event.event_id.trim().is_empty());
            assert!(matches!(event.role.as_str(), "user" | "assistant"));
            assert!(!event.text.trim().is_empty());
            event.event_id.clone()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(event_ids.len(), fixture.events.len());

    for query in &fixture.queries {
        assert!(!query.query.trim().is_empty());
        assert!(!query.relevant_event_ids.is_empty());
        for event_id in &query.relevant_event_ids {
            assert!(
                event_ids.contains(event_id),
                "query {:?} references unknown event id {event_id}",
                query.query
            );
        }
    }
}

#[test]
fn corroboration_extracts_and_resolves_refs_read_only_against_local_git() {
    let extraction_refs = extract_corroboration_candidates(
            "commit abcdef1 landed on branch feature/corroborate, touched src/lib.rs, and referenced PR #42.",
        )
        .into_iter()
        .map(|candidate| (candidate.kind.as_str().to_string(), candidate.reference))
        .collect::<BTreeSet<_>>();
    assert_eq!(
        extraction_refs,
        BTreeSet::from([
            ("branch".to_string(), "feature/corroborate".to_string()),
            ("commit".to_string(), "abcdef1".to_string()),
            ("file".to_string(), "src/lib.rs".to_string()),
            ("pr".to_string(), "#42".to_string()),
        ])
    );

    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let repo = temp.path().join("repo");
    fs::create_dir_all(repo.join("src")).unwrap();
    run_git_setup(temp.path(), &["init", repo.to_str().unwrap()]);
    run_git(&repo, &["config", "user.email", "nabu@example.invalid"]);
    run_git(&repo, &["config", "user.name", "Nabu Test"]);
    fs::write(repo.join("src/lib.rs"), "pub fn corroborated() {}\n").unwrap();
    run_git(&repo, &["add", "src/lib.rs"]);
    run_git(&repo, &["commit", "-m", "initial corroboration fixture"]);
    run_git(&repo, &["branch", "feature/corroborate"]);
    fs::create_dir_all(repo.join("notes")).unwrap();
    fs::write(
        repo.join("notes/trace.txt"),
        "untracked corroboration note\n",
    )
    .unwrap();
    let commit = run_git(&repo, &["rev-parse", "HEAD"]);
    let commit_prefix = &commit[..12];
    let missing_commit = "ffffffffffffffffffffffffffffffffffffffff";
    let before_snapshot = git_snapshot(&repo);

    init_home(&home).unwrap();
    let text = format!(
            "corroboration marker commit {commit_prefix} and missing commit {missing_commit}; branch feature/corroborate and branch missing/branch; files src/lib.rs notes/trace.txt src/missing.txt; PR #123."
        );
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "corroboration-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "corroboration-message",
            "cwd": repo,
            "project_root": repo,
            "prompt": text,
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    clear_git_invocations();
    let default_page = search_history_page(
        &home,
        "corroboration marker",
        SearchOptions {
            limit: 1,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(default_page.returned, 1);
    assert!(default_page.results[0].corroboration.is_none());
    assert!(captured_git_invocations().is_empty());

    let page = search_history_page(
        &home,
        "corroboration marker",
        SearchOptions {
            limit: 1,
            corroborate: true,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    let corroboration = page.results[0].corroboration.as_ref().unwrap();
    let canonical_repo = fs::canonicalize(&repo).unwrap();
    assert_eq!(
        corroboration.repo.as_deref(),
        Some(canonical_repo.to_str().unwrap())
    );
    assert_ref_status(corroboration, "commit", commit_prefix, "present", None);
    assert_ref_status(corroboration, "commit", missing_commit, "missing", None);
    assert_ref_status(
        corroboration,
        "branch",
        "feature/corroborate",
        "present",
        None,
    );
    assert_ref_status(corroboration, "branch", "missing/branch", "missing", None);
    assert_ref_status(corroboration, "file", "src/lib.rs", "present", None);
    assert_ref_status(corroboration, "file", "notes/trace.txt", "untracked", None);
    assert_ref_status(corroboration, "file", "src/missing.txt", "missing", None);
    assert_ref_status(
        corroboration,
        "pr",
        "#123",
        "unresolved",
        Some("needs_network"),
    );
    assert_eq!(git_snapshot(&repo), before_snapshot);
    assert_no_network_git_commands(&captured_git_invocations());

    let no_repo = temp.path().join("no-repo");
    fs::create_dir_all(&no_repo).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "no-repo-corroboration-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "no-repo-corroboration-message",
            "cwd": no_repo,
            "project_root": no_repo,
            "prompt": "no repo marker commit deadbee file src/lib.rs PR #7",
        }),
    )
    .unwrap();
    index_once(&home).unwrap();
    let no_repo_page = search_history_page(
        &home,
        "no repo marker",
        SearchOptions {
            limit: 1,
            corroborate: true,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    let no_repo_corroboration = no_repo_page.results[0].corroboration.as_ref().unwrap();
    assert_eq!(no_repo_corroboration.repo, None);
    assert_ref_status(
        no_repo_corroboration,
        "commit",
        "deadbee",
        "unresolved",
        Some("no_repo"),
    );
    assert_ref_status(
        no_repo_corroboration,
        "file",
        "src/lib.rs",
        "unresolved",
        Some("no_repo"),
    );
    assert_ref_status(
        no_repo_corroboration,
        "pr",
        "#7",
        "unresolved",
        Some("needs_network"),
    );
}

fn run_git_setup(cwd: &Path, args: &[&str]) -> String {
    let output = std::process::Command::new("git")
        .args(args)
        .current_dir(cwd)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_PAGER", "cat")
        .env("PAGER", "cat")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "git setup failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

fn run_git(repo: &Path, args: &[&str]) -> String {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_PAGER", "cat")
        .env("PAGER", "cat")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "git command failed: git -C {} {}\n{}\n{}",
        repo.display(),
        args.join(" "),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

#[derive(Debug, PartialEq, Eq)]
struct GitSnapshot {
    head: String,
    refs: String,
    index: String,
    status: String,
}

fn git_snapshot(repo: &Path) -> GitSnapshot {
    GitSnapshot {
        head: run_git(repo, &["rev-parse", "HEAD"]),
        refs: run_git(repo, &["for-each-ref", "--format=%(refname):%(objectname)"]),
        index: run_git(repo, &["ls-files", "-s"]),
        status: run_git(repo, &["status", "--porcelain=v1", "-z"]),
    }
}

fn assert_ref_status(
    corroboration: &Corroboration,
    kind: &str,
    reference: &str,
    status: &str,
    reason: Option<&str>,
) {
    let found = corroboration
        .refs
        .iter()
        .find(|candidate| candidate.kind == kind && candidate.reference == reference)
        .unwrap_or_else(|| panic!("missing corroborated ref {kind} {reference}"));
    assert_eq!(found.status, status);
    assert_eq!(found.reason.as_deref(), reason);
}

fn clear_git_invocations() {
    git_invocations().lock().unwrap().clear();
}

fn captured_git_invocations() -> Vec<Vec<String>> {
    git_invocations().lock().unwrap().clone()
}

fn assert_no_network_git_commands(commands: &[Vec<String>]) {
    assert!(
        !commands.is_empty(),
        "corroboration should have used local git read commands"
    );
    for command in commands {
        let Some(operation) = command.first().map(String::as_str) else {
            continue;
        };
        assert!(
            matches!(operation, "rev-parse" | "cat-file" | "log" | "ls-files"),
            "unexpected git operation in corroboration path: {command:?}"
        );
        assert!(
            !matches!(operation, "fetch" | "pull" | "ls-remote"),
            "network-capable git command must not run: {command:?}"
        );
    }
}

#[test]
fn date_or_duration_filters_and_purge_before_use_normalized_thresholds() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    for (session_id, message_id, captured_at, prompt) in [
        (
            "old-session",
            "old-message",
            "2020-01-01T00:00:00Z",
            "datefilter old marker",
        ),
        (
            "new-session",
            "new-message",
            "2099-01-01T00:00:00Z",
            "datefilter new marker",
        ),
    ] {
        let event = envelope_from_backfill_payload(
            Tool::Claude,
            Path::new("/tmp/datefilter.jsonl"),
            0,
            json!({
                "session_id": session_id,
                "hook_event_name": "UserPromptSubmit",
                "message_id": message_id,
                "captured_at": captured_at,
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": prompt
            }),
            &BackfillParseContext::default(),
        )
        .unwrap();
        append_prepared_event(&home, event).unwrap();
    }

    index_once(&home).unwrap();

    let recent = search_history_filtered(
        &home,
        "datefilter",
        SearchOptions {
            since: Some("1d".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].session_id, "new-session");

    let sessions = list_sessions(&home, Some(Tool::Claude), None, Some("1d"), 10).unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, "new-session");

    let report = purge_before(&home, "2021-01-01").unwrap();
    assert_eq!(report.indexed_events_removed, 1);
    // Purge dropped the old event; only the new one survives. Under OR
    // semantics the shared "datefilter"/"marker" terms match the survivor, so
    // assert on the surviving session rather than an AND-coupled zero count.
    let surviving = search_history(&home, "datefilter marker", 10).unwrap();
    assert_eq!(surviving.len(), 1);
    assert_eq!(surviving[0].session_id, "new-session");
}

// P0 bug #1: a more-specific multi-word query must not collapse recall to
// zero. Controlled by varying only term count with no session filter.
#[test]
fn search_multi_word_query_keeps_recall_with_or_semantics() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    // Target matches four of the long query's six terms; the distractor
    // matches only two. Neither matches all six.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "recall-target",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "recall-target-1",
            "prompt": "nabu reduce memory usage while profiling the index"
        }),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "recall-distractor",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "recall-distractor-1",
            "prompt": "nabu memory note"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    // Two terms: both events surface.
    let short = search_history(&home, "nabu memory", 10).unwrap();
    assert_eq!(short.len(), 2);

    // Six terms, more specific. AND semantics required every term in one event
    // and returned zero; OR keeps recall and bm25 ranks the event satisfying
    // more terms first.
    let long = search_history(
        &home,
        "nabu reduce memory usage performance optimization",
        10,
    )
    .unwrap();
    assert!(
        !long.is_empty(),
        "more-specific query must not collapse recall to zero"
    );
    assert_eq!(long[0].session_id, "recall-target");
}

#[test]
fn concept_expansion_retrieves_synonym_only_document_opt_in() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    // The target records the concept under a synonym only: it says "error" and
    // "latency", never the literal query words "bug" or "perf".
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "concept-target",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "concept-target-1",
            "prompt": "the index reported an error and high latency during rebuild"
        }),
    )
    .unwrap();
    // A distractor with neither the literal terms nor any synonym, so expansion
    // must not start matching unrelated documents.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "concept-distractor",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "concept-distractor-1",
            "prompt": "session export wrote markdown to disk"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let query = "bug perf";

    // Baseline lexical search has no concept knowledge: the synonym-only target
    // is invisible because neither "bug" nor "perf" appears in it.
    let baseline = search_history_page(
        &home,
        query,
        SearchOptions {
            mode: SearchMode::Lexical,
            expand_concepts: false,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert!(
        !baseline
            .results
            .iter()
            .any(|result| result.session_id == "concept-target"),
        "without expansion the synonym-only document must be missed"
    );

    // With the opt-in flag, "bug" expands to include "error" and "perf" to
    // include "latency", so the target is retrieved.
    let expanded = search_history_page(
        &home,
        query,
        SearchOptions {
            mode: SearchMode::Lexical,
            expand_concepts: true,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert!(expanded.expand_concepts, "page echoes the applied flag");
    assert!(
        expanded
            .results
            .iter()
            .any(|result| result.session_id == "concept-target"),
        "expansion must retrieve the synonym-only document"
    );
    // Expansion widens recall without dragging in the unrelated distractor.
    assert!(
        !expanded
            .results
            .iter()
            .any(|result| result.session_id == "concept-distractor"),
        "expansion must not start matching unrelated documents"
    );
}

#[test]
fn search_filters_apply_session_type_file_and_command() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "filter-session",
            "hook_event_name": "PreToolUse",
            "message_id": "command-filter-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "tool_name": "bash",
            "command": "cargo test --workspace",
            "input": "command filter marker"
        }),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Opencode,
        json!({
            "session_id": "file-session",
            "event": "file.edited",
            "id": "file-filter-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "path": "/tmp/nabu-fixture/src/auth.rs",
            "diff": "file filter marker"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let command_results = search_history_filtered(
        &home,
        "command filter marker",
        SearchOptions {
            session_id: Some("filter-session".to_string()),
            canonical_type: Some("tool.call".to_string()),
            command: Some("cargo test".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(command_results.len(), 1);
    assert_eq!(command_results[0].canonical_type, "tool.call");

    let wrong_command = search_history_filtered(
        &home,
        "command filter marker",
        SearchOptions {
            command: Some("npm install".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert!(wrong_command.is_empty());

    let file_results = search_history_filtered(
        &home,
        "file filter marker",
        SearchOptions {
            file: Some("src/auth.rs".to_string()),
            canonical_type: Some("file.changed".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(file_results.len(), 1);
    assert_eq!(file_results[0].session_id, "file-session");
}

// Provenance ref indexing (issue #1, item 8). Seeds two sessions that mention a
// PR ref and a commit SHA, indexes them, and asserts: the refs are queryable in
// event_refs, a `ref=` search returns the right events with full coordinates
// (invariant #13), and the commit prefix filter resolves abbreviated SHAs.
#[test]
fn provenance_refs_are_indexed_and_searchable() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    // Discovery session: a PR reference and a full commit SHA in one message.
    let sha = "100a8704bf3c2d1e5a6f7b8c9d0e1f2a3b4c5d6e";
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "discovery-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "prov-discovery-1",
            "prompt": format!("provenance marker: bug found, fixed in #54 at commit {sha}")
        }),
    )
    .unwrap();
    // An unrelated session that must not match the ref filters.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "unrelated-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "prov-unrelated-1",
            "prompt": "provenance marker: nothing to see here, just prose"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    // The discovery session's event carries exactly the two refs in event_refs.
    let db_path = home.join("index").join("harness.db");
    let conn = Connection::open(&db_path).unwrap();
    let mut stored: Vec<(String, String)> = conn
        .prepare(
            "SELECT er.ref_kind, er.ref_value
             FROM event_refs er
             JOIN events e ON e.id = er.event_id
             WHERE e.session_id = 'discovery-session'
             ORDER BY er.ref_kind, er.ref_value",
        )
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .map(|row| row.unwrap())
        .collect();
    stored.sort();
    assert_eq!(
        stored,
        vec![
            ("commit".to_string(), sha.to_string()),
            ("pr".to_string(), "#54".to_string()),
        ]
    );
    // The unrelated session has no refs.
    let unrelated_refs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM event_refs er
             JOIN events e ON e.id = er.event_id
             WHERE e.session_id = 'unrelated-session'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(unrelated_refs, 0);
    drop(conn);

    // A `ref=#54` filter returns the discovery event with full coordinates.
    let pr_hits = search_history_filtered(
        &home,
        "provenance marker",
        SearchOptions {
            ref_filter: Some("#54".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(pr_hits.len(), 1);
    let hit = &pr_hits[0];
    assert_eq!(hit.session_id, "discovery-session");
    // Invariant #13: the hit carries raw_file/raw_line/raw_offset/session_id.
    assert!(!hit.raw_file.is_empty());
    assert!(hit.raw_line > 0);
    assert!(hit.raw_offset.is_some());
    assert!(!hit.session_id.is_empty());

    // A bare PR number (`ref=54`) resolves to the same `#54` row.
    let pr_bare = search_history_filtered(
        &home,
        "provenance marker",
        SearchOptions {
            ref_filter: Some("54".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(pr_bare.len(), 1);
    assert_eq!(pr_bare[0].session_id, "discovery-session");

    // An abbreviated commit SHA prefix matches the stored full SHA.
    let commit_hits = search_history_filtered(
        &home,
        "provenance marker",
        SearchOptions {
            ref_filter: Some("100a8704".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(commit_hits.len(), 1);
    assert_eq!(commit_hits[0].session_id, "discovery-session");

    // A PR number that is not present yields nothing.
    let absent = search_history_filtered(
        &home,
        "provenance marker",
        SearchOptions {
            ref_filter: Some("#999".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert!(absent.is_empty());
}

// The event_refs migration must backfill a pre-provenance index: an index built
// without the table (simulated by dropping it) regains its refs on the next
// open, without a full reindex.
#[test]
fn provenance_refs_backfill_on_open_of_legacy_index() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "legacy-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "legacy-prov-1",
            "prompt": "legacy backfill marker: shipped in #73"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    // Simulate a pre-provenance index: drop the event_refs table outright. A
    // raw Connection::open does not run the ensure_* migrations, so the table
    // stays absent until we reopen through open_index.
    let db_path = home.join("index").join("harness.db");
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch("DROP TABLE IF EXISTS event_refs;")
            .unwrap();
        let still_present: i64 = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name = 'event_refs')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(still_present, 0, "event_refs should be dropped");
    }

    // open_index runs ensure_event_refs_schema, which recreates the table and
    // backfills from the already-indexed events' searchable_text.
    let conn = open_index(&db_path).unwrap();
    let backfilled: Vec<(String, String)> = conn
        .prepare("SELECT ref_kind, ref_value FROM event_refs ORDER BY ref_kind, ref_value")
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .map(|row| row.unwrap())
        .collect();
    assert_eq!(backfilled, vec![("pr".to_string(), "#73".to_string())]);
    drop(conn);

    // The backfilled ref is searchable end-to-end.
    let hits = search_history_filtered(
        &home,
        "legacy backfill marker",
        SearchOptions {
            ref_filter: Some("#73".to_string()),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].session_id, "legacy-session");
}

// P0 bug #2: a session-scoped search must fail open. Controlled by varying
// only session_id while holding the query fixed. Also covers invariant #13
// (every hit carries raw_file, raw_line, raw_offset, session_id) and that the
// filter never silently requires a tool arg.
#[test]
fn search_session_filter_fails_open_on_prefix_and_filename() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    // A full UUIDv7-style id (sanitizes to itself) and a session whose
    // filename-sanitized form differs from its canonical id.
    let full_id = "019d40b2-5250-7e40-9dc7-f2fb593bc2a8";
    let slashed_id = "team/raven-session";
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": full_id,
            "hook_event_name": "UserPromptSubmit",
            "message_id": "scope-alpha-1",
            "prompt": "session scope marker alpha"
        }),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": slashed_id,
            "hook_event_name": "UserPromptSubmit",
            "message_id": "scope-beta-1",
            "prompt": "session scope marker beta"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let query = "session scope marker";
    let scoped = |session: &str| {
        search_history_filtered(
            &home,
            query,
            SearchOptions {
                session_id: Some(session.to_string()),
                limit: 10,
                ..SearchOptions::default()
            },
        )
        .unwrap()
    };

    // No session filter: both events are present.
    assert_eq!(search_history(&home, query, 10).unwrap().len(), 2);

    // Exact canonical id.
    let exact = scoped(full_id);
    assert_eq!(exact.len(), 1);
    assert_eq!(exact[0].session_id, full_id);

    // Short id prefix — the failing case from the issue (a present session that
    // returned empty under exact match). No tool arg supplied.
    let by_prefix = scoped("019d40b2");
    assert_eq!(by_prefix.len(), 1);
    assert_eq!(by_prefix[0].session_id, full_id);

    // Filename-sanitized form resolves back to the canonical id.
    let by_filename = scoped("team_raven-session");
    assert_eq!(by_filename.len(), 1);
    assert_eq!(by_filename[0].session_id, slashed_id);

    // A genuinely absent session still returns empty — correct, not false-empty.
    assert!(scoped("ffffffff-0000-0000-0000-000000000000").is_empty());

    // Invariant #13: every hit carries the full coordinate contract.
    let hit = &exact[0];
    assert!(!hit.raw_file.is_empty());
    assert!(hit.raw_line > 0);
    assert!(hit.raw_offset.is_some());
    assert!(!hit.session_id.is_empty());

    // Item 14: the native handoff command is populated for a real hit, names the
    // hit's raw_file, and addresses the hit's raw_line. The path is shell-quoted.
    let command = hit
        .native_command
        .as_deref()
        .expect("indexed hit carries a native handoff command");
    assert_eq!(
        command,
        format!("sed -n '{}p' '{}' | jq .", hit.raw_line, hit.raw_file)
    );
    assert!(command.contains(&format!("'{}p'", hit.raw_line)));
    assert!(command.ends_with("| jq ."));
}

// Item 14: the native handoff command must be a single, safe, correct shell
// command — the path shell-quoted (paths can contain spaces), the actual
// raw_line used, and the raw_file targeted. Invalid line numbers yield None.
#[test]
fn native_handoff_command_is_line_addressed_and_shell_quoted() {
    // Path with a space stays one argument via single quotes.
    let cmd = native_jsonl_line_command("/var/log/my sessions/raven.jsonl", 42)
        .expect("positive line yields a command");
    assert_eq!(
        cmd,
        "sed -n '42p' '/var/log/my sessions/raven.jsonl' | jq ."
    );
    assert!(cmd.contains("'42p'"));
    assert!(cmd.contains("'/var/log/my sessions/raven.jsonl'"));

    // Embedded single quote is escaped via the '\'' idiom, keeping one argument.
    let tricky = native_jsonl_line_command("/tmp/o'brien.jsonl", 3).unwrap();
    assert_eq!(tricky, "sed -n '3p' '/tmp/o'\\''brien.jsonl' | jq .");

    // Non-positive line numbers have no valid 1-based address.
    assert_eq!(native_jsonl_line_command("/tmp/a.jsonl", 0), None);
    assert_eq!(native_jsonl_line_command("/tmp/a.jsonl", -1), None);
}

#[test]
fn search_defaults_are_citation_first_and_full_payload_is_opt_in() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": "citation-session",
                "hook_event_name": "UserPromptSubmit",
                "message_id": "citation-1",
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": format!("{} needle-centered citation marker {}", "prefix ".repeat(80), "suffix ".repeat(80))
            }),
        )
        .unwrap();
    index_once(&home).unwrap();
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();
    let payload_json: Option<String> = conn
        .query_row("SELECT payload_json FROM events LIMIT 1", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert!(payload_json.is_none());

    let default_page = search_history_page(
        &home,
        "needle-centered citation marker",
        SearchOptions {
            max_snippet_chars: 48,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(default_page.returned, 1);
    assert_eq!(default_page.max_snippet_chars_applied, 48);
    assert!(default_page.results[0].payload.is_null());
    assert!(default_page.results[0].score > 0.0);
    assert!(default_page.results[0].snippet.contains("needle-centered"));
    assert!(default_page.results[0].snippet.chars().count() <= 48);

    let full_page = search_history_page(
        &home,
        "needle-centered citation marker",
        SearchOptions {
            include_payload: true,
            max_snippet_chars: 5_000,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(full_page.max_snippet_chars_applied, 1_000);
    assert!(full_page.results[0].payload.get("prompt").is_some());
}

#[test]
fn search_default_snippet_length_is_triage_sized() {
    assert_eq!(DEFAULT_SEARCH_SNIPPET_CHARS, 500);
    assert_eq!(SearchOptions::default().max_snippet_chars, 500);

    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "snippet-default-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "snippet-default-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": format!("{} triage needle marker {}", "lead ".repeat(120), "tail ".repeat(120))
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    // Omitting max_snippet_chars applies the default and yields a longer,
    // match-centered snippet than the previous 240-char default would have.
    let page =
        search_history_page(&home, "triage needle marker", SearchOptions::default()).unwrap();
    assert_eq!(page.max_snippet_chars_applied, 500);
    let snippet = &page.results[0].snippet;
    assert!(snippet.contains("triage needle marker"));
    let len = snippet.chars().count();
    assert!(
        len > 240,
        "default snippet should exceed the old 240 cap, got {len}"
    );
    assert!(
        len <= 500,
        "default snippet should honor the 500 cap, got {len}"
    );
}

#[test]
fn payload_hydration_uses_raw_offset_and_falls_back_to_line_scan() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    for line in 1..=4 {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": "offset-payload-session",
                "hook_event_name": "UserPromptSubmit",
                "message_id": format!("offset-payload-{line}"),
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": format!("offset payload marker {line}")
            }),
        )
        .unwrap();
    }
    index_once(&home).unwrap();

    let raw_path = canonical_raw_path(&home, Tool::Claude, "offset-payload-session");
    let raw_file = raw_path.display().to_string();
    let offset = raw_offset_for_line(&raw_path, 3) as i64;
    let scanned = raw_envelope_for_line_scan(&raw_path, 4).unwrap();
    let sought = raw_envelope_for_pointer(&raw_file, 4, Some(offset)).unwrap();
    let fallback = raw_envelope_for_pointer(&raw_file, 4, Some(offset + 1)).unwrap();

    assert_eq!(sought, scanned);
    assert_eq!(fallback, scanned);
    assert_eq!(
        payload_for_raw_pointer(&raw_file, 4, Some(offset))
            .unwrap()
            .get("prompt"),
        Some(&json!("offset payload marker 4"))
    );
}

#[test]
fn search_payload_hydration_uses_grouped_raw_offsets() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    for line in 1..=3 {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": "grouped-payload-session",
                "hook_event_name": "UserPromptSubmit",
                "message_id": format!("grouped-payload-{line}"),
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": format!("grouped payload shared marker {line}")
            }),
        )
        .unwrap();
    }
    index_once(&home).unwrap();

    let page = search_history_page(
        &home,
        "grouped payload shared marker",
        SearchOptions {
            include_payload: true,
            limit: 3,
            dedupe: false,
            ..SearchOptions::default()
        },
    )
    .unwrap();

    assert_eq!(page.returned, 3);
    let prompts = page
        .results
        .iter()
        .map(|result| {
            result
                .payload
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap()
                .to_string()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(prompts.len(), 3);
    assert!(prompts.contains("grouped payload shared marker 1"));
    assert!(prompts.contains("grouped payload shared marker 2"));
    assert!(prompts.contains("grouped payload shared marker 3"));
}

#[test]
fn search_auto_falls_back_to_lexical_and_forced_hybrid_errors_without_semantic_backend() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "mode-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "mode-1",
            "prompt": "search mode lexical fallback marker"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let auto_page = search_history_page(
        &home,
        "search mode lexical fallback marker",
        SearchOptions {
            mode: SearchMode::Auto,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(auto_page.mode_requested, SearchMode::Auto);
    assert_eq!(auto_page.mode_applied, SearchMode::Lexical);
    assert!(!auto_page.semantic_available);
    assert_eq!(auto_page.returned, 1);

    let lexical_page = search_history_page(
        &home,
        "search mode lexical fallback marker",
        SearchOptions {
            mode: SearchMode::Lexical,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(lexical_page.mode_applied, SearchMode::Lexical);
    assert_eq!(lexical_page.returned, 1);

    let error = search_history_page(
        &home,
        "search mode lexical fallback marker",
        SearchOptions {
            mode: SearchMode::Hybrid,
            ..SearchOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, Error::SemanticUnavailable(_)));
}

#[test]
fn embedding_units_are_structured_and_exclude_tool_output_noise() {
    let payload = json!({
        "tool_name": "shell",
        "command": "cargo test --workspace",
        "status": "failed",
        "stdout": "very long compiler output that should remain lexical-only",
        "stderr": "more noisy output that should not become a vector unit"
    });
    let document = search_document_for_event(CanonicalType::ToolResult, &payload);

    let units = embedding_units_for_document(&document);

    assert_eq!(units.len(), 1);
    assert_eq!(units[0].kind, EmbeddingUnitKind::ToolIntent);
    assert!(units[0].text.contains("cargo test --workspace"));
    assert!(!units[0].text.contains("compiler output"));
    assert_eq!(units[0].text_hash, sha256_hex(units[0].text.as_bytes()));
}

#[test]
fn search_and_session_exclude_deltas_by_default_and_restore_on_opt_in() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "delta-session",
            "hook_event_name": "MessageDisplay",
            "message_id": "delta-message",
            "index": 0,
            "final": false,
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "delta": "delta-only fixture marker"
        }),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "delta-session",
            "hook_event_name": "MessageDisplay",
            "message_id": "final-message",
            "index": 1,
            "final": true,
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "message": "final fixture marker"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    // Default search excludes deltas. Under OR semantics the shared
    // "fixture"/"marker" terms also surface the non-delta final message, so
    // assert the delta is absent rather than an AND-coupled empty result.
    let default_search = search_history(&home, "delta-only fixture marker", 10).unwrap();
    assert!(default_search
        .iter()
        .all(|result| result.canonical_type != "assistant.delta"));
    let delta_search = search_history_page(
        &home,
        "delta-only fixture marker",
        SearchOptions {
            include_deltas: true,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(delta_search.results[0].canonical_type, "assistant.delta");

    let default_session = get_session_page(
        &home,
        Tool::Claude,
        "delta-session",
        SessionOptions::default(),
    )
    .unwrap();
    assert!(default_session
        .events
        .iter()
        .all(|event| event.canonical_type != "assistant.delta"));

    let full_session = get_session_page(
        &home,
        Tool::Claude,
        "delta-session",
        SessionOptions {
            include_deltas: true,
            ..SessionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(full_session.events[0].canonical_type, "assistant.delta");
    assert!(
        export_session_markdown_with_options(&home, Tool::Claude, "delta-session", false)
            .unwrap()
            .contains("delta-only fixture marker")
    );
}

#[test]
fn session_context_window_clamps_and_wins_over_after_raw_line() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    for line in 1..=5 {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": "window-session",
                "hook_event_name": "UserPromptSubmit",
                "message_id": format!("window-{line}"),
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": format!("window marker line {line}")
            }),
        )
        .unwrap();
    }
    index_once(&home).unwrap();

    let window = get_session_page(
        &home,
        Tool::Claude,
        "window-session",
        SessionOptions {
            around_raw_line: Some(3),
            after_raw_line: Some(4),
            before: 1,
            after: 1,
            ..SessionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(window.mode, "window");
    assert_eq!(
        window
            .events
            .iter()
            .map(|event| event.raw_line)
            .collect::<Vec<_>>(),
        vec![2, 3, 4]
    );

    let clamped = get_session_page(
        &home,
        Tool::Claude,
        "window-session",
        SessionOptions {
            around_raw_line: Some(1),
            before: 10,
            after: 0,
            ..SessionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(clamped.events[0].raw_line, 1);
}

#[test]
fn session_page_cursor_resumes_without_gap_or_overlap() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    let total = 7usize;
    for line in 1..=total {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": "paged-session",
                "hook_event_name": "UserPromptSubmit",
                "message_id": format!("paged-{line}"),
                "cwd": "/tmp/nabu-fixture",
                "project_root": "/tmp/nabu-fixture",
                "prompt": format!("paged marker line {line}")
            }),
        )
        .unwrap();
    }
    index_once(&home).unwrap();

    // First page is smaller than the session, so it must truncate and hand back
    // a forward cursor.
    let first = get_session_page(
        &home,
        Tool::Claude,
        "paged-session",
        SessionOptions {
            limit_events: 3,
            ..SessionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(first.mode, "page");
    assert!(first.truncated);
    assert_eq!(first.events.len(), 3);
    let cursor = first
        .next_after_raw_line
        .expect("truncated page must return a cursor");
    assert_eq!(cursor, first.events.last().unwrap().raw_line);

    // Walk the rest of the session through the cursor, collecting every raw_line.
    let mut seen: Vec<i64> = first.events.iter().map(|event| event.raw_line).collect();
    let mut after = cursor;
    loop {
        let page = get_session_page(
            &home,
            Tool::Claude,
            "paged-session",
            SessionOptions {
                limit_events: 3,
                after_raw_line: Some(after),
                ..SessionOptions::default()
            },
        )
        .unwrap();
        // No overlap: every line is strictly past the previous cursor.
        assert!(page.events.iter().all(|event| event.raw_line > after));
        seen.extend(page.events.iter().map(|event| event.raw_line));
        match page.next_after_raw_line {
            Some(next) => {
                assert!(page.truncated);
                after = next;
            }
            None => {
                assert!(!page.truncated);
                break;
            }
        }
    }

    // The concatenated pages reconstruct the session exactly: no gap, no overlap.
    let full: Vec<i64> = get_session_page(
        &home,
        Tool::Claude,
        "paged-session",
        SessionOptions {
            limit_events: 500,
            ..SessionOptions::default()
        },
    )
    .unwrap()
    .events
    .iter()
    .map(|event| event.raw_line)
    .collect();
    assert_eq!(seen, full);
    assert_eq!(seen.len(), total);
}

#[test]
fn search_dedupes_twins_only_at_retrieval_layer() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();

    let session_id = "019b0000-0000-7000-8000-000000000001";
    fs::write(
            source.join(format!("rollout-2026-06-18T00-00-00-{session_id}.jsonl")),
            format!(
                "{{\"timestamp\":\"2026-06-18T00:00:00Z\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\",\"cwd\":\"/tmp/native-codex\"}}}}\n\
                 {{\"timestamp\":\"2026-06-18T00:00:01Z\",\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"twinned codex answer marker\"}}]}}}}\n\
                 {{\"timestamp\":\"2026-06-18T00:00:01Z\",\"type\":\"event_msg\",\"payload\":{{\"type\":\"agent_message\",\"message\":\"twinned codex answer marker\"}}}}\n"
            ),
        )
        .unwrap();
    backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    index_once(&home).unwrap();

    let deduped = search_history_page(
        &home,
        "twinned codex answer marker",
        SearchOptions::default(),
    )
    .unwrap();
    assert_eq!(deduped.results.len(), 1);
    assert_eq!(deduped.results[0].also_at.len(), 1);

    let not_deduped = search_history_page(
        &home,
        "twinned codex answer marker",
        SearchOptions {
            dedupe: false,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(not_deduped.results.len(), 2);

    let session =
        get_session_page(&home, Tool::Codex, session_id, SessionOptions::default()).unwrap();
    assert_eq!(
        session
            .events
            .iter()
            .filter(|event| event.text.contains("twinned codex answer marker"))
            .count(),
        2
    );
}

#[test]
fn search_dedupes_adjacent_whitespace_divergent_twins() {
    // Two adjacent native captures of the same assistant answer that differ
    // only by internal whitespace (one has the body split across a newline,
    // the other collapses it to a single space). Before normalization the
    // retrieval_key was sha256 over the raw rendered text, so the embedded
    // whitespace produced two distinct hashes and the twin survived dedupe.
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();

    let session_id = "019b0000-0000-7000-8000-000000000077";
    fs::write(
        source.join(format!("rollout-2026-06-18T00-00-00-{session_id}.jsonl")),
        format!(
            "{{\"timestamp\":\"2026-06-18T00:00:00Z\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\",\"cwd\":\"/tmp/native-codex\"}}}}\n\
             {{\"timestamp\":\"2026-06-18T00:00:01Z\",\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"whitespace twin answer\\nmarker line\"}}]}}}}\n\
             {{\"timestamp\":\"2026-06-18T00:00:01Z\",\"type\":\"event_msg\",\"payload\":{{\"type\":\"agent_message\",\"message\":\"whitespace twin answer   marker line\"}}}}\n"
        ),
    )
    .unwrap();
    backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    index_once(&home).unwrap();

    let deduped = search_history_page(
        &home,
        "whitespace twin answer marker",
        SearchOptions::default(),
    )
    .unwrap();
    assert_eq!(
        deduped.results.len(),
        1,
        "whitespace-divergent twin must collapse to one hit"
    );
    assert_eq!(
        deduped.results[0].also_at.len(),
        1,
        "the collapsed twin's raw_line must be recorded in also_at"
    );
    let primary_line = deduped.results[0].raw_line;
    let collapsed_line = deduped.results[0].also_at[0];
    assert_ne!(
        primary_line, collapsed_line,
        "also_at records the other event's raw_line, not the primary's"
    );

    let not_deduped = search_history_page(
        &home,
        "whitespace twin answer marker",
        SearchOptions {
            dedupe: false,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        not_deduped.results.len(),
        2,
        "without dedupe both adjacent twins remain visible"
    );
}

#[test]
fn search_dedupe_keeps_distinct_events_separate() {
    // Guard against over-collapsing: two genuinely different assistant answers
    // in the same session must NOT be merged by the normalized retrieval_key.
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();

    let session_id = "019b0000-0000-7000-8000-000000000088";
    fs::write(
        source.join(format!("rollout-2026-06-18T00-00-00-{session_id}.jsonl")),
        format!(
            "{{\"timestamp\":\"2026-06-18T00:00:00Z\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\",\"cwd\":\"/tmp/native-codex\"}}}}\n\
             {{\"timestamp\":\"2026-06-18T00:00:01Z\",\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"distinct marker alpha answer\"}}]}}}}\n\
             {{\"timestamp\":\"2026-06-18T00:00:02Z\",\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"distinct marker beta answer\"}}]}}}}\n"
        ),
    )
    .unwrap();
    backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    index_once(&home).unwrap();

    let deduped =
        search_history_page(&home, "distinct marker answer", SearchOptions::default()).unwrap();
    assert_eq!(
        deduped.results.len(),
        2,
        "distinct answers must not collapse under normalized dedupe"
    );
    for result in &deduped.results {
        assert!(result.also_at.is_empty());
    }
}

#[test]
fn search_dedupe_collapses_tool_call_result_triplet_into_one_slot() {
    // One shell invocation captured as three events sharing a codex `call_id`:
    // the function_call, its function_call_output, and the exec_command_end
    // twin. The exec twin carries its own `event_id`, which wins the frozen
    // source_event_id probe race, so all three survive capture identity — as
    // in real codex streams. Their rendered texts differ, so the text key
    // cannot collapse them; the shared invocation id must.
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();

    let session_id = "019b0000-0000-7000-8000-000000000099";
    fs::write(
        source.join(format!("rollout-2026-06-18T00-00-00-{session_id}.jsonl")),
        format!(
            "{{\"timestamp\":\"2026-06-18T00:00:00Z\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\",\"cwd\":\"/tmp/native-codex\"}}}}\n\
             {{\"timestamp\":\"2026-06-18T00:00:01Z\",\"type\":\"response_item\",\"payload\":{{\"type\":\"function_call\",\"name\":\"shell\",\"arguments\":\"{{\\\"command\\\":[\\\"bash\\\",\\\"-lc\\\",\\\"echo invocation collapse fixture marker\\\"]}}\",\"call_id\":\"call-7\"}}}}\n\
             {{\"timestamp\":\"2026-06-18T00:00:02Z\",\"type\":\"response_item\",\"payload\":{{\"type\":\"function_call_output\",\"call_id\":\"call-7\",\"output\":\"invocation collapse fixture marker done\"}}}}\n\
             {{\"timestamp\":\"2026-06-18T00:00:02Z\",\"type\":\"event_msg\",\"payload\":{{\"type\":\"exec_command_end\",\"event_id\":\"evt-exec-1\",\"call_id\":\"call-7\",\"stdout\":\"invocation collapse fixture marker finished\"}}}}\n"
        ),
    )
    .unwrap();
    backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    index_once(&home).unwrap();

    let deduped = search_history_page(
        &home,
        "invocation collapse fixture marker",
        SearchOptions::default(),
    )
    .unwrap();
    assert_eq!(
        deduped.results.len(),
        1,
        "call/result/result of one invocation must occupy one ranked slot"
    );
    assert_eq!(
        deduped.results[0].also_at.len(),
        2,
        "the collapsed twins' raw_lines must stay cited via also_at"
    );

    let not_deduped = search_history_page(
        &home,
        "invocation collapse fixture marker",
        SearchOptions {
            dedupe: false,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        not_deduped.results.len(),
        3,
        "dedupe=false must restore all three events of the invocation"
    );
}

#[test]
fn search_dedupe_collapses_claude_pre_post_tool_use_pair() {
    // Claude hook events link a call to its result via snake_case
    // `tool_use_id` and carry no source_event_id at all, so only the
    // invocation key can collapse the pair.
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "invocation-pair-session",
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_use_id": "toolu_01collapse",
            "command": "echo hook invocation pair marker"
        }),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "invocation-pair-session",
            "hook_event_name": "PostToolUse",
            "tool_name": "Bash",
            "tool_use_id": "toolu_01collapse",
            "output": "hook invocation pair marker done"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let deduped = search_history_page(
        &home,
        "hook invocation pair marker",
        SearchOptions::default(),
    )
    .unwrap();
    assert_eq!(
        deduped.results.len(),
        1,
        "PreToolUse/PostToolUse sharing tool_use_id must occupy one ranked slot"
    );
    assert_eq!(deduped.results[0].also_at.len(), 1);
}

#[test]
fn session_ended_from_stop_hook_does_not_index_last_assistant_message() {
    // Claude's Stop hook fires per turn and repeats the turn's final assistant
    // message in `last_assistant_message`. The session.ended document must not
    // index that text — it is already indexed as the assistant.message event.
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "stop-fallback-session",
            "hook_event_name": "MessageDisplay",
            "message_id": "stop-fallback-1",
            "final": true,
            "delta": "stop fallback assistant prose marker"
        }),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "stop-fallback-session",
            "hook_event_name": "Stop",
            "cwd": "/tmp/nabu-fixture",
            "last_assistant_message": "stop fallback assistant prose marker",
            "transcript_path": "/tmp/transcripts/stop-fallback-session.jsonl",
            "permission_mode": "acceptEdits"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let page = search_history_page(
        &home,
        "stop fallback assistant prose marker",
        SearchOptions::default(),
    )
    .unwrap();
    assert!(
        !page.results.is_empty(),
        "the prose must stay reachable through its assistant.message event"
    );
    for result in &page.results {
        assert_eq!(
            result.canonical_type, "assistant.message",
            "session.ended must not index the Stop hook's assistant message copy"
        );
    }

    let transcript_hits =
        search_history_page(&home, "transcripts", SearchOptions::default()).unwrap();
    assert!(
        transcript_hits.results.is_empty(),
        "transcript_path must not leak into the session.ended document"
    );
}

#[test]
fn doctor_fast_and_deep_report_their_integrity_scope() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "doctor-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "doctor-1",
            "prompt": "doctor marker"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let fast = doctor_with_options(&home, false);
    assert_eq!(fast.level, "fast");
    assert_eq!(fast.integrity, "structural");
    assert!(fast.index.ok);
    assert!(fast.index.message.contains("core tables"));
    assert!(fast.stats.is_none());
    assert!(fast.latest_captured_events["claude"].is_some());

    let deep = doctor_with_options(&home, true);
    assert_eq!(deep.level, "deep");
    assert_eq!(deep.integrity, "full");
    assert!(deep.index.message.contains("integrity_check"));
    assert_eq!(deep.stats.unwrap().events, 1);

    let db_path = home.join("index").join("harness.db");
    let conn = Connection::open(&db_path).unwrap();
    let plan = conn
            .query_row(
                "EXPLAIN QUERY PLAN
                 SELECT tool, session_id, canonical_type, captured_at, searchable_text, raw_file, raw_line, raw_offset
                 FROM events
                 WHERE tool = 'claude'
                 ORDER BY captured_at DESC, id DESC
                 LIMIT 1",
                [],
                |row| row.get::<_, String>(3),
            )
            .unwrap();
    assert!(plan.contains("idx_events_tool_captured"), "{plan}");
}

#[test]
fn schema_helpers_reject_non_identifier_names() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let db_path = home.join("index").join("harness.db");
    let conn = open_index(&db_path).unwrap();

    let count_error = table_count(&conn, &db_path, "events;DROP TABLE events").unwrap_err();
    assert!(matches!(count_error, Error::Validation(_)));

    let column_error =
        crate::db::ensure_table_column(&conn, &db_path, "checkpoints", "bad-column", "TEXT")
            .unwrap_err();
    assert!(matches!(column_error, Error::Validation(_)));
}

#[cfg(unix)]
#[test]
fn directory_size_does_not_follow_symlink_cycles() {
    use std::os::unix::fs::symlink;

    let temp = tempdir().unwrap();
    let root = temp.path().join("root");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("payload.txt"), b"12345").unwrap();
    symlink(&root, root.join("cycle")).unwrap();

    assert_eq!(directory_size(&root).unwrap(), 5);
}

#[test]
fn set_opencode_server_url_round_trips_and_preserves_other_settings() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let config = home.join("config.toml");

    // A config with an unrelated key and a comment that must survive edits.
    fs::write(
        &config,
        "schema_version = 1\n# keep me\n\n[opencode]\n# server_url = \"http://127.0.0.1:4096\"\n",
    )
    .unwrap();

    // Set activates the commented seed and is readable through the reader.
    // Read via the config parser directly so ambient env vars can't shadow it.
    set_opencode_server_url(&home, Some("http://localhost:9999")).unwrap();
    assert_eq!(
        crate::config::read_opencode_server_url_from_config(&config)
            .unwrap()
            .as_deref(),
        Some("http://localhost:9999")
    );
    let after_set = fs::read_to_string(&config).unwrap();
    assert!(after_set.contains("schema_version = 1"));
    assert!(after_set.contains("# keep me"));
    assert!(after_set.contains("server_url = \"http://localhost:9999\""));

    // Idempotent: setting the same value does not rewrite the file.
    set_opencode_server_url(&home, Some("http://localhost:9999")).unwrap();
    assert_eq!(fs::read_to_string(&config).unwrap(), after_set);

    // Clear removes the active line but keeps the rest.
    set_opencode_server_url(&home, None).unwrap();
    assert_eq!(
        crate::config::read_opencode_server_url_from_config(&config).unwrap(),
        None
    );
    let after_clear = fs::read_to_string(&config).unwrap();
    assert!(after_clear.contains("schema_version = 1"));
    assert!(after_clear.contains("# keep me"));
    assert!(!after_clear.contains("server_url = \"http://localhost:9999\""));
}

#[test]
fn set_opencode_server_url_appends_section_when_absent() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    // No config.toml yet — writer must create it and append the section.
    set_opencode_server_url(&home, Some("http://127.0.0.1:4096")).unwrap();
    assert_eq!(
        crate::config::read_opencode_server_url_from_config(&home.join("config.toml"))
            .unwrap()
            .as_deref(),
        Some("http://127.0.0.1:4096")
    );
}

#[test]
fn set_opencode_server_url_rejects_invalid_values_without_rewriting_config() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let config = home.join("config.toml");
    let before = fs::read_to_string(&config).unwrap();

    for invalid in [
        "https://127.0.0.1:4096",
        "http://",
        "http://127.0.0.1:not-a-port",
        "http://127.0.0.1:4096\nserver_url = \"http://evil\"",
        "http://127.0.0.1:4096\\broken",
        " http://127.0.0.1:4096",
    ] {
        let error = set_opencode_server_url(&home, Some(invalid)).unwrap_err();
        assert!(matches!(error, Error::Validation(_)), "{invalid}: {error}");
        assert_eq!(fs::read_to_string(&config).unwrap(), before);
    }
}

#[test]
fn search_treats_hyphenated_queries_as_plain_text() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "hyphen-search-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "hyphen-search-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "nabu project setup goals and tasks"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let results = search_history(&home, "nabu project setup goals and tasks", 10).unwrap();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, "hyphen-search-session");
}

#[test]
fn search_rejects_queries_without_searchable_text() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    let error = search_history(&home, "-- : ()", 10).unwrap_err();

    assert!(
        matches!(error, Error::Validation(message) if message == "query must contain searchable text")
    );
}

#[test]
fn codex_exec_json_ingest_preserves_delta_order_and_usage_metadata() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    init_home(&home).unwrap();

    let report = ingest_file(
        &home,
        Tool::Codex,
        Source::ExecJson,
        &repo.join("fixtures/codex/exec-json.jsonl"),
    )
    .unwrap();

    assert_eq!(report.appended_events, 5);
    let raw_path = canonical_raw_path(&home, Tool::Codex, "codex-exec-stream-session");
    let envelopes = raw_envelopes(&raw_path);
    assert!(envelopes
        .iter()
        .all(|event| event.source == Source::ExecJson));
    let deltas = envelopes
        .iter()
        .filter(|event| event.canonical_type == CanonicalType::AssistantDelta)
        .collect::<Vec<_>>();
    assert_eq!(
        deltas
            .iter()
            .map(|event| event.sequence)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1)]
    );
    assert!(deltas[0]
        .payload
        .get("delta")
        .and_then(Value::as_str)
        .unwrap()
        .ends_with("delta one"));
    assert!(deltas[1]
        .payload
        .get("delta")
        .and_then(Value::as_str)
        .unwrap()
        .ends_with("delta two"));

    index_once(&home).unwrap();
    let usage_results = search_history_page(
        &home,
        "total_tokens 42",
        SearchOptions {
            tool: Some(Tool::Codex),
            limit: 10,
            ..SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(usage_results.results.len(), 1);
    assert_eq!(usage_results.results[0].canonical_type, "session.ended");
    let export =
        export_session_jsonl_with_options(&home, Tool::Codex, "codex-exec-stream-session", false)
            .unwrap();
    assert!(export.contains("\"total_tokens\":42"));
}

#[test]
fn codex_app_server_ingest_preserves_jsonrpc_payloads_and_delta_order() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    init_home(&home).unwrap();

    let report = ingest_file(
        &home,
        Tool::Codex,
        Source::AppServer,
        &repo.join("fixtures/codex/app-server-notifications.jsonl"),
    )
    .unwrap();

    assert_eq!(report.appended_events, 6);
    let raw_path = canonical_raw_path(&home, Tool::Codex, "codex-app-server-session");
    let envelopes = raw_envelopes(&raw_path);
    assert!(envelopes
        .iter()
        .all(|event| event.source == Source::AppServer));
    assert_eq!(envelopes[0].source_event_type, "thread/started");
    assert!(envelopes[0].payload.get("jsonrpc").is_some());
    assert!(envelopes
        .iter()
        .any(|event| event.canonical_type == CanonicalType::ToolCall));
    let deltas = envelopes
        .iter()
        .filter(|event| event.canonical_type == CanonicalType::AssistantDelta)
        .collect::<Vec<_>>();
    assert_eq!(
        deltas
            .iter()
            .map(|event| event.sequence)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1)]
    );
    assert!(deltas.iter().all(|event| event
        .source_event_id
        .as_deref()
        .unwrap()
        .contains(":delta")));
}

#[test]
fn codex_streaming_and_hook_identity_dedupe_same_event_but_keep_deltas() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let stream = temp.path().join("codex-stream.jsonl");
    let session_id = "codex-stream-identity-session";
    init_home(&home).unwrap();

    ingest_hook_event(
        &home,
        Tool::Codex,
        json!({
            "session_id": session_id,
            "type": "response_item",
            "payload": {
                "id": "codex-stream-shared-item",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "codex stream shared identity marker"}]
            }
        }),
    )
    .unwrap();
    fs::write(
            &stream,
            format!(
                "{}\n{}\n",
                serde_json::to_string(&json!({
                    "timestamp": "2026-06-18T10:00:00Z",
                    "type": "item.completed",
                    "thread_id": session_id,
                    "item": {
                        "id": "codex-stream-shared-item",
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "codex stream shared identity marker"}]
                    }
                }))
                .unwrap(),
                serde_json::to_string(&json!({
                    "timestamp": "2026-06-18T10:00:01Z",
                    "type": "item/agentMessage/delta",
                    "thread_id": session_id,
                    "turn_id": "codex-stream-turn",
                    "message_id": "codex-stream-delta-message",
                    "sequence": 0,
                    "delta": "codex stream granularity marker"
                }))
                .unwrap()
            ),
        )
        .unwrap();

    let report = ingest_file(&home, Tool::Codex, Source::ExecJson, &stream).unwrap();

    assert_eq!(report.appended_events, 1);
    let envelopes = raw_envelopes(&canonical_raw_path(&home, Tool::Codex, session_id));
    assert_eq!(
        envelopes
            .iter()
            .filter(|event| event.source_event_id.as_deref() == Some("codex-stream-shared-item"))
            .count(),
        1
    );
    assert!(envelopes
        .iter()
        .any(|event| event.canonical_type == CanonicalType::AssistantDelta));
}

#[test]
fn opencode_server_messages_reconcile_gaps_without_spool_copy() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let session_id = "opencode-server-reconcile-session";
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Opencode,
        json!({
            "session_id": session_id,
            "hook_event_name": "message.updated",
            "id": "opencode-server-shared-message",
            "role": "assistant",
            "text": "opencode server shared marker"
        }),
    )
    .unwrap();

    let report = ingest_opencode_server_messages(
        &home,
        session_id,
        json!([
            {
                "id": "opencode-server-shared-message",
                "sessionID": session_id,
                "role": "assistant",
                "text": "opencode server shared marker"
            },
            {
                "id": "opencode-server-gap-message",
                "sessionID": session_id,
                "role": "assistant",
                "worktree": "/Users/example/opencode-server-worktree",
                "parts": [
                    {
                        "id": "opencode-server-gap-part",
                        "type": "text",
                        "text": "opencode server recovered part marker"
                    }
                ]
            }
        ]),
    )
    .unwrap();

    assert_eq!(report.appended_events, 1);
    assert!(!home.join("spool/opencode-api").exists());
    let envelopes = raw_envelopes(&canonical_raw_path(&home, Tool::Opencode, session_id));
    assert_eq!(
        envelopes
            .iter()
            .filter(
                |event| event.source_event_id.as_deref() == Some("opencode-server-shared-message")
            )
            .count(),
        1
    );
    let gap = envelopes
        .iter()
        .find(|event| {
            event.source_event_type == "message.part.updated"
                && event.payload.pointer("/part/text").and_then(Value::as_str)
                    == Some("opencode server recovered part marker")
        })
        .unwrap();
    assert_eq!(
        gap.project_root.as_deref(),
        Some("/Users/example/opencode-server-worktree")
    );
    assert_eq!(
        gap.cwd.as_deref(),
        Some("/Users/example/opencode-server-worktree")
    );
    assert!(envelopes.iter().any(|event| {
        event.source_event_type == "message.part.updated"
            && event.payload.pointer("/part/text").and_then(Value::as_str)
                == Some("opencode server recovered part marker")
    }));
}

fn raw_line_count(path: &Path) -> usize {
    fs::read_to_string(path).unwrap().lines().count()
}

fn dedupe_sidecar_entry_count(sidecar: &DedupeSidecarFiles) -> usize {
    fs::read_dir(&sidecar.buckets_dir)
        .unwrap()
        .map(|entry| raw_line_count(&entry.unwrap().path()))
        .sum()
}

fn raw_envelopes(path: &Path) -> Vec<EventEnvelope> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn raw_offset_for_line(path: &Path, zero_based_line: usize) -> u64 {
    let content = fs::read_to_string(path).unwrap();
    content
        .lines()
        .take(zero_based_line)
        .map(|line| line.len() as u64 + 1)
        .sum()
}

fn checkpoint_row_count(home: &Path) -> i64 {
    let db_path = home.join("index").join("harness.db");
    let conn = Connection::open(db_path).unwrap();
    conn.query_row("SELECT COUNT(*) FROM checkpoints", [], |row| row.get(0))
        .unwrap()
}

fn checkpoint_sidecar_count(home: &Path) -> usize {
    let dir = home.join("checkpoints");
    fs::read_dir(dir)
        .unwrap()
        .filter(|entry| {
            entry
                .as_ref()
                .ok()
                .map(|entry| entry.path().is_file())
                .unwrap_or(false)
        })
        .count()
}

fn discontinuity_count(home: &Path, tool: Tool, session_id: &str, reason: &str) -> usize {
    raw_envelopes(&canonical_raw_path(home, tool, session_id))
        .into_iter()
        .filter(|event| {
            event.canonical_type == CanonicalType::SourceDiscontinuity
                && event.payload.get("reason").and_then(Value::as_str) == Some(reason)
        })
        .count()
}

fn claude_user_line(session_id: &str, uuid: &str, text: &str) -> String {
    serde_json::to_string(&json!({
        "type": "user",
        "sessionId": session_id,
        "uuid": uuid,
        "timestamp": "2026-06-18T12:00:00.000Z",
        "cwd": "/tmp/native-claude",
        "message": {
            "role": "user",
            "content": text
        }
    }))
    .unwrap()
        + "\n"
}

fn assert_reconciles_claude(home: &Path, temp_root: &Path) {
    let source = temp_root.join("reconcile-claude");
    fs::create_dir_all(&source).unwrap();
    let session_id = "aaaaaaa1-aaaa-4aaa-8aaa-aaaaaaaaaaa1";
    ingest_hook_event(
        home,
        Tool::Claude,
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "event_id": "claude-reconcile-shared",
            "prompt": "claude reconcile shared marker"
        }),
    )
    .unwrap();
    ingest_hook_event(
        home,
        Tool::Claude,
        json!({
            "session_id": session_id,
            "hook_event_name": "MessageDisplay",
            "message_id": "claude-reconcile-delta",
            "index": 0,
            "final": false,
            "delta": "claude reconcile granularity marker"
        }),
    )
    .unwrap();
    fs::write(
        source.join(format!("{session_id}.jsonl")),
        format!(
            "{}{}{}",
            claude_user_line(
                session_id,
                "claude-reconcile-shared",
                "claude reconcile shared marker"
            ),
            serde_json::to_string(&json!({
                "type": "assistant",
                "sessionId": session_id,
                "timestamp": "2026-06-18T12:00:01.000Z",
                "message": {
                    "id": "claude-reconcile-gap",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "claude reconcile gap marker"}]
                }
            }))
            .unwrap()
                + "\n",
            serde_json::to_string(&json!({
                "type": "assistant",
                "sessionId": session_id,
                "timestamp": "2026-06-18T12:00:02.000Z",
                "message": {
                    "id": "claude-reconcile-final",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "claude reconcile granularity marker"}]
                }
            }))
            .unwrap()
                + "\n"
        ),
    )
    .unwrap();

    let report = backfill_since(home, Some(Tool::Claude), &source, None).unwrap();
    assert_eq!(report.appended_events, 2);
    let envelopes = raw_envelopes(&canonical_raw_path(home, Tool::Claude, session_id));
    assert_eq!(
        envelopes
            .iter()
            .filter(|event| event.source_event_id.as_deref() == Some("claude-reconcile-shared"))
            .count(),
        1
    );
    assert!(envelopes.iter().any(|event| {
        event.canonical_type == CanonicalType::AssistantMessage
            && event.source_event_id.as_deref() == Some("claude-reconcile-gap")
    }));
    assert!(envelopes
        .iter()
        .any(|event| event.canonical_type == CanonicalType::AssistantDelta));
    assert!(envelopes.iter().any(
        |event| event.canonical_type == CanonicalType::AssistantMessage
            && event.source_event_id.as_deref() == Some("claude-reconcile-final")
    ));
}

fn assert_reconciles_codex(home: &Path, temp_root: &Path) {
    let source = temp_root.join("reconcile-codex");
    fs::create_dir_all(&source).unwrap();
    let session_id = "bbbbbbb2-bbbb-4bbb-8bbb-bbbbbbbbbbb2";
    ingest_hook_event(
        home,
        Tool::Codex,
        json!({
            "session_id": session_id,
            "type": "response_item",
            "payload": {
                "id": "codex-reconcile-shared",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "codex reconcile shared marker"}]
            }
        }),
    )
    .unwrap();
    fs::write(
            source.join(format!("rollout-2026-06-18T12-00-00-{session_id}.jsonl")),
            "{\"timestamp\":\"2026-06-18T12:00:00.000Z\",\"type\":\"response_item\",\"payload\":{\"id\":\"codex-reconcile-shared\",\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"codex reconcile shared marker\"}]}}\n\
                 {\"timestamp\":\"2026-06-18T12:00:01.000Z\",\"type\":\"response_item\",\"payload\":{\"id\":\"codex-reconcile-gap\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"codex reconcile gap marker\"}]}}\n",
        )
        .unwrap();

    let report = backfill_since(home, Some(Tool::Codex), &source, None).unwrap();
    assert_eq!(report.appended_events, 1);
    let envelopes = raw_envelopes(&canonical_raw_path(home, Tool::Codex, session_id));
    assert_eq!(
        envelopes
            .iter()
            .filter(|event| event.source_event_id.as_deref() == Some("codex-reconcile-shared"))
            .count(),
        1
    );
    assert!(envelopes
        .iter()
        .any(|event| event.source_event_id.as_deref() == Some("codex-reconcile-gap")));
}

fn assert_reconciles_opencode(home: &Path, temp_root: &Path) {
    let root = temp_root.join("reconcile-opencode");
    let session_id = "ccccccc3-cccc-4ccc-8ccc-ccccccccccc3";
    let message_dir = root.join("storage/message").join(session_id);
    fs::create_dir_all(&message_dir).unwrap();
    ingest_hook_event(
        home,
        Tool::Opencode,
        json!({
            "session_id": session_id,
            "event": "message.updated",
            "id": "opencode-reconcile-shared",
            "text": "opencode reconcile shared marker"
        }),
    )
    .unwrap();
    fs::write(
        message_dir.join("opencode-reconcile-shared.json"),
        serde_json::to_string_pretty(&json!({
            "id": "opencode-reconcile-shared",
            "sessionID": session_id,
            "role": "assistant",
            "text": "opencode reconcile shared marker"
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        message_dir.join("opencode-reconcile-gap.json"),
        serde_json::to_string_pretty(&json!({
            "id": "opencode-reconcile-gap",
            "sessionID": session_id,
            "role": "assistant",
            "text": "opencode reconcile gap marker"
        }))
        .unwrap(),
    )
    .unwrap();

    let report = backfill_since(home, Some(Tool::Opencode), &root, None).unwrap();
    assert_eq!(report.appended_events, 1);
    let envelopes = raw_envelopes(&canonical_raw_path(home, Tool::Opencode, session_id));
    assert_eq!(
        envelopes
            .iter()
            .filter(|event| event.source_event_id.as_deref() == Some("opencode-reconcile-shared"))
            .count(),
        1
    );
    assert!(envelopes
        .iter()
        .any(|event| event.source_event_id.as_deref() == Some("opencode-reconcile-gap")));
}

#[test]
fn summary_kind_classifies_phase_handover_types_only() {
    // The summary-bearing canonical types that actually exist.
    assert_eq!(
        CanonicalType::SessionStarted.summary_kind(),
        Some(SummaryKind::SessionStart)
    );
    assert_eq!(
        CanonicalType::SessionEnded.summary_kind(),
        Some(SummaryKind::SessionEnd)
    );
    assert_eq!(
        CanonicalType::CompactionAfter.summary_kind(),
        Some(SummaryKind::Compaction)
    );

    // Ordinary events and non-summary lifecycle events are not flagged.
    for canonical_type in [
        CanonicalType::SessionResumed,
        CanonicalType::UserMessage,
        CanonicalType::AssistantDelta,
        CanonicalType::AssistantMessage,
        CanonicalType::ToolCall,
        CanonicalType::ToolResult,
        CanonicalType::PermissionRequested,
        CanonicalType::PermissionReplied,
        CanonicalType::FileChanged,
        CanonicalType::CompactionBefore,
        CanonicalType::SourceDiscontinuity,
        CanonicalType::Error,
    ] {
        assert_eq!(
            canonical_type.summary_kind(),
            None,
            "{canonical_type:?} must not be a summary"
        );
    }

    // String resolution matches the typed classifier; unknown types are None.
    assert_eq!(
        summary_kind_for_canonical_str("session.started"),
        Some(SummaryKind::SessionStart)
    );
    assert_eq!(summary_kind_for_canonical_str("user.message"), None);
    assert_eq!(summary_kind_for_canonical_str("not.a.real.type"), None);
}

#[test]
fn search_flags_summary_events_and_not_ordinary_events() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    // A session-start handover (summary-bearing canonical type).
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "summary-surface-session",
            "hook_event_name": "SessionStart",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "matter": "phase handover surfacing marker"
        }),
    )
    .unwrap();
    // An ordinary user message sharing the search term.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "summary-surface-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "summary-surface-user-1",
            "cwd": "/tmp/nabu-fixture",
            "project_root": "/tmp/nabu-fixture",
            "prompt": "phase handover surfacing marker followup"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let results = search_history(&home, "phase handover surfacing marker", 10).unwrap();
    assert!(results.len() >= 2, "expected both events, got {results:?}");

    let summary_hit = results
        .iter()
        .find(|result| result.canonical_type == "session.started")
        .expect("session.started hit present");
    assert_eq!(summary_hit.summary_kind, Some(SummaryKind::SessionStart));
    // Invariant #13: coordinates always present on every hit.
    assert!(!summary_hit.raw_file.is_empty());
    assert!(summary_hit.raw_offset.is_some());
    assert_eq!(summary_hit.session_id, "summary-surface-session");

    let ordinary_hit = results
        .iter()
        .find(|result| result.canonical_type == "user.message")
        .expect("user.message hit present");
    assert_eq!(ordinary_hit.summary_kind, None);
}

#[test]
fn session_page_flags_summary_events() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "summary-page-session",
            "hook_event_name": "SessionStart",
            "cwd": "/tmp/nabu-fixture",
            "matter": "session page summary marker"
        }),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "summary-page-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "summary-page-user-1",
            "cwd": "/tmp/nabu-fixture",
            "prompt": "session page ordinary marker"
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let page = get_session_page(
        &home,
        Tool::Claude,
        "summary-page-session",
        SessionOptions::default(),
    )
    .unwrap();

    let started = page
        .events
        .iter()
        .find(|event| event.canonical_type == "session.started")
        .expect("session.started event present");
    assert_eq!(started.summary_kind, Some(SummaryKind::SessionStart));

    let user = page
        .events
        .iter()
        .find(|event| event.canonical_type == "user.message")
        .expect("user.message event present");
    assert_eq!(user.summary_kind, None);
}

// Issue #1 item 7: list_sessions must carry triage metadata derived from
// already-indexed tables so a caller can pick a session without loading it.
// Controlled by seeding a multi-event session with a known first prompt, a
// known tool-name mix, and a final compaction, then asserting the derived
// fields reflect exactly that.
#[test]
fn list_sessions_surfaces_triage_metadata_for_multi_event_session() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    // A rich Claude session: first user prompt, three tool calls (bash x2,
    // edit x1), then a compaction. The first prompt is the triage signal.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "triage-rich",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "triage-rich-prompt",
            "cwd": "/tmp/nabu-triage",
            "project_root": "/tmp/nabu-triage",
            "prompt": "Refactor the auth module and add tests"
        }),
    )
    .unwrap();
    // A later prompt must NOT win: first_user_prompt is the earliest one.
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "triage-rich",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "triage-rich-prompt-2",
            "prompt": "Now also update the README"
        }),
    )
    .unwrap();
    for (idx, tool_name, command) in [
        (0, "bash", "cargo test"),
        (1, "bash", "cargo clippy"),
        (2, "edit", ""),
    ] {
        ingest_hook_event(
            &home,
            Tool::Claude,
            json!({
                "session_id": "triage-rich",
                "hook_event_name": "PreToolUse",
                "message_id": format!("triage-rich-tool-{idx}"),
                "tool_name": tool_name,
                "command": command
            }),
        )
        .unwrap();
    }
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "triage-rich",
            "hook_event_name": "PreCompact",
            "message_id": "triage-rich-compact",
            "trigger": "auto"
        }),
    )
    .unwrap();

    // A second session that edits two files (one file twice) so top_files is
    // exercised. Opencode's file.edited maps to file.changed which records the
    // 'edited' relationship that top_files counts.
    ingest_hook_event(
        &home,
        Tool::Opencode,
        json!({
            "hook_event_name": "session.created",
            "id": "triage-files",
            "directory": "/tmp/nabu-triage"
        }),
    )
    .unwrap();
    for (idx, path) in [
        "/tmp/nabu-triage/src/auth.rs",
        "/tmp/nabu-triage/src/auth.rs",
        "/tmp/nabu-triage/src/lib.rs",
    ]
    .into_iter()
    .enumerate()
    {
        // Distinct `diff` per edit so the two auth.rs edits are distinct events
        // (byte-identical events dedupe by design).
        ingest_hook_event(
            &home,
            Tool::Opencode,
            json!({
                "hook_event_name": "file.edited",
                "sessionID": "triage-files",
                "path": path,
                "diff": format!("edit marker {idx}")
            }),
        )
        .unwrap();
    }
    index_once(&home).unwrap();

    let sessions = list_sessions(&home, None, None, None, 20).unwrap();

    let rich = sessions
        .iter()
        .find(|session| session.session_id == "triage-rich")
        .expect("rich session listed");
    // Triage from the list row alone: what it was about, what it did, how it
    // ended.
    assert_eq!(
        rich.first_user_prompt.as_deref(),
        Some("Refactor the auth module and add tests")
    );
    assert_eq!(
        rich.last_canonical_type.as_deref(),
        Some("compaction.before")
    );
    assert_eq!(rich.compaction_count, 1);
    assert_eq!(rich.tool_event_count, 3);
    // bash (2) outranks edit (1); ties would break alphabetically.
    assert_eq!(
        rich.top_tools,
        vec![
            ToolUsage {
                tool_name: "bash".to_string(),
                count: 2,
            },
            ToolUsage {
                tool_name: "edit".to_string(),
                count: 1,
            },
        ]
    );

    let files = sessions
        .iter()
        .find(|session| session.session_id == "triage-files")
        .expect("file session listed");
    // auth.rs edited twice outranks lib.rs edited once.
    assert_eq!(
        files.top_files,
        vec![
            FileTouch {
                path: "/tmp/nabu-triage/src/auth.rs".to_string(),
                edits: 2,
            },
            FileTouch {
                path: "/tmp/nabu-triage/src/lib.rs".to_string(),
                edits: 1,
            },
        ]
    );

    // Triage fields serialize for MCP and omit when empty (the file session has
    // no tool calls, so top_tools is skipped, not emitted as []).
    let json = serde_json::to_value(files).unwrap();
    assert!(json.get("top_tools").is_none());
    assert!(json.get("top_files").is_some());
    assert!(json.get("first_user_prompt").is_none());
}

// Issue #1 item 7: the first-user-prompt snippet must truncate long prompts on
// a char boundary so the list row stays compact and never panics on multibyte
// input. Controlled by varying only prompt length around the cap.
#[test]
fn list_sessions_truncates_long_first_user_prompt() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();

    let long_prompt = "x".repeat(SESSION_PROMPT_SNIPPET_CHARS + 50);
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "triage-long",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "triage-long-1",
            "prompt": long_prompt
        }),
    )
    .unwrap();
    index_once(&home).unwrap();

    let sessions = list_sessions(&home, Some(Tool::Claude), None, None, 10).unwrap();
    let snippet = sessions[0]
        .first_user_prompt
        .as_deref()
        .expect("prompt present");
    // SESSION_PROMPT_SNIPPET_CHARS chars plus the single ellipsis char.
    assert_eq!(snippet.chars().count(), SESSION_PROMPT_SNIPPET_CHARS + 1);
    assert!(snippet.ends_with('\u{2026}'));
}

fn valid_envelope_json() -> Value {
    json!({
        "schema_version": 1,
        "captured_at": "2026-06-17T12:00:00Z",
        "tool": "codex",
        "tool_version": null,
        "session_id": "session/one",
        "filename_session_id": "session_one",
        "turn_id": null,
        "message_id": null,
        "project_root": null,
        "cwd": "/tmp/nabu-fixture",
        "source": "hook",
        "source_event_type": "UserPromptSubmit",
        "canonical_type": "user.message",
        "source_event_id": null,
        "dedupe_key": "sha256:abc",
        "sequence": null,
        "raw_file": null,
        "raw_offset": null,
        "payload": {}
    })
}

#[test]
fn session_ended_fallback_excludes_assistant_message_and_transcript_path() {
    // A Claude Stop payload has none of the session.ended preferred keys, so
    // the document falls back to the nonvolatile string dump. That dump must
    // skip the turn's assistant message and the transcript path while keeping
    // the payload's other strings.
    let payload = json!({
        "hook_event_name": "Stop",
        "session_id": "session-stop",
        "cwd": "/workspace",
        "last_assistant_message": "full turn prose duplicated from assistant.message",
        "transcript_path": "/transcripts/session-stop.jsonl",
        "permission_mode": "acceptEdits"
    });
    let rendered = search_document_for_event(CanonicalType::SessionEnded, &payload).render();
    assert!(
        !rendered.contains("full turn prose"),
        "assistant message leaked into session.ended: {rendered}"
    );
    assert!(
        !rendered.contains("session-stop.jsonl"),
        "transcript path leaked into session.ended: {rendered}"
    );
    assert!(
        rendered.contains("acceptEdits"),
        "fallback must still capture the payload's other strings: {rendered}"
    );
}

#[test]
fn codex_exec_wrapper_intent_strips_scaffolding_and_keeps_command() {
    // codex emits the shell command as a JSON-encoded exec wrapper under
    // `arguments`; the searchable text must carry the command, not the envelope.
    let string_encoded = json!({
        "type": "function_call",
        "name": "shell",
        "arguments": "{\"command\":[\"bash\",\"-lc\",\"cargo test --workspace\"],\"workdir\":\"/repo\",\"yield_time_ms\":250,\"with_escalated_permissions\":true,\"justification\":\"run the suite codex justification marker\"}",
        "call_id": "call-1"
    });
    let rendered = search_document_for_event(CanonicalType::ToolCall, &string_encoded).render();
    for key in ["workdir", "yield_time_ms", "with_escalated_permissions"] {
        assert!(
            !rendered.contains(key),
            "scaffolding key {key} leaked: {rendered}"
        );
    }
    assert!(
        rendered.contains("cargo test --workspace"),
        "missing command: {rendered}"
    );
    assert!(
        rendered.contains("run the suite codex justification marker"),
        "missing justification: {rendered}"
    );

    // Same wrapper as an inline object (not a JSON-encoded string).
    let inline = json!({
        "type": "function_call",
        "name": "shell",
        "arguments": {
            "command": ["bash", "-lc", "cargo test --workspace"],
            "workdir": "/repo",
            "timeout_ms": 1000
        }
    });
    let rendered = search_document_for_event(CanonicalType::ToolCall, &inline).render();
    assert!(
        !rendered.contains("workdir"),
        "scaffolding leaked: {rendered}"
    );
    assert!(
        !rendered.contains("timeout_ms"),
        "scaffolding leaked: {rendered}"
    );
    assert!(
        rendered.contains("cargo test --workspace"),
        "missing command: {rendered}"
    );

    // Non-wrapper tool input keeps its existing plain-string rendering.
    let plain = json!({"tool_name": "shell", "input": "printf plain codex marker"});
    let rendered = search_document_for_event(CanonicalType::ToolCall, &plain).render();
    assert!(
        rendered.contains("printf plain codex marker"),
        "plain input lost: {rendered}"
    );
}

#[test]
fn codex_exec_wrapper_tool_call_is_searchable_by_command_without_scaffolding() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let source = temp.path().join("codex-sessions");
    init_home(&home).unwrap();
    fs::create_dir_all(&source).unwrap();

    let session_id = "019b0000-0000-7000-8000-000000000077";
    let arguments = serde_json::to_string(&json!({
        "command": ["bash", "-lc", "cargo build --release codexcmdmarker"],
        "workdir": "/tmp/native-codex",
        "yield_time_ms": 500
    }))
    .unwrap();
    let line = serde_json::to_string(&json!({
        "timestamp": "2026-06-18T00:00:01Z",
        "type": "response_item",
        "payload": {
            "type": "function_call",
            "name": "shell",
            "call_id": "codex-exec-call-1",
            "arguments": arguments
        }
    }))
    .unwrap();
    fs::write(
        source.join(format!("rollout-2026-06-18T00-00-00-{session_id}.jsonl")),
        format!(
            "{{\"timestamp\":\"2026-06-18T00:00:00Z\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\",\"cwd\":\"/tmp/native-codex\"}}}}\n{line}\n"
        ),
    )
    .unwrap();

    backfill_since(&home, Some(Tool::Codex), &source, None).unwrap();
    index_once(&home).unwrap();

    // A search for the real command returns the event.
    let hits = search_history(&home, "codexcmdmarker", 10).unwrap();
    assert_eq!(hits.len(), 1, "command not searchable: {hits:?}");
    let hit = &hits[0];
    assert_eq!(hit.session_id, session_id);
    // Invariant #13: raw provenance is intact.
    assert!(hit.raw_line > 0);
    assert!(!hit.raw_file.is_empty());
    // The snippet carries the command and excludes exec scaffolding.
    assert!(
        hit.snippet.contains("cargo build --release codexcmdmarker"),
        "snippet missing command: {:?}",
        hit.snippet
    );
    for key in ["workdir", "yield_time_ms"] {
        assert!(
            !hit.snippet.contains(key),
            "scaffolding key {key} leaked into snippet: {:?}",
            hit.snippet
        );
    }

    // A search for a scaffolding key does not surface this event.
    assert!(
        search_history(&home, "yield_time_ms", 10)
            .unwrap()
            .is_empty(),
        "scaffolding key became searchable"
    );
}

#[test]
fn single_flight_indexes_appended_delta() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "sf-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "sf-1",
            "prompt": "single flight delta marker"
        }),
    )
    .unwrap();

    match index_once_single_flight(
        &home,
        IndexOptions {
            embed: false,
            sync_memory: false,
        },
    )
    .unwrap()
    {
        SingleFlightOutcome::Ran(report) => assert!(report.indexed_events >= 1),
        SingleFlightOutcome::Skipped => panic!("expected a pass to run"),
    }
    assert!(latest_event(&home, Tool::Claude).unwrap().is_some());

    // A second pass with no new data indexes nothing but still ran (lock was free).
    let again = index_once_single_flight(
        &home,
        IndexOptions {
            embed: false,
            sync_memory: false,
        },
    )
    .unwrap();
    assert_eq!(
        again,
        SingleFlightOutcome::Ran(IndexReport { indexed_events: 0 })
    );
}

#[test]
fn single_flight_skips_when_lock_held_then_drains_after_release() {
    use fs2::FileExt;
    use std::fs::OpenOptions;

    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "sf-lock",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "sf-lock-1",
            "prompt": "held lock marker"
        }),
    )
    .unwrap();

    let lock_path = home.join("index").join(".index.lock");
    let holder = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .unwrap();
    holder.lock_exclusive().unwrap();

    // Another pass holds the lock: the attempt is a no-op, nothing indexed.
    assert_eq!(
        index_once_single_flight(
            &home,
            IndexOptions {
                embed: false,
                sync_memory: false
            }
        )
        .unwrap(),
        SingleFlightOutcome::Skipped
    );
    assert!(latest_event(&home, Tool::Claude).unwrap().is_none());

    // Once free, the next trigger drains the same delta — no coverage lost.
    FileExt::unlock(&holder).unwrap();
    assert!(matches!(
        index_once_single_flight(&home, IndexOptions { embed: false, sync_memory: false }).unwrap(),
        SingleFlightOutcome::Ran(report) if report.indexed_events >= 1
    ));
}

#[test]
fn doctor_freshness_flags_unindexed_capture_then_clears_after_index() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "fresh-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "fresh-1",
            "prompt": "freshness marker"
        }),
    )
    .unwrap();

    // Captured but not indexed: raw bytes exist, none consumed by a checkpoint.
    let report = doctor_with_options(&home, false);
    let before = report.index_freshness.get("claude").unwrap();
    assert!(before.stale, "unindexed capture must read as stale");
    assert!(before.raw_bytes > 0);
    assert_eq!(before.indexed_bytes, 0);
    assert_eq!(before.unindexed_bytes, before.raw_bytes);
    assert_eq!(before.pending_files, 1);

    index_once_with_options(
        &home,
        IndexOptions {
            embed: false,
            sync_memory: false,
        },
    )
    .unwrap();

    // Indexed now: the checkpoint has consumed the whole file, so lag clears.
    let report = doctor_with_options(&home, false);
    let after = report.index_freshness.get("claude").unwrap();
    assert!(!after.stale, "indexed capture must not read as stale");
    assert_eq!(after.unindexed_bytes, 0);
    assert_eq!(after.pending_files, 0);
    assert_eq!(after.indexed_bytes, after.raw_bytes);
}

#[test]
fn doctor_freshness_counts_partially_indexed_delta() {
    // Index a first event, then append a second without re-indexing. Freshness
    // must report exactly the un-checkpointed tail as unindexed — proving the
    // signal tracks byte offsets, not whole-file or clock state.
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "partial-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "partial-1",
            "prompt": "first event, will be indexed"
        }),
    )
    .unwrap();
    index_once_with_options(
        &home,
        IndexOptions {
            embed: false,
            sync_memory: false,
        },
    )
    .unwrap();
    let indexed_after_first = doctor_with_options(&home, false)
        .index_freshness
        .get("claude")
        .unwrap()
        .indexed_bytes;

    ingest_hook_event(
        &home,
        Tool::Claude,
        json!({
            "session_id": "partial-session",
            "hook_event_name": "UserPromptSubmit",
            "message_id": "partial-2",
            "prompt": "second event, left unindexed"
        }),
    )
    .unwrap();

    let freshness = doctor_with_options(&home, false)
        .index_freshness
        .get("claude")
        .unwrap()
        .clone();
    assert!(freshness.stale, "a pending tail must read as stale");
    assert_eq!(freshness.pending_files, 1);
    assert_eq!(freshness.indexed_bytes, indexed_after_first);
    assert_eq!(
        freshness.unindexed_bytes,
        freshness.raw_bytes - indexed_after_first
    );
}

// ---- Codex rollout reconcile ----

const ROLLOUT_THREAD_ID: &str = "01a0d482-236c-7731-9447-cfcaa7c28964";

fn rollout_path(dir: &Path, thread_id: &str) -> PathBuf {
    dir.join(format!("rollout-2026-09-24T19-41-33-{thread_id}.jsonl"))
}

/// Captured envelopes of one session; empty when nothing was captured.
fn session_envelopes(home: &Path, tool: Tool, session_id: &str) -> Vec<EventEnvelope> {
    let raw_file = canonical_raw_path(home, tool, session_id);
    if raw_file.exists() {
        raw_envelopes(&raw_file)
    } else {
        Vec::new()
    }
}

fn rollout_line(value: Value) -> String {
    format!("{}\n", serde_json::to_string(&value).unwrap())
}

fn rollout_session_meta(thread_id: &str, session_id: &str) -> String {
    rollout_line(json!({
        "timestamp": "2026-09-24T17:44:24.810Z",
        "type": "session_meta",
        "payload": {"id": thread_id, "session_id": session_id, "cwd": "/tmp/nabu-fixture", "source": "cli"}
    }))
}

fn rollout_assistant_message(text: &str) -> String {
    rollout_line(json!({
        "timestamp": "2026-09-24T17:45:00.000Z",
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": "assistant",
            "phase": "final_answer",
            "content": [{"type": "output_text", "text": text}]
        }
    }))
}

fn accepted_rollout(path: &Path, thread_id: &str) -> CodexRollout {
    CodexRollout::parse(path.to_path_buf(), thread_id).unwrap()
}

#[test]
fn codex_stop_hook_claims_its_session_rollout() {
    let path = format!("/Users/me/.codex/sessions/2026/09/24/rollout-2026-09-24T19-41-33-{ROLLOUT_THREAD_ID}.jsonl");
    let claims = codex_rollouts_for_hook(&json!({
        "hook_event_name": "Stop",
        "session_id": ROLLOUT_THREAD_ID,
        "transcript_path": path,
        "last_assistant_message": "done"
    }));
    match claims.as_slice() {
        [CodexRolloutClaim::Accepted(rollout)] => {
            assert_eq!(rollout.path(), Path::new(&path));
            assert_eq!(rollout.thread_id(), ROLLOUT_THREAD_ID);
        }
        other => panic!("expected one accepted claim, got {other:?}"),
    }
}

#[test]
fn codex_subagent_stop_hook_claims_the_subagent_rollout() {
    let agent_id = "01a0aa82-77d8-7b71-8102-3359a040fdbd";
    let agent_path = format!("/c/sessions/rollout-2026-09-16T15-57-52-{agent_id}.jsonl");
    let claims = codex_rollouts_for_hook(&json!({
        "hook_event_name": "SubagentStop",
        "session_id": ROLLOUT_THREAD_ID,
        "agent_id": agent_id,
        "agent_transcript_path": agent_path,
        "transcript_path": format!("/c/sessions/rollout-2026-08-31T10-27-15-{ROLLOUT_THREAD_ID}.jsonl")
    }));
    match claims.as_slice() {
        [CodexRolloutClaim::Accepted(rollout)] => assert_eq!(rollout.thread_id(), agent_id),
        other => panic!("expected one accepted claim, got {other:?}"),
    }
}

#[test]
fn codex_stop_hook_rejects_a_rollout_of_another_thread() {
    let other_thread = "01a0aa82-77d8-7b71-8102-3359a040fdbd";
    let claims = codex_rollouts_for_hook(&json!({
        "hook_event_name": "Stop",
        "session_id": ROLLOUT_THREAD_ID,
        "transcript_path": format!("/c/rollout-2026-09-24T19-41-33-{other_thread}.jsonl")
    }));
    match claims.as_slice() {
        [CodexRolloutClaim::Rejected(rejection)] => assert_eq!(
            rejection.reason,
            CodexRolloutRejectReason::ThreadMismatch {
                expected: ROLLOUT_THREAD_ID.to_string(),
                found: other_thread.to_string(),
            }
        ),
        other => panic!("expected one rejected claim, got {other:?}"),
    }
}

#[test]
fn codex_stop_hook_rejects_a_relative_rollout_path() {
    let claims = codex_rollouts_for_hook(&json!({
        "hook_event_name": "Stop",
        "session_id": ROLLOUT_THREAD_ID,
        "transcript_path": format!("rollout-2026-09-24T19-41-33-{ROLLOUT_THREAD_ID}.jsonl")
    }));
    match claims.as_slice() {
        [CodexRolloutClaim::Rejected(rejection)] => {
            assert_eq!(rejection.reason, CodexRolloutRejectReason::RelativePath)
        }
        other => panic!("expected one rejected claim, got {other:?}"),
    }
}

#[test]
fn codex_stop_hook_rejects_a_file_that_is_not_a_rollout() {
    let claims = codex_rollouts_for_hook(&json!({
        "hook_event_name": "Stop",
        "session_id": ROLLOUT_THREAD_ID,
        "transcript_path": "/etc/passwd"
    }));
    match claims.as_slice() {
        [CodexRolloutClaim::Rejected(rejection)] => {
            assert_eq!(
                rejection.reason,
                CodexRolloutRejectReason::NotARolloutFileName
            )
        }
        other => panic!("expected one rejected claim, got {other:?}"),
    }
}

#[test]
fn codex_hooks_other_than_stop_claim_no_rollout() {
    for payload in [
        json!({"hook_event_name": "PreToolUse", "session_id": ROLLOUT_THREAD_ID,
               "transcript_path": format!("/c/rollout-2026-09-24T19-41-33-{ROLLOUT_THREAD_ID}.jsonl")}),
        json!({"hook_event_name": "Stop", "session_id": ROLLOUT_THREAD_ID}),
    ] {
        assert!(codex_rollouts_for_hook(&payload).is_empty(), "{payload}");
    }
}

#[test]
fn codex_rollout_reconcile_imports_replies_once() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let path = rollout_path(temp.path(), ROLLOUT_THREAD_ID);
    fs::write(
        &path,
        format!(
            "{}{}",
            rollout_session_meta(ROLLOUT_THREAD_ID, ROLLOUT_THREAD_ID),
            rollout_assistant_message("rollout reconcile final answer marker")
        ),
    )
    .unwrap();
    let rollout = accepted_rollout(&path, ROLLOUT_THREAD_ID);

    let first = reconcile_codex_rollout(&home, &rollout).unwrap();
    assert_eq!(
        first,
        CodexRolloutReconcile::Imported {
            appended_events: 2,
            discontinuities: 0
        }
    );
    let second = reconcile_codex_rollout(&home, &rollout).unwrap();
    assert_eq!(
        second,
        CodexRolloutReconcile::Imported {
            appended_events: 0,
            discontinuities: 0
        }
    );

    index_once(&home).unwrap();
    let page = search_history_page(
        &home,
        "rollout reconcile final answer marker",
        SearchOptions::default(),
    )
    .unwrap();
    let hit = &page.results[0];
    assert_eq!(hit.tool, Tool::Codex);
    assert_eq!(hit.session_id, ROLLOUT_THREAD_ID);
    assert_eq!(hit.canonical_type, "assistant.message");
}

#[test]
fn codex_rollout_reconcile_leaves_a_half_written_line_for_the_next_pass() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let path = rollout_path(temp.path(), ROLLOUT_THREAD_ID);
    let complete = rollout_assistant_message("second reply after partial write");
    let (head, tail) = complete.split_at(complete.len() / 2);
    fs::write(
        &path,
        format!(
            "{}{}",
            rollout_session_meta(ROLLOUT_THREAD_ID, ROLLOUT_THREAD_ID),
            head
        ),
    )
    .unwrap();
    let rollout = accepted_rollout(&path, ROLLOUT_THREAD_ID);

    let first = reconcile_codex_rollout(&home, &rollout).unwrap();
    assert_eq!(
        first,
        CodexRolloutReconcile::Imported {
            appended_events: 1,
            discontinuities: 0
        }
    );
    let mut file = OpenOptions::new().append(true).open(&path).unwrap();
    std::io::Write::write_all(&mut file, tail.as_bytes()).unwrap();
    drop(file);

    let second = reconcile_codex_rollout(&home, &rollout).unwrap();
    assert_eq!(
        second,
        CodexRolloutReconcile::Imported {
            appended_events: 1,
            discontinuities: 0
        }
    );
    let types: Vec<CanonicalType> = session_envelopes(&home, Tool::Codex, ROLLOUT_THREAD_ID)
        .into_iter()
        .map(|envelope| envelope.canonical_type)
        .collect();
    assert_eq!(
        types,
        vec![
            CanonicalType::SessionStarted,
            CanonicalType::AssistantMessage
        ]
    );
}

#[test]
fn codex_rollout_reconcile_reports_a_missing_rollout() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let path = rollout_path(temp.path(), ROLLOUT_THREAD_ID);
    let rollout = accepted_rollout(&path, ROLLOUT_THREAD_ID);

    assert_eq!(
        reconcile_codex_rollout(&home, &rollout).unwrap(),
        CodexRolloutReconcile::SourceMissing
    );
    assert!(session_envelopes(&home, Tool::Codex, ROLLOUT_THREAD_ID).is_empty());
}

#[test]
fn codex_subagent_rollout_lines_stay_in_the_subagent_session() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let agent_id = "01a0aa82-77d8-7b71-8102-3359a040fdbd";
    let path = rollout_path(temp.path(), agent_id);
    fs::write(
        &path,
        format!(
            "{}{}",
            rollout_session_meta(agent_id, ROLLOUT_THREAD_ID),
            rollout_assistant_message("subagent reply")
        ),
    )
    .unwrap();

    reconcile_codex_rollout(&home, &accepted_rollout(&path, agent_id)).unwrap();

    assert_eq!(session_envelopes(&home, Tool::Codex, agent_id).len(), 2);
    assert!(session_envelopes(&home, Tool::Codex, ROLLOUT_THREAD_ID).is_empty());
}

#[test]
fn codex_completed_tool_items_are_tool_results_linked_to_the_hook_call() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let path = rollout_path(temp.path(), ROLLOUT_THREAD_ID);
    let turn_id = "01a0d484-be08-7011-b52e-6c71c28f02af";
    let command_item = |id: &str, command: &str| {
        rollout_line(json!({
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "thread_id": ROLLOUT_THREAD_ID,
                "turn_id": turn_id,
                "item": {"type": "CommandExecution", "id": id, "command": ["/bin/zsh", "-lc", command],
                         "aggregated_output": format!("{command} output"), "exit_code": 0}
            }
        }))
    };
    fs::write(
        &path,
        format!(
            "{}{}{}{}{}",
            command_item("exec-aaaa", "echo first"),
            command_item("exec-bbbb", "echo second"),
            rollout_line(json!({
                "type": "event_msg",
                "payload": {"type": "item_completed", "turn_id": turn_id,
                            "item": {"type": "AgentMessage", "id": "msg_1",
                                     "content": [{"type": "Text", "text": "twin of response_item"}]}}
            })),
            rollout_line(json!({
                "type": "event_msg",
                "payload": {"type": "token_count", "turn_id": turn_id, "info": null}
            })),
            rollout_line(json!({
                "type": "event_msg",
                "payload": {"type": "task_complete", "turn_id": turn_id}
            })),
        ),
    )
    .unwrap();

    reconcile_codex_rollout(&home, &accepted_rollout(&path, ROLLOUT_THREAD_ID)).unwrap();

    let envelopes = session_envelopes(&home, Tool::Codex, ROLLOUT_THREAD_ID);
    let summary: Vec<(CanonicalType, Option<String>)> = envelopes
        .iter()
        .map(|envelope| (envelope.canonical_type, envelope.source_event_id.clone()))
        .collect();
    assert_eq!(
        summary,
        vec![
            (
                CanonicalType::ToolResult,
                Some("item_completed:exec-aaaa".to_string())
            ),
            (
                CanonicalType::ToolResult,
                Some("item_completed:exec-bbbb".to_string())
            ),
            (
                CanonicalType::Unclassified,
                Some("item_completed:msg_1".to_string())
            ),
            (CanonicalType::Unclassified, None),
            (CanonicalType::Unclassified, None),
        ]
    );
    assert_eq!(
        tool_invocation_id_for_payload(CanonicalType::ToolResult, &envelopes[0].payload),
        Some("exec-aaaa".to_string())
    );
}

#[test]
fn codex_hook_tool_calls_of_one_turn_are_all_kept() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let turn_id = "01a0d484-be08-7011-b52e-6c71c28f02af";
    for (tool_use_id, command) in [("exec-1111", "ls"), ("exec-2222", "pwd")] {
        let report = ingest_hook_event(
            &home,
            Tool::Codex,
            json!({
                "hook_event_name": "PreToolUse",
                "session_id": ROLLOUT_THREAD_ID,
                "turn_id": turn_id,
                "tool_name": "Bash",
                "tool_use_id": tool_use_id,
                "tool_input": {"command": command}
            }),
        )
        .unwrap();
        assert!(report.appended, "{tool_use_id} must not dedupe");
    }
    assert_eq!(
        session_envelopes(&home, Tool::Codex, ROLLOUT_THREAD_ID).len(),
        2
    );
}

#[test]
fn unclassified_event_keeps_the_identity_it_had_as_error() {
    let payload = json!({"type": "event_msg", "payload": {"type": "token_count"}});
    let key = |canonical_type| {
        dedupe_key(DedupeParts {
            tool: Tool::Codex,
            session_id: ROLLOUT_THREAD_ID,
            canonical_type,
            source_event_id: None,
            sequence: Some(42),
            payload: &payload,
        })
        .unwrap()
    };
    assert_eq!(key(CanonicalType::Unclassified), key(CanonicalType::Error));
}

#[test]
fn unknown_native_records_are_unclassified_and_parse_failures_stay_errors() {
    assert_eq!(
        canonical_type_for_payload(
            Tool::Codex,
            "world_state",
            &json!({"type": "world_state", "payload": {}})
        ),
        CanonicalType::Unclassified
    );
    assert_eq!(
        canonical_type_for_payload(
            Tool::Codex,
            "response_item",
            &json!({"type": "response_item", "payload": {"type": "message", "role": "developer"}})
        ),
        CanonicalType::Unclassified
    );
    assert_eq!(
        canonical_type_for_payload(Tool::Claude, "SomeFutureHook", &json!({})),
        CanonicalType::Unclassified
    );
    assert_eq!(
        canonical_type_for_payload(Tool::Opencode, "session.error", &json!({})),
        CanonicalType::Error
    );
}

#[test]
fn codex_hook_tool_result_and_rollout_item_are_both_kept_and_merged_in_search() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Codex,
        json!({
            "hook_event_name": "PostToolUse",
            "session_id": ROLLOUT_THREAD_ID,
            "turn_id": "01a0d484-be08-7011-b52e-6c71c28f02af",
            "tool_name": "Bash",
            "tool_use_id": "exec-cccc",
            "tool_input": {"command": "echo twin merge marker"},
            "tool_response": "twin merge marker"
        }),
    )
    .unwrap();
    let path = rollout_path(temp.path(), ROLLOUT_THREAD_ID);
    fs::write(
        &path,
        rollout_line(json!({
            "type": "event_msg",
            "payload": {"type": "item_completed", "turn_id": "01a0d484-be08-7011-b52e-6c71c28f02af",
                        "item": {"type": "CommandExecution", "id": "exec-cccc",
                                 "command": ["/bin/zsh", "-lc", "echo twin merge marker"],
                                 "aggregated_output": "twin merge marker"}}
        })),
    )
    .unwrap();
    reconcile_codex_rollout(&home, &accepted_rollout(&path, ROLLOUT_THREAD_ID)).unwrap();

    assert_eq!(
        session_envelopes(&home, Tool::Codex, ROLLOUT_THREAD_ID).len(),
        2
    );
    index_once(&home).unwrap();
    let page = search_history_page(&home, "twin merge marker", SearchOptions::default()).unwrap();
    assert_eq!(page.results.len(), 1);
    assert_eq!(page.results[0].also_at.len(), 1);
}

/// Rounds of concurrent index passes; with a deferred transaction, most
/// rounds of four threads ended in an immediate `database is locked`.
const CONCURRENT_INDEX_ROUNDS: usize = 10;
const CONCURRENT_INDEX_THREADS: usize = 4;

#[test]
fn concurrent_ingest_and_index_passes_on_one_home_all_succeed() {
    for _ in 0..CONCURRENT_INDEX_ROUNDS {
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        init_home(&home).unwrap();
        let results: Vec<Result<IndexReport>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..CONCURRENT_INDEX_THREADS)
                .map(|thread| {
                    let home = home.clone();
                    scope.spawn(move || {
                        ingest_hook_event(
                            &home,
                            Tool::Claude,
                            json!({
                                "session_id": format!("concurrent-index-{thread}"),
                                "hook_event_name": "UserPromptSubmit",
                                "message_id": format!("concurrent-index-message-{thread}"),
                                "cwd": "/tmp/nabu-fixture",
                                "project_root": "/tmp/nabu-fixture",
                                "prompt": "concurrent index pass marker"
                            }),
                        )
                        .unwrap();
                        index_once(&home)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        for result in results {
            result.unwrap();
        }
        let conn = Connection::open(home.join("index").join("harness.db")).unwrap();
        let indexed: i64 = conn
            .query_row("SELECT COUNT(*) FROM events", [], |row| row.get(0))
            .unwrap();
        assert_eq!(indexed, CONCURRENT_INDEX_THREADS as i64);
    }
}

/// A call that must not wait finishes well inside this bound; the waits it
/// must avoid (the init lock wait and the SQLite busy timeout) are 30 s.
const NO_WAIT_BOUND: std::time::Duration = std::time::Duration::from_secs(2);

#[test]
fn single_flight_pass_skips_at_once_while_another_pass_holds_the_index_lock() {
    use fs2::FileExt;
    use std::fs::OpenOptions;

    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    let index_dir = home.join("index");
    let open_lock = |name: &str| {
        OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(index_dir.join(name))
            .unwrap()
    };
    let index_lock = open_lock(".index.lock");
    index_lock.lock_exclusive().unwrap();
    // A pass that reached init_home would now wait for the init lock: the
    // store is not current and another process holds that lock.
    let init_lock = open_lock(".init.lock");
    init_lock.lock_exclusive().unwrap();
    Connection::open(index_dir.join("harness.db"))
        .unwrap()
        .execute_batch("PRAGMA user_version = 1;")
        .unwrap();

    let started = std::time::Instant::now();
    let outcome = index_once_single_flight(
        &home,
        IndexOptions {
            embed: false,
            sync_memory: false,
        },
    )
    .unwrap();
    assert_eq!(outcome, SingleFlightOutcome::Skipped);
    assert!(started.elapsed() < NO_WAIT_BOUND);
}

fn claude_prompt_payload(session_id: &str, index: usize) -> Value {
    json!({
        "session_id": session_id,
        "hook_event_name": "UserPromptSubmit",
        "message_id": format!("{session_id}-{index}"),
        "prompt": format!("{session_id} marker {index}")
    })
}

fn bucket_file_count(sidecar: &DedupeSidecarFiles) -> usize {
    fs::read_dir(&sidecar.buckets_dir).unwrap().count()
}

/// Write the sidecar of `raw_path` in the version 2 layout: 256 buckets by the
/// first byte of the key hash, metadata `schema_version: 2`.
fn write_version_2_sidecar(home: &Path, raw_path: &Path) {
    let sidecar = DedupeSidecarFiles::for_raw_file(home, raw_path);
    let _ = fs::remove_dir_all(&sidecar.buckets_dir);
    fs::create_dir_all(&sidecar.buckets_dir).unwrap();
    let mut lengths = vec![0u64; 256];
    for envelope in raw_envelopes(raw_path) {
        let bucket = usize::from_str_radix(&envelope.dedupe_key[7..9], 16).unwrap();
        let line = format!(
            "{}\t{}\n",
            envelope.dedupe_key,
            envelope.raw_offset.unwrap()
        );
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(sidecar.bucket_path(bucket))
            .unwrap();
        std::io::Write::write_all(&mut file, line.as_bytes()).unwrap();
        lengths[bucket] += line.len() as u64;
    }
    let base = raw_path.file_stem().unwrap().to_string_lossy().into_owned();
    let meta = json!({
        "schema_version": 2,
        "raw_len": fs::metadata(raw_path).unwrap().len(),
        "key_count": raw_line_count(raw_path),
        "bucket_count": 256,
        "bucket_lengths": lengths,
    });
    fs::write(
        home.join("spool/dedupe").join(format!("{base}.meta.json")),
        serde_json::to_vec(&meta).unwrap(),
    )
    .unwrap();
}

#[test]
fn bucket_count_parse_accepts_only_powers_of_two_up_to_256() {
    use crate::ingest::BucketCount;
    for count in [1, 2, 64, 256] {
        assert_eq!(BucketCount::parse(count).map(BucketCount::get), Some(count));
    }
    for count in [0, 3, 255, 512] {
        assert_eq!(BucketCount::parse(count), None);
    }
}

#[test]
fn bucket_count_for_entry_bytes_targets_64_kib_per_bucket() {
    use crate::ingest::BucketCount;
    let kib = 1024;
    assert_eq!(BucketCount::for_entry_bytes(0).get(), 1);
    assert_eq!(BucketCount::for_entry_bytes(64 * kib).get(), 1);
    assert_eq!(BucketCount::for_entry_bytes(64 * kib + 1).get(), 2);
    assert_eq!(BucketCount::for_entry_bytes(3 * 64 * kib).get(), 4);
    assert_eq!(BucketCount::for_entry_bytes(u64::MAX).get(), 256);
}

#[test]
fn bucket_of_uses_the_top_bits_of_the_first_hash_byte() {
    use crate::ingest::BucketCount;
    let key = format!("sha256:c3{}", "0".repeat(62));
    let bucket = |count| BucketCount::parse(count).unwrap().bucket_of(&key);
    assert_eq!(bucket(1), Some(0));
    assert_eq!(bucket(2), Some(1));
    assert_eq!(bucket(16), Some(0xc));
    assert_eq!(bucket(256), Some(0xc3));
    assert_eq!(
        BucketCount::parse(256).unwrap().bucket_of("sha256:zz"),
        None
    );
}

#[test]
fn small_session_sidecar_uses_one_bucket_file() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    for index in 0..20 {
        ingest_hook_event(
            &home,
            Tool::Claude,
            claude_prompt_payload("small-sidecar", index),
        )
        .unwrap();
    }
    let raw_path = canonical_raw_path(&home, Tool::Claude, "small-sidecar");
    let sidecar = DedupeSidecarFiles::for_raw_file(&home, &raw_path);
    assert_eq!(bucket_file_count(&sidecar), 1);
    assert_eq!(dedupe_sidecar_entry_count(&sidecar), 20);
}

#[test]
fn sidecar_grows_its_bucket_count_and_keeps_deduplicating() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    // About 85 bytes per entry: 1,000 entries pass the 64 KiB of one bucket.
    for index in 0..1_000 {
        ingest_hook_event(
            &home,
            Tool::Claude,
            claude_prompt_payload("growing-sidecar", index),
        )
        .unwrap();
    }
    let raw_path = canonical_raw_path(&home, Tool::Claude, "growing-sidecar");
    let sidecar = DedupeSidecarFiles::for_raw_file(&home, &raw_path);
    assert_eq!(
        crate::ingest::dedupe_sidecar_bucket_count(&raw_path, &sidecar),
        Some(2)
    );
    assert_eq!(dedupe_sidecar_entry_count(&sidecar), 1_000);
    for index in [0, 499, 999] {
        let again = ingest_hook_event(
            &home,
            Tool::Claude,
            claude_prompt_payload("growing-sidecar", index),
        )
        .unwrap();
        assert!(!again.appended);
    }
    assert_eq!(raw_line_count(&raw_path), 1_000);
}

#[test]
fn version_2_sidecar_with_256_buckets_keeps_working_without_rebuild() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    for index in 0..30 {
        ingest_hook_event(
            &home,
            Tool::Claude,
            claude_prompt_payload("v2-sidecar", index),
        )
        .unwrap();
    }
    let raw_path = canonical_raw_path(&home, Tool::Claude, "v2-sidecar");
    write_version_2_sidecar(&home, &raw_path);
    let sidecar = DedupeSidecarFiles::for_raw_file(&home, &raw_path);
    let version_2_files = bucket_file_count(&sidecar);
    assert!(version_2_files > 1);

    let again =
        ingest_hook_event(&home, Tool::Claude, claude_prompt_payload("v2-sidecar", 7)).unwrap();
    assert!(!again.appended);
    let next =
        ingest_hook_event(&home, Tool::Claude, claude_prompt_payload("v2-sidecar", 30)).unwrap();
    assert!(next.appended);
    // Read and extended in its 256-bucket layout, not rebuilt into one bucket.
    assert_eq!(
        crate::ingest::dedupe_sidecar_bucket_count(&raw_path, &sidecar),
        Some(256)
    );
    assert_eq!(dedupe_sidecar_entry_count(&sidecar), 31);
}

#[test]
fn reclaim_compacts_sidecars_and_removes_orphans_and_version_1_files() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    for index in 0..30 {
        ingest_hook_event(
            &home,
            Tool::Claude,
            claude_prompt_payload("compact-me", index),
        )
        .unwrap();
    }
    let raw_path = canonical_raw_path(&home, Tool::Claude, "compact-me");
    write_version_2_sidecar(&home, &raw_path);
    let dedupe_dir = home.join("spool/dedupe");
    let base = raw_path.file_stem().unwrap().to_string_lossy().into_owned();
    fs::write(dedupe_dir.join(format!("{base}.keys")), b"old").unwrap();
    fs::write(dedupe_dir.join(format!("{base}.offsets")), b"old").unwrap();
    fs::create_dir_all(dedupe_dir.join("claude_gone-session.buckets")).unwrap();
    fs::write(dedupe_dir.join("claude_gone-session.meta.json"), b"{}").unwrap();

    let report = reclaim_index(&home).unwrap().dedupe;

    assert_eq!(report.sidecars_rewritten, 1);
    assert_eq!(report.orphan_sidecars_removed, 1);
    assert_eq!(report.legacy_files_removed, 2);
    assert!(report.spool_bytes_after < report.spool_bytes_before);
    let sidecar = DedupeSidecarFiles::for_raw_file(&home, &raw_path);
    assert_eq!(bucket_file_count(&sidecar), 1);
    assert!(!dedupe_dir.join(format!("{base}.keys")).exists());
    assert!(!dedupe_dir.join("claude_gone-session.meta.json").exists());
    assert!(!dedupe_dir.join("claude_gone-session.buckets").exists());
    let again =
        ingest_hook_event(&home, Tool::Claude, claude_prompt_payload("compact-me", 3)).unwrap();
    assert!(!again.appended);
}

const BATCH_SESSION: &str = "batch-twin-session";

fn claude_tool_call(tool_use_id: &str, output_marker: &str) -> Value {
    json!({
        "tool_use_id": tool_use_id,
        "tool_name": "Bash",
        "tool_input": { "command": format!("echo {output_marker}") },
        "tool_response": { "stdout": output_marker }
    })
}

fn claude_post_tool_use(tool_use_id: &str, output_marker: &str) -> Value {
    let mut payload = claude_tool_call(tool_use_id, output_marker);
    payload["session_id"] = json!(BATCH_SESSION);
    payload["hook_event_name"] = json!("PostToolUse");
    payload
}

fn claude_post_tool_batch(calls: Vec<Value>) -> Value {
    json!({
        "session_id": BATCH_SESSION,
        "hook_event_name": "PostToolBatch",
        "tool_calls": calls
    })
}

/// FTS rowids matching `term`, straight from the contentless index: a row
/// deleted with wrong values would still match.
fn fts_rowids(home: &Path, term: &str) -> Vec<i64> {
    let conn = Connection::open(home.join("index").join("harness.db")).unwrap();
    let mut statement = conn
        .prepare("SELECT rowid FROM events_fts WHERE events_fts MATCH ?1 ORDER BY rowid")
        .unwrap();
    let rowids = statement
        .query_map([term], |row| row.get::<_, i64>(0))
        .unwrap()
        .map(|row| row.unwrap())
        .collect();
    rowids
}

fn event_id_of(home: &Path, source_event_type: &str) -> i64 {
    Connection::open(home.join("index").join("harness.db"))
        .unwrap()
        .query_row(
            "SELECT id FROM events WHERE source_event_type = ?1",
            [source_event_type],
            |row| row.get(0),
        )
        .unwrap()
}

/// A home with a PostToolUse twin of call `toolu_a` and a batch of calls
/// `toolu_a` (covered) and `toolu_b` (no twin), indexed.
fn home_with_indexed_batch() -> (tempfile::TempDir, std::path::PathBuf) {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        claude_post_tool_use("toolu_a", "alphatwinmarker"),
    )
    .unwrap();
    ingest_hook_event(
        &home,
        Tool::Claude,
        claude_post_tool_batch(vec![
            claude_tool_call("toolu_a", "alphatwinmarker"),
            claude_tool_call("toolu_b", "bravobatchmarker"),
        ]),
    )
    .unwrap();
    index_once(&home).unwrap();
    (temp, home)
}

#[test]
fn batch_document_keeps_uncovered_calls_in_full_and_names_covered_ones() {
    let payload = claude_post_tool_batch(vec![
        claude_tool_call("toolu_a", "alphatwinmarker"),
        claude_tool_call("toolu_b", "bravobatchmarker"),
        json!({ "tool_name": "Read", "tool_response": { "stdout": "charlienoidmarker" } }),
    ]);
    let full_calls = std::collections::HashSet::from(["toolu_b".to_string()]);
    let document = crate::batch_search_document(&payload, &full_calls);
    assert!(!document.tool_output.contains("alphatwinmarker"));
    assert!(document.tool_output.contains("bravobatchmarker"));
    assert!(document.tool_output.contains("charlienoidmarker"));
    assert!(document.tool_intent.contains("Bash"));
    assert_eq!(
        crate::batch_search_document(&payload, &full_calls),
        document
    );
}

#[test]
fn indexed_batch_drops_output_its_twin_holds() {
    let (_temp, home) = home_with_indexed_batch();
    let twin = event_id_of(&home, "PostToolUse");
    let batch = event_id_of(&home, "PostToolBatch");
    assert_eq!(fts_rowids(&home, "alphatwinmarker"), vec![twin]);
    assert_eq!(fts_rowids(&home, "bravobatchmarker"), vec![batch]);
    let stored: Vec<String> = Connection::open(home.join("index").join("harness.db"))
        .unwrap()
        .prepare("SELECT tool_use_id FROM batch_render_calls WHERE event_id = ?1")
        .unwrap()
        .query_map([batch], |row| row.get(0))
        .unwrap()
        .map(|row| row.unwrap())
        .collect();
    assert_eq!(stored, vec!["toolu_b".to_string()]);
}

#[test]
fn purge_deletes_filtered_batch_rows_exactly() {
    let (_temp, home) = home_with_indexed_batch();
    purge_session(&home, Tool::Claude, BATCH_SESSION).unwrap();
    assert!(fts_rowids(&home, "alphatwinmarker").is_empty());
    assert!(fts_rowids(&home, "bravobatchmarker").is_empty());
}

#[test]
fn fts_rebuild_renders_batches_through_their_stored_decision() {
    let (_temp, home) = home_with_indexed_batch();
    let twin = event_id_of(&home, "PostToolUse");
    let batch = event_id_of(&home, "PostToolBatch");
    let db_path = home.join("index").join("harness.db");
    Connection::open(&db_path)
        .unwrap()
        .execute_batch("DROP TABLE events_fts;")
        .unwrap();
    drop(crate::open_index(&db_path).unwrap());
    assert_eq!(fts_rowids(&home, "alphatwinmarker"), vec![twin]);
    assert_eq!(fts_rowids(&home, "bravobatchmarker"), vec![batch]);
}

/// Turn the batch of [`home_with_indexed_batch`] into a row indexed before
/// stored decisions: FTS row and searchable_text from search_document_for_event,
/// no batch_renders row.
fn make_batch_legacy(home: &Path) {
    let db_path = home.join("index").join("harness.db");
    let conn = Connection::open(&db_path).unwrap();
    let (id, raw_file, raw_line, raw_offset): (i64, String, i64, Option<i64>) = conn
        .query_row(
            "SELECT id, raw_file, raw_line, raw_offset FROM events WHERE source_event_type = 'PostToolBatch'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    let payload = crate::payload_for_raw_pointer(&raw_file, raw_line, raw_offset).unwrap();
    let filtered = crate::batch_search_document(
        &payload,
        &std::collections::HashSet::from(["toolu_b".to_string()]),
    );
    let legacy = search_document_for_event(CanonicalType::ToolResult, &payload);
    let fts = |command: &str, document: &crate::SearchDocument| {
        conn.execute(
            &format!(
                "INSERT INTO events_fts(events_fts, rowid, user_text, assistant_text, tool_intent, tool_output, metadata_text, tool, session_id, canonical_type, raw_file, raw_line, raw_offset)
                 VALUES ({command}, ?1, ?2, ?3, ?4, ?5, ?6, 'claude', ?7, 'tool.result', ?8, ?9, ?10)"
            ),
            rusqlite::params![
                id,
                &document.user_text,
                &document.assistant_text,
                &document.tool_intent,
                &document.tool_output,
                &document.metadata_text,
                BATCH_SESSION,
                &raw_file,
                raw_line,
                raw_offset,
            ],
        )
        .unwrap();
    };
    fts("'delete'", &filtered);
    fts("NULL", &legacy);
    conn.execute(
        "UPDATE events SET searchable_text = ?2 WHERE id = ?1",
        rusqlite::params![id, legacy.render()],
    )
    .unwrap();
    conn.execute("DELETE FROM batch_renders WHERE event_id = ?1", [id])
        .unwrap();
}

#[test]
fn reclaim_renders_legacy_batch_events_again_and_purge_stays_exact() {
    let (_temp, home) = home_with_indexed_batch();
    make_batch_legacy(&home);
    let twin = event_id_of(&home, "PostToolUse");
    let batch = event_id_of(&home, "PostToolBatch");
    assert_eq!(fts_rowids(&home, "alphatwinmarker"), vec![twin, batch]);

    let report = reclaim_index(&home).unwrap().batch_rerender;

    assert_eq!(report.events_rerendered, 1);
    assert_eq!(report.calls_kept, 1);
    assert_eq!(report.calls_covered_by_twin, 1);
    assert_eq!(fts_rowids(&home, "alphatwinmarker"), vec![twin]);
    assert_eq!(fts_rowids(&home, "bravobatchmarker"), vec![batch]);
    assert_eq!(
        reclaim_index(&home)
            .unwrap()
            .batch_rerender
            .events_rerendered,
        0
    );
    purge_session(&home, Tool::Claude, BATCH_SESSION).unwrap();
    assert!(fts_rowids(&home, "alphatwinmarker").is_empty());
    assert!(fts_rowids(&home, "bravobatchmarker").is_empty());
}

const SEALED_SESSION: &str = "sealed-session";

fn sealed_session_prompt(index: usize) -> Value {
    json!({
        "session_id": SEALED_SESSION,
        "hook_event_name": "UserPromptSubmit",
        "message_id": format!("sealed-{index}"),
        "prompt": format!("sealedmarker{index} {}", "padding text ".repeat(40))
    })
}

/// A home with one Claude session of 2,500 prompts (about 1.5 MB raw,
/// more than one 1 MiB frame), indexed.
fn home_with_large_session() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    init_home(&home).unwrap();
    for index in 0..2_500 {
        ingest_hook_event(&home, Tool::Claude, sealed_session_prompt(index)).unwrap();
    }
    index_once(&home).unwrap();
    let raw_path = canonical_raw_path(&home, Tool::Claude, SEALED_SESSION);
    (temp, home, raw_path)
}

fn indexed_event_count(home: &Path) -> i64 {
    Connection::open(home.join("index").join("harness.db"))
        .unwrap()
        .query_row("SELECT COUNT(*) FROM events", [], |row| row.get(0))
        .unwrap()
}

#[test]
fn sealed_raw_stream_serves_every_reader_and_keeps_capturing() {
    let (_temp, home, raw_path) = home_with_large_session();
    let original = fs::read(&raw_path).unwrap();
    let events_before = indexed_event_count(&home);

    let report = crate::reclaim_index_with(&home, crate::RawSealing::Seal).unwrap();
    let crate::RawSealOutcome::Sealed(seal) = report.raw_seal else {
        panic!("reclaim --seal-raw must report sealing");
    };
    assert_eq!(seal.streams_sealed, 1);
    assert!(seal.raw_bytes_after < seal.raw_bytes_before);
    assert!(
        !raw_path.exists(),
        "the plain file is replaced by the sealed stream"
    );

    // Every reader sees the same bytes and events.
    let exported =
        crate::export_session_jsonl_with_options(&home, Tool::Claude, SEALED_SESSION, false)
            .unwrap();
    assert_eq!(exported.as_bytes(), original.as_slice());
    let hits = search_history(&home, "sealedmarker1234", 5).unwrap();
    assert!(hits[0].snippet.contains("sealedmarker1234"));
    let pointer_payload = crate::payload_for_raw_pointer(
        &raw_path.display().to_string(),
        1235,
        Some(raw_offset_for_line(&raw_path_bytes_file(&home, &original), 1234) as i64),
    )
    .unwrap();
    assert!(pointer_payload["prompt"]
        .as_str()
        .unwrap()
        .starts_with("sealedmarker1234 "));

    // The index pass re-reads the stream once (new identity) and adds nothing.
    index_once(&home).unwrap();
    assert_eq!(indexed_event_count(&home), events_before);

    // Capture continues: a repeat is deduplicated, a new event lands at the
    // logical end and is indexed.
    assert!(
        !ingest_hook_event(&home, Tool::Claude, sealed_session_prompt(7))
            .unwrap()
            .appended
    );
    let appended = ingest_hook_event(&home, Tool::Claude, sealed_session_prompt(2_500)).unwrap();
    assert!(appended.appended);
    assert_eq!(appended.raw_offset, original.len() as u64);
    index_once(&home).unwrap();
    assert_eq!(indexed_event_count(&home), events_before + 1);
    assert!(search_history(&home, "sealedmarker2500", 5).unwrap()[0]
        .snippet
        .contains("sealedmarker2500"));

    // Unseal writes the full stream back to the plain file.
    let unsealed = crate::unseal_raw(&home, crate::UnsealScope::AllStreams).unwrap();
    assert_eq!(unsealed.streams_unsealed, 1);
    let plain = fs::read(&raw_path).unwrap();
    assert!(plain.starts_with(&original));
    assert_eq!(raw_line_count(&raw_path), 2_501);
}

/// A plain copy of `bytes` to find line offsets with the existing helper.
fn raw_path_bytes_file(home: &Path, bytes: &[u8]) -> std::path::PathBuf {
    let path = home.join("offsets-copy.jsonl");
    fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn purge_works_on_a_sealed_raw_stream() {
    let (_temp, home, raw_path) = home_with_large_session();
    crate::reclaim_index_with(&home, crate::RawSealing::Seal).unwrap();
    assert!(!raw_path.exists());

    // --before with a date before every event keeps every line; the sealed
    // stream is written back to a plain file first.
    purge_before(&home, "2000-01-01T00:00:00Z").unwrap();
    assert_eq!(raw_line_count(&raw_path), 2_500);

    crate::reclaim_index_with(&home, crate::RawSealing::Seal).unwrap();
    purge_session(&home, Tool::Claude, SEALED_SESSION).unwrap();
    let left: Vec<String> = fs::read_dir(home.join("raw").join("claude"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| !name.ends_with(".lock"))
        .collect();
    assert!(left.is_empty(), "files left after purge: {left:?}");
}

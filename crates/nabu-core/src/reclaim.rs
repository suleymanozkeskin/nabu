//! `nabu reclaim`: return free space of derived data to the disk.
//!
//! The index and the dedupe sidecars are derived state. Reclaim compacts the
//! sidecars, removes index data the installed build does not read, then
//! rewrites the database file with `VACUUM`.

#[cfg(not(feature = "semantic"))]
use crate::table_exists;
use crate::{
    chmod, compact_dedupe_sidecar, init_home, list_dedupe_sidecar_bases, lock_raw_file, open_index,
    remove_dedupe_sidecar_base, Error, Result, SidecarCompaction, Tool,
};
use crate::{
    list_raw_streams, rerender_legacy_batch_events, seal_all_raw_streams, BatchRerenderReport,
    RawSealOutcome, RawSealing,
};
use fs2::FileExt;
use rusqlite::Connection;
use serde::Serialize;
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

/// `VACUUM` can need free space of twice the database: a temporary copy plus
/// the write-ahead log (SQLite documentation, "VACUUM").
const VACUUM_FREE_SPACE_FACTOR: u64 = 2;

/// Tables that stage embedding input. A build without `semantic` never reads
/// them; a build with `semantic` needs them to embed.
#[cfg(not(feature = "semantic"))]
const VECTOR_STAGING_TABLES: [&str; 2] = ["vector_units", "vector_unit_texts"];

/// What reclaim did to the vector staging tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorStagingOutcome {
    /// The tables existed and their rows were deleted.
    Removed { units: u64, texts: u64 },
    /// This build has the `semantic` feature, so the rows were left in place.
    KeptForSemanticBuild,
    /// The index has no vector staging tables.
    NoStagingTables,
}

/// Result of one reclaim run. Sizes are the byte length of `harness.db` after
/// its write-ahead log is checkpointed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReclaimReport {
    pub database_bytes_before: u64,
    pub database_bytes_after: u64,
    pub vector_staging: VectorStagingOutcome,
    pub dedupe: DedupeCompactionReport,
    pub batch_rerender: BatchRerenderReport,
    pub raw_seal: RawSealOutcome,
    pub vacuum: VacuumOutcome,
}

/// Whether reclaim rewrote the index: FTS `optimize`, then `VACUUM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum VacuumOutcome {
    /// FTS `optimize` and `VACUUM` ran.
    Vacuumed,
    /// The volume had less free space than `VACUUM` can need (twice the live
    /// database); neither FTS `optimize` nor `VACUUM` ran, every other step
    /// did.
    SkippedForSpace {
        required_bytes: u64,
        available_bytes: u64,
    },
}

/// What reclaim did to the dedupe sidecars in `spool/dedupe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DedupeCompactionReport {
    /// Sidecars whose bucket count already fit their size.
    pub sidecars_already_compact: u64,
    /// Sidecars rewritten at the bucket count that fits their size.
    pub sidecars_rewritten: u64,
    /// Sidecars that were missing or did not match their raw file, rebuilt
    /// from it.
    pub sidecars_rebuilt_from_raw: u64,
    /// Sidecars whose raw file is gone, deleted.
    pub orphan_sidecars_removed: u64,
    /// Version 1 `.keys`/`.offsets` files deleted.
    pub legacy_files_removed: u64,
    /// Disk space (allocated blocks) of `spool/dedupe` before and after.
    pub spool_bytes_before: u64,
    pub spool_bytes_after: u64,
}

/// Subdirectory levels under `spool/dedupe`: each sidecar has one
/// `<base>.buckets` directory of files.
const DEDUPE_DIR_DEPTH: u32 = 1;

/// Serializes the use of SQLite's process-wide `temp_store_directory` (set by
/// `point_temp_files_at`, used by `VACUUM`) across reclaims in one process.
static TEMP_STORE_DIRECTORY_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Page counts and page size read from the open database.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DatabaseExtent {
    page_count: u64,
    freelist_count: u64,
    page_size: u64,
}

/// Rewrite `harness.db` without its free pages and drop unused derived data.
///
/// Effects, in order:
/// - Takes `index/.index.lock` with a blocking exclusive lock and holds it
///   until return. It waits for a running index pass; hook-spawned passes skip
///   while it is held.
/// - Opens the index, which applies pending migrations.
/// - Renders every Claude batch event indexed before stored render decisions
///   again from its calls (see `batch_render`), in chunked transactions.
/// - Compacts every dedupe sidecar under its raw file's lock: rewrites it at
///   the bucket count that fits its size, rebuilds a stale one from raw,
///   deletes version 1 `.keys`/`.offsets` files and orphaned sidecars.
/// - Without the `semantic` feature, deletes all rows of `vector_units` and
///   `vector_unit_texts`.
/// - When the volume has free space of twice the live database size at that
///   point: runs the FTS `optimize` command, then `VACUUM`. Else runs neither
///   and reports [`VacuumOutcome::SkippedForSpace`]. Then a truncating
///   checkpoint.
///
/// Raw files change only with [`RawSealing::Seal`]: every stream's complete
/// frames are compressed under its raw file lock, first of all steps. Each
/// stream needs free space of its current file sizes, else reclaim fails with
/// `InsufficientDiskSpace` before that stream changes.
/// Blobs and captured events are not touched. After a failure past the space
/// check, the steps before it may be applied while `VACUUM` did not run; the
/// index and the raw streams stay valid. Safe to run again.
pub fn reclaim_index(home: &Path) -> Result<ReclaimReport> {
    reclaim_index_with(home, RawSealing::Keep)
}

/// [`reclaim_index`] with a choice whether to seal raw streams.
pub fn reclaim_index_with(home: &Path, sealing: RawSealing) -> Result<ReclaimReport> {
    init_home(home)?;
    let index_dir = home.join("index");
    let _lock = lock_index_exclusive(&index_dir.join(".index.lock"))?;

    let db_path = index_dir.join("harness.db");
    let mut conn = open_index(&db_path)?;
    checkpoint_truncate(&conn, &db_path)?;
    let database_bytes_before = file_len(&db_path)?;

    // Sealing first: it frees the most space, and each stream checks the
    // space its own new generation needs. The VACUUM rule below then sees
    // the space sealing returned.
    let raw_seal = match sealing {
        RawSealing::Keep => RawSealOutcome::NotRequested,
        RawSealing::Seal => RawSealOutcome::Sealed(seal_all_raw_streams(home)?),
    };
    let dedupe = compact_dedupe_sidecars(home)?;
    let batch_rerender = rerender_legacy_batch_events(&mut conn, &db_path)?;
    // temp_store_directory is one SQLite setting for the whole process: hold
    // the guard from setting it until VACUUM has used it, so a second reclaim
    // in the same process cannot change it in between.
    let _temp_directory = TEMP_STORE_DIRECTORY_GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    point_temp_files_at(&conn, &db_path, &index_dir)?;

    let vector_staging = clear_vector_staging(&conn, &db_path)?;
    // The space rule is checked last, against the live size after every step
    // above shrank it. Without the space, neither rewrite runs and the skip is
    // reported: the freed pages stay in the file for later writes, and a
    // later reclaim can run both.
    let extent = read_extent(&conn, &db_path)?;
    let available_bytes = fs2::available_space(&index_dir).map_err(|source| Error::Io {
        path: index_dir.clone(),
        source,
    })?;
    let vacuum = rewrite_index(
        &conn,
        &db_path,
        vacuum_decision(extent.live_bytes(), available_bytes),
    )?;
    checkpoint_truncate(&conn, &db_path)?;

    Ok(ReclaimReport {
        database_bytes_before,
        database_bytes_after: file_len(&db_path)?,
        vector_staging,
        dedupe,
        batch_rerender,
        raw_seal,
        vacuum,
    })
}

/// Compact the dedupe sidecar of every raw file under that raw file's lock,
/// then delete the sidecars whose raw file is gone. Sidecars are listed before
/// raw files: a sidecar exists only after its raw file, so a session that
/// starts during the run is never taken for an orphan.
fn compact_dedupe_sidecars(home: &Path) -> Result<DedupeCompactionReport> {
    let dedupe_dir = home.join("spool").join("dedupe");
    let spool_bytes_before = allocated_bytes(&dedupe_dir, DEDUPE_DIR_DEPTH)?;
    let sidecar_bases = list_dedupe_sidecar_bases(home)?;
    let raw_files = list_raw_files(home)?;
    let (mut already_compact, mut rewritten, mut rebuilt, mut legacy) = (0, 0, 0, 0);
    for raw_file in &raw_files {
        let _raw_lock = lock_raw_file(raw_file)?;
        let (outcome, legacy_removed) = compact_dedupe_sidecar(home, raw_file)?;
        legacy += legacy_removed;
        match outcome {
            SidecarCompaction::AlreadyCompact => already_compact += 1,
            SidecarCompaction::Rewritten => rewritten += 1,
            SidecarCompaction::RebuiltFromRaw => rebuilt += 1,
        }
    }
    let raw_bases: HashSet<String> = raw_files
        .iter()
        .filter_map(|raw_file| raw_file.file_stem())
        .map(|stem| stem.to_string_lossy().into_owned())
        .collect();
    let mut orphans = 0;
    for base in sidecar_bases.difference(&raw_bases) {
        if remove_dedupe_sidecar_base(home, base)? > 0 {
            orphans += 1;
        }
    }
    Ok(DedupeCompactionReport {
        sidecars_already_compact: already_compact,
        sidecars_rewritten: rewritten,
        sidecars_rebuilt_from_raw: rebuilt,
        orphan_sidecars_removed: orphans,
        legacy_files_removed: legacy,
        spool_bytes_before,
        spool_bytes_after: allocated_bytes(&dedupe_dir, DEDUPE_DIR_DEPTH)?,
    })
}

/// Every raw stream of the home (plain or sealed), sorted.
fn list_raw_files(home: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut raw_files = Vec::new();
    for tool in Tool::all() {
        raw_files.extend(list_raw_streams(&home.join("raw").join(tool.as_str()))?);
    }
    Ok(raw_files)
}

/// Disk space (allocated blocks, not apparent size) of the files in `dir` and
/// its subdirectories down to `depth` levels. A missing directory uses none.
/// Symlinks are counted as links, not followed.
pub(crate) fn allocated_bytes(dir: &Path, depth: u32) -> Result<u64> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(source) => {
            return Err(Error::Io {
                path: dir.to_path_buf(),
                source,
            })
        }
    };
    let mut total = 0;
    for entry in entries {
        let entry = entry.map_err(|source| Error::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let metadata = fs::symlink_metadata(entry.path()).map_err(|source| Error::Io {
            path: entry.path(),
            source,
        })?;
        total += metadata.blocks() * 512;
        if metadata.is_dir() && depth > 0 {
            total += allocated_bytes(&entry.path(), depth - 1)?;
        }
    }
    Ok(total)
}

impl DatabaseExtent {
    /// Bytes held by pages in use; free pages are excluded.
    fn live_bytes(self) -> u64 {
        self.page_count
            .saturating_sub(self.freelist_count)
            .saturating_mul(self.page_size)
    }
}

/// Free bytes `VACUUM` needs for a database whose pages in use total `live_bytes`.
fn required_free_bytes(live_bytes: u64) -> u64 {
    live_bytes.saturating_mul(VACUUM_FREE_SPACE_FACTOR)
}

/// Pure space rule of `VACUUM`: run it when `available_bytes` is at least
/// [`required_free_bytes`] of `live_bytes`, else skip it with both numbers.
fn vacuum_decision(live_bytes: u64, available_bytes: u64) -> VacuumOutcome {
    let required_bytes = required_free_bytes(live_bytes);
    match available_bytes >= required_bytes {
        true => VacuumOutcome::Vacuumed,
        false => VacuumOutcome::SkippedForSpace {
            required_bytes,
            available_bytes,
        },
    }
}

/// Carry out `decision`. With [`VacuumOutcome::Vacuumed`]: FTS `optimize`
/// (merges every FTS segment into one, which rewrites the whole FTS index
/// through the write-ahead log once any index pass added a segment), then
/// `VACUUM`. With [`VacuumOutcome::SkippedForSpace`]: runs neither and changes
/// nothing. `optimize` rides on the space rule of `VACUUM`: it needs WAL space
/// of the FTS index size, and the space of segments that `purge` marked
/// deleted returns to the disk only through both. Returns `decision`.
fn rewrite_index(
    conn: &Connection,
    db_path: &Path,
    decision: VacuumOutcome,
) -> Result<VacuumOutcome> {
    match decision {
        VacuumOutcome::Vacuumed => {
            sql(
                conn,
                db_path,
                "INSERT INTO events_fts(events_fts) VALUES('optimize')",
            )?;
            sql(conn, db_path, "VACUUM")?;
            Ok(VacuumOutcome::Vacuumed)
        }
        skipped @ VacuumOutcome::SkippedForSpace { .. } => Ok(skipped),
    }
}

/// Open the lock file with the options of `index_once_single_flight` and wait
/// for an exclusive lock. The lock is released when the returned file drops.
fn lock_index_exclusive(lock_path: &Path) -> Result<File> {
    let io_error = |source| Error::Io {
        path: lock_path.to_path_buf(),
        source,
    };
    let lock_file = OpenOptions::new()
        .create(true)
        // Lock sentinel: content is never written, so do not truncate.
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .map_err(io_error)?;
    chmod(lock_path, 0o600)?;
    lock_file.lock_exclusive().map_err(io_error)?;
    Ok(lock_file)
}

fn file_len(path: &Path) -> Result<u64> {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn sqlite_error(path: &Path) -> impl Fn(rusqlite::Error) -> Error + '_ {
    |source| Error::Sqlite {
        path: path.to_path_buf(),
        source,
    }
}

/// Run one statement that returns no rows. Does not retry.
fn sql(conn: &Connection, db_path: &Path, statement: &str) -> Result<()> {
    conn.execute_batch(statement).map_err(sqlite_error(db_path))
}

/// Move the write-ahead log into the main file and cut it to zero bytes.
fn checkpoint_truncate(conn: &Connection, db_path: &Path) -> Result<()> {
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))
        .map_err(sqlite_error(db_path))
}

fn read_extent(conn: &Connection, db_path: &Path) -> Result<DatabaseExtent> {
    let read = |pragma: &str| -> Result<u64> {
        let value = conn
            .query_row(&format!("PRAGMA {pragma}"), [], |row| row.get::<_, i64>(0))
            .map_err(sqlite_error(db_path))?;
        u64::try_from(value).map_err(|_| {
            Error::Validation(format!(
                "PRAGMA {pragma} of {} returned {value}",
                db_path.display()
            ))
        })
    };
    Ok(DatabaseExtent {
        page_count: read("page_count")?,
        freelist_count: read("freelist_count")?,
        page_size: read("page_size")?,
    })
}

/// Set `PRAGMA temp_store_directory` to `index_dir` and read it back, so the
/// `VACUUM` copy and the database share one volume. Fails with
/// [`Error::Validation`] when SQLite does not report the directory back.
fn point_temp_files_at(conn: &Connection, db_path: &Path, index_dir: &Path) -> Result<()> {
    let directory = index_dir.to_str().ok_or_else(|| {
        Error::Validation(format!(
            "index directory is not valid UTF-8: {}",
            index_dir.display()
        ))
    })?;
    let quoted = directory.replace('\'', "''");
    sql(
        conn,
        db_path,
        &format!("PRAGMA temp_store_directory = '{quoted}'"),
    )?;
    let reported: String = conn
        .query_row("PRAGMA temp_store_directory", [], |row| row.get(0))
        .map_err(sqlite_error(db_path))?;
    match reported == directory {
        true => Ok(()),
        false => Err(Error::Validation(format!(
            "SQLite temp_store_directory is {reported:?}, expected {directory:?}"
        ))),
    }
}

/// Delete every row of the vector staging tables. Build without `semantic`.
#[cfg(not(feature = "semantic"))]
fn clear_vector_staging(conn: &Connection, db_path: &Path) -> Result<VectorStagingOutcome> {
    let mut deleted = [0u64; 2];
    let mut found_any = false;
    for (slot, table) in deleted.iter_mut().zip(VECTOR_STAGING_TABLES) {
        if table_exists(conn, db_path, table)? {
            found_any = true;
            let rows = conn
                .execute(&format!("DELETE FROM {table}"), [])
                .map_err(sqlite_error(db_path))?;
            *slot = rows as u64;
        }
    }
    Ok(match found_any {
        true => VectorStagingOutcome::Removed {
            units: deleted[0],
            texts: deleted[1],
        },
        false => VectorStagingOutcome::NoStagingTables,
    })
}

/// Keep the vector staging rows. Build with `semantic`.
#[cfg(feature = "semantic")]
fn clear_vector_staging(_conn: &Connection, _db_path: &Path) -> Result<VectorStagingOutcome> {
    Ok(VectorStagingOutcome::KeptForSemanticBuild)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn home_with_index() -> (tempfile::TempDir, std::path::PathBuf) {
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        init_home(&home).unwrap();
        let db_path = home.join("index").join("harness.db");
        drop(open_index(&db_path).unwrap());
        (temp, home)
    }

    /// Fill the two staging tables with rows that fit the schema a semantic
    /// build creates. A build without `semantic` has no such tables, so they
    /// are created here with the same columns. Foreign keys are off for the
    /// insert because no `events` row backs the staged units.
    fn stage_vector_rows(home: &Path, units: u64, texts: u64) {
        let conn = open_index(&home.join("index").join("harness.db")).unwrap();
        conn.execute_batch(
            "PRAGMA foreign_keys = OFF;
             CREATE TABLE IF NOT EXISTS vector_units (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               event_id INTEGER NOT NULL,
               tool TEXT NOT NULL,
               session_id TEXT NOT NULL,
               unit_kind TEXT NOT NULL,
               unit_index INTEGER NOT NULL DEFAULT 0,
               text_hash TEXT NOT NULL,
               raw_file TEXT NOT NULL,
               raw_line INTEGER,
               raw_offset INTEGER,
               created_at TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS vector_unit_texts (
               text_hash TEXT PRIMARY KEY, text TEXT NOT NULL, created_at TEXT NOT NULL
             );",
        )
        .unwrap();
        // Long values so that deleting the rows frees whole pages.
        let padding = "x".repeat(2000);
        for index in 0..units {
            conn.execute(
                "INSERT INTO vector_units
                   (event_id, tool, session_id, unit_kind, text_hash, raw_file, created_at)
                 VALUES (?1, 'codex', 'session-1', 'user_text', ?2, ?3, 't')",
                rusqlite::params![index as i64 + 1, format!("h{index}"), padding],
            )
            .unwrap();
        }
        for index in 0..texts {
            conn.execute(
                "INSERT INTO vector_unit_texts (text_hash, text, created_at) VALUES (?1, ?2, 't')",
                rusqlite::params![format!("h{index}"), padding],
            )
            .unwrap();
        }
    }

    fn count(home: &Path, table: &str) -> i64 {
        let conn = open_index(&home.join("index").join("harness.db")).unwrap();
        conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
            row.get(0)
        })
        .unwrap()
    }

    #[test]
    fn sqlite_accepts_temp_store_directory() {
        let (_temp, home) = home_with_index();
        let db_path = home.join("index").join("harness.db");
        let conn = open_index(&db_path).unwrap();
        let _temp_directory = TEMP_STORE_DIRECTORY_GUARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        point_temp_files_at(&conn, &db_path, &home.join("index")).unwrap();
    }

    #[cfg(not(feature = "semantic"))]
    #[test]
    fn reclaim_removes_vector_staging_rows_and_shrinks_the_file() {
        let (_temp, home) = home_with_index();
        stage_vector_rows(&home, 300, 200);
        let report = reclaim_index(&home).unwrap();
        assert_eq!(
            report.vector_staging,
            VectorStagingOutcome::Removed {
                units: 300,
                texts: 200,
            }
        );
        assert_eq!(count(&home, "vector_units"), 0);
        assert_eq!(count(&home, "vector_unit_texts"), 0);
        assert!(report.database_bytes_after < report.database_bytes_before);
    }

    #[cfg(feature = "semantic")]
    #[test]
    fn reclaim_keeps_vector_staging_rows_in_a_semantic_build() {
        let (_temp, home) = home_with_index();
        stage_vector_rows(&home, 3, 2);
        let report = reclaim_index(&home).unwrap();
        assert_eq!(
            report.vector_staging,
            VectorStagingOutcome::KeptForSemanticBuild
        );
        assert_eq!(count(&home, "vector_units"), 3);
        assert_eq!(count(&home, "vector_unit_texts"), 2);
    }

    #[cfg(not(feature = "semantic"))]
    #[test]
    fn reclaim_reports_no_staging_tables_when_they_are_absent() {
        let (_temp, home) = home_with_index();
        let report = reclaim_index(&home).unwrap();
        assert_eq!(report.vector_staging, VectorStagingOutcome::NoStagingTables);
        assert!(report.database_bytes_after <= report.database_bytes_before);
    }

    #[test]
    fn required_free_bytes_is_twice_the_live_bytes() {
        assert_eq!(required_free_bytes(1000), 2000);
        assert_eq!(required_free_bytes(u64::MAX), u64::MAX);
    }

    #[test]
    fn live_bytes_excludes_free_pages() {
        let extent = DatabaseExtent {
            page_count: 100,
            freelist_count: 40,
            page_size: 4096,
        };
        assert_eq!(extent.live_bytes(), 60 * 4096);
    }

    #[test]
    fn vacuum_is_skipped_below_the_requirement_with_both_numbers() {
        assert_eq!(
            vacuum_decision(1000, 1999),
            VacuumOutcome::SkippedForSpace {
                required_bytes: 2000,
                available_bytes: 1999,
            }
        );
    }

    #[test]
    fn vacuum_runs_when_free_space_equals_the_requirement() {
        assert_eq!(vacuum_decision(1000, 2000), VacuumOutcome::Vacuumed);
    }

    /// A home whose FTS index has one segment per index pass: two passes.
    fn home_with_two_fts_segments() -> (tempfile::TempDir, std::path::PathBuf) {
        let (temp, home) = home_with_index();
        for pass in 0..2 {
            crate::ingest_hook_event(
                &home,
                Tool::Claude,
                serde_json::json!({
                    "session_id": "segments",
                    "hook_event_name": "UserPromptSubmit",
                    "message_id": format!("segments-{pass}"),
                    "prompt": format!("segment marker pass {pass}")
                }),
            )
            .unwrap();
            crate::index_once(&home).unwrap();
        }
        assert!(fts_segment_count(&home) >= 2);
        (temp, home)
    }

    fn fts_segment_count(home: &Path) -> i64 {
        let conn = open_index(&home.join("index").join("harness.db")).unwrap();
        conn.query_row(
            "SELECT count(DISTINCT segid) FROM events_fts_idx",
            [],
            |row| row.get(0),
        )
        .unwrap()
    }

    #[test]
    fn rewrite_skipped_for_space_leaves_the_fts_segments() {
        let (_temp, home) = home_with_two_fts_segments();
        let segments = fts_segment_count(&home);
        let db_path = home.join("index").join("harness.db");
        let conn = open_index(&db_path).unwrap();
        let skipped = VacuumOutcome::SkippedForSpace {
            required_bytes: 2,
            available_bytes: 1,
        };

        assert_eq!(rewrite_index(&conn, &db_path, skipped).unwrap(), skipped);
        assert_eq!(fts_segment_count(&home), segments);
    }

    #[test]
    fn reclaim_with_space_merges_the_fts_index_into_one_segment() {
        let (_temp, home) = home_with_two_fts_segments();

        let report = reclaim_index(&home).unwrap();

        assert_eq!(report.vacuum, VacuumOutcome::Vacuumed);
        assert_eq!(fts_segment_count(&home), 1);
    }
}

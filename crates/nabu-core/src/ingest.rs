//! Ingest pipeline: home initialization; hook, file, and server event
//! ingestion; append-with-lock; the dedupe sidecar; and payload spilling.

use crate::{
    append_prepared_events, canonical_raw_path, canonical_type_for_payload, chmod,
    create_config_if_missing, create_dir_0700, dedupe_key, expand_pi_hook_payload,
    harness_home_for_raw_file, hook_event_name, i64_pointer, initialize_database,
    lock_path_for_raw_file, message_id_for_payload, opencode_hook_session_id,
    opencode_server_events_from_payload, parse_ingest_file_source, required_string,
    sanitize_session_id, string_pointer, AppendReport, DedupeParts, Error, EventEnvelope,
    FileIngestReport, InitReport, Result, Source, Tool, MAX_INLINE_ENVELOPE_BYTES, SCHEMA_VERSION,
};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

pub fn init_home(home: &Path) -> Result<InitReport> {
    let dirs = [
        home.to_path_buf(),
        home.join("raw"),
        home.join("raw").join("codex"),
        home.join("raw").join("claude"),
        home.join("raw").join("opencode"),
        home.join("raw").join("pi"),
        home.join("spool"),
        home.join("spool").join("dedupe"),
        home.join("index"),
        home.join("models"),
        home.join("checkpoints"),
        home.join("blobs"),
        home.join("blobs").join("sha256"),
        home.join("logs"),
        home.join("backups"),
    ];

    for dir in dirs {
        create_dir_0700(&dir)?;
    }

    let config_path = home.join("config.toml");
    create_config_if_missing(&config_path)?;

    let db_path = home.join("index").join("harness.db");
    initialize_database(&db_path)?;

    Ok(InitReport {
        home: home.to_path_buf(),
        db_path,
    })
}

pub fn ingest_hook_event(home: &Path, tool: Tool, payload: Value) -> Result<AppendReport> {
    let reports = ingest_hook_events(home, tool, payload)?;
    reports.into_iter().last().ok_or_else(|| {
        Error::Validation("ingest produced no events (unknown hook payload)".to_string())
    })
}

/// Ingest one live hook payload, appending one or more envelopes. Pi
/// `message_end` expands into several events (assistant.message plus one
/// tool.call per toolCall block, bashExecution into a call/result pair), so
/// the pi path returns a report per appended envelope; other tools keep the
/// single-envelope behavior. Unknown pi hook names append nothing and return
/// an empty vec (fail-open ingest).
pub fn ingest_hook_events(home: &Path, tool: Tool, payload: Value) -> Result<Vec<AppendReport>> {
    if tool == Tool::Pi {
        let envelopes = expand_pi_hook_payload(&payload)?;
        if envelopes.is_empty() {
            return Ok(Vec::new());
        }
        return append_prepared_events(home, envelopes);
    }

    let source_event_type = hook_event_name(&payload)?.to_string();
    // OpenCode plugin events do not carry a top-level `session_id`; resolve from
    // the tool's own event shapes. Claude/Codex hooks emit `session_id` directly.
    let session_id = match tool {
        Tool::Opencode => opencode_hook_session_id(&payload, &source_event_type)?,
        _ => required_string(&payload, "session_id")?.to_string(),
    };
    let filename_session_id = sanitize_session_id(&session_id);
    let canonical_type = canonical_type_for_payload(tool, &source_event_type, &payload);
    let sequence = sequence_for_payload(tool, &source_event_type, &payload, None);
    let source_event_id = source_event_id_for_payload(tool, &source_event_type, &payload, sequence);
    let raw_file = canonical_raw_path(home, tool, &session_id);

    if let Some(parent) = raw_file.parent() {
        create_dir_0700(parent)?;
    }

    let lock_path = lock_path_for_raw_file(&raw_file);
    let lock_file = OpenOptions::new()
        .create(true)
        // Lock sentinel: content is never written, so do not truncate.
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|source| Error::Io {
            path: lock_path.clone(),
            source,
        })?;
    chmod(&lock_path, 0o600)?;
    lock_file.lock_exclusive().map_err(|source| Error::Io {
        path: lock_path.clone(),
        source,
    })?;

    let append_result = append_envelope_locked(
        home,
        &raw_file,
        EventEnvelope {
            schema_version: SCHEMA_VERSION,
            captured_at: OffsetDateTime::now_utc().format(&Rfc3339)?,
            tool,
            tool_version: payload
                .get("tool_version")
                .and_then(Value::as_str)
                .map(str::to_string),
            session_id,
            filename_session_id,
            turn_id: payload
                .get("turn_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            message_id: payload
                .get("message_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            project_root: payload
                .get("project_root")
                .and_then(Value::as_str)
                .map(str::to_string),
            cwd: payload
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::to_string),
            source: Source::Hook,
            source_event_type,
            canonical_type,
            source_event_id,
            dedupe_key: String::new(),
            sequence,
            raw_file: None,
            raw_offset: None,
            payload,
            payload_ref: None,
        },
    );

    let unlock_result = FileExt::unlock(&lock_file).map_err(|source| Error::Io {
        path: lock_path,
        source,
    });

    match (append_result, unlock_result) {
        (Ok(report), Ok(())) => Ok(vec![report]),
        (Err(error), _) => Err(error),
        (Ok(_), Err(error)) => Err(error),
    }
}

pub fn ingest_file(
    home: &Path,
    tool: Tool,
    source: Source,
    path: &Path,
) -> Result<FileIngestReport> {
    let parsed = parse_ingest_file_source(tool, source, path)?;
    let mut events = parsed.events;
    for event in &mut events {
        event.source = source;
    }
    let appended_events = append_prepared_events(home, events)?
        .into_iter()
        .filter(|report| report.appended)
        .count();
    Ok(FileIngestReport { appended_events })
}

pub fn ingest_opencode_server_messages(
    home: &Path,
    session_id: &str,
    payload: Value,
) -> Result<FileIngestReport> {
    let events = opencode_server_events_from_payload(session_id, payload)?;
    let appended_events = append_prepared_events(home, events)?
        .into_iter()
        .filter(|report| report.appended)
        .count();
    Ok(FileIngestReport { appended_events })
}

pub(crate) fn append_envelope_locked(
    home: &Path,
    raw_file: &Path,
    envelope: EventEnvelope,
) -> Result<AppendReport> {
    let mut reports = append_envelopes_locked(home, raw_file, vec![envelope])?;
    reports
        .pop()
        .ok_or_else(|| Error::Validation("append produced no report".to_string()))
}

pub(crate) fn append_envelopes_locked(
    home: &Path,
    raw_file: &Path,
    events: Vec<EventEnvelope>,
) -> Result<Vec<AppendReport>> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .read(true)
        .open(raw_file)
        .map_err(|source| Error::Io {
            path: raw_file.to_path_buf(),
            source,
        })?;
    chmod(raw_file, 0o600)?;

    let mut keyed_events = Vec::with_capacity(events.len());
    let mut lookup_keys = HashSet::with_capacity(events.len());
    for mut envelope in events {
        envelope.dedupe_key = dedupe_key(DedupeParts {
            tool: envelope.tool,
            session_id: &envelope.session_id,
            canonical_type: envelope.canonical_type,
            source_event_id: envelope.source_event_id.as_deref(),
            sequence: envelope.sequence,
            payload: &envelope.payload,
        })?;
        lookup_keys.insert(envelope.dedupe_key.clone());
        keyed_events.push(envelope);
    }

    let mut dedupe_state = append_dedupe_state(home, raw_file, &lookup_keys)?;
    let mut raw_offset = file
        .metadata()
        .map_err(|source| Error::Io {
            path: raw_file.to_path_buf(),
            source,
        })?
        .len();
    let mut reports = Vec::with_capacity(keyed_events.len());

    for mut envelope in keyed_events {
        if let Some(existing) = dedupe_state.existing(&envelope.dedupe_key) {
            reports.push(AppendReport {
                raw_file: raw_file.to_path_buf(),
                raw_offset: existing.raw_offset,
                session_id: envelope.session_id,
                dedupe_key: envelope.dedupe_key,
                appended: false,
            });
            continue;
        }

        let event_raw_offset = raw_offset;
        envelope.raw_file = Some(raw_file.display().to_string());
        envelope.raw_offset = Some(event_raw_offset as i64);
        spill_payload_if_needed(home, &mut envelope)?;
        envelope.validate()?;

        let line = serde_json::to_vec(&envelope)?;
        file.write_all(&line).map_err(|source| Error::Io {
            path: raw_file.to_path_buf(),
            source,
        })?;
        file.write_all(b"\n").map_err(|source| Error::Io {
            path: raw_file.to_path_buf(),
            source,
        })?;

        let line_len = line.len() as u64 + 1;
        dedupe_state.record_appended(
            envelope.dedupe_key.clone(),
            ExistingRawEvent {
                raw_offset: event_raw_offset,
            },
            line_len,
        );
        raw_offset += line_len;

        reports.push(AppendReport {
            raw_file: raw_file.to_path_buf(),
            raw_offset: event_raw_offset,
            session_id: envelope.session_id,
            dedupe_key: envelope.dedupe_key,
            appended: true,
        });
    }

    dedupe_state.flush();

    Ok(reports)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExistingRawEvent {
    raw_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawDedupeSnapshot {
    pub(crate) events: HashMap<String, ExistingRawEvent>,
    ordered: Vec<(String, u64)>,
    raw_len: u64,
}

impl RawDedupeSnapshot {
    fn empty(raw_len: u64) -> Self {
        Self {
            events: HashMap::new(),
            ordered: Vec::new(),
            raw_len,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AppendDedupeState {
    events: HashMap<String, ExistingRawEvent>,
    pending: Vec<(String, u64)>,
    raw_len: u64,
    key_count: usize,
    layout: BucketLayout,
    sidecar: Option<DedupeSidecarFiles>,
}

impl AppendDedupeState {
    fn from_sidecar(
        events: HashMap<String, ExistingRawEvent>,
        meta: SidecarMeta,
        sidecar: DedupeSidecarFiles,
    ) -> Self {
        Self {
            events,
            pending: Vec::new(),
            raw_len: meta.raw_len,
            key_count: meta.key_count,
            layout: meta.layout,
            sidecar: Some(sidecar),
        }
    }

    fn from_snapshot(
        snapshot: RawDedupeSnapshot,
        sidecar: Option<DedupeSidecarFiles>,
        layout: BucketLayout,
        lookup_keys: &HashSet<String>,
    ) -> Self {
        let key_count = snapshot.ordered.len();
        let events = snapshot
            .events
            .into_iter()
            .filter(|(dedupe_key, _)| lookup_keys.contains(dedupe_key))
            .collect();
        Self {
            events,
            pending: Vec::new(),
            raw_len: snapshot.raw_len,
            key_count,
            layout,
            sidecar,
        }
    }

    fn existing(&self, dedupe_key: &str) -> Option<&ExistingRawEvent> {
        self.events.get(dedupe_key)
    }

    fn record_appended(
        &mut self,
        dedupe_key: String,
        existing: ExistingRawEvent,
        raw_line_len: u64,
    ) {
        self.pending.push((dedupe_key.clone(), existing.raw_offset));
        self.events.entry(dedupe_key).or_insert(existing);
        self.raw_len = self.raw_len.saturating_add(raw_line_len);
        self.key_count = self.key_count.saturating_add(1);
    }

    /// Append the pending entries to the sidecar, give it more buckets when
    /// its entries outgrew the count ([`BucketCount::for_entry_bytes`]), then
    /// write the metadata last. On an error the sidecar is dropped for the
    /// rest of this append; the next append finds the metadata stale and
    /// rebuilds the sidecar from raw.
    fn flush(&mut self) {
        let Some(sidecar) = self.sidecar.as_ref() else {
            return;
        };
        if self.pending.is_empty() {
            return;
        }
        let updated = append_dedupe_sidecar(sidecar, &self.layout, &self.pending)
            .and_then(|layout| grow_dedupe_sidecar(sidecar, layout))
            .and_then(|layout| {
                write_dedupe_sidecar_meta(sidecar, self.raw_len, self.key_count, &layout)?;
                Ok(layout)
            });
        match updated {
            Ok(layout) => {
                self.layout = layout;
                self.pending.clear();
            }
            Err(error) => {
                eprintln!(
                    "nabu: dedupe sidecar update failed at {}: {}; future appends will rebuild or fall back to raw",
                    sidecar.meta.display(),
                    error
                );
                self.sidecar = None;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DedupeSidecarFiles {
    pub(crate) buckets_dir: PathBuf,
    meta: PathBuf,
    legacy_keys: PathBuf,
    legacy_offsets: PathBuf,
}

impl DedupeSidecarFiles {
    pub(crate) fn for_raw_file(home: &Path, raw_file: &Path) -> Self {
        let base = raw_file
            .file_stem()
            .and_then(|value| value.to_str())
            .filter(|value| !value.is_empty())
            .unwrap_or("raw");
        let dir = dedupe_sidecar_dir(home);
        Self {
            buckets_dir: dir.join(format!("{base}{BUCKETS_DIR_SUFFIX}")),
            meta: dir.join(format!("{base}{META_FILE_SUFFIX}")),
            legacy_keys: dir.join(format!("{base}{LEGACY_KEYS_SUFFIX}")),
            legacy_offsets: dir.join(format!("{base}{LEGACY_OFFSETS_SUFFIX}")),
        }
    }

    pub(crate) fn bucket_path(&self, bucket: usize) -> PathBuf {
        self.buckets_dir.join(format!("{bucket:02x}.dedupe"))
    }

    fn file_paths(&self) -> [&Path; 3] {
        [&self.meta, &self.legacy_keys, &self.legacy_offsets]
    }
}

/// Directory of every dedupe sidecar of a home.
fn dedupe_sidecar_dir(home: &Path) -> PathBuf {
    home.join("spool").join("dedupe")
}

/// Name suffixes of the entries a sidecar of raw file `<base>.jsonl` has in
/// [`dedupe_sidecar_dir`]. The `.keys` and `.offsets` files are the version 1
/// sidecar; this version only deletes them.
const BUCKETS_DIR_SUFFIX: &str = ".buckets";
const META_FILE_SUFFIX: &str = ".meta.json";
const LEGACY_KEYS_SUFFIX: &str = ".keys";
const LEGACY_OFFSETS_SUFFIX: &str = ".offsets";
const SIDECAR_ENTRY_SUFFIXES: [&str; 4] = [
    BUCKETS_DIR_SUFFIX,
    META_FILE_SUFFIX,
    LEGACY_KEYS_SUFFIX,
    LEGACY_OFFSETS_SUFFIX,
];

/// Sidecar metadata as stored on disk. Only [`parse_sidecar_meta`] turns it
/// into a [`SidecarMeta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DedupeSidecarMetaFile {
    schema_version: u32,
    raw_len: u64,
    key_count: usize,
    bucket_count: usize,
    bucket_lengths: Vec<u64>,
}

/// Metadata version this build writes: the bucket count varies per sidecar.
const DEDUPE_SIDECAR_SCHEMA_VERSION: u32 = 3;
/// Version 2 always had [`DEDUPE_MAX_BUCKET_COUNT`] buckets with the same key
/// to bucket mapping, so it reads as version 3 with that count.
const DEDUPE_SIDECAR_FIXED_LAYOUT_VERSION: u32 = 2;
/// Most buckets a sidecar has: one per value of the first byte of the key hash.
const DEDUPE_MAX_BUCKET_COUNT: usize = 256;
/// Entry bytes per bucket file that the bucket count aims for. An append reads
/// the bucket files of its own keys, so this bounds that read until a sidecar
/// reaches [`DEDUPE_MAX_BUCKET_COUNT`]. A small session gets one bucket file
/// instead of up to 256, each of which takes at least one 4 KB disk block.
const DEDUPE_TARGET_BUCKET_BYTES: u64 = 64 * 1024;

/// Number of bucket files of a sidecar: a power of two from 1 to
/// [`DEDUPE_MAX_BUCKET_COUNT`]. Only [`BucketCount::parse`] and
/// [`BucketCount::for_entry_bytes`] build it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BucketCount(usize);

impl BucketCount {
    /// `count` when it is a power of two from 1 to [`DEDUPE_MAX_BUCKET_COUNT`].
    pub(crate) fn parse(count: usize) -> Option<Self> {
        match count.is_power_of_two() && count <= DEDUPE_MAX_BUCKET_COUNT {
            true => Some(Self(count)),
            false => None,
        }
    }

    /// Smallest count whose buckets hold [`DEDUPE_TARGET_BUCKET_BYTES`] or
    /// less on average, at most [`DEDUPE_MAX_BUCKET_COUNT`].
    pub(crate) fn for_entry_bytes(entry_bytes: u64) -> Self {
        let wanted = entry_bytes.div_ceil(DEDUPE_TARGET_BUCKET_BYTES).max(1);
        let capped = wanted.min(DEDUPE_MAX_BUCKET_COUNT as u64) as usize;
        Self(capped.next_power_of_two())
    }

    pub(crate) fn get(self) -> usize {
        self.0
    }

    /// Bucket of a key: the top log2(count) bits of the first byte of its hash.
    /// None for a key that is not `sha256:` plus 64 hex digits.
    pub(crate) fn bucket_of(self, dedupe_key: &str) -> Option<usize> {
        if !valid_dedupe_key(dedupe_key) {
            return None;
        }
        let first_byte =
            usize::from_str_radix(&dedupe_key["sha256:".len().."sha256:".len() + 2], 16).ok()?;
        Some(first_byte >> (8 - self.0.trailing_zeros()))
    }
}

/// Bucket count and the byte length of each bucket file;
/// `lengths.len() == count.get()`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BucketLayout {
    count: BucketCount,
    lengths: Vec<u64>,
}

impl BucketLayout {
    fn empty(count: BucketCount) -> Self {
        Self {
            count,
            lengths: vec![0; count.get()],
        }
    }

    fn total_bytes(&self) -> u64 {
        self.lengths.iter().sum()
    }
}

/// Metadata of a sidecar that matches its raw file; only
/// [`read_dedupe_sidecar_meta`] builds it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SidecarMeta {
    raw_len: u64,
    key_count: usize,
    layout: BucketLayout,
}

fn append_dedupe_state(
    home: &Path,
    raw_file: &Path,
    lookup_keys: &HashSet<String>,
) -> Result<AppendDedupeState> {
    let sidecar = DedupeSidecarFiles::for_raw_file(home, raw_file);
    match load_append_dedupe_sidecar(raw_file, &sidecar, lookup_keys) {
        Ok(Some(state)) => Ok(state),
        Ok(None) => rebuild_dedupe_state(raw_file, sidecar, lookup_keys),
        Err(error) => {
            eprintln!(
                "nabu: dedupe sidecar read failed at {}: {}; falling back to raw-derived check",
                sidecar.meta.display(),
                error
            );
            Ok(AppendDedupeState::from_snapshot(
                read_raw_dedupe_snapshot(raw_file)?,
                None,
                BucketLayout::empty(BucketCount::for_entry_bytes(0)),
                lookup_keys,
            ))
        }
    }
}

fn rebuild_dedupe_state(
    raw_file: &Path,
    sidecar: DedupeSidecarFiles,
    lookup_keys: &HashSet<String>,
) -> Result<AppendDedupeState> {
    let snapshot = read_raw_dedupe_snapshot(raw_file)?;
    match write_dedupe_sidecar(&sidecar, &snapshot.ordered, snapshot.raw_len) {
        Ok(layout) => Ok(AppendDedupeState::from_snapshot(
            snapshot,
            Some(sidecar),
            layout,
            lookup_keys,
        )),
        Err(error) => {
            eprintln!(
                "nabu: dedupe sidecar rebuild failed at {}: {}; falling back to raw-derived check",
                sidecar.meta.display(),
                error
            );
            Ok(AppendDedupeState::from_snapshot(
                snapshot,
                None,
                BucketLayout::empty(BucketCount::for_entry_bytes(0)),
                lookup_keys,
            ))
        }
    }
}

fn load_append_dedupe_sidecar(
    raw_file: &Path,
    sidecar: &DedupeSidecarFiles,
    lookup_keys: &HashSet<String>,
) -> Result<Option<AppendDedupeState>> {
    let Some(meta) = read_dedupe_sidecar_meta(raw_file, sidecar)? else {
        return Ok(None);
    };
    let mut events = HashMap::new();
    let mut buckets = BTreeMap::<usize, HashSet<String>>::new();
    for dedupe_key in lookup_keys {
        let Some(bucket) = meta.layout.count.bucket_of(dedupe_key) else {
            return Ok(None);
        };
        buckets
            .entry(bucket)
            .or_default()
            .insert(dedupe_key.clone());
    }

    for (bucket, needed) in buckets {
        let Some(entries) = read_bucket_entries(sidecar, &meta.layout, bucket)? else {
            return Ok(None);
        };
        insert_first_offsets(entries, Some(&needed), &mut events);
    }

    Ok(Some(AppendDedupeState::from_sidecar(
        events,
        meta,
        sidecar.clone(),
    )))
}

pub(crate) fn load_full_dedupe_sidecar_events(
    raw_file: &Path,
    sidecar: &DedupeSidecarFiles,
) -> Result<Option<HashMap<String, ExistingRawEvent>>> {
    let Some(meta) = read_dedupe_sidecar_meta(raw_file, sidecar)? else {
        return Ok(None);
    };
    let Some(entries) = read_sidecar_entries(sidecar, &meta.layout)? else {
        return Ok(None);
    };
    let mut events = HashMap::new();
    insert_first_offsets(entries, None, &mut events);
    if events.len() > meta.key_count {
        return Ok(None);
    }
    Ok(Some(events))
}

/// Add each entry's offset to `events` unless its key is already there (the
/// first entry of a key is its first raw line). With `needed`, only those keys.
fn insert_first_offsets(
    entries: Vec<(String, u64)>,
    needed: Option<&HashSet<String>>,
    events: &mut HashMap<String, ExistingRawEvent>,
) {
    for (dedupe_key, raw_offset) in entries {
        if needed
            .map(|keys| keys.contains(&dedupe_key))
            .unwrap_or(true)
        {
            events
                .entry(dedupe_key)
                .or_insert(ExistingRawEvent { raw_offset });
        }
    }
}

/// The sidecar metadata when it parses and matches the length of `raw_file`.
/// None when it is missing, unreadable as JSON, or stale.
fn read_dedupe_sidecar_meta(
    raw_file: &Path,
    sidecar: &DedupeSidecarFiles,
) -> Result<Option<SidecarMeta>> {
    let raw_len = match fs::metadata(raw_file) {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
        Err(source) => {
            return Err(Error::Io {
                path: raw_file.to_path_buf(),
                source,
            })
        }
    };
    let meta_bytes = match fs::read(&sidecar.meta) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(Error::Io {
                path: sidecar.meta.clone(),
                source,
            })
        }
    };
    let Ok(meta_file) = serde_json::from_slice::<DedupeSidecarMetaFile>(&meta_bytes) else {
        return Ok(None);
    };
    Ok(parse_sidecar_meta(meta_file, raw_len))
}

/// Validate stored metadata against the raw file length. Version 3 needs a
/// [`BucketCount`]; version 2 needs exactly [`DEDUPE_MAX_BUCKET_COUNT`].
fn parse_sidecar_meta(meta_file: DedupeSidecarMetaFile, raw_len: u64) -> Option<SidecarMeta> {
    let count = match meta_file.schema_version {
        DEDUPE_SIDECAR_SCHEMA_VERSION => BucketCount::parse(meta_file.bucket_count)?,
        DEDUPE_SIDECAR_FIXED_LAYOUT_VERSION
            if meta_file.bucket_count == DEDUPE_MAX_BUCKET_COUNT =>
        {
            BucketCount::parse(meta_file.bucket_count)?
        }
        _ => return None,
    };
    if meta_file.raw_len != raw_len || meta_file.bucket_lengths.len() != count.get() {
        return None;
    }
    Some(SidecarMeta {
        raw_len,
        key_count: meta_file.key_count,
        layout: BucketLayout {
            count,
            lengths: meta_file.bucket_lengths,
        },
    })
}

/// Every entry of a sidecar, bucket by bucket in file order, so the entries of
/// one key keep their order. None when a bucket file does not match `layout`.
fn read_sidecar_entries(
    sidecar: &DedupeSidecarFiles,
    layout: &BucketLayout,
) -> Result<Option<Vec<(String, u64)>>> {
    let mut entries = Vec::new();
    for bucket in 0..layout.count.get() {
        let Some(bucket_entries) = read_bucket_entries(sidecar, layout, bucket)? else {
            return Ok(None);
        };
        entries.extend(bucket_entries);
    }
    Ok(Some(entries))
}

/// The entries of one bucket file. None when its length differs from the
/// layout, a line does not parse, or a key belongs to another bucket.
fn read_bucket_entries(
    sidecar: &DedupeSidecarFiles,
    layout: &BucketLayout,
    bucket: usize,
) -> Result<Option<Vec<(String, u64)>>> {
    let expected_len = layout.lengths[bucket];
    let path = sidecar.bucket_path(bucket);
    match fs::metadata(&path) {
        Ok(metadata) if metadata.len() == expected_len => {}
        Ok(_) => return Ok(None),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && expected_len == 0 => {
            return Ok(Some(Vec::new()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(Error::Io { path, source }),
    }
    let file = File::open(&path).map_err(|source| Error::Io {
        path: path.clone(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut entries = Vec::new();
    loop {
        line.clear();
        let bytes = reader.read_line(&mut line).map_err(|source| Error::Io {
            path: path.clone(),
            source,
        })?;
        if bytes == 0 {
            break;
        }
        let Some((dedupe_key, raw_offset)) = parse_dedupe_bucket_entry(line.trim_end()) else {
            return Ok(None);
        };
        if layout.count.bucket_of(dedupe_key) != Some(bucket) {
            return Ok(None);
        }
        entries.push((dedupe_key.to_string(), raw_offset));
    }
    Ok(Some(entries))
}

fn parse_dedupe_bucket_entry(line: &str) -> Option<(&str, u64)> {
    let (dedupe_key, raw_offset) = line.split_once('\t')?;
    if !valid_dedupe_key(dedupe_key) {
        return None;
    }
    Some((dedupe_key, raw_offset.parse::<u64>().ok()?))
}

fn valid_dedupe_key(value: &str) -> bool {
    value.len() == "sha256:".len() + 64
        && value.starts_with("sha256:")
        && value["sha256:".len()..]
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
}

pub(crate) fn read_raw_dedupe_snapshot(raw_file: &Path) -> Result<RawDedupeSnapshot> {
    if !raw_file.exists() {
        return Ok(RawDedupeSnapshot::empty(0));
    }

    let file = File::open(raw_file).map_err(|source| Error::Io {
        path: raw_file.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut raw_offset = 0u64;
    let mut events = HashMap::new();
    let mut ordered = Vec::new();

    loop {
        line.clear();
        let bytes = reader.read_line(&mut line).map_err(|source| Error::Io {
            path: raw_file.to_path_buf(),
            source,
        })?;
        if bytes == 0 {
            break;
        }
        let parsed: EventEnvelope = serde_json::from_str(line.trim_end())?;
        if !parsed.dedupe_key.is_empty() {
            let event_raw_offset = parsed.raw_offset.unwrap_or(raw_offset as i64).max(0) as u64;
            ordered.push((parsed.dedupe_key.clone(), event_raw_offset));
            events.entry(parsed.dedupe_key).or_insert(ExistingRawEvent {
                raw_offset: event_raw_offset,
            });
        }
        raw_offset += bytes as u64;
    }

    Ok(RawDedupeSnapshot {
        events,
        ordered,
        raw_len: raw_offset,
    })
}

/// Replace the sidecar with `entries` (one per raw line, in raw order) at the
/// bucket count that fits their size, writing the metadata last. Returns the
/// layout of the new bucket files.
fn write_dedupe_sidecar(
    sidecar: &DedupeSidecarFiles,
    entries: &[(String, u64)],
    raw_len: u64,
) -> Result<BucketLayout> {
    let count = BucketCount::for_entry_bytes(entry_bytes(entries));
    let layout = write_dedupe_buckets(sidecar, entries, count)?;
    write_dedupe_sidecar_meta(sidecar, raw_len, entries.len(), &layout)?;
    Ok(layout)
}

/// Bytes the bucket lines of `entries` take.
fn entry_bytes(entries: &[(String, u64)]) -> u64 {
    entries
        .iter()
        .map(|(dedupe_key, raw_offset)| dedupe_bucket_entry(dedupe_key, *raw_offset).len() as u64)
        .sum()
}

/// Delete the bucket directory and write `entries` into `count` new bucket
/// files. Does not write the metadata: until the caller does, the old
/// metadata no longer matches and readers rebuild from raw.
fn write_dedupe_buckets(
    sidecar: &DedupeSidecarFiles,
    entries: &[(String, u64)],
    count: BucketCount,
) -> Result<BucketLayout> {
    let Some(parent) = sidecar.meta.parent() else {
        return Err(Error::Validation(
            "dedupe sidecar has no parent".to_string(),
        ));
    };
    create_dir_0700(parent)?;
    match fs::remove_dir_all(&sidecar.buckets_dir) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(Error::Io {
                path: sidecar.buckets_dir.clone(),
                source,
            })
        }
    }
    create_dir_0700(&sidecar.buckets_dir)?;
    append_bucket_entries(sidecar, BucketLayout::empty(count), entries)
}

/// Append `pending` to the bucket files of `layout`; returns the new layout.
fn append_dedupe_sidecar(
    sidecar: &DedupeSidecarFiles,
    layout: &BucketLayout,
    pending: &[(String, u64)],
) -> Result<BucketLayout> {
    let Some(parent) = sidecar.meta.parent() else {
        return Err(Error::Validation(
            "dedupe sidecar has no parent".to_string(),
        ));
    };
    create_dir_0700(parent)?;
    create_dir_0700(&sidecar.buckets_dir)?;
    append_bucket_entries(sidecar, layout.clone(), pending)
}

/// Append each entry to the bucket file of its key under `layout.count`.
/// Returns `layout` with the new bucket lengths.
fn append_bucket_entries(
    sidecar: &DedupeSidecarFiles,
    mut layout: BucketLayout,
    entries: &[(String, u64)],
) -> Result<BucketLayout> {
    let mut entries_by_bucket = BTreeMap::<usize, Vec<&(String, u64)>>::new();
    for entry in entries {
        let Some(bucket) = layout.count.bucket_of(&entry.0) else {
            return Err(Error::Validation(format!(
                "invalid dedupe key: {}",
                entry.0
            )));
        };
        entries_by_bucket.entry(bucket).or_default().push(entry);
    }
    for (bucket, bucket_entries) in entries_by_bucket {
        let path = sidecar.bucket_path(bucket);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|source| Error::Io {
                path: path.clone(),
                source,
            })?;
        for (dedupe_key, raw_offset) in bucket_entries {
            let line = dedupe_bucket_entry(dedupe_key, *raw_offset);
            file.write_all(line.as_bytes())
                .map_err(|source| Error::Io {
                    path: path.clone(),
                    source,
                })?;
            layout.lengths[bucket] = layout.lengths[bucket].saturating_add(line.len() as u64);
        }
        chmod(&path, 0o600)?;
    }
    Ok(layout)
}

/// Re-bucket a sidecar whose entries outgrew its bucket count. Reads the
/// entries from the sidecar's own bucket files, not from raw. Returns the
/// layout the bucket files have afterwards; the caller writes the metadata.
fn grow_dedupe_sidecar(sidecar: &DedupeSidecarFiles, layout: BucketLayout) -> Result<BucketLayout> {
    let wanted = BucketCount::for_entry_bytes(layout.total_bytes());
    if wanted <= layout.count {
        return Ok(layout);
    }
    let Some(entries) = read_sidecar_entries(sidecar, &layout)? else {
        return Err(Error::Validation(format!(
            "dedupe sidecar {} does not match its bucket lengths",
            sidecar.buckets_dir.display()
        )));
    };
    write_dedupe_buckets(sidecar, &entries, wanted)
}

fn write_dedupe_sidecar_meta(
    sidecar: &DedupeSidecarFiles,
    raw_len: u64,
    key_count: usize,
    layout: &BucketLayout,
) -> Result<()> {
    let meta = DedupeSidecarMetaFile {
        schema_version: DEDUPE_SIDECAR_SCHEMA_VERSION,
        raw_len,
        key_count,
        bucket_count: layout.count.get(),
        bucket_lengths: layout.lengths.clone(),
    };
    let bytes = serde_json::to_vec_pretty(&meta)?;
    fs::write(&sidecar.meta, bytes).map_err(|source| Error::Io {
        path: sidecar.meta.clone(),
        source,
    })?;
    chmod(&sidecar.meta, 0o600)
}

fn dedupe_bucket_entry(dedupe_key: &str, raw_offset: u64) -> String {
    format!("{dedupe_key}\t{raw_offset}\n")
}

/// Bucket of `dedupe_key` in the sidecar of `raw_file`, from its metadata.
#[cfg(test)]
pub(crate) fn dedupe_bucket_for_key(
    raw_file: &Path,
    sidecar: &DedupeSidecarFiles,
    dedupe_key: &str,
) -> Option<usize> {
    read_dedupe_sidecar_meta(raw_file, sidecar)
        .ok()??
        .layout
        .count
        .bucket_of(dedupe_key)
}

/// Bucket count of the sidecar of `raw_file`, from its metadata.
#[cfg(test)]
pub(crate) fn dedupe_sidecar_bucket_count(
    raw_file: &Path,
    sidecar: &DedupeSidecarFiles,
) -> Option<usize> {
    Some(
        read_dedupe_sidecar_meta(raw_file, sidecar)
            .ok()??
            .layout
            .count
            .get(),
    )
}

/// What [`compact_dedupe_sidecar`] did to the sidecar of one raw file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SidecarCompaction {
    /// It matched its raw file and its bucket count already fit its size.
    AlreadyCompact,
    /// It matched its raw file; rewritten at the bucket count that fits.
    Rewritten,
    /// It was missing or did not match its raw file; rebuilt from raw.
    RebuiltFromRaw,
}

/// Make the sidecar of `raw_file` match it at the bucket count that fits its
/// size, and delete the version 1 `.keys`/`.offsets` files. Returns the outcome
/// and the number of version 1 files deleted. The caller holds the raw file's
/// lock ([`lock_raw_file`]), so no append runs at the same time.
pub(crate) fn compact_dedupe_sidecar(
    home: &Path,
    raw_file: &Path,
) -> Result<(SidecarCompaction, u64)> {
    let sidecar = DedupeSidecarFiles::for_raw_file(home, raw_file);
    let legacy_removed = remove_files_if_present(&[&sidecar.legacy_keys, &sidecar.legacy_offsets])?;
    let outcome = match read_dedupe_sidecar_meta(raw_file, &sidecar)? {
        Some(meta) => compact_matching_sidecar(raw_file, &sidecar, meta)?,
        None => {
            rebuild_sidecar_from_raw(raw_file, &sidecar)?;
            SidecarCompaction::RebuiltFromRaw
        }
    };
    Ok((outcome, legacy_removed))
}

fn compact_matching_sidecar(
    raw_file: &Path,
    sidecar: &DedupeSidecarFiles,
    meta: SidecarMeta,
) -> Result<SidecarCompaction> {
    let wanted = BucketCount::for_entry_bytes(meta.layout.total_bytes());
    if wanted == meta.layout.count {
        return Ok(SidecarCompaction::AlreadyCompact);
    }
    match read_sidecar_entries(sidecar, &meta.layout)? {
        Some(entries) => {
            let layout = write_dedupe_buckets(sidecar, &entries, wanted)?;
            write_dedupe_sidecar_meta(sidecar, meta.raw_len, meta.key_count, &layout)?;
            Ok(SidecarCompaction::Rewritten)
        }
        None => {
            rebuild_sidecar_from_raw(raw_file, sidecar)?;
            Ok(SidecarCompaction::RebuiltFromRaw)
        }
    }
}

fn rebuild_sidecar_from_raw(raw_file: &Path, sidecar: &DedupeSidecarFiles) -> Result<()> {
    let snapshot = read_raw_dedupe_snapshot(raw_file)?;
    write_dedupe_sidecar(sidecar, &snapshot.ordered, snapshot.raw_len).map(|_| ())
}

/// Delete each existing file; returns how many existed.
fn remove_files_if_present(paths: &[&Path]) -> Result<u64> {
    let mut removed = 0;
    for path in paths {
        match fs::remove_file(path) {
            Ok(()) => removed += 1,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(Error::Io {
                    path: path.to_path_buf(),
                    source,
                })
            }
        }
    }
    Ok(removed)
}

/// The raw file stems (`<base>` of `<base>.jsonl`) that have an entry in the
/// sidecar directory. Entries with another suffix are not sidecar entries and
/// are not listed.
pub(crate) fn list_dedupe_sidecar_bases(home: &Path) -> Result<HashSet<String>> {
    let dir = dedupe_sidecar_dir(home);
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(HashSet::new()),
        Err(source) => return Err(Error::Io { path: dir, source }),
    };
    let mut bases = HashSet::new();
    for entry in entries {
        let entry = entry.map_err(|source| Error::Io {
            path: dir.clone(),
            source,
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(base) = SIDECAR_ENTRY_SUFFIXES
            .iter()
            .find_map(|suffix| name.strip_suffix(suffix))
        {
            bases.insert(base.to_string());
        }
    }
    Ok(bases)
}

/// Delete every sidecar entry of raw file stem `base`; returns how many
/// entries existed. For a sidecar whose raw file is gone.
pub(crate) fn remove_dedupe_sidecar_base(home: &Path, base: &str) -> Result<u64> {
    let dir = dedupe_sidecar_dir(home);
    let mut removed = 0;
    for suffix in SIDECAR_ENTRY_SUFFIXES {
        let path = dir.join(format!("{base}{suffix}"));
        let result = match suffix == BUCKETS_DIR_SUFFIX {
            true => fs::remove_dir_all(&path),
            false => fs::remove_file(&path),
        };
        match result {
            Ok(()) => removed += 1,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(Error::Io { path, source }),
        }
    }
    Ok(removed)
}

/// Open the lock file of `raw_file` and wait for its exclusive lock, as every
/// appender does. The lock is released when the returned file drops.
pub(crate) fn lock_raw_file(raw_file: &Path) -> Result<File> {
    let lock_path = lock_path_for_raw_file(raw_file);
    let lock_file = OpenOptions::new()
        .create(true)
        // Lock sentinel: content is never written, so do not truncate.
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|source| Error::Io {
            path: lock_path.clone(),
            source,
        })?;
    chmod(&lock_path, 0o600)?;
    lock_file.lock_exclusive().map_err(|source| Error::Io {
        path: lock_path,
        source,
    })?;
    Ok(lock_file)
}

pub(crate) fn remove_dedupe_sidecar_for_raw_file(raw_file: &Path) -> Result<()> {
    let home = harness_home_for_raw_file(raw_file);
    let sidecar = DedupeSidecarFiles::for_raw_file(&home, raw_file);
    for path in sidecar.file_paths() {
        match fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(Error::Io {
                    path: path.to_path_buf(),
                    source,
                })
            }
        }
    }
    match fs::remove_dir_all(&sidecar.buckets_dir) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(Error::Io {
                path: sidecar.buckets_dir,
                source,
            })
        }
    }
    Ok(())
}

fn spill_payload_if_needed(home: &Path, envelope: &mut EventEnvelope) -> Result<()> {
    if serde_json::to_vec(envelope)?.len() <= MAX_INLINE_ENVELOPE_BYTES {
        return Ok(());
    }

    let payload_bytes = serde_json::to_vec(&envelope.payload)?;
    let mut hasher = Sha256::new();
    hasher.update(&payload_bytes);
    let hash = hex::encode(hasher.finalize());
    let blob_dir = home.join("blobs").join("sha256");
    create_dir_0700(&blob_dir)?;
    let blob_path = blob_dir.join(format!("{hash}.json"));
    if !blob_path.exists() {
        fs::write(&blob_path, &payload_bytes).map_err(|source| Error::Io {
            path: blob_path.clone(),
            source,
        })?;
        chmod(&blob_path, 0o600)?;
    }
    envelope.payload = Value::Null;
    envelope.payload_ref = Some(format!("sha256:{hash}"));
    Ok(())
}

pub(crate) fn source_event_id_for_payload(
    tool: Tool,
    source_event_type: &str,
    payload: &Value,
    sequence: Option<i64>,
) -> Option<String> {
    if source_event_type == "MessageDisplay" {
        if let Some(message_id) = payload.get("message_id").and_then(Value::as_str) {
            let index = payload
                .get("index")
                .and_then(Value::as_i64)
                .map(|value| value.to_string())
                .unwrap_or_else(|| "unknown".to_string());
            let final_state = payload
                .get("final")
                .and_then(Value::as_bool)
                .map(|value| value.to_string())
                .unwrap_or_else(|| "false".to_string());
            return Some(format!("{message_id}:{index}:{final_state}"));
        }
    }
    if source_event_type == "item/agentMessage/delta" {
        if let Some(message_id) = message_id_for_payload(payload) {
            let sequence = sequence
                .map(|value| value.to_string())
                .unwrap_or_else(|| "unknown".to_string());
            return Some(format!("{message_id}:{sequence}:delta"));
        }
    }
    if tool == Tool::Codex {
        match codex_event_identity(source_event_type, payload) {
            CodexEventIdentity::Native(id) => return Some(id),
            CodexEventIdentity::Positional => return None,
            CodexEventIdentity::Generic => {}
        }
    }
    if tool == Tool::Opencode
        && matches!(
            source_event_type,
            "message.part.updated" | "message.part.removed"
        )
    {
        for key in ["event_id", "id", "part_id"] {
            if let Some(value) = payload.get(key).and_then(Value::as_str) {
                if !value.is_empty() {
                    return Some(value.to_string());
                }
            }
        }
        for pointer in [
            "/payload/event_id",
            "/payload/id",
            "/payload/part_id",
            "/part/id",
            "/payload/part/id",
        ] {
            if let Some(value) = string_pointer(payload, pointer) {
                return Some(value);
            }
        }
        return None;
    }

    for key in ["event_id", "message_id", "turn_id", "id"] {
        if let Some(value) = payload.get(key).and_then(Value::as_str) {
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    for pointer in [
        "/payload/event_id",
        "/payload/message_id",
        "/payload/turn_id",
        "/payload/call_id",
        "/payload/id",
        "/payload/item/id",
        "/payload/item/message_id",
        "/payload/item/messageId",
        "/params/event_id",
        "/params/message_id",
        "/params/turn_id",
        "/params/call_id",
        "/params/id",
        "/params/item/id",
        "/params/item/message_id",
        "/params/item/messageId",
        "/item/id",
        "/item/message_id",
        "/item/messageId",
        "/message/id",
        "/messageID",
        "/uuid",
        "/attachment/toolUseID",
        "/toolUseID",
    ] {
        if let Some(value) = string_pointer(payload, pointer) {
            return Some(value);
        }
    }
    None
}

/// How a Codex event is identified for dedupe.
///
/// Codex hook payloads and rollout lines carry the turn's `turn_id`. The
/// generic probe order picks it before any item id, so every event of one
/// kind in a turn shared one identity and dedupe kept only the first.
enum CodexEventIdentity {
    /// A native id of this one event.
    Native(String),
    /// A rollout line with no per-line id: identity is its content and its
    /// position in the rollout file, which never changes for a given line.
    Positional,
    /// One event per turn (prompt, stop, compaction hooks) or a stream
    /// payload: the generic probes apply, unchanged.
    Generic,
}

/// Rollout-line id fields: the generic probe order for `/payload`, without
/// `/payload/turn_id`. Lines that matched an earlier field keep their
/// identity.
const CODEX_ROLLOUT_ID_POINTERS: [&str; 5] = [
    "/payload/event_id",
    "/payload/message_id",
    "/payload/call_id",
    "/payload/id",
    "/payload/item/id",
];

fn codex_event_identity(source_event_type: &str, payload: &Value) -> CodexEventIdentity {
    let native_or_generic = |pointer: &str| {
        string_pointer(payload, pointer)
            .map(CodexEventIdentity::Native)
            .unwrap_or(CodexEventIdentity::Generic)
    };
    match source_event_type {
        "PreToolUse" | "PostToolUse" | "PostToolUseFailure" | "PermissionRequest" => {
            native_or_generic("/tool_use_id")
        }
        "SubagentStart" | "SubagentStop" => native_or_generic("/agent_id"),
        _ if is_codex_rollout_line(payload) => codex_rollout_line_identity(payload),
        _ => CodexEventIdentity::Generic,
    }
}

/// A completed rollout item shares its id with the hook `tool_use_id` of
/// the same tool run. The prefix keeps both captures; search merges them
/// through the tool-invocation id.
fn codex_rollout_line_identity(payload: &Value) -> CodexEventIdentity {
    let completed_item_id = match string_pointer(payload, "/payload/type").as_deref() {
        Some("item_completed") => string_pointer(payload, "/payload/item/id"),
        _ => None,
    };
    match completed_item_id {
        Some(item_id) => CodexEventIdentity::Native(format!("item_completed:{item_id}")),
        None => CODEX_ROLLOUT_ID_POINTERS
            .iter()
            .find_map(|pointer| string_pointer(payload, pointer))
            .map(CodexEventIdentity::Native)
            .unwrap_or(CodexEventIdentity::Positional),
    }
}

/// A line of a Codex rollout file: `{"timestamp", "type", "payload": {..}}`.
/// Hook payloads carry `hook_event_name`; `exec --json` and app-server
/// payloads have no object-valued `payload` field.
fn is_codex_rollout_line(payload: &Value) -> bool {
    payload.get("hook_event_name").is_none()
        && payload.get("type").and_then(Value::as_str).is_some()
        && payload.get("payload").is_some_and(Value::is_object)
}

pub(crate) fn sequence_for_payload(
    tool: Tool,
    source_event_type: &str,
    payload: &Value,
    backfill_offset: Option<u64>,
) -> Option<i64> {
    for pointer in [
        "/sequence",
        "/index",
        "/ordinal",
        "/order",
        "/payload/sequence",
        "/payload/index",
        "/payload/ordinal",
        "/payload/order",
        "/params/sequence",
        "/params/index",
        "/params/ordinal",
        "/params/order",
    ] {
        if let Some(sequence) = i64_pointer(payload, pointer) {
            return Some(sequence);
        }
    }

    if tool == Tool::Codex {
        for pointer in [
            "/item_index",
            "/item_ordinal",
            "/turn_index",
            "/turn_ordinal",
            "/response_index",
            "/output_index",
            "/payload/item_index",
            "/payload/item_ordinal",
            "/payload/turn_index",
            "/payload/turn_ordinal",
            "/payload/response_index",
            "/payload/output_index",
            "/payload/item/index",
            "/payload/item/ordinal",
            "/payload/turn/index",
            "/payload/turn/ordinal",
            "/params/item_index",
            "/params/item_ordinal",
            "/params/turn_index",
            "/params/turn_ordinal",
            "/params/response_index",
            "/params/output_index",
            "/params/item/index",
            "/params/item/ordinal",
            "/params/turn/index",
            "/params/turn/ordinal",
            "/item/index",
            "/item/ordinal",
            "/turn/index",
            "/turn/ordinal",
        ] {
            if let Some(sequence) = i64_pointer(payload, pointer) {
                return Some(sequence);
            }
        }
    }

    if tool == Tool::Opencode
        && matches!(
            source_event_type,
            "message.part.updated" | "message.part.removed"
        )
    {
        for pointer in [
            "/part_index",
            "/part_sequence",
            "/payload/part_index",
            "/payload/part_sequence",
            "/part/index",
            "/part/sequence",
            "/payload/part/index",
            "/payload/part/sequence",
            "/params/part_index",
            "/params/part_sequence",
            "/params/part/index",
            "/params/part/sequence",
        ] {
            if let Some(sequence) = i64_pointer(payload, pointer) {
                return Some(sequence);
            }
        }
    }

    backfill_offset.and_then(|offset| i64::try_from(offset).ok())
}

pub(crate) fn resolved_payload_for_envelope(
    raw_file: &Path,
    envelope: &EventEnvelope,
) -> Result<Value> {
    let Some(payload_ref) = envelope.payload_ref.as_deref() else {
        return Ok(envelope.payload.clone());
    };
    let Some(hash) = payload_ref.strip_prefix("sha256:") else {
        return Err(Error::Validation(format!(
            "unsupported payload_ref: {payload_ref}"
        )));
    };
    let blob_path = harness_home_for_raw_file(raw_file)
        .join("blobs")
        .join("sha256")
        .join(format!("{hash}.json"));
    let content = fs::read_to_string(&blob_path).map_err(|source| Error::Io {
        path: blob_path,
        source,
    })?;
    Ok(serde_json::from_str(&content)?)
}

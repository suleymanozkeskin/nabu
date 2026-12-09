//! Raw streams: the JSONL history of one session, plain or sealed.
//!
//! A raw stream is named by its logical path `raw/<tool>/<base>.jsonl`, the
//! path that index rows, dedupe sidecars, and raw lines themselves record.
//! Offsets are always offsets into the uncompressed stream.
//!
//! - Plain: `<base>.jsonl` holds the whole stream (missing means empty).
//! - Sealed: `<base>.raw.json` (the manifest) names generation `N`;
//!   `<base>.gN.jsonl.zst` holds the logical bytes `[0, sealed_len)` in the zstd
//!   seekable format, and `<base>.gN.tail.jsonl` holds the rest as plain JSONL.
//!   Appends go to the tail. The manifest rename is the only commit point of a
//!   seal or unseal, so a crash leaves either the old or the new generation.

use crate::raw_seekable::{
    append_frames, copy_frames, corrupt, read_frame, read_seek_table, write_seek_table, SeekTable,
    RAW_FRAME_TARGET_BYTES,
};
use crate::{source_file_metadata, Error, RawStreamProblem, Result, SourceFileMetadata};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Version of the manifest format this build reads and writes.
const RAW_MANIFEST_FORMAT: u32 = 1;
/// Times [`RawStreamReader::open`] reads the manifest again when a file it
/// names was replaced by a seal that committed meanwhile.
const RAW_OPEN_ATTEMPTS: u32 = 3;
const MANIFEST_SUFFIX: &str = ".raw.json";
const JSONL_SUFFIX: &str = ".jsonl";

/// The manifest as stored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct RawManifestFile {
    format: u32,
    generation: u64,
    sealed_len: u64,
    frames: u64,
}

/// Paths of the files of one raw stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawStreamPaths {
    logical: PathBuf,
    dir: PathBuf,
    base: String,
}

impl RawStreamPaths {
    /// Paths of the stream named `logical` (`<dir>/<base>.jsonl`).
    pub(crate) fn for_logical(logical: &Path) -> Result<Self> {
        let name = logical
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        let (Some(base), Some(dir)) = (name.strip_suffix(JSONL_SUFFIX), logical.parent()) else {
            return Err(Error::Validation(format!(
                "raw stream path {} does not end in {JSONL_SUFFIX}",
                logical.display()
            )));
        };
        Ok(Self {
            logical: logical.to_path_buf(),
            dir: dir.to_path_buf(),
            base: base.to_string(),
        })
    }

    fn manifest(&self) -> PathBuf {
        self.dir.join(format!("{}{MANIFEST_SUFFIX}", self.base))
    }

    fn manifest_tmp(&self) -> PathBuf {
        self.dir.join(format!("{}{MANIFEST_SUFFIX}.tmp", self.base))
    }

    fn sealed(&self, generation: u64) -> PathBuf {
        self.dir
            .join(format!("{}.g{generation}.jsonl.zst", self.base))
    }

    fn tail(&self, generation: u64) -> PathBuf {
        self.dir
            .join(format!("{}.g{generation}.tail.jsonl", self.base))
    }

    fn unseal_tmp(&self) -> PathBuf {
        self.dir.join(format!("{}.jsonl.unseal.tmp", self.base))
    }

    /// Every generation file of the stream, with its generation.
    fn generation_files(&self) -> Result<Vec<(u64, PathBuf)>> {
        let prefix = format!("{}.g", self.base);
        let mut files = Vec::new();
        for entry in read_dir_entries(&self.dir)? {
            let Some(name) = entry
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
            else {
                continue;
            };
            let Some(rest) = name.strip_prefix(&prefix) else {
                continue;
            };
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            let suffix = &rest[digits.len()..];
            if digits.is_empty() || !matches!(suffix, ".jsonl.zst" | ".tail.jsonl") {
                continue;
            }
            if let Ok(generation) = digits.parse::<u64>() {
                files.push((generation, entry));
            }
        }
        Ok(files)
    }
}

/// Where the bytes of a stream are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RawLayout {
    /// No manifest: the logical file holds the whole stream.
    Plain,
    /// The manifest names a generation.
    Sealed(SealedLayout),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SealedLayout {
    pub(crate) generation: u64,
    pub(crate) sealed_len: u64,
    pub(crate) frames: u64,
}

/// The layout of a stream from its manifest. A manifest that does not parse
/// or has another format fails with [`RawStreamProblem::ManifestUnreadable`].
pub(crate) fn read_layout(paths: &RawStreamPaths) -> Result<RawLayout> {
    let manifest_path = paths.manifest();
    let bytes = match fs::read(&manifest_path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(RawLayout::Plain),
        Err(source) => {
            return Err(Error::Io {
                path: manifest_path,
                source,
            })
        }
    };
    match serde_json::from_slice::<RawManifestFile>(&bytes) {
        Ok(manifest) if manifest.format == RAW_MANIFEST_FORMAT => {
            Ok(RawLayout::Sealed(SealedLayout {
                generation: manifest.generation,
                sealed_len: manifest.sealed_len,
                frames: manifest.frames,
            }))
        }
        _ => Err(corrupt(
            &manifest_path,
            RawStreamProblem::ManifestUnreadable,
        )),
    }
}

/// The plain file appends go to, and the logical offset of its first byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AppendTarget {
    pub(crate) path: PathBuf,
    pub(crate) logical_base: u64,
}

/// Where an append to the stream named `logical` writes. The caller holds
/// the raw file lock, so no seal changes the layout meanwhile.
pub(crate) fn append_target(logical: &Path) -> Result<AppendTarget> {
    let paths = RawStreamPaths::for_logical(logical)?;
    Ok(match read_layout(&paths)? {
        RawLayout::Plain => AppendTarget {
            path: logical.to_path_buf(),
            logical_base: 0,
        },
        RawLayout::Sealed(layout) => AppendTarget {
            path: paths.tail(layout.generation),
            logical_base: layout.sealed_len,
        },
    })
}

/// Uncompressed length of the stream; 0 for a stream with no files.
pub(crate) fn logical_len(logical: &Path) -> Result<u64> {
    let target = append_target(logical)?;
    match fs::metadata(&target.path) {
        Ok(metadata) => Ok(target.logical_base + metadata.len()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(target.logical_base),
        Err(source) => Err(Error::Io {
            path: target.path,
            source,
        }),
    }
}

/// Bytes of the stream's current files on disk (plain file, or the named
/// generation's sealed file and tail). A stream with no files has 0.
pub(crate) fn raw_stream_physical_len(logical: &Path) -> Result<u64> {
    let paths = RawStreamPaths::for_logical(logical)?;
    let files = match read_layout(&paths)? {
        RawLayout::Plain => vec![paths.logical.clone()],
        RawLayout::Sealed(layout) => vec![
            paths.sealed(layout.generation),
            paths.tail(layout.generation),
        ],
    };
    let mut total = 0;
    for file in files {
        match fs::metadata(&file) {
            Ok(metadata) => total += metadata.len(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(Error::Io { path: file, source }),
        }
    }
    Ok(total)
}

/// Checkpoint metadata of a stream. Plain: the file's metadata, as before.
/// Sealed: an identity that every generation shares, the logical length, and
/// the tail's modification time.
pub(crate) fn raw_stream_metadata(logical: &Path) -> Result<SourceFileMetadata> {
    let paths = RawStreamPaths::for_logical(logical)?;
    match read_layout(&paths)? {
        RawLayout::Plain => source_file_metadata(logical),
        RawLayout::Sealed(layout) => {
            let tail = source_file_metadata(&paths.tail(layout.generation))?;
            Ok(SourceFileMetadata {
                identity: Some(format!("raw-stream:{}", logical.display())),
                size: layout.sealed_len + tail.size,
                mtime: tail.mtime,
            })
        }
    }
}

/// Whether the stream has any file: a manifest or a plain file.
pub(crate) fn raw_stream_exists(logical: &Path) -> Result<bool> {
    let paths = RawStreamPaths::for_logical(logical)?;
    Ok(paths.manifest().exists() || logical.exists())
}

/// The logical paths of the raw streams in `dir`, sorted: plain `.jsonl`
/// files and sealed streams. Generation files are parts of a stream.
pub(crate) fn list_raw_streams(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut streams = BTreeSet::new();
    for entry in read_dir_entries(dir)? {
        let Some(name) = entry.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if let Some(base) = name.strip_suffix(MANIFEST_SUFFIX) {
            streams.insert(dir.join(format!("{base}{JSONL_SUFFIX}")));
        } else if name.ends_with(JSONL_SUFFIX) && !is_generation_tail_name(name) {
            streams.insert(entry);
        }
    }
    Ok(streams.into_iter().collect())
}

/// Whether `name` is `<base>.g<digits>.tail.jsonl`.
fn is_generation_tail_name(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".tail.jsonl") else {
        return false;
    };
    let Some((_, generation)) = stem.rsplit_once(".g") else {
        return false;
    };
    !generation.is_empty() && generation.bytes().all(|byte| byte.is_ascii_digit())
}

/// Every entry of `dir`; a missing directory has none.
fn read_dir_entries(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(Error::Io {
                path: dir.to_path_buf(),
                source,
            })
        }
    };
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| Error::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        paths.push(entry.path());
    }
    Ok(paths)
}

/// Reads a stream by logical offset, as one plain file would be read.
/// Implements `Read` and `Seek` over the uncompressed bytes; wrap it in a
/// `BufReader` for line reads. Keeps one decompressed frame.
pub(crate) struct RawStreamReader {
    sealed: Option<SealedPart>,
    tail: Option<File>,
    tail_base: u64,
    position: u64,
    tail_position: Option<u64>,
}

struct SealedPart {
    file: File,
    path: PathBuf,
    table: SeekTable,
    cached: Option<(usize, Vec<u8>)>,
}

impl RawStreamReader {
    /// Open the stream named `logical`. A plain stream with no file fails
    /// with the `NotFound` I/O error a plain open gives. When a seal replaces
    /// the files between reading the manifest and opening them, the manifest
    /// is read again, at most [`RAW_OPEN_ATTEMPTS`] times.
    pub(crate) fn open(logical: &Path) -> Result<Self> {
        let paths = RawStreamPaths::for_logical(logical)?;
        for _ in 0..RAW_OPEN_ATTEMPTS {
            match Self::open_layout(&paths, read_layout(&paths)?) {
                Ok(reader) => return Ok(reader),
                Err(Error::Io { source, .. })
                    if source.kind() == std::io::ErrorKind::NotFound
                        && paths.manifest().exists() => {}
                Err(error) => return Err(error),
            }
        }
        Err(corrupt(logical, RawStreamProblem::ChangedWhileOpening))
    }

    fn open_layout(paths: &RawStreamPaths, layout: RawLayout) -> Result<Self> {
        let open = |path: &Path| {
            File::open(path).map_err(|source| Error::Io {
                path: path.to_path_buf(),
                source,
            })
        };
        match layout {
            RawLayout::Plain => Ok(Self {
                sealed: None,
                tail: Some(open(&paths.logical)?),
                tail_base: 0,
                position: 0,
                tail_position: Some(0),
            }),
            RawLayout::Sealed(layout) => {
                let sealed_path = paths.sealed(layout.generation);
                let mut file = open(&sealed_path)?;
                let table = read_seek_table(&mut file, &sealed_path)?;
                if table.logical_len() != layout.sealed_len {
                    return Err(corrupt(&sealed_path, RawStreamProblem::SeekTableTruncated));
                }
                let tail_path = paths.tail(layout.generation);
                Ok(Self {
                    sealed: Some(SealedPart {
                        file,
                        path: sealed_path,
                        table,
                        cached: None,
                    }),
                    tail: Some(open(&tail_path)?),
                    tail_base: layout.sealed_len,
                    position: 0,
                    tail_position: Some(0),
                })
            }
        }
    }

    /// Uncompressed length of the stream now.
    pub(crate) fn logical_len(&self) -> std::io::Result<u64> {
        let tail_len = match &self.tail {
            Some(tail) => tail.metadata()?.len(),
            None => 0,
        };
        Ok(self.tail_base + tail_len)
    }

    fn read_sealed(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let position = self.position;
        let Some(sealed) = self.sealed.as_mut() else {
            return Ok(0);
        };
        let Some(index) = sealed.table.frame_index_for(position) else {
            return Ok(0);
        };
        if sealed.cached.as_ref().map(|(cached, _)| *cached) != Some(index) {
            let frame = sealed.table.frames[index];
            let bytes = read_frame(&mut sealed.file, &sealed.path, &frame)
                .map_err(|error| std::io::Error::other(error.to_string()))?;
            sealed.cached = Some((index, bytes));
        }
        let frame = sealed.table.frames[index];
        let Some((_, bytes)) = sealed.cached.as_ref() else {
            return Ok(0);
        };
        let start = (position - frame.logical_offset) as usize;
        let count = buf.len().min(bytes.len() - start);
        buf[..count].copy_from_slice(&bytes[start..start + count]);
        Ok(count)
    }

    fn read_tail(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let target = self.position - self.tail_base;
        let Some(tail) = self.tail.as_mut() else {
            return Ok(0);
        };
        if self.tail_position != Some(target) {
            tail.seek(SeekFrom::Start(target))?;
        }
        let count = tail.read(buf)?;
        self.tail_position = Some(target + count as u64);
        Ok(count)
    }
}

impl Read for RawStreamReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let count = match self.position < self.tail_base {
            true => self.read_sealed(buf)?,
            false => self.read_tail(buf)?,
        };
        self.position += count as u64;
        Ok(count)
    }
}

impl Seek for RawStreamReader {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        let target = match position {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(delta) => self.logical_len()?.checked_add_signed(delta),
            SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
        };
        let Some(target) = target else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek before the start of the raw stream",
            ));
        };
        self.position = target;
        Ok(target)
    }
}

/// What [`seal_raw_stream`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SealOutcome {
    /// The plain part holds no complete frame; nothing changed.
    NothingToSeal,
    /// Complete frames of the plain part were compressed.
    Sealed {
        frames_added: u64,
        bytes_sealed: u64,
    },
}

/// Compress the complete frames of the stream's plain part into a new
/// generation. The caller holds the raw file lock (`lock_raw_file`). Effects
/// in order: new sealed file (old frames copied, new frames appended, seek
/// table), verified by decompressing the new frames; new tail with the rest;
/// manifest rename (the commit); old files deleted. Before the manifest
/// rename nothing a reader uses changed; leftovers of an interrupted seal are
/// deleted by the next one.
pub(crate) fn seal_raw_stream(logical: &Path) -> Result<SealOutcome> {
    seal_raw_stream_with_target(logical, RAW_FRAME_TARGET_BYTES)
}

pub(crate) fn seal_raw_stream_with_target(
    logical: &Path,
    frame_target: usize,
) -> Result<SealOutcome> {
    assert!(frame_target > 0, "frame target must be positive");
    let paths = RawStreamPaths::for_logical(logical)?;
    remove_stale_generation_files(&paths)?;
    let (generation, table, plain_part) = match read_layout(&paths)? {
        RawLayout::Plain => (0, SeekTable::empty(), paths.logical.clone()),
        RawLayout::Sealed(layout) => {
            remove_verified_plain_leftover(&paths)?;
            let sealed_path = paths.sealed(layout.generation);
            let mut sealed = open_file(&sealed_path)?;
            let table = read_seek_table(&mut sealed, &sealed_path)?;
            (layout.generation, table, paths.tail(layout.generation))
        }
    };
    let next = generation + 1;
    let Some(written) =
        write_sealed_generation(&paths, generation, next, table, &plain_part, frame_target)?
    else {
        return Ok(SealOutcome::NothingToSeal);
    };
    verify_new_frames(&paths.sealed(next), &written)?;
    write_synced(&paths.tail(next), &written.rest)?;
    commit_manifest(&paths, next, &written.table)?;
    remove_generation_inputs(&paths, generation, &plain_part)?;
    Ok(SealOutcome::Sealed {
        frames_added: written.new_frame_hashes.len() as u64,
        bytes_sealed: written.bytes_sealed,
    })
}

/// A sealed file written by [`write_sealed_generation`], before its commit.
struct WrittenGeneration {
    table: SeekTable,
    /// Index of the first frame this seal added.
    first_new_frame: usize,
    /// SHA-256 of each new frame's uncompressed bytes.
    new_frame_hashes: Vec<[u8; 32]>,
    bytes_sealed: u64,
    /// Bytes after the last complete frame: the new tail.
    rest: Vec<u8>,
}

/// Write `<base>.g<next>.jsonl.zst`: the frames of generation `generation`
/// copied byte for byte, then the complete frames of `plain_part` (whole
/// lines, each frame ending at the first line end at or after
/// `frame_target`), then the seek table. Streams the plain part with one
/// frame in memory. None, with the new file removed, when the plain part
/// holds no complete frame.
fn write_sealed_generation(
    paths: &RawStreamPaths,
    generation: u64,
    next: u64,
    mut table: SeekTable,
    plain_part: &Path,
    frame_target: usize,
) -> Result<Option<WrittenGeneration>> {
    let plain = match File::open(plain_part) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(Error::Io {
                path: plain_part.to_path_buf(),
                source,
            })
        }
    };
    let out_path = paths.sealed(next);
    let mut out = create_file(&out_path)?;
    if !table.frames.is_empty() {
        let old_path = paths.sealed(generation);
        let mut old = open_file(&old_path)?;
        copy_frames(&mut old, &old_path, &table, &mut out, &out_path)?;
    }
    let first_new_frame = table.frames.len();
    let mut reader = BufReader::new(plain);
    let mut frame = Vec::with_capacity(frame_target + frame_target / 8);
    let mut new_frame_hashes = Vec::new();
    let mut bytes_sealed = 0u64;
    loop {
        let read = reader
            .read_until(b'\n', &mut frame)
            .map_err(|source| Error::Io {
                path: plain_part.to_path_buf(),
                source,
            })?;
        if read == 0 {
            break;
        }
        if frame.len() >= frame_target && frame.ends_with(b"\n") {
            table = append_frames(&mut out, &out_path, table, &[&frame])?;
            new_frame_hashes.push(Sha256::digest(&frame).into());
            bytes_sealed += frame.len() as u64;
            frame.clear();
        }
    }
    if new_frame_hashes.is_empty() {
        drop(out);
        remove_if_present(&out_path)?;
        return Ok(None);
    }
    write_seek_table(&mut out, &out_path, &table)?;
    sync_file(&out, &out_path)?;
    Ok(Some(WrittenGeneration {
        table,
        first_new_frame,
        new_frame_hashes,
        bytes_sealed,
        rest: frame,
    }))
}

/// Decompress the frames this seal added and compare their SHA-256 with the
/// bytes they were made from.
fn verify_new_frames(sealed_path: &Path, written: &WrittenGeneration) -> Result<()> {
    let mut file = open_file(sealed_path)?;
    let table = read_seek_table(&mut file, sealed_path)?;
    if table != written.table {
        return Err(corrupt(
            sealed_path,
            RawStreamProblem::SealVerificationFailed,
        ));
    }
    for (frame, expected) in table.frames[written.first_new_frame..]
        .iter()
        .zip(&written.new_frame_hashes)
    {
        let digest: [u8; 32] = Sha256::digest(read_frame(&mut file, sealed_path, frame)?).into();
        if digest != *expected {
            return Err(corrupt(
                sealed_path,
                RawStreamProblem::SealVerificationFailed,
            ));
        }
    }
    Ok(())
}

/// A sealed stream can have a plain `<base>.jsonl` left over: a seal or an
/// unseal stopped between its rename and its delete. Then its bytes equal the
/// start of the stream, and it is deleted. A plain file with other bytes
/// (for example lines an older nabu appended) fails with
/// [`RawStreamProblem::PlainFileDiffersFromStream`] and is kept.
fn remove_verified_plain_leftover(paths: &RawStreamPaths) -> Result<()> {
    let plain = match File::open(&paths.logical) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(Error::Io {
                path: paths.logical.clone(),
                source,
            })
        }
    };
    let mut plain = BufReader::new(plain);
    let mut stream = BufReader::new(RawStreamReader::open(&paths.logical)?);
    let io_error = |source| Error::Io {
        path: paths.logical.clone(),
        source,
    };
    loop {
        let plain_bytes = plain.fill_buf().map_err(io_error)?;
        if plain_bytes.is_empty() {
            break;
        }
        let stream_bytes = stream.fill_buf().map_err(io_error)?;
        let count = plain_bytes.len().min(stream_bytes.len());
        if count == 0 || plain_bytes[..count] != stream_bytes[..count] {
            return Err(corrupt(
                &paths.logical,
                RawStreamProblem::PlainFileDiffersFromStream,
            ));
        }
        plain.consume(count);
        stream.consume(count);
    }
    remove_if_present(&paths.logical)
}

/// Write the manifest of generation `generation` to a temporary name, sync
/// it, rename it over the manifest, and sync the directory: the commit point.
fn commit_manifest(paths: &RawStreamPaths, generation: u64, table: &SeekTable) -> Result<()> {
    let manifest = RawManifestFile {
        format: RAW_MANIFEST_FORMAT,
        generation,
        sealed_len: table.logical_len(),
        frames: table.frames.len() as u64,
    };
    let tmp = paths.manifest_tmp();
    write_synced(&tmp, &serde_json::to_vec_pretty(&manifest)?)?;
    rename(&tmp, &paths.manifest())?;
    sync_dir(&paths.dir)
}

/// After a commit: delete the files of the previous generation, or the plain
/// file when the stream was plain.
fn remove_generation_inputs(
    paths: &RawStreamPaths,
    generation: u64,
    plain_part: &Path,
) -> Result<()> {
    remove_if_present(plain_part)?;
    if generation > 0 {
        remove_if_present(&paths.sealed(generation))?;
    }
    sync_dir(&paths.dir)
}

/// Delete generation files that the manifest does not name: leftovers of an
/// interrupted seal, or of a generation a reader may still hold open (its
/// open file stays readable after the delete).
fn remove_stale_generation_files(paths: &RawStreamPaths) -> Result<()> {
    let current = match read_layout(paths)? {
        RawLayout::Plain => None,
        RawLayout::Sealed(layout) => Some(layout.generation),
    };
    for (generation, path) in paths.generation_files()? {
        if Some(generation) != current {
            remove_if_present(&path)?;
        }
    }
    remove_if_present(&paths.manifest_tmp())
}

/// What [`unseal_raw_stream`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnsealOutcome {
    AlreadyPlain,
    Unsealed { bytes: u64 },
}

/// Write the stream back to a plain `<base>.jsonl` and remove its sealed
/// files. The caller holds the raw file lock. Effects in order: the logical
/// bytes to a temporary file (synced, length checked); rename over the plain
/// path; manifest delete (the commit: from here the stream is plain); the
/// generation files deleted.
pub(crate) fn unseal_raw_stream(logical: &Path) -> Result<UnsealOutcome> {
    let paths = RawStreamPaths::for_logical(logical)?;
    let RawLayout::Sealed(_) = read_layout(&paths)? else {
        return Ok(UnsealOutcome::AlreadyPlain);
    };
    remove_verified_plain_leftover(&paths)?;
    let mut reader = RawStreamReader::open(logical)?;
    let expected = reader.logical_len().map_err(|source| Error::Io {
        path: logical.to_path_buf(),
        source,
    })?;
    let tmp = paths.unseal_tmp();
    let mut out = create_file(&tmp)?;
    let copied = std::io::copy(&mut reader, &mut out).map_err(|source| Error::Io {
        path: tmp.clone(),
        source,
    })?;
    if copied != expected {
        remove_if_present(&tmp)?;
        return Err(corrupt(logical, RawStreamProblem::SealVerificationFailed));
    }
    sync_file(&out, &tmp)?;
    rename(&tmp, &paths.logical)?;
    remove_if_present(&paths.manifest())?;
    sync_dir(&paths.dir)?;
    for (_, path) in paths.generation_files()? {
        remove_if_present(&path)?;
    }
    Ok(UnsealOutcome::Unsealed { bytes: copied })
}

/// Delete every file of the stream: plain file, manifest, generation files,
/// and temporary files. For purging a session.
pub(crate) fn remove_raw_stream_files(logical: &Path) -> Result<()> {
    let paths = RawStreamPaths::for_logical(logical)?;
    for (_, path) in paths.generation_files()? {
        remove_if_present(&path)?;
    }
    for path in [
        paths.manifest(),
        paths.manifest_tmp(),
        paths.unseal_tmp(),
        paths.logical.clone(),
    ] {
        remove_if_present(&path)?;
    }
    Ok(())
}

fn open_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn create_file(path: &Path) -> Result<File> {
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn write_synced(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = create_file(path)?;
    file.write_all(bytes).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    sync_file(&file, path)?;
    crate::chmod(path, 0o600)
}

fn sync_file(file: &File, path: &Path) -> Result<()> {
    file.sync_all().map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    crate::chmod(path, 0o600)
}

fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir)
        .and_then(|dir_file| dir_file.sync_all())
        .map_err(|source| Error::Io {
            path: dir.to_path_buf(),
            source,
        })
}

fn rename(from: &Path, to: &Path) -> Result<()> {
    fs::rename(from, to).map_err(|source| Error::Io {
        path: to.to_path_buf(),
        source,
    })
}

fn remove_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(Error::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_seekable::read_seek_table;
    use proptest::prelude::*;

    /// Small frames so a short stream has many of them.
    const TEST_FRAME_TARGET: usize = 64;

    fn lines(count: usize) -> Vec<u8> {
        (0..count)
            .map(|index| format!("{{\"line\":{index},\"text\":\"raw line number {index}\"}}\n"))
            .collect::<String>()
            .into_bytes()
    }

    fn read_all(logical: &Path) -> Vec<u8> {
        let mut bytes = Vec::new();
        RawStreamReader::open(logical)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }

    /// The offset of every line start in `bytes`.
    fn line_offsets(bytes: &[u8]) -> Vec<(u64, Vec<u8>)> {
        let mut offset = 0u64;
        bytes
            .split_inclusive(|byte| *byte == b'\n')
            .map(|line| {
                let entry = (offset, line.to_vec());
                offset += line.len() as u64;
                entry
            })
            .collect()
    }

    fn assert_every_line_reads_at_its_offset(logical: &Path, bytes: &[u8]) {
        let mut reader = BufReader::new(RawStreamReader::open(logical).unwrap());
        for (offset, expected) in line_offsets(bytes).into_iter().rev() {
            reader.seek(SeekFrom::Start(offset)).unwrap();
            let mut line = Vec::new();
            reader.read_until(b'\n', &mut line).unwrap();
            assert_eq!(line, expected, "line at offset {offset}");
        }
    }

    fn stream_with(bytes: &[u8]) -> (tempfile::TempDir, PathBuf) {
        let temp = tempfile::tempdir().unwrap();
        let logical = temp.path().join("claude_session.jsonl");
        fs::write(&logical, bytes).unwrap();
        (temp, logical)
    }

    fn append(logical: &Path, bytes: &[u8]) {
        let target = append_target(logical).unwrap();
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&target.path)
            .unwrap();
        file.write_all(bytes).unwrap();
    }

    #[test]
    fn plain_stream_reads_like_its_file() {
        let bytes = lines(20);
        let (_temp, logical) = stream_with(&bytes);
        assert_eq!(read_all(&logical), bytes);
        assert_every_line_reads_at_its_offset(&logical, &bytes);
        assert_eq!(logical_len(&logical).unwrap(), bytes.len() as u64);
    }

    #[test]
    fn sealed_stream_keeps_every_byte_and_offset() {
        let bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        let outcome = seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        assert!(matches!(outcome, SealOutcome::Sealed { frames_added, .. } if frames_added > 10));
        assert!(
            !logical.exists(),
            "the plain file is replaced by the sealed generation"
        );
        assert_eq!(read_all(&logical), bytes);
        assert_every_line_reads_at_its_offset(&logical, &bytes);
        assert_eq!(logical_len(&logical).unwrap(), bytes.len() as u64);
    }

    #[test]
    fn standard_zstd_decoder_reads_the_sealed_file() {
        let bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        let paths = RawStreamPaths::for_logical(&logical).unwrap();
        let sealed = fs::read(paths.sealed(1)).unwrap();
        let tail = fs::read(paths.tail(1)).unwrap();
        let mut decoded = zstd::stream::decode_all(sealed.as_slice()).unwrap();
        decoded.extend_from_slice(&tail);
        assert_eq!(decoded, bytes);
    }

    #[test]
    fn appends_after_a_seal_go_to_the_tail_at_logical_offsets() {
        let mut bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        let more = b"{\"line\":\"appended\"}\n";
        let target = append_target(&logical).unwrap();
        assert_eq!(
            target.logical_base + fs::metadata(&target.path).unwrap().len(),
            bytes.len() as u64
        );
        append(&logical, more);
        bytes.extend_from_slice(more);
        assert_eq!(read_all(&logical), bytes);
        assert_every_line_reads_at_its_offset(&logical, &bytes);
    }

    #[test]
    fn second_seal_adds_frames_and_removes_the_previous_generation() {
        let mut bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        let more = lines(30);
        append(&logical, &more);
        bytes.extend_from_slice(&more);
        assert!(matches!(
            seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap(),
            SealOutcome::Sealed { .. }
        ));
        let paths = RawStreamPaths::for_logical(&logical).unwrap();
        let generations: BTreeSet<u64> = paths
            .generation_files()
            .unwrap()
            .into_iter()
            .map(|(generation, _)| generation)
            .collect();
        assert_eq!(generations, BTreeSet::from([2]));
        assert_eq!(read_all(&logical), bytes);
        assert_every_line_reads_at_its_offset(&logical, &bytes);
    }

    #[test]
    fn short_plain_part_is_nothing_to_seal() {
        let bytes = b"{\"line\":1}\n".to_vec();
        let (_temp, logical) = stream_with(&bytes);
        assert_eq!(
            seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap(),
            SealOutcome::NothingToSeal
        );
        assert_eq!(fs::read(&logical).unwrap(), bytes);
    }

    #[test]
    fn unseal_writes_the_plain_file_back_and_removes_sealed_files() {
        let bytes = lines(40);
        let (temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        assert_eq!(
            unseal_raw_stream(&logical).unwrap(),
            UnsealOutcome::Unsealed {
                bytes: bytes.len() as u64
            }
        );
        assert_eq!(fs::read(&logical).unwrap(), bytes);
        let names: Vec<String> = fs::read_dir(temp.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["claude_session.jsonl".to_string()]);
        assert_eq!(
            unseal_raw_stream(&logical).unwrap(),
            UnsealOutcome::AlreadyPlain
        );
    }

    #[test]
    fn uncommitted_generation_files_are_ignored_and_then_removed() {
        let bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        let paths = RawStreamPaths::for_logical(&logical).unwrap();
        // An interrupted seal wrote generation 2 but never committed it.
        fs::write(paths.sealed(2), b"partial").unwrap();
        fs::write(paths.tail(2), b"partial").unwrap();
        assert_eq!(read_all(&logical), bytes);
        append(&logical, &lines(30));
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        let generations: Vec<u64> = paths
            .generation_files()
            .unwrap()
            .into_iter()
            .map(|(generation, _)| generation)
            .collect();
        assert_eq!(
            generations.iter().copied().collect::<BTreeSet<_>>(),
            BTreeSet::from([2])
        );
        assert_eq!(
            read_layout(&paths).unwrap(),
            RawLayout::Sealed(SealedLayout {
                generation: 2,
                sealed_len: match read_layout(&paths).unwrap() {
                    RawLayout::Sealed(layout) => layout.sealed_len,
                    RawLayout::Plain => 0,
                },
                frames: match read_layout(&paths).unwrap() {
                    RawLayout::Sealed(layout) => layout.frames,
                    RawLayout::Plain => 0,
                },
            })
        );
    }

    #[test]
    fn plain_leftover_equal_to_the_stream_start_is_removed() {
        let bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        // A seal stopped between its commit and deleting the plain file.
        fs::write(&logical, &bytes[..bytes.len() / 2]).unwrap();
        append(&logical, &lines(30));
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        assert!(!logical.exists());
    }

    #[test]
    fn plain_file_with_other_bytes_stops_seal_and_unseal_and_is_kept() {
        let bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        fs::write(&logical, b"{\"line\":\"an older nabu appended this\"}\n").unwrap();
        for result in [
            seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).map(|_| ()),
            unseal_raw_stream(&logical).map(|_| ()),
        ] {
            assert!(matches!(
                result,
                Err(Error::RawStream {
                    problem: RawStreamProblem::PlainFileDiffersFromStream,
                    ..
                })
            ));
        }
        assert!(logical.exists());
    }

    #[test]
    fn list_raw_streams_lists_each_stream_once() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        fs::write(dir.join("claude_plain.jsonl"), lines(2)).unwrap();
        fs::write(dir.join("claude_plain.jsonl.lock"), b"").unwrap();
        fs::write(dir.join("claude_sealed.jsonl"), lines(40)).unwrap();
        seal_raw_stream_with_target(&dir.join("claude_sealed.jsonl"), TEST_FRAME_TARGET).unwrap();
        assert_eq!(
            list_raw_streams(dir).unwrap(),
            vec![
                dir.join("claude_plain.jsonl"),
                dir.join("claude_sealed.jsonl")
            ]
        );
    }

    #[test]
    fn sealed_file_without_seek_table_fails_to_open() {
        let bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        let paths = RawStreamPaths::for_logical(&logical).unwrap();
        let sealed = fs::read(paths.sealed(1)).unwrap();
        fs::write(paths.sealed(1), &sealed[..sealed.len() - 4]).unwrap();
        assert!(matches!(
            RawStreamReader::open(&logical),
            Err(Error::RawStream {
                problem: RawStreamProblem::SeekTableMissing,
                ..
            })
        ));
    }

    #[test]
    fn changed_frame_byte_fails_its_checksum() {
        let bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        let paths = RawStreamPaths::for_logical(&logical).unwrap();
        let mut file = File::open(paths.sealed(1)).unwrap();
        let table = read_seek_table(&mut file, &paths.sealed(1)).unwrap();
        let mut sealed = fs::read(paths.sealed(1)).unwrap();
        // The last byte of the first frame is part of its content checksum.
        let last = (table.frames[0].compressed_offset + u64::from(table.frames[0].compressed_size)
            - 1) as usize;
        sealed[last] ^= 0xff;
        fs::write(paths.sealed(1), sealed).unwrap();
        let mut out = Vec::new();
        assert!(RawStreamReader::open(&logical)
            .unwrap()
            .read_to_end(&mut out)
            .is_err());
    }

    #[test]
    fn sealed_stream_metadata_has_a_stable_identity_and_the_logical_size() {
        let bytes = lines(40);
        let (_temp, logical) = stream_with(&bytes);
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        let metadata = raw_stream_metadata(&logical).unwrap();
        assert_eq!(
            metadata.identity,
            Some(format!("raw-stream:{}", logical.display()))
        );
        assert_eq!(metadata.size, bytes.len() as u64);
        append(&logical, &lines(30));
        seal_raw_stream_with_target(&logical, TEST_FRAME_TARGET).unwrap();
        assert_eq!(
            raw_stream_metadata(&logical).unwrap().identity,
            metadata.identity
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn any_lines_survive_any_sequence_of_seals_and_appends(
            batches in proptest::collection::vec(proptest::collection::vec("[a-z0-9 {}:\",]{0,40}", 0..12), 1..5),
            frame_target in 1usize..200,
        ) {
            let temp = tempfile::tempdir().unwrap();
            let logical = temp.path().join("claude_prop.jsonl");
            let mut expected = Vec::new();
            for batch in batches {
                let chunk: Vec<u8> = batch.iter().map(|line| format!("{line}\n")).collect::<String>().into_bytes();
                append(&logical, &chunk);
                expected.extend_from_slice(&chunk);
                seal_raw_stream_with_target(&logical, frame_target).unwrap();
                prop_assert_eq!(read_all(&logical), expected.clone());
            }
            assert_every_line_reads_at_its_offset(&logical, &expected);
            prop_assert_eq!(logical_len(&logical).unwrap(), expected.len() as u64);
        }
    }
}

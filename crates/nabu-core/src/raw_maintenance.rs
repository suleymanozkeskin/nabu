//! Sealing and unsealing raw streams across a home (`nabu reclaim
//! --seal-raw`, `nabu raw unseal`). Each stream changes under its raw file
//! lock, the lock every appender takes, so no capture write interleaves.

use crate::{
    canonical_raw_path, init_home, list_raw_streams, lock_raw_file, raw_stream_physical_len,
    seal_raw_stream, unseal_raw_stream, Error, Result, SealOutcome, Tool, UnsealOutcome,
};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Whether `nabu reclaim` seals raw streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawSealing {
    /// Raw files stay as they are.
    Keep,
    /// Compress the complete frames of every stream (`--seal-raw`).
    Seal,
}

/// What reclaim did to the raw streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum RawSealOutcome {
    /// Reclaim ran without `--seal-raw`.
    NotRequested,
    Sealed(RawSealReport),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RawSealReport {
    /// Streams that got new compressed frames.
    pub streams_sealed: u64,
    /// Streams whose plain part holds no complete frame.
    pub streams_unchanged: u64,
    pub frames_added: u64,
    /// Uncompressed bytes moved into compressed frames.
    pub bytes_sealed: u64,
    /// Disk space (allocated blocks) of `raw/` before and after.
    pub raw_bytes_before: u64,
    pub raw_bytes_after: u64,
}

/// Subdirectory levels under `raw/`: one directory per tool.
const RAW_DIR_DEPTH: u32 = 1;

/// Seal every raw stream of the home, one at a time under its raw file lock.
pub(crate) fn seal_all_raw_streams(home: &Path) -> Result<RawSealReport> {
    let raw_dir = home.join("raw");
    let raw_bytes_before = crate::reclaim::allocated_bytes(&raw_dir, RAW_DIR_DEPTH)?;
    let (mut sealed, mut unchanged, mut frames, mut bytes) = (0, 0, 0, 0);
    for stream in all_raw_streams(home)? {
        let _raw_lock = lock_raw_file(&stream)?;
        let available = fs2::available_space(&raw_dir).map_err(|source| Error::Io {
            path: raw_dir.clone(),
            source,
        })?;
        ensure_seal_space(&stream, raw_stream_physical_len(&stream)?, available)?;
        match seal_raw_stream(&stream)? {
            SealOutcome::NothingToSeal => unchanged += 1,
            SealOutcome::Sealed {
                frames_added,
                bytes_sealed,
            } => {
                sealed += 1;
                frames += frames_added;
                bytes += bytes_sealed;
            }
        }
    }
    Ok(RawSealReport {
        streams_sealed: sealed,
        streams_unchanged: unchanged,
        frames_added: frames,
        bytes_sealed: bytes,
        raw_bytes_before,
        raw_bytes_after: crate::reclaim::allocated_bytes(&raw_dir, RAW_DIR_DEPTH)?,
    })
}

/// Which streams `nabu raw unseal` writes back to plain files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnsealScope {
    AllStreams,
    Session { tool: Tool, session_id: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct UnsealReport {
    pub streams_unsealed: u64,
    pub streams_already_plain: u64,
    /// Bytes written to plain files.
    pub bytes_written: u64,
}

/// Write the sealed streams of `scope` back to plain `<base>.jsonl` files,
/// one at a time under the raw file lock. The way back before running a nabu
/// version that cannot read sealed streams. Needs free disk space for the
/// uncompressed bytes of the largest stream at a time.
pub fn unseal_raw(home: &Path, scope: UnsealScope) -> Result<UnsealReport> {
    init_home(home)?;
    let streams = match scope {
        UnsealScope::AllStreams => all_raw_streams(home)?,
        UnsealScope::Session { tool, session_id } => {
            vec![canonical_raw_path(home, tool, &session_id)]
        }
    };
    let (mut unsealed, mut plain, mut bytes) = (0, 0, 0);
    for stream in streams {
        let _raw_lock = lock_raw_file(&stream)?;
        match unseal_raw_stream(&stream)? {
            UnsealOutcome::AlreadyPlain => plain += 1,
            UnsealOutcome::Unsealed { bytes: written } => {
                unsealed += 1;
                bytes += written;
            }
        }
    }
    Ok(UnsealReport {
        streams_unsealed: unsealed,
        streams_already_plain: plain,
        bytes_written: bytes,
    })
}

/// Pure space rule of one seal: the new generation is complete before the
/// old files are deleted, and in the worst case (no compression) it is as
/// large as the stream's current files. Fails with
/// [`Error::InsufficientDiskSpace`] before the stream changes.
fn ensure_seal_space(stream: &Path, current_file_bytes: u64, available_bytes: u64) -> Result<()> {
    match available_bytes >= current_file_bytes {
        true => Ok(()),
        false => Err(Error::InsufficientDiskSpace {
            path: stream.to_path_buf(),
            required_bytes: current_file_bytes,
            available_bytes,
        }),
    }
}

fn all_raw_streams(home: &Path) -> Result<Vec<PathBuf>> {
    let mut streams = Vec::new();
    for tool in Tool::all() {
        streams.extend(list_raw_streams(&home.join("raw").join(tool.as_str()))?);
    }
    Ok(streams)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seal_space_rule_needs_the_current_file_bytes() {
        let stream = Path::new("/home/raw/claude/claude_s.jsonl");
        assert!(ensure_seal_space(stream, 100, 100).is_ok());
        assert!(matches!(
            ensure_seal_space(stream, 100, 99),
            Err(Error::InsufficientDiskSpace {
                required_bytes: 100,
                available_bytes: 99,
                ..
            })
        ));
    }
}

//! The zstd seekable format for sealed raw streams.
//!
//! A sealed file is a sequence of independent zstd frames followed by a seek
//! table in a skippable frame, as the zstd seekable format specifies
//! (contrib/seekable_format in the zstd repository). A standard decoder such as
//! `zstd -dc` skips the skippable frame and outputs the original bytes.
//!
//! Each frame holds whole JSONL lines: a frame ends at the first line end at or
//! after the frame target, so reading one line decompresses one frame.

use crate::{Error, RawStreamProblem, Result};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Magic number of a zstd skippable frame (the seek table frame).
const SKIPPABLE_MAGIC: u32 = 0x184D_2A5E;
/// Magic number that ends a seek table.
const SEEKABLE_MAGIC: u32 = 0x8F92_EAB1;
/// Bytes of the seek table footer: number of frames (u32), descriptor (u8),
/// seekable magic (u32).
const SEEK_TABLE_FOOTER_LEN: u64 = 9;
/// Bytes of one seek table entry without checksum: compressed size (u32) and
/// decompressed size (u32).
const SEEK_TABLE_ENTRY_LEN: u64 = 8;
/// Bytes of a skippable frame header: magic (u32) and frame size (u32).
const SKIPPABLE_HEADER_LEN: u64 = 8;
/// zstd compression level of sealed frames.
const ZSTD_LEVEL: i32 = 3;
/// Uncompressed bytes a frame aims for: 1 MiB gave 8.9x on Claude raw
/// files, and one random line read decompresses one frame (about 0.4 ms).
pub(crate) const RAW_FRAME_TARGET_BYTES: usize = 1024 * 1024;

/// One frame: its place in the sealed file and in the logical stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SeekFrame {
    pub(crate) compressed_offset: u64,
    pub(crate) compressed_size: u32,
    pub(crate) logical_offset: u64,
    pub(crate) logical_size: u32,
}

impl SeekFrame {
    pub(crate) fn logical_end(&self) -> u64 {
        self.logical_offset + u64::from(self.logical_size)
    }
}

/// The frames of a sealed file in order; their logical ranges are contiguous
/// from 0. Only [`read_seek_table`] and [`append_frames`] build it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SeekTable {
    pub(crate) frames: Vec<SeekFrame>,
}

impl SeekTable {
    pub(crate) fn empty() -> Self {
        Self { frames: Vec::new() }
    }

    pub(crate) fn logical_len(&self) -> u64 {
        self.frames.last().map(SeekFrame::logical_end).unwrap_or(0)
    }

    /// Bytes of frame data before the seek table.
    pub(crate) fn compressed_len(&self) -> u64 {
        self.frames
            .last()
            .map(|frame| frame.compressed_offset + u64::from(frame.compressed_size))
            .unwrap_or(0)
    }

    /// Index of the frame that holds logical offset `offset`.
    pub(crate) fn frame_index_for(&self, offset: u64) -> Option<usize> {
        let index = self
            .frames
            .partition_point(|frame| frame.logical_end() <= offset);
        (index < self.frames.len()).then_some(index)
    }
}

/// Compress each chunk into one frame, write the frames to `out` after the
/// frames of `table`, and return the table with the new frames added. Does
/// not write the seek table.
pub(crate) fn append_frames(
    out: &mut impl Write,
    out_path: &Path,
    mut table: SeekTable,
    chunks: &[&[u8]],
) -> Result<SeekTable> {
    let io_error = |source| Error::Io {
        path: out_path.to_path_buf(),
        source,
    };
    let mut compressor = zstd::bulk::Compressor::new(ZSTD_LEVEL).map_err(io_error)?;
    // Each frame carries zstd's content checksum: every decompression
    // verifies the frame it reads.
    compressor.include_checksum(true).map_err(io_error)?;
    for chunk in chunks {
        let compressed = compressor.compress(chunk).map_err(io_error)?;
        let logical_size = u32::try_from(chunk.len())
            .map_err(|_| corrupt(out_path, RawStreamProblem::FrameTooLarge))?;
        let compressed_size = u32::try_from(compressed.len())
            .map_err(|_| corrupt(out_path, RawStreamProblem::FrameTooLarge))?;
        out.write_all(&compressed).map_err(io_error)?;
        let frame = SeekFrame {
            compressed_offset: table.compressed_len(),
            compressed_size,
            logical_offset: table.logical_len(),
            logical_size,
        };
        table.frames.push(frame);
    }
    Ok(table)
}

/// Write the seek table of `table` as a skippable frame.
pub(crate) fn write_seek_table(
    out: &mut impl Write,
    out_path: &Path,
    table: &SeekTable,
) -> Result<()> {
    let frame_count = u32::try_from(table.frames.len())
        .map_err(|_| corrupt(out_path, RawStreamProblem::FrameTooLarge))?;
    let content_len = u64::from(frame_count) * SEEK_TABLE_ENTRY_LEN + SEEK_TABLE_FOOTER_LEN;
    let content_len = u32::try_from(content_len)
        .map_err(|_| corrupt(out_path, RawStreamProblem::FrameTooLarge))?;
    let mut bytes = Vec::with_capacity(content_len as usize + SKIPPABLE_HEADER_LEN as usize);
    bytes.extend_from_slice(&SKIPPABLE_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&content_len.to_le_bytes());
    for frame in &table.frames {
        bytes.extend_from_slice(&frame.compressed_size.to_le_bytes());
        bytes.extend_from_slice(&frame.logical_size.to_le_bytes());
    }
    bytes.extend_from_slice(&frame_count.to_le_bytes());
    // Descriptor: no per-frame checksums.
    bytes.push(0);
    bytes.extend_from_slice(&SEEKABLE_MAGIC.to_le_bytes());
    out.write_all(&bytes).map_err(|source| Error::Io {
        path: out_path.to_path_buf(),
        source,
    })
}

/// Read and check the seek table at the end of a sealed file. The frame
/// sizes must add up to the bytes before the table.
pub(crate) fn read_seek_table(file: &mut File, path: &Path) -> Result<SeekTable> {
    let file_len = file
        .metadata()
        .map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if file_len < SEEK_TABLE_FOOTER_LEN + SKIPPABLE_HEADER_LEN {
        return Err(corrupt(path, RawStreamProblem::SeekTableMissing));
    }
    let footer = read_exact_at(file, path, file_len - SEEK_TABLE_FOOTER_LEN, 9)?;
    let frame_count = u32::from_le_bytes([footer[0], footer[1], footer[2], footer[3]]);
    let descriptor = footer[4];
    let magic = u32::from_le_bytes([footer[5], footer[6], footer[7], footer[8]]);
    if magic != SEEKABLE_MAGIC || descriptor != 0 {
        return Err(corrupt(path, RawStreamProblem::SeekTableMissing));
    }
    let table_len = SKIPPABLE_HEADER_LEN
        + u64::from(frame_count) * SEEK_TABLE_ENTRY_LEN
        + SEEK_TABLE_FOOTER_LEN;
    if table_len > file_len {
        return Err(corrupt(path, RawStreamProblem::SeekTableTruncated));
    }
    let table_bytes = read_exact_at(file, path, file_len - table_len, table_len as usize)?;
    let header_magic = u32::from_le_bytes([
        table_bytes[0],
        table_bytes[1],
        table_bytes[2],
        table_bytes[3],
    ]);
    if header_magic != SKIPPABLE_MAGIC {
        return Err(corrupt(path, RawStreamProblem::SeekTableTruncated));
    }
    let mut table = SeekTable::empty();
    let (entries, _) = table_bytes[SKIPPABLE_HEADER_LEN as usize..]
        .as_chunks::<{ SEEK_TABLE_ENTRY_LEN as usize }>();
    for entry in entries.iter().take(frame_count as usize) {
        let frame = SeekFrame {
            compressed_offset: table.compressed_len(),
            compressed_size: u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]),
            logical_offset: table.logical_len(),
            logical_size: u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]),
        };
        table.frames.push(frame);
    }
    if table.compressed_len() != file_len - table_len {
        return Err(corrupt(path, RawStreamProblem::SeekTableTruncated));
    }
    Ok(table)
}

/// Decompress one frame. Its output must have the size the seek table states.
pub(crate) fn read_frame(file: &mut File, path: &Path, frame: &SeekFrame) -> Result<Vec<u8>> {
    let compressed = read_exact_at(
        file,
        path,
        frame.compressed_offset,
        frame.compressed_size as usize,
    )?;
    let bytes = zstd::bulk::decompress(&compressed, frame.logical_size as usize)
        .map_err(|_| corrupt(path, RawStreamProblem::FrameUnreadable))?;
    if bytes.len() != frame.logical_size as usize {
        return Err(corrupt(path, RawStreamProblem::FrameUnreadable));
    }
    Ok(bytes)
}

/// Copy the compressed bytes of every frame of `table` from `source` to `out`.
pub(crate) fn copy_frames(
    source: &mut File,
    source_path: &Path,
    table: &SeekTable,
    out: &mut impl Write,
    out_path: &Path,
) -> Result<()> {
    source.seek(SeekFrom::Start(0)).map_err(|error| Error::Io {
        path: source_path.to_path_buf(),
        source: error,
    })?;
    let mut frames = source.take(table.compressed_len());
    let copied = std::io::copy(&mut frames, out).map_err(|error| Error::Io {
        path: out_path.to_path_buf(),
        source: error,
    })?;
    match copied == table.compressed_len() {
        true => Ok(()),
        false => Err(corrupt(source_path, RawStreamProblem::SeekTableTruncated)),
    }
}

fn read_exact_at(file: &mut File, path: &Path, offset: u64, len: usize) -> Result<Vec<u8>> {
    let io_error = |source| Error::Io {
        path: path.to_path_buf(),
        source,
    };
    file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
    let mut bytes = vec![0; len];
    file.read_exact(&mut bytes).map_err(io_error)?;
    Ok(bytes)
}

pub(crate) fn corrupt(path: &Path, problem: RawStreamProblem) -> Error {
    Error::RawStream {
        path: path.to_path_buf(),
        problem,
    }
}

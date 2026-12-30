//! Where the data of a dataset is in the file.

use super::{
    SERIAL_BYTES,
    chunks::{Chunks, Location},
    file::{OpenFile, duplicate_handle},
    output::{Output, copy},
};
use crate::{driver, state::Snapshot};
use anndata::backend::{advise_huge_pages, run_isolated};
use bytemuck::Pod;
use hdf5::{
    dataset::{Dataset, Layout},
    file::FileDriver,
};
use ndarray::{Array, Dimension, IxDyn};
use rayon::prelude::*;
use std::{any::TypeId, mem::MaybeUninit, ops::Range};

/// Bytes per task in a contiguous dataset.
const CONTIGUOUS_BLOCK: usize = 1024 * 1024;

/// Picked rows closer than this are one read.
const MAX_GAP: usize = 16 * 1024;

/// Location and encoding of a dataset. Valid until it changes.
pub(super) struct Source {
    pub(super) dataset: Dataset,
    pub(super) kind: TypeId,
    shape: Vec<usize>,
    pub(super) storage: Storage,
}

pub(super) enum Storage {
    Contiguous { offset: u64 },
    Chunked(Chunks),
}

impl Source {
    pub(super) fn locate(
        dataset: &Dataset,
        snapshot: Snapshot,
        kind: TypeId,
        item: usize,
    ) -> Option<Self> {
        // Keeps the file from being closed.
        let _guard = hdf5_sys::LOCK.lock();

        let file = dataset.file().ok()?;
        let access = file.access_plist().ok()?;
        let has_descriptor =
            || driver::is_used_for(&file) || matches!(access.get_driver(), Ok(FileDriver::Sec2));
        if file.userblock() != 0 || !has_descriptor() {
            return None;
        }
        // Flushing a dataset skips the page buffer.
        if !file.is_read_only() && access.get_page_buffer_size().ok()?.buf_size > 0 {
            return None;
        }
        snapshot.flush(dataset)?;

        let shape = dataset.shape();
        let storage = match dataset.layout() {
            Layout::Contiguous => Storage::Contiguous {
                offset: dataset.offset()?,
            },
            Layout::Chunked => Storage::Chunked(Chunks::locate(dataset, &shape, item)?),
            _ => return None,
        };
        let source = Self {
            dataset: dataset.clone(),
            kind,
            shape,
            storage,
        };
        if let Storage::Chunked(chunks) = &source.storage {
            let file_size = source.open(snapshot)?.size()?;
            let in_file = |x: &Location| {
                x.offset
                    .checked_add(x.size as u64)
                    .is_some_and(|end| end <= file_size)
            };
            if !chunks.locations.iter().all(in_file) {
                return None;
            }
        }
        Some(source)
    }

    /// Opened per read, to save file descriptors.
    pub(super) fn open<'a>(&self, snapshot: Snapshot<'a>) -> Option<OpenFile<'a>> {
        let _guard = hdf5_sys::LOCK.lock();
        let file = duplicate_handle(&self.dataset.file().ok()?)?;
        Some(OpenFile { file, snapshot })
    }

    /// The snapshot must have the change count this was located with.
    pub(super) fn read<T: Pod, D: Dimension>(
        &self,
        snapshot: Snapshot,
        rows: &[Range<usize>],
    ) -> Option<Array<T, D>> {
        let n = *self.shape.first()?;
        if rows.iter().any(|x| x.start > x.end || x.end > n) {
            return None;
        }
        let mut shape = self.shape.clone();
        shape[0] = rows.iter().map(ExactSizeIterator::len).sum();
        let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
        if len == 0 {
            return None;
        }
        let data = self.read_vec(&self.open(snapshot)?, rows, len)?;
        Array::from_shape_vec(IxDyn(&shape), data)
            .ok()?
            .into_dimensionality()
            .ok()
    }

    /// `rows` must not be empty and have `len` items.
    pub(super) fn read_vec<T: Pod>(
        &self,
        file: &OpenFile,
        rows: &[Range<usize>],
        len: usize,
    ) -> Option<Vec<T>> {
        let mut data = Vec::with_capacity(len);
        let memory: &mut [MaybeUninit<T>] = &mut data.spare_capacity_mut()[..len];
        advise_huge_pages(memory);
        // SAFETY: same memory, as uninitialised bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(memory.as_mut_ptr().cast(), size_of_val(memory))
        };
        self.read_into(file, rows, bytes)?;
        // SAFETY: fully written on success, `T` is `Pod`.
        unsafe { data.set_len(len) };
        Some(data)
    }

    fn read_into(
        &self,
        file: &OpenFile,
        rows: &[Range<usize>],
        out: &mut [MaybeUninit<u8>],
    ) -> Option<()> {
        let [rows] = rows else {
            return self.pick_into(file, rows, out);
        };
        let rows = rows.clone();
        match &self.storage {
            Storage::Contiguous { offset } => {
                let row_bytes = out.len() / rows.len();
                let start = offset + (rows.start * row_bytes) as u64;
                if out.len() <= SERIAL_BYTES {
                    return file.read_into(start, out);
                }
                run_isolated(|| {
                    out.par_chunks_mut(CONTIGUOUS_BLOCK)
                        .enumerate()
                        .try_for_each(|(i, block)| {
                            file.read_into(start + (i * CONTIGUOUS_BLOCK) as u64, block)
                        })
                })
            }
            Storage::Chunked(chunks) => chunks.read_rows(file, rows, out),
        }
    }

    /// Many ranges: read each place in the file once.
    fn pick_into(
        &self,
        file: &OpenFile,
        rows: &[Range<usize>],
        out: &mut [MaybeUninit<u8>],
    ) -> Option<()> {
        let n_rows: usize = rows.iter().map(ExactSizeIterator::len).sum();
        let row_bytes = out.len() / n_rows;
        let out = Output::new(out);
        let offset = match &self.storage {
            Storage::Contiguous { offset } => *offset,
            Storage::Chunked(chunks) => return chunks.pick_rows(file, rows, row_bytes, &out),
        };

        let picks = to_picks(rows, (CONTIGUOUS_BLOCK / row_bytes).max(1), row_bytes);
        let mut parts: Vec<(Range<usize>, Range<usize>)> = Vec::new();
        for (i, x) in picks.iter().enumerate() {
            let (start, end) = (x.rows.start * row_bytes, x.rows.end * row_bytes);
            match parts.last_mut() {
                Some((bytes, picks))
                    if start <= bytes.end + MAX_GAP && end <= bytes.start + CONTIGUOUS_BLOCK =>
                {
                    bytes.end = bytes.end.max(end);
                    picks.end = i + 1;
                }
                _ => parts.push((start..end, i..i + 1)),
            }
        }
        let read = |buffer: &mut Vec<u8>, (bytes, places): &(Range<usize>, Range<usize>)| {
            let start = offset + bytes.start as u64;
            // SAFETY: picks have separate places.
            let place = |x: &Pick| unsafe { out.part(x.to..x.to + x.rows.len() * row_bytes) };
            if let [pick] = &picks[places.clone()] {
                return file.read_into(start, place(pick));
            }
            file.read(start, bytes.len(), buffer)?;
            for x in &picks[places.clone()] {
                let start = x.rows.start * row_bytes - bytes.start;
                copy(&buffer[start..][..x.rows.len() * row_bytes], place(x));
            }
            Some(())
        };
        if out.len <= SERIAL_BYTES {
            let mut buffer = Vec::new();
            return parts.iter().try_for_each(|x| read(&mut buffer, x));
        }
        run_isolated(|| parts.par_iter().try_for_each_init(Vec::new, read))
    }
}

/// Picked rows next to each other.
pub(super) struct Pick {
    pub(super) rows: Range<usize>,
    /// First byte in the output.
    pub(super) to: usize,
}

/// Cut `rows` at multiples of `size`, in the order of the file.
pub(super) fn to_picks(rows: &[Range<usize>], size: usize, row_bytes: usize) -> Vec<Pick> {
    let mut picks = Vec::with_capacity(rows.len());
    let mut to = 0;
    for rows in rows {
        let mut start = rows.start;
        while start < rows.end {
            let end = rows.end.min((start / size + 1) * size);
            let rows = start..end;
            picks.push(Pick { rows, to });
            to += (end - start) * row_bytes;
            start = end;
        }
    }
    picks.sort_by_key(|x| x.rows.start);
    picks
}

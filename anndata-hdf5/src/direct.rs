//! Parallel reads that bypass `H5Dread`.
//!
//! - HDF5 only gives the chunk locations.
//! - Chunks are read and decoded in parallel, into the output buffer.
//! - `None` means unsupported, failed or changed meanwhile: use `H5Dread`.
#![allow(
    clippy::single_range_in_vec_init,
    reason = "a list of row ranges, often only one"
)]

use std::any::TypeId;
use std::fs::File;
use std::io::ErrorKind;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::os::fd::{AsRawFd, BorrowedFd};
use std::sync::{Arc, Mutex};

use anndata::backend::{MIN_HUGE_PAGES_BYTES, advise_huge_pages, run_isolated};
use anndata::data::utils::to_usize;
use bytemuck::Pod;
use hdf5::dataset::{Dataset, Layout};
use hdf5::datatype::Datatype;
use hdf5::file::FileDriver;
use hdf5::filters::Filter;
use hdf5::types::TypeDescriptor;
use hdf5::{Dataspace, H5Type, Selection};
use libdeflater::Decompressor;
use ndarray::{Array, Dimension, IxDyn};
use rayon::prelude::*;

use crate::{
    journal,
    state::{DatasetState, Snapshot},
};

/// Smaller datasets are faster with `H5Dread`.
const MIN_BYTES: usize = 64 * 1024;
const MIN_STRINGS: usize = 256;
/// Bytes per task in a contiguous dataset.
const CONTIGUOUS_BLOCK: usize = 1024 * 1024;
/// Picked rows closer than this are one read.
const MAX_GAP: usize = 16 * 1024;
/// Largest read without other threads, unless it has to be decoded.
const SERIAL_BYTES: usize = 1024 * 1024;
const SERIAL_BYTES_FILTERED: usize = 128 * 1024;
/// Decoded bytes kept per dataset for the next read.
const MAX_KEPT_BYTES: usize = 8 * 1024 * 1024;

pub(crate) fn read<T: H5Type + Pod, D: Dimension>(
    dataset: &Dataset,
    state: &DatasetState,
) -> Option<Array<T, D>> {
    let snapshot = state.snapshot()?;
    let shape = dataset.shape();
    let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if len.checked_mul(size_of::<T>())? < MIN_BYTES || !stores::<T>(dataset)? {
        return None;
    }
    let source = Source::locate(dataset, snapshot, TypeId::of::<T>(), size_of::<T>())?;
    source.read(snapshot, &[0..shape[0]])
}

/// Read ranges of rows, one after the other. Chunk locations are kept for further reads.
pub(crate) fn read_rows<T: H5Type + Pod, D: Dimension>(
    dataset: &Dataset,
    state: &DatasetState,
    rows: &[Range<usize>],
) -> Option<Array<T, D>> {
    let snapshot = state.snapshot()?;
    let span = rows.iter().map(|x| x.start).min()?..rows.iter().map(|x| x.end).max()?;
    let source = state
        .found
        .lock()
        .ok()?
        .source::<T>(dataset, snapshot, &span)?;
    source.read(snapshot, rows)
}

/// What is known about a dataset from earlier reads.
#[derive(Default)]
pub(crate) struct Found {
    /// Change count at the last read.
    last_read: u64,
    /// Change count when located, and the location if readable directly.
    source: Option<(u64, Option<Arc<Source>>)>,
}

impl Found {
    pub(crate) fn dataset(&self) -> Option<Dataset> {
        let (_, source) = self.source.as_ref()?;
        Some(source.as_ref()?.dataset.clone())
    }

    fn source<T: H5Type + Pod>(
        &mut self,
        dataset: &Dataset,
        snapshot: Snapshot,
        rows: &Range<usize>,
    ) -> Option<Arc<Source>> {
        let count = snapshot.count();
        let is_known = self.source.as_ref().is_some_and(|x| x.0 == count);
        if !is_known {
            // Changed since the last small read: `H5Dread` is faster.
            let is_first = std::mem::replace(&mut self.last_read, count) != count;
            let row_size: usize = dataset.shape().iter().skip(1).product();
            if is_first && rows.len() * row_size * size_of::<T>() < SERIAL_BYTES {
                return None;
            }
            if !stores::<T>(dataset)? {
                return None;
            }
            // Close the old one first.
            self.source = None;
            let source = Source::locate(dataset, snapshot, TypeId::of::<T>(), size_of::<T>());
            self.source = Some((count, source.map(Arc::new)));
        }
        let source = self.source.as_ref()?.1.as_ref()?;
        (source.kind == TypeId::of::<T>()).then(|| source.clone())
    }
}

/// `H5Dread` into memory that is quick to fill. `None` for small reads.
pub(crate) fn read_large<T: H5Type + Pod, D: Dimension>(
    dataset: &Dataset,
    selection: Selection,
) -> Option<Array<T, D>> {
    let is_large = dataset.size().checked_mul(size_of::<T>())? >= MIN_HUGE_PAGES_BYTES;
    // Points still need reshaping.
    if !is_large || matches!(selection, Selection::Points(_)) {
        return None;
    }
    let shape = selection.out_shape(dataset.shape()).ok()?;
    let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if len.checked_mul(size_of::<T>())? < MIN_HUGE_PAGES_BYTES || !stores::<T>(dataset)? {
        return None;
    }
    let mut data: Vec<T> = Vec::with_capacity(len);
    advise_huge_pages(data.spare_capacity_mut());

    let in_file = dataset.space().ok()?.select(selection).ok()?;
    let in_memory = Dataspace::try_new(&shape).ok()?;
    let datatype = Datatype::from_type::<T>().ok()?;
    if in_file.selection_size() != len {
        return None;
    }
    let status = {
        let _guard = hdf5_sys::LOCK.lock();
        // SAFETY: ids are valid, `data` has room for the selection.
        unsafe {
            hdf5_sys::h5d::H5Dread(
                dataset.id(),
                datatype.id(),
                in_memory.id(),
                in_file.id(),
                hdf5_sys::h5p::H5P_DEFAULT,
                data.as_mut_ptr().cast(),
            )
        }
    };
    if status < 0 {
        return None;
    }
    // SAFETY: fully written, `T` is `Pod`.
    unsafe { data.set_len(len) };
    Array::from_shape_vec(IxDyn(&shape), data)
        .ok()?
        .into_dimensionality()
        .ok()
}

/// Whether the file stores `T` as in memory.
fn stores<T: H5Type>(dataset: &Dataset) -> Option<bool> {
    Some(dataset.dtype().ok()? == Datatype::from_type::<T>().ok()?)
}

/// Read variable-length strings, each global heap collection once.
pub(crate) fn read_strings<D: Dimension>(
    dataset: &Dataset,
    state: &DatasetState,
) -> Option<Array<String, D>> {
    // Collections are shared by the whole file.
    let snapshot = state.file_snapshot()?;
    let shape = dataset.shape();
    let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if len < MIN_STRINGS {
        return None;
    }
    let is_string = matches!(
        dataset.dtype().ok()?.to_descriptor().ok()?,
        TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii
    );
    let sizes = dataset.file().ok()?.create_plist().ok()?.sizes();
    if !is_string || usize::from(sizes.sizeof_addr) != 8 || usize::from(sizes.sizeof_size) != 8 {
        return None;
    }
    let source = Source::locate(dataset, snapshot, TypeId::of::<HeapRef>(), HeapRef::SIZE)?;
    let file = source.open(snapshot)?;
    let refs: Vec<[u8; HeapRef::SIZE]> = source.read_vec(&file, &[0..shape[0]], len)?;
    let refs: Vec<HeapRef> = refs.iter().map(HeapRef::parse).collect::<Option<_>>()?;

    // By collection, to hold one at a time.
    let mut order: Vec<usize> = (0..len).filter(|&i| refs[i].len > 0).collect();
    order.sort_by_key(|&i| refs[i].collection);
    let mut strings = vec![String::new(); len];
    let mut collection = HeapCollection::default();
    for group in order.chunk_by(|&a, &b| refs[a].collection == refs[b].collection) {
        collection.load(&file, refs[group[0]].collection)?;
        for &i in group {
            collection.string(&refs[i])?.clone_into(&mut strings[i]);
        }
    }
    Array::from_shape_vec(IxDyn(&shape), strings)
        .ok()?
        .into_dimensionality()
        .ok()
}

/// Length and location of a string.
struct HeapRef {
    len: usize,
    collection: u64,
    index: usize,
}

impl HeapRef {
    const SIZE: usize = 16;

    fn parse(bytes: &[u8; Self::SIZE]) -> Option<Self> {
        Some(Self {
            len: u32::from_le_bytes(bytes[..4].try_into().ok()?) as usize,
            collection: u64::from_le_bytes(bytes[4..12].try_into().ok()?),
            index: u32::from_le_bytes(bytes[12..].try_into().ok()?) as usize,
        })
    }
}

/// A global heap collection.
#[derive(Default)]
struct HeapCollection {
    bytes: Vec<u8>,
    /// Position and size by object index.
    objects: Vec<(usize, usize)>,
}

impl HeapCollection {
    /// Header size of a collection and of an object.
    const HEADER: usize = 16;

    fn load(&mut self, file: &OpenFile, offset: u64) -> Option<()> {
        file.read(offset, Self::HEADER, &mut self.bytes)?;
        let header: [u8; Self::HEADER] = self.bytes[..].try_into().ok()?;
        let size = u64::from_le_bytes(header[8..].try_into().ok()?);
        let available = file.size()?.checked_sub(offset)?;
        if &header[..5] != b"GCOL\x01" || size > available {
            return None;
        }
        file.read(offset, usize::try_from(size).ok()?, &mut self.bytes)?;

        self.objects.clear();
        let mut start = Self::HEADER;
        while let Some(header) = self.bytes.get(start..start + Self::HEADER) {
            let index = u16::from_le_bytes(header[..2].try_into().ok()?) as usize;
            let size = u64::from_le_bytes(header[8..].try_into().ok()?);
            // Free space at the end.
            if index == 0 {
                break;
            }
            let size = usize::try_from(size).ok()?;
            if self.objects.len() <= index {
                self.objects.resize(index + 1, (0, 0));
            }
            start += Self::HEADER;
            self.objects[index] = (start, size);
            start = start.checked_add(size.checked_next_multiple_of(8)?)?;
            if start > self.bytes.len() {
                return None;
            }
        }
        Some(())
    }

    fn string(&self, reference: &HeapRef) -> Option<&str> {
        let &(start, size) = self.objects.get(reference.index)?;
        if reference.len > size {
            return None;
        }
        let bytes = &self.bytes[start..start + reference.len];
        // `H5Dread` also stops at the first NUL.
        let end = bytes.iter().position(|&x| x == 0).unwrap_or(bytes.len());
        std::str::from_utf8(&bytes[..end]).ok()
    }
}

/// Location and encoding of a dataset. Valid until it changes.
struct Source {
    dataset: Dataset,
    kind: TypeId,
    shape: Vec<usize>,
    storage: Storage,
}

enum Storage {
    Contiguous { offset: u64 },
    Chunked(Chunks),
}

struct Chunks {
    /// Row-major in the chunk grid.
    locations: Vec<Location>,
    /// Chunks per band. A band is one row of the chunk grid.
    per_band: usize,
    chunk_bytes: usize,
    grid: Grid,
    filters: Vec<Codec>,
    kept: Mutex<Kept>,
}

/// Decoded bands for the next read.
#[derive(Default)]
struct Kept {
    end: usize,
    bands: Vec<Band>,
}

#[derive(Clone, Copy)]
struct Location {
    offset: u64,
    size: usize,
    /// Bit `i`: filter `i` was skipped.
    skipped: u32,
}

struct Grid {
    shape: Vec<usize>,
    chunk: Vec<usize>,
    item: usize,
}

struct Band {
    index: usize,
    bytes: Vec<u8>,
}

/// The needed rows of a band and their destination.
struct Piece<'a> {
    band: usize,
    rows: Range<usize>,
    out: Output<'a>,
}

/// Uninitialised memory that several threads write to.
struct Output<'a> {
    start: *mut MaybeUninit<u8>,
    len: usize,
    memory: PhantomData<&'a mut [MaybeUninit<u8>]>,
}

// SAFETY: a mutable slice, only handed out by `part`.
unsafe impl Send for Output<'_> {}
unsafe impl Sync for Output<'_> {}

impl<'a> Output<'a> {
    fn new(memory: &'a mut [MaybeUninit<u8>]) -> Self {
        Self {
            start: memory.as_mut_ptr(),
            len: memory.len(),
            memory: PhantomData,
        }
    }

    fn sub(&self, range: Range<usize>) -> Output<'_> {
        assert!(range.start <= range.end && range.end <= self.len);
        Output {
            // SAFETY: within the slice.
            start: unsafe { self.start.add(range.start) },
            len: range.len(),
            memory: PhantomData,
        }
    }

    /// # Safety
    /// Parts in use must not overlap.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, range: Range<usize>) -> &mut [MaybeUninit<u8>] {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: within the slice, the caller rules out overlaps.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(range.start), range.len()) }
    }
}

#[derive(Clone, Copy)]
enum Codec {
    Deflate,
    Shuffle(usize),
    Blosc,
}

#[derive(Default)]
struct Scratch {
    stored: Vec<u8>,
    partial: Vec<u8>,
    chunk: Vec<u8>,
    inflate: Option<Decompressor>,
}

/// File descriptor for one read.
struct OpenFile<'a> {
    file: File,
    snapshot: Snapshot<'a>,
}

impl OpenFile<'_> {
    fn size(&self) -> Option<u64> {
        Some(self.file.metadata().ok()?.len())
    }

    /// Fill `out`. Fails if the file changed since the snapshot.
    fn read_into(&self, mut offset: u64, mut out: &mut [MaybeUninit<u8>]) -> Option<()> {
        // Some systems refuse more than 2 GiB at once.
        const MAX_BYTES: usize = 1 << 30;
        while !out.is_empty() {
            let n = out.len().min(MAX_BYTES);
            let position = offset.try_into().ok()?;
            let file = self.file.as_raw_fd();
            // SAFETY: the descriptor is open, `out` has room for `n` bytes.
            let n = unsafe { libc::pread(file, out.as_mut_ptr().cast(), n, position) };
            match usize::try_from(n) {
                Ok(0) => return None,
                Ok(n) => {
                    offset += n as u64;
                    out = &mut out[n..];
                }
                Err(_) if std::io::Error::last_os_error().kind() == ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
        self.snapshot.is_current().then_some(())
    }

    fn read(&self, offset: u64, size: usize, out: &mut Vec<u8>) -> Option<()> {
        out.clear();
        out.reserve(size);
        self.read_into(offset, &mut out.spare_capacity_mut()[..size])?;
        // SAFETY: fully written.
        unsafe { out.set_len(size) };
        Some(())
    }
}

impl Source {
    fn locate(dataset: &Dataset, snapshot: Snapshot, kind: TypeId, item: usize) -> Option<Self> {
        // Keeps the file from being closed.
        let _guard = hdf5_sys::LOCK.lock();

        let file = dataset.file().ok()?;
        let access = file.access_plist().ok()?;
        let has_descriptor =
            || journal::is_used_for(&file) || matches!(access.get_driver(), Ok(FileDriver::Sec2));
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
    fn open<'a>(&self, snapshot: Snapshot<'a>) -> Option<OpenFile<'a>> {
        let _guard = hdf5_sys::LOCK.lock();
        let file = duplicate_handle(&self.dataset.file().ok()?)?;
        Some(OpenFile { file, snapshot })
    }

    /// The snapshot must have the change count this was located with.
    fn read<T: Pod, D: Dimension>(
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
    fn read_vec<T: Pod>(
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
struct Pick {
    rows: Range<usize>,
    /// First byte in the output.
    to: usize,
}

/// Cut `rows` at multiples of `size`, in the order of the file.
fn to_picks(rows: &[Range<usize>], size: usize, row_bytes: usize) -> Vec<Pick> {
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

impl Chunks {
    fn locate(dataset: &Dataset, shape: &[usize], item: usize) -> Option<Self> {
        let chunk = dataset.chunk()?;
        if chunk.len() != shape.len() || chunk.contains(&0) {
            return None;
        }
        // `Dataset::filters` returns none if one is unknown.
        let filters = dataset
            .create_plist()
            .ok()?
            .get_filters()
            .ok()?
            .iter()
            .map(|filter| match filter {
                Filter::Deflate(_) => Some(Codec::Deflate),
                Filter::Shuffle => Some(Codec::Shuffle(item)),
                Filter::Blosc(..) => Some(Codec::Blosc),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        if filters.len() > 2 || stores_partial_chunks_unfiltered(dataset)? {
            return None;
        }

        let grid_shape: Vec<usize> = shape
            .iter()
            .zip(&chunk)
            .map(|(&n, &c)| n.div_ceil(c))
            .collect();
        let n_chunks = grid_shape.iter().product();
        let mut slots: Vec<Option<Location>> = vec![None; n_chunks];
        let mut valid = true;
        dataset
            .chunks_visit(|info| {
                let mut index = Some(0);
                for ((&start, &c), &n) in info.offset.iter().zip(&chunk).zip(&grid_shape) {
                    let start = to_usize(start);
                    let position = start / c;
                    index = index
                        .filter(|_| start.is_multiple_of(c) && position < n)
                        .map(|i| i * n + position);
                }
                let location = Location {
                    offset: info.addr,
                    size: to_usize(info.size),
                    skipped: info.filter_mask,
                };
                let is_new = index.is_some_and(|i| slots[i].replace(location).is_none());
                valid &= is_new;
                0
            })
            .ok()?;
        // Unwritten chunks have no location.
        let locations = slots.into_iter().collect::<Option<Vec<_>>>()?;
        if !valid {
            return None;
        }

        Some(Self {
            locations,
            per_band: grid_shape[1..].iter().product(),
            chunk_bytes: chunk.iter().product::<usize>().checked_mul(item)?,
            grid: Grid {
                shape: shape.to_vec(),
                chunk,
                item,
            },
            filters,
            kept: Mutex::default(),
        })
    }

    fn read_rows(
        &self,
        file: &OpenFile,
        rows: Range<usize>,
        out: &mut [MaybeUninit<u8>],
    ) -> Option<()> {
        let row_bytes = out.len() / rows.len();
        let (size, total) = (self.grid.chunk[0], self.grid.shape[0]);
        let (first, last) = (rows.start / size, (rows.end - 1) / size);
        let used = |band: usize| {
            let start = band * size;
            rows.start.max(start) - start..rows.end.min(start + size) - start
        };
        if self.filters.is_empty() {
            let mut rest = out;
            let pieces = (first..=last).map(|band| {
                let rows = used(band);
                let (out, tail) = std::mem::take(&mut rest).split_at_mut(rows.len() * row_bytes);
                rest = tail;
                let out = Output::new(out);
                Piece { band, rows, out }
            });
            return self.read_pieces(file, &pieces.collect::<Vec<_>>(), SERIAL_BYTES);
        }

        let max_kept = MAX_KEPT_BYTES.max(out.len()) / (size * row_bytes).max(1);
        let mut kept = std::mem::take(&mut *self.kept.lock().ok()?);
        let is_next = rows.start > 0 && rows.start == kept.end;
        if !is_next {
            // Drop bands outside this read.
            kept.bands.retain(|x| (first..=last).contains(&x.index));
        }

        // Copy kept bands, collect the others.
        let mut rest = out;
        let mut pieces = Vec::with_capacity(last - first + 1);
        let mut unfinished = None;
        for band in first..=last {
            let rows = used(band);
            let bytes = rows.start * row_bytes..rows.end * row_bytes;
            let (out, tail) = std::mem::take(&mut rest).split_at_mut(bytes.len());
            rest = tail;
            if let Some(band) = kept.bands.iter().find(|x| x.index == band) {
                copy(&band.bytes[bytes], out);
            } else if band == last && rows.end < size.min(total - band * size) && max_kept > 0 {
                unfinished = Some((bytes, out));
            } else {
                let out = Output::new(out);
                pieces.push(Piece { band, rows, out });
            }
        }

        // Keep the last band if partly needed, and more after small reads.
        let mut n_ahead = 0;
        let n_missing = pieces.len() + usize::from(unfinished.is_some());
        if is_next && n_missing > 0 {
            let n_tasks = rayon::current_num_threads().div_ceil(self.per_band);
            n_ahead = n_tasks.saturating_sub(n_missing);
            n_ahead = n_ahead.min(max_kept.saturating_sub(1));
        }
        let ahead = (last + 1..total.div_ceil(size)).take(n_ahead);
        let mut decoded: Vec<(usize, usize, Vec<u8>)> = unfinished
            .is_some()
            .then_some(last)
            .into_iter()
            .chain(ahead)
            .map(|band| {
                let n = size.min(total - band * size);
                (band, n, Vec::with_capacity(n * row_bytes))
            })
            .collect();
        pieces.extend(decoded.iter_mut().map(|(band, n, bytes)| Piece {
            band: *band,
            rows: 0..*n,
            out: Output::new(&mut bytes.spare_capacity_mut()[..*n * row_bytes]),
        }));
        self.read_pieces(file, &pieces, SERIAL_BYTES_FILTERED)?;
        drop(pieces);

        kept.end = rows.end;
        kept.bands
            .extend(decoded.into_iter().map(|(index, n, mut bytes)| {
                // SAFETY: fully written by `read_pieces`.
                unsafe { bytes.set_len(n * row_bytes) };
                Band { index, bytes }
            }));
        if let Some((bytes, out)) = unfinished {
            let band = kept.bands.iter().find(|x| x.index == last)?;
            copy(&band.bytes[bytes], out);
        }
        // Drop finished bands.
        kept.bands
            .retain(|x| x.index * size >= rows.end || x.index == last);
        if rows.end == total.min((last + 1) * size) {
            kept.bands.retain(|x| x.index != last);
        }
        *self.kept.lock().ok()? = kept;
        Some(())
    }

    /// Read many ranges of rows: each chunk once.
    fn pick_rows(
        &self,
        file: &OpenFile,
        rows: &[Range<usize>],
        row_bytes: usize,
        out: &Output,
    ) -> Option<()> {
        let size = self.grid.chunk[0];
        let picks = to_picks(rows, size, row_bytes);
        let bands: Vec<&[Pick]> = picks
            .chunk_by(|a, b| a.rows.start / size == b.rows.start / size)
            .collect();
        let read = |scratch: &mut Scratch, i: usize| {
            let (picks, i) = (bands[i / self.per_band], i % self.per_band);
            let band = picks[0].rows.start / size;
            let first = picks[0].rows.start;
            let end = picks.iter().map(|x| x.rows.end).max()?;
            let rows = first - band * size..end - band * size;
            let start = self.load_rows(
                file,
                self.locations[band * self.per_band + i],
                &rows,
                scratch,
            )?;
            let chunk_row = self.chunk_bytes / size;
            for x in picks {
                let n = x.rows.len();
                let from = &scratch.chunk[start + (x.rows.start - first) * chunk_row..];
                let to = x.to..x.to + n * row_bytes;
                if self.is_one_wide() {
                    // SAFETY: picks have separate places, the band has no other chunk.
                    copy(&from[..to.len()], unsafe { out.part(to) });
                } else {
                    self.grid.scatter(i, from, n, &out.sub(to));
                }
            }
            Some(())
        };
        let n_chunks = bands.len() * self.per_band;
        let (n_bytes, max_serial) = if self.filters.is_empty() {
            (out.len, SERIAL_BYTES)
        } else {
            (n_chunks * self.chunk_bytes, SERIAL_BYTES_FILTERED)
        };
        if n_chunks < 2 || n_bytes <= max_serial {
            let mut scratch = Scratch::default();
            return (0..n_chunks).try_for_each(|i| read(&mut scratch, i));
        }
        run_isolated(|| {
            (0..n_chunks)
                .into_par_iter()
                .try_for_each_init(Scratch::default, read)
        })
    }

    /// Whether chunks have the same layout as the output.
    fn is_one_wide(&self) -> bool {
        self.grid.shape[1..] == self.grid.chunk[1..]
    }

    /// Read all pieces, in parallel above `max_serial` bytes.
    fn read_pieces(&self, file: &OpenFile, pieces: &[Piece], max_serial: usize) -> Option<()> {
        let n_chunks = pieces.len() * self.per_band;
        let read = |scratch: &mut Scratch, i: usize| {
            self.read_chunk(file, &pieces[i / self.per_band], i % self.per_band, scratch)
        };
        let n_bytes: usize = pieces.iter().map(|x| x.out.len).sum();
        if n_chunks < 2 || n_bytes <= max_serial {
            let mut scratch = Scratch::default();
            return (0..n_chunks).try_for_each(|i| read(&mut scratch, i));
        }
        run_isolated(|| {
            (0..n_chunks)
                .into_par_iter()
                .try_for_each_init(Scratch::default, read)
        })
    }

    /// Read chunk `i` of a band.
    fn read_chunk(
        &self,
        file: &OpenFile,
        piece: &Piece,
        i: usize,
        scratch: &mut Scratch,
    ) -> Option<()> {
        let (rows, out) = (&piece.rows, &piece.out);
        let location = self.locations[piece.band * self.per_band + i];
        let is_plain = self.codecs(location).0.is_none();
        let row_bytes = self.chunk_bytes / self.grid.chunk[0];
        let needed = rows.start * row_bytes..rows.end * row_bytes;
        if is_plain && needed.end > location.size {
            return None;
        }

        // Same layout as the output: no copy needed.
        if self.is_one_wide() {
            // SAFETY: the band has no other chunk.
            let out = unsafe { out.part(0..out.len) };
            if is_plain {
                return file.read_into(location.offset + needed.start as u64, out);
            }
            if out.len() == self.chunk_bytes {
                return self.decode(file, location, out, scratch);
            }
        }

        let start = self.load_rows(file, location, rows, scratch)?;
        self.grid
            .scatter(i, &scratch.chunk[start..], rows.len(), out);
        Some(())
    }

    /// Read rows of a chunk into `scratch.chunk`. Returns where they start.
    fn load_rows(
        &self,
        file: &OpenFile,
        location: Location,
        rows: &Range<usize>,
        scratch: &mut Scratch,
    ) -> Option<usize> {
        let is_plain = self.codecs(location).0.is_none();
        let row_bytes = self.chunk_bytes / self.grid.chunk[0];
        let needed = rows.start * row_bytes..rows.end * row_bytes;
        if is_plain && needed.end > location.size {
            return None;
        }
        let mut chunk = std::mem::take(&mut scratch.chunk);
        chunk.clear();
        chunk.reserve(self.chunk_bytes);
        let (n, start) = if is_plain {
            (needed.len(), 0)
        } else {
            (self.chunk_bytes, needed.start)
        };
        let memory = &mut chunk.spare_capacity_mut()[..n];
        if is_plain {
            file.read_into(location.offset + needed.start as u64, memory)?;
        } else {
            self.decode(file, location, memory, scratch)?;
        }
        // SAFETY: fully written on success.
        unsafe { chunk.set_len(n) };
        scratch.chunk = chunk;
        Some(start)
    }

    fn decode(
        &self,
        file: &OpenFile,
        location: Location,
        out: &mut [MaybeUninit<u8>],
        scratch: &mut Scratch,
    ) -> Option<()> {
        let (first, second) = self.codecs(location);
        let Some(first) = first else {
            if location.size != out.len() {
                return None;
            }
            return file.read_into(location.offset, out);
        };
        let Scratch {
            stored,
            partial,
            inflate,
            ..
        } = scratch;
        file.read(location.offset, location.size, stored)?;
        match second {
            None => first.decode(stored, out, inflate),
            Some(second) => {
                partial.clear();
                partial.reserve(out.len());
                let memory = &mut partial.spare_capacity_mut()[..out.len()];
                second.decode(stored, memory, inflate)?;
                // SAFETY: fully written on success.
                unsafe { partial.set_len(out.len()) };
                first.decode(partial, out, inflate)
            }
        }
    }

    fn codecs(&self, location: Location) -> (Option<Codec>, Option<Codec>) {
        let mut applied = (0..)
            .zip(&self.filters)
            .filter(|(i, _)| location.skipped & (1 << i) == 0)
            .map(|(_, codec)| *codec);
        (applied.next(), applied.next())
    }
}

impl Grid {
    /// Copy the first `n_rows` of chunk `i` to their place, without padding.
    fn scatter(&self, i: usize, chunk: &[u8], n_rows: usize, out: &Output) {
        let last = self.shape.len() - 1;
        // Position in the band and used size.
        let mut origin = vec![0; last + 1];
        let mut rest = i;
        for axis in (1..=last).rev() {
            let n = self.shape[axis].div_ceil(self.chunk[axis]);
            origin[axis] = rest % n * self.chunk[axis];
            rest /= n;
        }
        let mut used: Vec<usize> = (0..=last)
            .map(|axis| self.chunk[axis].min(self.shape[axis] - origin[axis]))
            .collect();
        used[0] = n_rows;

        let run = used[last] * self.item;
        let n_runs: usize = used[..last].iter().product();
        for run_index in 0..n_runs {
            let (mut from, mut to) = (0, origin[last]);
            let (mut chunk_stride, mut band_stride) = (self.chunk[last], self.shape[last]);
            let mut rest = run_index;
            for axis in (0..last).rev() {
                let position = rest % used[axis];
                rest /= used[axis];
                from += position * chunk_stride;
                to += (origin[axis] + position) * band_stride;
                chunk_stride *= self.chunk[axis];
                band_stride *= self.shape[axis];
            }
            let (from, to) = (from * self.item, to * self.item);
            // SAFETY: chunks and runs do not overlap.
            copy(&chunk[from..from + run], unsafe { out.part(to..to + run) });
        }
    }
}

impl Codec {
    fn decode(
        self,
        data: &[u8],
        out: &mut [MaybeUninit<u8>],
        inflate: &mut Option<Decompressor>,
    ) -> Option<()> {
        match self {
            Codec::Deflate => {
                out.fill(MaybeUninit::new(0));
                // SAFETY: just initialised.
                let out = unsafe { &mut *(&raw mut *out as *mut [u8]) };
                let n = inflate
                    .get_or_insert_with(Decompressor::new)
                    .zlib_decompress(data, out)
                    .ok()?;
                (n == out.len()).then_some(())
            }
            Codec::Shuffle(item) => {
                if data.len() != out.len() {
                    return None;
                }
                match item {
                    1 => copy(data, out),
                    2 => unshuffle::<2>(data, out),
                    4 => unshuffle::<4>(data, out),
                    8 => unshuffle::<8>(data, out),
                    16 => unshuffle::<16>(data, out),
                    _ => return None,
                }
                Some(())
            }
            Codec::Blosc => blosc_decompress(data, out),
        }
    }
}

fn copy(from: &[u8], to: &mut [MaybeUninit<u8>]) {
    assert_eq!(from.len(), to.len());
    // SAFETY: same length, `to` is not shared.
    unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.as_mut_ptr().cast(), from.len()) };
}

/// Undo HDF5's shuffle, which groups the bytes by their position in an item.
fn unshuffle<const N: usize>(data: &[u8], out: &mut [MaybeUninit<u8>]) {
    let n = data.len() / N;
    let planes: [&[u8]; N] = std::array::from_fn(|i| &data[i * n..(i + 1) * n]);
    for (i, item) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        for (byte, plane) in item.iter_mut().zip(&planes) {
            byte.write(plane[i]);
        }
    }
}

fn blosc_decompress(data: &[u8], out: &mut [MaybeUninit<u8>]) -> Option<()> {
    let mut n = 0;
    // SAFETY: live slices, validated header, writes at most `out.len()` bytes.
    let written = unsafe {
        if blosc_src::blosc_cbuffer_validate(data.as_ptr().cast(), data.len(), &raw mut n) != 0
            || n != out.len()
        {
            return None;
        }
        blosc_src::blosc_decompress_ctx(data.as_ptr().cast(), out.as_mut_ptr().cast(), n, 1)
    };
    (usize::try_from(written) == Ok(n)).then_some(())
}

/// Whether partial edge chunks skip the filters. Not in their filter mask.
fn stores_partial_chunks_unfiltered(dataset: &Dataset) -> Option<bool> {
    let plist = dataset.create_plist().ok()?;
    let mut options = 0;
    // SAFETY: `plist` is a live property list.
    let status = unsafe { hdf5_sys::h5p::H5Pget_chunk_opts(plist.id(), &raw mut options) };
    (status >= 0).then_some(options != 0)
}

/// Duplicate HDF5's descriptor: same file even if the path was replaced.
pub(crate) fn duplicate_handle(file: &hdf5::File) -> Option<File> {
    let mut handle = std::ptr::null_mut();
    // SAFETY: open file, sec2 handles are descriptor pointers, caller holds the HDF5 lock.
    unsafe {
        let status = hdf5_sys::h5f::H5Fget_vfd_handle(
            file.id(),
            hdf5_sys::h5p::H5P_DEFAULT,
            &raw mut handle,
        );
        if status < 0 || handle.is_null() {
            return None;
        }
        let fd = BorrowedFd::borrow_raw(*handle.cast::<std::os::fd::RawFd>());
        fd.try_clone_to_owned().ok().map(File::from)
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "test data"
)]
mod tests {
    use super::*;
    use hdf5::filters::BloscShuffle;
    use hdf5::types::VarLenUnicode;
    use ndarray::{ArrayD, s};
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use std::os::unix::fs::FileExt;

    use crate::state::FileState;

    const FILTERS: [&str; 6] = [
        "none",
        "gzip",
        "shuffle",
        "shuffle+gzip",
        "blosc",
        "fletcher32",
    ];

    fn state(dataset: &Dataset) -> Arc<DatasetState> {
        FileState::of(dataset).dataset(dataset)
    }

    fn read_new<T: H5Type + Pod>(dataset: &Dataset) -> Option<ArrayD<T>> {
        read(dataset, &state(dataset))
    }

    fn random<T: H5Type + Clone>(shape: &[usize], cast: impl Fn(u32) -> T) -> ArrayD<T> {
        let mut rng = StdRng::seed_from_u64(1);
        // Compressible.
        ArrayD::from_shape_simple_fn(IxDyn(shape), || cast(rng.gen_range(0..1000)))
    }

    fn write<T: H5Type>(
        file: &hdf5::File,
        name: &str,
        data: &ArrayD<T>,
        chunk: Option<&[usize]>,
        filter: &str,
    ) {
        let builder = file.new_dataset::<T>();
        let builder = match chunk {
            // Resizable: chunks may exceed the data.
            Some(chunk) => builder
                .shape(hdf5::Extents::resizable(data.shape().into()))
                .chunk(chunk),
            None => builder.shape(data.shape()).no_chunk(),
        };
        let builder = match filter {
            "none" => builder,
            "gzip" => builder.deflate(4),
            "shuffle" => builder.shuffle(),
            "shuffle+gzip" => builder.shuffle().deflate(4),
            "blosc" => builder.blosc_zstd(3, BloscShuffle::Byte),
            "fletcher32" => builder.fletcher32(),
            _ => unreachable!(),
        };
        builder.create(name).unwrap().write(data).unwrap();
    }

    /// Direct reads are used and match `H5Dread`.
    fn check<T>(shape: &[usize], chunk: Option<&[usize]>, filter: &str, cast: impl Fn(u32) -> T)
    where
        T: H5Type + Pod + PartialEq + std::fmt::Debug,
    {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        let data = random(shape, cast);
        write(
            &hdf5::File::create(&path).unwrap(),
            "x",
            &data,
            chunk,
            filter,
        );

        for open in [hdf5::File::open, hdf5::File::open_rw] {
            let file = open(&path).unwrap();
            let dataset = file.dataset("x").unwrap();
            assert_eq!(dataset.read::<T, IxDyn>().unwrap(), data);
            let direct = read_new::<T>(&dataset);
            let case = format!("{shape:?} {chunk:?} {filter}");
            assert_eq!(direct.is_some(), filter != "fletcher32", "{case}");
            assert!(direct.is_none_or(|x| x == data), "{case}");
        }
    }

    #[test]
    fn matches_h5dread() {
        for filter in FILTERS {
            // Whole chunks, a partial last chunk, one oversized chunk.
            for (len, chunk) in [(40_000, 5_000), (40_001, 7_919), (40_000, 65_536)] {
                check(&[len], Some(&[chunk]), filter, |x| x as f32);
                check(&[len], Some(&[chunk]), filter, |x| x as i64);
            }
            check(&[90_000], Some(&[1_000]), filter, |x| x as u8);
            check(&[90_000], Some(&[1_000]), filter, |x| x as i16);
            for chunk in [
                [300, 200],
                [64, 200],
                [300, 33],
                [47, 31],
                [1, 200],
                [512, 512],
            ] {
                check(&[300, 200], Some(&chunk), filter, |x| x as f64);
            }
            check(&[31, 45, 53], Some(&[8, 10, 53]), filter, |x| x as f32);
            check(&[31, 45, 53], Some(&[7, 11, 13]), filter, |x| x as f32);
        }
        // Incompressible: chunks stay unfiltered.
        for filter in ["gzip", "shuffle+gzip", "blosc"] {
            let noise = |x: u32| x.wrapping_mul(0x9e37_79b9).rotate_left(x % 32);
            check(&[90_000], Some(&[100]), filter, noise);
        }
        check(&[700_001], None, "none", |x| x as f32);
        check(&[1_000, 333], None, "none", |x| x as f64);
    }

    fn kept_sizes(state: &DatasetState) -> Vec<usize> {
        let found = state.found.lock().unwrap();
        match found.source.as_ref().and_then(|x| x.1.as_ref()) {
            Some(source) => match &source.storage {
                Storage::Contiguous { .. } => Vec::new(),
                Storage::Chunked(chunks) => {
                    let kept = chunks.kept.lock().unwrap();
                    kept.bands.iter().map(|x| x.bytes.len()).collect()
                }
            },
            None => Vec::new(),
        }
    }

    /// Row ranges in an order that uses and drops kept bands.
    fn check_rows(shape: &[usize], chunk: Option<&[usize]>, filter: &str) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        let data = random(shape, |x| x as f32);
        let file = hdf5::File::create(&path).unwrap();
        write(&file, "x", &data, chunk, filter);
        file.close().unwrap();

        let file = hdf5::File::open(&path).unwrap();
        let dataset = file.dataset("x").unwrap();
        let state = state(&dataset);
        let n = shape[0];
        let check = |rows: Range<usize>| {
            let direct = read_rows::<f32, IxDyn>(&dataset, &state, std::slice::from_ref(&rows));
            let case = format!("{rows:?} of {shape:?} {chunk:?} {filter}");
            assert_eq!(direct.is_some(), filter != "fletcher32", "{case}");
            let expected = data.slice_axis(ndarray::Axis(0), rows.into());
            assert!(direct.is_none_or(|x| x == expected), "{case}");
        };
        for size in [n.div_ceil(40), n.div_ceil(7), n - 1, n] {
            (0..n).step_by(size).for_each(|i| check(i..n.min(i + size)));
        }
        let mut rng = StdRng::seed_from_u64(2);
        let mut last = 0;
        for _ in 0..60 {
            // Often continue the last read.
            let start = match rng.gen_range(0..3) {
                0 if last < n => last,
                _ => rng.gen_range(0..n),
            };
            last = rng.gen_range(start + 1..=n.min(start + n.div_ceil(5)));
            check(start..last);
        }
        // Concurrent passes share kept bands.
        (0..8usize).into_par_iter().for_each(|i| {
            let size = n.div_ceil(11 + i);
            (0..n).step_by(size).for_each(|i| check(i..n.min(i + size)));
        });

        check(0..n);
        assert_eq!(kept_sizes(&state), [0; 0]);
    }

    /// Many ranges: unsorted, empty, repeated, overlapping, close and far apart.
    fn check_picks(shape: &[usize], chunk: Option<&[usize]>, filter: &str) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        let data = random(shape, |x| x as f32);
        let file = hdf5::File::create(&path).unwrap();
        write(&file, "x", &data, chunk, filter);
        file.close().unwrap();

        let file = hdf5::File::open(&path).unwrap();
        let dataset = file.dataset("x").unwrap();
        let state = state(&dataset);
        let n = shape[0];
        let mut rng = StdRng::seed_from_u64(3);
        for i in 0..40 {
            let longest = [1, 3, n.div_ceil(9), n][i % 4];
            let mut ranges: Vec<Range<usize>> = (0..rng.gen_range(2..60))
                .map(|_| {
                    let start = rng.gen_range(0..=n);
                    start..rng.gen_range(start..=n.min(start + longest))
                })
                .collect();
            ranges.push(0..n.min(20_000));
            if i % 3 == 0 {
                ranges.sort_by_key(|x| x.start);
            }
            let direct = read_rows::<f32, IxDyn>(&dataset, &state, &ranges);
            let case = format!("{ranges:?} of {shape:?} {chunk:?} {filter}");
            assert_eq!(direct.is_some(), filter != "fletcher32", "{case}");
            let rows: Vec<usize> = ranges.into_iter().flatten().collect();
            let expected = data.select(ndarray::Axis(0), &rows);
            assert!(direct.is_none_or(|x| x == expected), "{case}");
        }
        for ranges in [vec![], vec![3..3, 5..5], vec![0..2, n..n + 1]] {
            assert!(read_rows::<f32, IxDyn>(&dataset, &state, &ranges).is_none());
        }
    }

    #[test]
    fn picked_rows_match() {
        FILTERS.par_iter().for_each(|filter| {
            check_picks(&[60_000], Some(&[1_709]), filter);
            check_picks(&[60_000], Some(&[65_536]), filter);
            check_picks(&[700, 60], Some(&[31, 60]), filter);
            check_picks(&[700, 60], Some(&[31, 17]), filter);
            check_picks(&[700, 60], Some(&[31, 64]), filter);
            check_picks(&[90, 30, 20], Some(&[13, 30, 7]), filter);
        });
        check_picks(&[600_000], None, "none");
        check_picks(&[700, 60], None, "none");
        // Rows larger than a task
        check_picks(&[7, 300_000], None, "none");
    }

    #[test]
    fn row_ranges_match() {
        FILTERS.par_iter().for_each(|filter| {
            check_rows(&[60_000], Some(&[1_709]), filter);
            check_rows(&[60_000], Some(&[65_536]), filter);
            // Chunks as wide as the dataset, narrower, wider.
            check_rows(&[700, 60], Some(&[31, 60]), filter);
            check_rows(&[700, 60], Some(&[31, 17]), filter);
            check_rows(&[700, 60], Some(&[31, 64]), filter);
            check_rows(&[90, 30, 20], Some(&[13, 30, 7]), filter);
        });
        check_rows(&[600_000], None, "none");
        check_rows(&[700, 60], None, "none");
    }

    #[test]
    fn row_ranges_leave_the_rest_to_h5dread() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        let file = hdf5::File::create(&path).unwrap();
        let data = random(&[50_000], |x| x as f32);
        write(&file, "x", &data, Some(&[5_000]), "gzip");
        let empty = random(&[500, 0], |x| x as f32);
        write(&file, "empty", &empty, Some(&[10, 10]), "gzip");

        file.close().unwrap();

        let file = hdf5::File::open(&path).unwrap();
        let dataset = file.dataset("x").unwrap();
        let known = state(&dataset);
        // The wrong type must not block the right one.
        assert!(read_rows::<f64, IxDyn>(&dataset, &known, &[0..10]).is_none());
        assert!(read_rows::<f32, IxDyn>(&dataset, &known, &[0..10]).is_some());
        assert!(read_rows::<i32, IxDyn>(&dataset, &known, &[0..10]).is_none());
        assert!(read_rows::<f32, IxDyn>(&dataset, &known, &[7..7]).is_none());
        assert!(read_rows::<f32, IxDyn>(&dataset, &known, &[49_999..50_001]).is_none());

        let dataset = file.dataset("empty").unwrap();
        let known = state(&dataset);
        for i in 0..50 {
            let rows = i * 7..(i + 1) * 7;
            assert!(read_rows::<f32, IxDyn>(&dataset, &known, &[rows]).is_none());
        }
    }

    /// Changes invalidate what is known.
    #[test]
    fn changes_are_noticed() {
        let dir = tempfile::tempdir().unwrap();
        let chunk = Some(&[5_000][..]);
        let chunked = FILTERS[..5].iter().map(|x| (chunk, *x));
        for (i, (chunk, filter)) in chunked.chain([(None, "none")]).enumerate() {
            let file = hdf5::File::create(dir.path().join(format!("{i}.h5"))).unwrap();
            let mut data = random(&[50_000], |x| x as f32);
            write(&file, "x", &data, chunk, filter);
            let dataset = file.dataset("x").unwrap();
            let known = state(&dataset);
            // Seen through other handles too.
            let other = file.dataset("x").unwrap();
            let other_known = state(&other);
            assert!(Arc::ptr_eq(&known, &other_known));

            let rows = |rows| read_rows::<f32, IxDyn>(&dataset, &known, &[rows]);
            let mut rng = StdRng::seed_from_u64(3);
            for round in 0..20 {
                let expected = data.slice(s![20..40]).into_dyn();
                // Falls back after a change.
                assert_eq!(rows(20..40).is_none(), round > 0, "{filter}");
                assert_eq!(rows(20..40).unwrap(), expected, "{filter}");
                assert_eq!(read::<f32, IxDyn>(&dataset, &known).unwrap(), data);

                // HDF5 may delay small writes.
                let (n, start) = ([10, 10_000][round as usize % 2], rng.gen_range(0..40_000));
                let change = random(&[n], |x| (x * round) as f32 / 7.0);
                {
                    let _change = other_known.change();
                    assert!(rows(0..50_000).is_none());
                    assert!(read::<f32, IxDyn>(&dataset, &known).is_none());
                    other.write_slice(&change, start..start + n).unwrap();
                }
                data.slice_axis_mut(ndarray::Axis(0), (start..start + n).into())
                    .assign(&change);
            }

            // An exposed handle ends tracking.
            FileState::of(&dataset).expose();
            assert!(rows(0..50_000).is_none());
            assert!(rows(0..50_000).is_none());
            assert!(read::<f32, IxDyn>(&dataset, &known).is_none());
            assert!(read_new::<f32>(&dataset).is_none());
        }
    }

    /// Change between lookup and read.
    #[test]
    fn changes_during_a_read_are_noticed() {
        let dir = tempfile::tempdir().unwrap();
        for (i, filter) in FILTERS[..5].iter().enumerate() {
            let file = hdf5::File::create(dir.path().join(format!("{i}.h5"))).unwrap();
            write(
                &file,
                "x",
                &random(&[50_000], |x| x),
                Some(&[5_000]),
                filter,
            );
            let dataset = file.dataset("x").unwrap();
            let known = state(&dataset);
            let locate = |x| Source::locate(&dataset, x, TypeId::of::<u32>(), 4).unwrap();

            let snapshot = known.snapshot().unwrap();
            let source = locate(snapshot);
            assert!(source.read::<u32, IxDyn>(snapshot, &[0..9_000]).is_some());
            drop(known.change());
            assert!(source.read::<u32, IxDyn>(snapshot, &[0..9_000]).is_none());

            let snapshot = known.snapshot().unwrap();
            let source = locate(snapshot);
            FileState::of(&dataset).expose();
            assert!(source.read::<u32, IxDyn>(snapshot, &[0..9_000]).is_none());
        }
    }

    #[test]
    fn large_reads_match() {
        let dir = tempfile::tempdir().unwrap();
        let file = hdf5::File::create(dir.path().join("x.h5")).unwrap();
        let mut data = random(&[1_500, 1_000], |x| x as f32);
        for (name, chunk) in [("a", None), ("b", Some(&[100, 300][..]))] {
            write(&file, name, &data, chunk, "none");
            let dataset = file.dataset(name).unwrap();
            let read = |selection| read_large::<f32, IxDyn>(&dataset, selection);
            for _ in 0..2 {
                assert_eq!(read(Selection::All).unwrap(), data);
                let part = s![100.., ..;1];
                assert_eq!(
                    read(part.try_into().unwrap()).unwrap(),
                    data.slice(part).into_dyn()
                );
                let part = s![..1_400, 7..];
                assert_eq!(
                    read(part.try_into().unwrap()).unwrap(),
                    data.slice(part).into_dyn()
                );
                // Nothing may be cached.
                data[[700, 500]] += 1.0;
                dataset.write(&data).unwrap();
            }
            assert!(read(s![..100, ..].try_into().unwrap()).is_none());
            assert!(read_large::<i32, IxDyn>(&dataset, Selection::All).is_none());
            let points = ndarray::Array2::<usize>::zeros((2_000_000, 2));
            assert!(read(points.into()).is_none());
        }
    }

    /// Bands decoded ahead stay within the memory limit.
    #[test]
    fn little_is_kept_for_the_next_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        let file = hdf5::File::create(&path).unwrap();
        // 3 MiB per band.
        let data = random(&[96, 256 * 1024], |x| x as f32);
        write(&file, "x", &data, Some(&[3, 256 * 1024]), "shuffle");
        file.close().unwrap();

        let file = hdf5::File::open(&path).unwrap();
        let dataset = file.dataset("x").unwrap();
        let state = state(&dataset);
        let mut most = 0;
        for i in 0..96 {
            let row = read_rows::<f32, IxDyn>(&dataset, &state, &[i..i + 1]).unwrap();
            assert_eq!(row, data.slice_axis(ndarray::Axis(0), (i..i + 1).into()));
            most = most.max(kept_sizes(&state).iter().sum());
        }
        assert!(most > 0 && most <= MAX_KEPT_BYTES, "{most}");
    }

    #[test]
    fn leaves_the_rest_to_h5dread() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        let data = random(&[50_000], |x| x as i32);
        let writer = hdf5::File::create(&path).unwrap();
        write(&writer, "x", &data, Some(&[1_000]), "none");
        write(&writer, "small", &random(&[10], |x| x as i32), None, "none");
        let sparse = writer.new_dataset::<i32>().shape([50_000]).chunk([1_000]);
        let sparse = sparse.fill_value(7).create("unwritten").unwrap();
        sparse.write_slice(&[1; 1_000], 3_000..4_000).unwrap();
        let direct = |file: &hdf5::File, name| read_new::<i32>(&file.dataset(name).unwrap());

        // A read-only handle can still see changes.
        let reader = hdf5::File::open(&path).unwrap();
        assert!(FileState::of(&reader).is_writable());
        assert_eq!(direct(&reader, "x").unwrap(), data);
        assert!(direct(&writer, "unwritten").is_none());
        drop((sparse, reader));
        writer.close().unwrap();

        let file = hdf5::File::open(&path).unwrap();
        assert!(direct(&file, "x").is_some());
        assert!(direct(&file, "small").is_none());
        assert!(direct(&file, "unwritten").is_none());
        // Needs a type conversion.
        assert!(read_new::<i64>(&file.dataset("x").unwrap()).is_none());
        assert!(read_new::<f32>(&file.dataset("x").unwrap()).is_none());
    }

    /// Unknown filters must not look like unfiltered data.
    #[test]
    fn unknown_filters_are_not_ignored() {
        const BLOSC: i32 = 32001;
        const LZ4: u32 = 1;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        // Noise stays uncompressed, the mostly empty last chunk does not.
        let noise = |x: u32| x.wrapping_mul(0x9e37_79b9).rotate_left(x % 32);
        let data = random(&[40_100], noise);
        let writer = hdf5::File::create(&path).unwrap();
        write(&writer, "zstd", &data, Some(&[10_000]), "blosc");

        // Wrong codec in the metadata. Chunks name the right one.
        let dataset = writer
            .new_dataset::<u32>()
            .shape(40_100)
            .chunk(10_000)
            .add_filter(BLOSC, &[2, 2, 4, 40_000, 3, 1, LZ4])
            .create("lz4")
            .unwrap();
        writer.flush().unwrap();
        for i in 0..5 {
            let info = writer.dataset("zstd").unwrap().chunk_info(i).unwrap();
            assert_eq!(info.filter_mask, u32::from(i < 4));
            let mut chunk = vec![0; info.size as usize];
            let raw = File::open(&path).unwrap();
            raw.read_exact_at(&mut chunk, info.addr).unwrap();
            let _guard = hdf5_sys::LOCK.lock();
            // SAFETY: open dataset, live pointers.
            let status = unsafe {
                hdf5_sys::h5d::H5Dwrite_chunk(
                    dataset.id(),
                    hdf5_sys::h5p::H5P_DEFAULT,
                    info.filter_mask,
                    info.offset.as_ptr(),
                    chunk.len(),
                    chunk.as_ptr().cast(),
                )
            };
            assert!(status >= 0);
        }
        drop(dataset);
        writer.close().unwrap();

        let file = hdf5::File::open(&path).unwrap();
        assert_eq!(read_new(&file.dataset("zstd").unwrap()), Some(data.clone()));
        let dataset = file.dataset("lz4").unwrap();
        assert!(read_new::<u32>(&dataset).is_none_or(|x| x == data));
        // Fails if Blosc was built without the codec.
        if let Ok(x) = dataset.read::<u32, IxDyn>() {
            assert_eq!(x, data);
        }
    }

    #[test]
    fn strings_match_h5dread() {
        let dir = tempfile::tempdir().unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        // Empty, multi-byte, larger than a collection.
        let data = ArrayD::from_shape_fn(IxDyn(&[6_000, 2]), |ix| {
            let text = match rng.gen_range(0..1000) {
                0 => "long".repeat(5_000),
                1..300 => String::new(),
                300..600 => format!("gène_{}_β", ix[0]),
                _ => format!("cell_{}", ix[0]),
            };
            text.parse::<VarLenUnicode>().unwrap()
        });
        let layouts: [(Option<&[usize]>, &str); 5] = [
            (None, "none"),
            (Some(&[1_000, 2]), "none"),
            (Some(&[999, 1]), "gzip"),
            (Some(&[1_000, 2]), "shuffle+gzip"),
            (Some(&[1_000, 2]), "blosc"),
        ];
        for (i, (chunk, filter)) in layouts.into_iter().enumerate() {
            let path = dir.path().join(format!("{i}.h5"));
            write(
                &hdf5::File::create(&path).unwrap(),
                "x",
                &data,
                chunk,
                filter,
            );
            for open in [hdf5::File::open, hdf5::File::open_rw] {
                let file = open(&path).unwrap();
                let dataset = file.dataset("x").unwrap();
                let expected = dataset.read::<VarLenUnicode, IxDyn>().unwrap();
                let expected = expected.mapv(|x| x.as_str().to_owned());
                assert_eq!(expected, data.mapv(|x| x.as_str().to_owned()));
                let direct = read_strings::<IxDyn>(&dataset, &state(&dataset)).unwrap();
                assert_eq!(direct, expected, "{filter}");
            }
        }

        // HDF5 keeps strings in memory at first.
        let file = hdf5::File::create(dir.path().join("new.h5")).unwrap();
        for (i, (chunk, filter)) in layouts.into_iter().enumerate() {
            let name = i.to_string();
            write(&file, &name, &data, chunk, filter);
            let dataset = file.dataset(&name).unwrap();
            let known = state(&dataset);
            let direct = || read_strings::<IxDyn>(&dataset, &known);
            assert_eq!(direct().unwrap(), data.mapv(|x| x.as_str().to_owned()));
            let changed = data.mapv(|x| format!("{i}{x}").parse::<VarLenUnicode>().unwrap());
            {
                // Collections are shared by datasets.
                let _change = known.file().change();
                assert!(direct().is_none());
                dataset.write(&changed).unwrap();
            }
            assert_eq!(direct().unwrap(), changed.mapv(|x| x.as_str().to_owned()));
        }

        // A broken heap is an error, not wrong strings.
        let path = dir.path().join("0.h5");
        let bytes = std::fs::read(&path).unwrap();
        let heap = bytes.windows(5).position(|x| x == b"GCOL\x01").unwrap() as u64;
        for (position, value) in [(0, [0xff; 8]), (8, [0xff; 8]), (24, [0xff; 8])] {
            std::fs::write(&path, &bytes).unwrap();
            let raw = File::options().write(true).open(&path).unwrap();
            raw.write_all_at(&value, heap + position).unwrap();
            let file = hdf5::File::open(&path).unwrap();
            let dataset = file.dataset("x").unwrap();
            assert!(read_strings::<IxDyn>(&dataset, &state(&dataset)).is_none());
        }
    }

    #[test]
    fn corrupted_chunks_are_not_returned() {
        for filter in ["gzip", "shuffle+gzip", "blosc"] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("x.h5");
            let data = random(&[50_000], |x| x as i32);
            write(
                &hdf5::File::create(&path).unwrap(),
                "x",
                &data,
                Some(&[5_000]),
                filter,
            );
            let info = {
                let file = hdf5::File::open(&path).unwrap();
                file.dataset("x").unwrap().chunk_info(4).unwrap()
            };
            let raw = File::options().write(true).open(&path).unwrap();
            raw.write_all_at(&[0xff; 64], info.addr).unwrap();

            let file = hdf5::File::open(&path).unwrap();
            let dataset = file.dataset("x").unwrap();
            assert!(read_new::<i32>(&dataset).is_none(), "{filter}");
            assert!(dataset.read::<i32, IxDyn>().is_err(), "{filter}");
        }
    }
}

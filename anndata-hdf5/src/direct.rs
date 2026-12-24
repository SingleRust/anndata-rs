//! Parallel whole-dataset reads that bypass `H5Dread`.
//!
//! HDF5 serialises every call behind a global lock and decodes one chunk at a
//! time. Here it is only asked *where* the chunks are; they are then read and
//! decoded in parallel, straight into the output buffer.
//!
//! [`read`] returns `None` for anything it does not handle, and for any error,
//! so that the caller falls back to `H5Dread` and its error reporting.

use std::fs::File;
use std::os::fd::BorrowedFd;
use std::os::unix::fs::FileExt;

use bytemuck::Pod;
use hdf5::H5Type;
use hdf5::dataset::{Dataset, Layout};
use hdf5::datatype::Datatype;
use hdf5::file::FileDriver;
use hdf5::filters::Filter;
use hdf5::types::TypeDescriptor;
use libdeflater::Decompressor;
use ndarray::{Array, Dimension, IxDyn};
use rayon::prelude::*;

/// Below this size the bookkeeping costs more than `H5Dread` does.
const MIN_BYTES: usize = 64 * 1024;
/// The same for strings, which cost `H5Dread` far more per item.
const MIN_STRINGS: usize = 256;
/// How much of a contiguous dataset one task reads.
const CONTIGUOUS_BLOCK: usize = 1024 * 1024;

pub(crate) fn read<T: H5Type + Pod, D: Dimension>(dataset: &Dataset) -> Option<Array<T, D>> {
    let shape = dataset.shape();
    let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if len.checked_mul(size_of::<T>())? < MIN_BYTES {
        return None;
    }
    // The stored bytes must already be what `T` looks like in memory.
    let source = Source::locate(dataset, &shape, size_of::<T>(), || {
        Some(dataset.dtype().ok()? == Datatype::from_type::<T>().ok()?)
    })?;

    // Zeroed pages come straight from the OS, so this costs no extra pass.
    let mut data: Vec<T> = bytemuck::zeroed_vec(len);
    source.read_into(bytemuck::cast_slice_mut(&mut data))?;
    Array::from_shape_vec(IxDyn(&shape), data)
        .ok()?
        .into_dimensionality()
        .ok()
}

/// Read a dataset of variable-length strings.
///
/// Such a dataset holds references into "global heap collections", blocks that
/// contain many strings each. `H5Dread` looks up and allocates every string
/// separately; here each collection is read once.
pub(crate) fn read_strings<D: Dimension>(dataset: &Dataset) -> Option<Array<String, D>> {
    let shape = dataset.shape();
    let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if len < MIN_STRINGS {
        return None;
    }
    let source = Source::locate(dataset, &shape, HeapRef::SIZE, || {
        let is_string = matches!(
            dataset.dtype().ok()?.to_descriptor().ok()?,
            TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii
        );
        // The layout of the heap depends on these.
        let sizes = dataset.file().ok()?.create_plist().ok()?.sizes();
        Some(is_string && sizes.sizeof_addr == 8 && sizes.sizeof_size == 8)
    })?;
    let mut refs = vec![0; len.checked_mul(HeapRef::SIZE)?];
    source.read_into(&mut refs)?;
    let refs: Vec<HeapRef> = refs
        .chunks_exact(HeapRef::SIZE)
        .map(HeapRef::parse)
        .collect::<Option<_>>()?;

    // Visit the strings by collection, so that only one is in memory at a time.
    let mut order: Vec<usize> = (0..len).filter(|&i| refs[i].len > 0).collect();
    order.sort_by_key(|&i| refs[i].collection);
    let mut strings = vec![String::new(); len];
    let mut collection = HeapCollection::default();
    for group in order.chunk_by(|&a, &b| refs[a].collection == refs[b].collection) {
        collection.load(&source.file, refs[group[0]].collection)?;
        for &i in group {
            strings[i] = collection.string(&refs[i])?.to_owned();
        }
    }
    Array::from_shape_vec(IxDyn(&shape), strings)
        .ok()?
        .into_dimensionality()
        .ok()
}

/// A stored variable-length value: its length and where to find it.
struct HeapRef {
    len: usize,
    collection: u64,
    index: usize,
}

impl HeapRef {
    const SIZE: usize = 16;

    fn parse(bytes: &[u8]) -> Option<Self> {
        Some(Self {
            len: u32::from_le_bytes(bytes[..4].try_into().ok()?) as usize,
            collection: u64::from_le_bytes(bytes[4..12].try_into().ok()?),
            index: u32::from_le_bytes(bytes[12..].try_into().ok()?) as usize,
        })
    }
}

/// A block of the file that holds many variable-length values.
#[derive(Default)]
struct HeapCollection {
    bytes: Vec<u8>,
    /// Position and size of each object, by its index. Unused ones are empty.
    objects: Vec<(usize, usize)>,
}

impl HeapCollection {
    /// Size of the header of a collection, and of each object in it.
    const HEADER: usize = 16;

    fn load(&mut self, file: &File, offset: u64) -> Option<()> {
        let mut header = [0; Self::HEADER];
        file.read_exact_at(&mut header, offset).ok()?;
        let size = u64::from_le_bytes(header[8..].try_into().ok()?);
        let available = file.metadata().ok()?.len().checked_sub(offset)?;
        if &header[..5] != b"GCOL\x01" || size > available {
            return None;
        }
        self.bytes.resize(usize::try_from(size).ok()?, 0);
        file.read_exact_at(&mut self.bytes, offset).ok()?;

        self.objects.clear();
        let mut start = Self::HEADER;
        while let Some(header) = self.bytes.get(start..start + Self::HEADER) {
            let index = u16::from_le_bytes(header[..2].try_into().ok()?) as usize;
            let size = u64::from_le_bytes(header[8..].try_into().ok()?);
            // Index 0 marks the free space at the end.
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
        // Like `H5Dread`, which returns C strings, stop at the first NUL.
        let end = bytes.iter().position(|&x| x == 0).unwrap_or(bytes.len());
        std::str::from_utf8(&bytes[..end]).ok()
    }
}

/// Where the bytes of a dataset are, and how to decode them.
struct Source {
    file: File,
    storage: Storage,
}

enum Storage {
    Contiguous { offset: u64 },
    Chunked(Chunks),
}

struct Chunks {
    /// Chunk locations in row-major order of the chunk grid.
    locations: Vec<Location>,
    /// Number of chunks sharing the same position along the first axis.
    per_band: usize,
    /// Size of a decoded chunk.
    chunk_bytes: usize,
    /// Size of the output covered by one full band.
    band_bytes: usize,
    grid: Grid,
    /// In the order they were applied when writing.
    filters: Vec<Codec>,
}

#[derive(Clone, Copy)]
struct Location {
    offset: u64,
    size: usize,
    /// Bit `i` is set if the `i`-th filter was skipped, which HDF5 does when a
    /// chunk would not get smaller.
    skipped: u32,
}

struct Grid {
    shape: Vec<usize>,
    chunk: Vec<usize>,
    item: usize,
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

impl Source {
    fn locate(
        dataset: &Dataset,
        shape: &[usize],
        item: usize,
        is_supported: impl FnOnce() -> Option<bool>,
    ) -> Option<Self> {
        // Hold the lock throughout, so that the file cannot be closed meanwhile.
        let _guard = hdf5_sys::LOCK.lock();

        if !is_supported()? {
            return None;
        }
        let file = dataset.file().ok()?;
        // A writable file can have newer data in HDF5's caches than on disk.
        if !file.is_read_only() || file.userblock() != 0 {
            return None;
        }
        if !matches!(
            file.access_plist().ok()?.get_driver().ok()?,
            FileDriver::Sec2
        ) {
            return None;
        }

        let storage = match dataset.layout() {
            Layout::Contiguous => Storage::Contiguous {
                offset: dataset.offset()?,
            },
            Layout::Chunked => Storage::Chunked(Chunks::locate(dataset, shape, item)?),
            _ => return None,
        };
        let file = duplicate_handle(&file)?;
        if let Storage::Chunked(chunks) = &storage {
            let file_size = file.metadata().ok()?.len();
            let in_file = |x: &Location| {
                x.offset
                    .checked_add(x.size as u64)
                    .is_some_and(|end| end <= file_size)
            };
            if !chunks.locations.iter().all(in_file) {
                return None;
            }
        }
        Some(Self { file, storage })
    }

    fn read_into(&self, out: &mut [u8]) -> Option<()> {
        match &self.storage {
            Storage::Contiguous { offset } => out
                .par_chunks_mut(CONTIGUOUS_BLOCK)
                .enumerate()
                .try_for_each(|(i, block)| {
                    let start = offset + (i * CONTIGUOUS_BLOCK) as u64;
                    self.file.read_exact_at(block, start).ok()
                }),
            Storage::Chunked(chunks) => out
                .par_chunks_mut(chunks.band_bytes)
                .zip(chunks.locations.par_chunks(chunks.per_band))
                .try_for_each_init(Scratch::default, |scratch, (band, locations)| {
                    chunks.read_band(&self.file, band, locations, scratch)
                }),
        }
    }
}

impl Chunks {
    fn locate(dataset: &Dataset, shape: &[usize], item: usize) -> Option<Self> {
        let chunk = dataset.chunk()?;
        if chunk.len() != shape.len() || chunk.contains(&0) {
            return None;
        }
        let filters = dataset
            .filters()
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
                    let (start, position) = (start as usize, start as usize / c);
                    index = index
                        .filter(|_| start % c == 0 && position < n)
                        .map(|i| i * n + position);
                }
                let location = Location {
                    offset: info.addr,
                    size: info.size as usize,
                    skipped: info.filter_mask,
                };
                let is_new = index.is_some_and(|i| slots[i].replace(location).is_none());
                valid &= is_new;
                0
            })
            .ok()?;
        // A chunk that was never written has no location, only a fill value.
        let locations = slots.into_iter().collect::<Option<Vec<_>>>()?;
        if !valid {
            return None;
        }

        let row_bytes = shape[1..].iter().product::<usize>() * item;
        Some(Self {
            locations,
            per_band: grid_shape[1..].iter().product(),
            chunk_bytes: chunk.iter().product::<usize>().checked_mul(item)?,
            band_bytes: chunk[0].checked_mul(row_bytes)?,
            grid: Grid {
                shape: shape.to_vec(),
                chunk,
                item,
            },
            filters,
        })
    }

    /// Fill the part of the output covered by one row of the chunk grid.
    fn read_band(
        &self,
        file: &File,
        band: &mut [u8],
        locations: &[Location],
        scratch: &mut Scratch,
    ) -> Option<()> {
        // One chunk that is laid out like the output needs no intermediate copy.
        if self.grid.shape[1..] == self.grid.chunk[1..] {
            let location = locations[0];
            if self.codecs(location).0.is_none() && band.len() <= location.size {
                return file.read_exact_at(band, location.offset).ok();
            }
            if band.len() == self.chunk_bytes {
                return self.decode(file, location, band, scratch);
            }
        }

        let mut chunk = std::mem::take(&mut scratch.chunk);
        chunk.resize(self.chunk_bytes, 0);
        for (i, location) in locations.iter().enumerate() {
            self.decode(file, *location, &mut chunk, scratch)?;
            self.grid.scatter(i, &chunk, band);
        }
        scratch.chunk = chunk;
        Some(())
    }

    fn decode(
        &self,
        file: &File,
        location: Location,
        out: &mut [u8],
        scratch: &mut Scratch,
    ) -> Option<()> {
        let (first, second) = self.codecs(location);
        let Some(first) = first else {
            if location.size != out.len() {
                return None;
            }
            return file.read_exact_at(out, location.offset).ok();
        };
        let Scratch {
            stored,
            partial,
            inflate,
            ..
        } = scratch;
        stored.resize(location.size, 0);
        file.read_exact_at(stored, location.offset).ok()?;
        match second {
            None => first.decode(stored, out, inflate),
            Some(second) => {
                partial.resize(out.len(), 0);
                second.decode(stored, partial, inflate)?;
                first.decode(partial, out, inflate)
            }
        }
    }

    /// The filters that were applied to a chunk, of which there are at most two.
    fn codecs(&self, location: Location) -> (Option<Codec>, Option<Codec>) {
        let mut applied = (0..)
            .zip(&self.filters)
            .filter(|(i, _)| location.skipped & (1 << i) == 0)
            .map(|(_, codec)| *codec);
        (applied.next(), applied.next())
    }
}

impl Grid {
    /// Copy the `i`-th chunk of a band to its place, dropping what lies beyond
    /// the edges of the dataset.
    fn scatter(&self, i: usize, chunk: &[u8], band: &mut [u8]) {
        let last = self.shape.len() - 1;
        // Position of the chunk within the band, and how much of it is used.
        let mut origin = vec![0; last + 1];
        let mut rest = i;
        for axis in (1..=last).rev() {
            let n = self.shape[axis].div_ceil(self.chunk[axis]);
            origin[axis] = rest % n * self.chunk[axis];
            rest /= n;
        }
        let row_bytes = self.shape[1..].iter().product::<usize>() * self.item;
        let mut used: Vec<usize> = (0..=last)
            .map(|axis| self.chunk[axis].min(self.shape[axis] - origin[axis]))
            .collect();
        used[0] = band.len() / row_bytes;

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
            band[to..to + run].copy_from_slice(&chunk[from..from + run]);
        }
    }
}

impl Codec {
    /// Undo the filter. Succeeds only if this fills `out` exactly.
    fn decode(self, data: &[u8], out: &mut [u8], inflate: &mut Option<Decompressor>) -> Option<()> {
        match self {
            Codec::Deflate => {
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
                    1 => out.copy_from_slice(data),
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

/// Undo HDF5's byte shuffle, which stores the first byte of every item, then
/// the second byte of every item, and so on.
fn unshuffle<const N: usize>(data: &[u8], out: &mut [u8]) {
    let n = data.len() / N;
    let planes: [&[u8]; N] = std::array::from_fn(|i| &data[i * n..(i + 1) * n]);
    for (i, item) in out.chunks_exact_mut(N).enumerate() {
        for (byte, plane) in item.iter_mut().zip(&planes) {
            *byte = plane[i];
        }
    }
}

fn blosc_decompress(data: &[u8], out: &mut [u8]) -> Option<()> {
    let mut n = 0;
    // SAFETY: the pointers and lengths come from live slices. The header is
    // validated first, and blosc never writes more than `out.len()` bytes.
    let written = unsafe {
        if blosc_src::blosc_cbuffer_validate(data.as_ptr().cast(), data.len(), &mut n) != 0
            || n != out.len()
        {
            return None;
        }
        blosc_src::blosc_decompress_ctx(data.as_ptr().cast(), out.as_mut_ptr().cast(), n, 1)
    };
    (usize::try_from(written) == Ok(n)).then_some(())
}

/// Whether chunks at the edge of the dataset skip the filters, which is not
/// reflected in their filter mask.
fn stores_partial_chunks_unfiltered(dataset: &Dataset) -> Option<bool> {
    let plist = dataset.create_plist().ok()?;
    let mut options = 0;
    // SAFETY: `plist` is a live dataset creation property list.
    let status = unsafe { hdf5_sys::h5p::H5Pget_chunk_opts(plist.id(), &mut options) };
    (status >= 0).then_some(options != 0)
}

/// Duplicate the descriptor HDF5 uses, so that ours refers to the same file
/// even if the path was replaced, and stays valid if HDF5 closes its own.
fn duplicate_handle(file: &hdf5::File) -> Option<File> {
    let mut handle = std::ptr::null_mut();
    // SAFETY: `file` is open and uses the sec2 driver, whose handle is a
    // pointer to its file descriptor. The caller holds the HDF5 lock, so the
    // descriptor stays open until it has been duplicated.
    unsafe {
        let status =
            hdf5_sys::h5f::H5Fget_vfd_handle(file.id(), hdf5_sys::h5p::H5P_DEFAULT, &mut handle);
        if status < 0 || handle.is_null() {
            return None;
        }
        let fd = BorrowedFd::borrow_raw(*handle.cast::<std::os::fd::RawFd>());
        fd.try_clone_to_owned().ok().map(File::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hdf5::filters::BloscShuffle;
    use hdf5::types::VarLenUnicode;
    use ndarray::ArrayD;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    const FILTERS: [&str; 6] = [
        "none",
        "gzip",
        "shuffle",
        "shuffle+gzip",
        "blosc",
        "fletcher32",
    ];

    fn random<T: H5Type + Clone>(shape: &[usize], cast: impl Fn(u32) -> T) -> ArrayD<T> {
        let mut rng = StdRng::seed_from_u64(1);
        // A narrow range of values, so that the filters have something to do.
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
            // Resizable, like h5py's, so that a chunk can be larger than the data.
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

    /// The direct read must be taken when expected, and agree with `H5Dread`.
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

        let file = hdf5::File::open(&path).unwrap();
        let dataset = file.dataset("x").unwrap();
        assert_eq!(dataset.read::<T, IxDyn>().unwrap(), data);
        let direct = read::<T, IxDyn>(&dataset);
        let case = format!("{shape:?} {chunk:?} {filter}");
        assert_eq!(direct.is_some(), filter != "fletcher32", "{case}");
        assert!(direct.is_none_or(|x| x == data), "{case}");
    }

    #[test]
    fn matches_h5dread() {
        for filter in FILTERS {
            // Whole number of chunks, a partial last chunk, and a single chunk
            // that extends beyond the data.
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
        // Incompressible, so that HDF5 leaves chunks unfiltered.
        for filter in ["gzip", "shuffle+gzip", "blosc"] {
            let noise = |x: u32| x.wrapping_mul(0x9e37_79b9).rotate_left(x % 32);
            check(&[90_000], Some(&[100]), filter, noise);
        }
        check(&[700_001], None, "none", |x| x as f32);
        check(&[1_000, 333], None, "none", |x| x as f64);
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
        let direct = |file: &hdf5::File, name| read::<i32, IxDyn>(&file.dataset(name).unwrap());

        // Data that may not have reached the disk yet, also when the same file
        // is opened a second time as read-only.
        assert!(direct(&writer, "x").is_none());
        if let Ok(reader) = hdf5::File::open(&path) {
            assert!(direct(&reader, "x").is_none());
        }
        drop(sparse);
        writer.close().unwrap();

        let file = hdf5::File::open(&path).unwrap();
        assert!(direct(&file, "x").is_some());
        assert!(direct(&file, "small").is_none());
        assert!(direct(&file, "unwritten").is_none());
        // Reading as another type needs a conversion.
        assert!(read::<i64, IxDyn>(&file.dataset("x").unwrap()).is_none());
        assert!(read::<f32, IxDyn>(&file.dataset("x").unwrap()).is_none());
    }

    #[test]
    fn strings_match_h5dread() {
        let dir = tempfile::tempdir().unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        // Empty, multi-byte, and some larger than a whole heap collection.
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
            let file = hdf5::File::open(&path).unwrap();
            let dataset = file.dataset("x").unwrap();
            let expected = dataset.read::<VarLenUnicode, IxDyn>().unwrap();
            let expected = expected.mapv(|x| x.as_str().to_owned());
            assert_eq!(expected, data.mapv(|x| x.as_str().to_owned()));
            assert_eq!(
                read_strings::<IxDyn>(&dataset).unwrap(),
                expected,
                "{filter}"
            );
        }

        // Break the heap: this must be noticed rather than give wrong strings.
        let path = dir.path().join("0.h5");
        let bytes = std::fs::read(&path).unwrap();
        let heap = bytes.windows(5).position(|x| x == b"GCOL\x01").unwrap() as u64;
        for (position, value) in [(0, [0xff; 8]), (8, [0xff; 8]), (24, [0xff; 8])] {
            std::fs::write(&path, &bytes).unwrap();
            let raw = File::options().write(true).open(&path).unwrap();
            raw.write_all_at(&value, heap + position).unwrap();
            let file = hdf5::File::open(&path).unwrap();
            assert!(read_strings::<IxDyn>(&file.dataset("x").unwrap()).is_none());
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
            assert!(read::<i32, IxDyn>(&dataset).is_none(), "{filter}");
            assert!(dataset.read::<i32, IxDyn>().is_err(), "{filter}");
        }
    }
}

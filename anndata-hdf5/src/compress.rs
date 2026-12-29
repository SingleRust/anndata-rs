//! Compresses new chunks in parallel. HDF5 uses one thread, and copies each chunk before.
//!
//! HDF5 itself overwrites chunks, because `H5Dwrite_chunk`
//!
//! - keeps outdated information about their filters,
//! - replaces one after another, so that others can read a mix of old and new data.

use super::WRITE_BYTES;
use anyhow::{Context, Result, ensure};
use blosc_src::BLOSC_MAX_OVERHEAD;
use bytemuck::Pod;
use hdf5::{
    Dataset, H5Type,
    datatype::Datatype,
    filters::{Blosc, BloscShuffle, Filter},
};
use hdf5_sys::{
    h5::{herr_t, hsize_t},
    h5d::{H5D_fill_value_t, H5Dwrite_chunk},
    h5i::hid_t,
    h5p::{H5P_DEFAULT, H5Pfill_value_defined},
};
use ndarray::{ArrayView, Axis, IxDyn};
use std::{
    collections::BTreeMap,
    ffi::CStr,
    ops::Range,
    os::raw::c_int,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering::Relaxed},
        mpsc::channel,
    },
    thread,
};

unsafe extern "C" {
    // Missing in `hdf5_sys`
    fn H5Dget_chunk_storage_size(
        dataset: hid_t,
        offset: *const hsize_t,
        size: *mut hsize_t,
    ) -> herr_t;
}

/// Whether partial edge chunks skip the filters. Not in their filter mask.
pub(crate) fn stores_partial_chunks_unfiltered(dataset: &Dataset) -> Option<bool> {
    let plist = dataset.create_plist().ok()?;
    let mut options = 0;
    // SAFETY: `plist` is a live property list.
    let status = unsafe { hdf5_sys::h5p::H5Pget_chunk_opts(plist.id(), &raw mut options) };
    (status >= 0).then_some(options != 0)
}

/// Unused parts of chunks are zeros here.
fn has_fill_value(dataset: &Dataset) -> Option<bool> {
    let plist = dataset.create_plist().ok()?;
    let mut value = H5D_fill_value_t::H5D_FILL_VALUE_ERROR;
    // SAFETY: `plist` is a live property list.
    let status = unsafe { H5Pfill_value_defined(plist.id(), &raw mut value) };
    (status >= 0).then_some(value == H5D_fill_value_t::H5D_FILL_VALUE_USER_DEFINED)
}

/// Smaller parts are written by HDF5.
const MIN_BYTES: usize = 1 << 16;
/// Compressed at once by a thread.
const TASK_BYTES: usize = 1 << 18;
/// Larger chunks are written by HDF5.
const MAX_CHUNK_BYTES: usize = 1 << 26;

pub(crate) struct ChunkWriter<'a> {
    dataset: &'a Dataset,
    shape: Vec<usize>,
    chunk: Vec<usize>,
    codec: Codec,
}

#[derive(Clone, Copy)]
enum Codec {
    Blosc(&'static CStr, c_int, c_int),
    Deflate(c_int),
}

impl<'a> ChunkWriter<'a> {
    /// `None`: only HDF5 can write this.
    pub(crate) fn new<T: H5Type + Pod>(dataset: &'a Dataset, bytes: usize) -> Option<Self> {
        if bytes < MIN_BYTES {
            return None;
        }
        let chunk = dataset.chunk()?;
        let filters = dataset.create_plist().ok()?.get_filters().ok()?;
        let codec = match filters[..] {
            [Filter::Blosc(kind, level, shuffle)] => {
                let name = match kind {
                    Blosc::ZStd => c"zstd",
                    Blosc::LZ4 => c"lz4",
                    _ => return None,
                };
                let shuffle = match shuffle {
                    BloscShuffle::None => blosc_src::BLOSC_NOSHUFFLE,
                    BloscShuffle::Byte => blosc_src::BLOSC_SHUFFLE,
                    BloscShuffle::Bit => blosc_src::BLOSC_BITSHUFFLE,
                };
                Codec::Blosc(name, level.into(), shuffle.try_into().ok()?)
            }
            [Filter::Deflate(level)] => Codec::Deflate(level.into()),
            _ => return None,
        };
        if chunk.iter().product::<usize>() * size_of::<T>() > MAX_CHUNK_BYTES
            || dataset.dtype().ok()? != Datatype::from_type::<T>().ok()?
            || stores_partial_chunks_unfiltered(dataset)?
            || has_fill_value(dataset)?
        {
            return None;
        }
        Some(Self {
            shape: dataset.shape(),
            dataset,
            chunk,
            codec,
        })
    }

    /// The part of `rows` that consists of whole chunks.
    pub(crate) fn whole_rows(&self, rows: &Range<usize>) -> Range<usize> {
        let chunk = self.chunk[0];
        let start = rows.start.next_multiple_of(chunk).min(rows.end);
        let end = if rows.end == self.shape[0] {
            rows.end
        } else {
            rows.end / chunk * chunk
        };
        start..end.max(start)
    }

    /// Whole chunks, up to [`WRITE_BYTES`] each.
    pub(crate) fn parts(
        &self,
        rows: Range<usize>,
        item: usize,
    ) -> impl Iterator<Item = Range<usize>> {
        let row_bytes = self.shape[1..].iter().product::<usize>() * item;
        let step = (WRITE_BYTES / row_bytes)
            .max(1)
            .next_multiple_of(self.chunk[0]);
        let end = rows.end;
        rows.step_by(step).map(move |i| i..(i + step).min(end))
    }

    /// Whether nothing was written to these rows, which are from [`Self::whole_rows`].
    pub(crate) fn is_new(&self, rows: &Range<usize>) -> bool {
        let grid = self.grid(rows.len());
        let _guard = hdf5_sys::LOCK.lock();
        (0..grid.iter().product()).all(|i| {
            let offset = self.offset(&position(&grid, i), rows.start);
            let mut size = 0;
            // SAFETY: open dataset, one offset per axis, valid pointer.
            let status = unsafe {
                H5Dget_chunk_storage_size(self.dataset.id(), offset.as_ptr(), &raw mut size)
            };
            // Chunks that don't exist are an error
            status < 0 || size == 0
        })
    }

    /// Write new rows from [`Self::whole_rows`], with all columns.
    pub(crate) fn write<T: H5Type + Pod + Sync>(
        &self,
        array: &ArrayView<'_, T, IxDyn>,
        start: usize,
    ) -> Result<()> {
        let grid = self.grid(array.len_of(Axis(0)));
        let n_chunks = grid.iter().product::<usize>();
        let chunk_bytes = self.chunk.iter().product::<usize>() * size_of::<T>();
        let per_task = (TASK_BYTES / chunk_bytes).max(1);
        let compress = |task: usize, scratch: &mut Vec<T>, chunks: &mut Chunks| {
            chunks.clear();
            let first = task * per_task;
            (first..n_chunks.min(first + per_task)).try_for_each(|i| {
                let data = self.gather(array, &position(&grid, i), scratch);
                chunks.add(|out| self.codec.compress(data, out))
            })
        };
        let write = |task: usize, chunks: &Chunks| {
            (task * per_task..)
                .zip(chunks.iter())
                .try_for_each(|(i, x)| {
                    let offset = self.offset(&position(&grid, i), start);
                    self.write_chunk(&offset, x)
                })
        };
        in_order(n_chunks.div_ceil(per_task), compress, write)
    }

    /// The number of chunks along each axis.
    fn grid(&self, n_rows: usize) -> Vec<usize> {
        let shape = [&[n_rows], &self.shape[1..]].concat();
        let shape = shape.iter().zip(&self.chunk);
        shape.map(|(n, chunk)| n.div_ceil(*chunk)).collect()
    }

    /// The first element of a chunk, as HDF5 needs it.
    fn offset(&self, position: &[usize], start: usize) -> Vec<u64> {
        let offset = position
            .iter()
            .zip(&self.chunk)
            .map(|(i, x)| (i * x) as u64);
        let mut offset: Vec<_> = offset.collect();
        offset[0] += start as u64;
        offset
    }

    /// One chunk, with zeros after the end of the dataset.
    fn gather<'b, T: Pod>(
        &self,
        array: &'b ArrayView<'_, T, IxDyn>,
        position: &[usize],
        scratch: &'b mut Vec<T>,
    ) -> &'b [T] {
        let mut part = array.view();
        for (axis, (i, chunk)) in position.iter().zip(&self.chunk).enumerate() {
            let end = ((i + 1) * chunk).min(array.shape()[axis]);
            part.slice_axis_inplace(Axis(axis), (i * chunk..end).into());
        }
        let len = self.chunk.iter().product();
        if part.len() == len
            && let Some(data) = part.to_slice()
        {
            return data;
        }
        scratch.clear();
        scratch.resize(len, T::zeroed());
        let is_whole = part.shape()[1..] == self.chunk[1..];
        if is_whole && let Some(data) = part.as_slice() {
            scratch[..data.len()].copy_from_slice(data);
            return scratch;
        }
        let mut out = ndarray::ArrayViewMut::from_shape(&self.chunk[..], scratch)
            .expect("one chunk of elements");
        for (axis, n) in part.shape().iter().enumerate() {
            out.slice_axis_inplace(Axis(axis), (0..*n).into());
        }
        let last = Axis(part.ndim() - 1);
        for (from, mut to) in part.lanes(last).into_iter().zip(out.lanes_mut(last)) {
            match (from.as_slice(), to.as_slice_mut()) {
                (Some(from), Some(to)) => to.copy_from_slice(from),
                _ => to.assign(&from),
            }
        }
        scratch
    }

    fn write_chunk(&self, offset: &[u64], data: &[u8]) -> Result<()> {
        let _guard = hdf5_sys::LOCK.lock();
        // SAFETY: open dataset, one offset per axis, valid slice.
        let status = unsafe {
            H5Dwrite_chunk(
                self.dataset.id(),
                H5P_DEFAULT,
                0,
                offset.as_ptr(),
                data.len(),
                data.as_ptr().cast(),
            )
        };
        ensure!(status >= 0, "HDF5 cannot write a chunk");
        Ok(())
    }
}

/// Compressed chunks, one after another.
#[derive(Default)]
struct Chunks {
    data: Vec<u8>,
    ends: Vec<usize>,
}

impl Chunks {
    fn clear(&mut self) {
        self.data.clear();
        self.ends.clear();
    }

    /// `write` appends one.
    fn add(&mut self, write: impl FnOnce(&mut Vec<u8>) -> Option<()>) -> Option<()> {
        write(&mut self.data)?;
        self.ends.push(self.data.len());
        Some(())
    }

    fn iter(&self) -> impl Iterator<Item = &[u8]> {
        let starts = [0].into_iter().chain(self.ends.iter().copied());
        starts.zip(&self.ends).map(|(a, b)| &self.data[a..*b])
    }
}

/// Prepare tasks in parallel, and write them in order in this thread.
///
/// - Its own threads: rayon could give this one other work, which waits for a lock held here.
/// - Tasks begin in order, and only with an empty buffer. So the next one to write always has one.
/// - This thread also prepares tasks if there is nothing to write.
fn in_order<S: Default, B: Default + Send>(
    n_tasks: usize,
    prepare: impl Fn(usize, &mut S, &mut B) -> Option<()> + Sync,
    write: impl Fn(usize, &B) -> Result<()>,
) -> Result<()> {
    let n_others = rayon::current_num_threads().min(n_tasks).saturating_sub(1);
    let next = AtomicUsize::new(0);
    let run = |scratch: &mut S, mut buffer: B| {
        let i = next.fetch_add(1, Relaxed);
        (i < n_tasks).then(|| {
            let is_done = prepare(i, scratch, &mut buffer).is_some();
            (i, is_done.then_some(buffer))
        })
    };
    let (give, empty) = channel();
    for _ in 0..=2 * n_others {
        let _ = give.send(B::default());
    }
    let empty = Mutex::new(empty);
    let wait_for_empty = || empty.lock().ok()?.recv().ok();
    // The lock is held while others wait, but then there is none
    let try_empty = || empty.try_lock().ok()?.try_recv().ok();

    thread::scope(|scope| {
        let (send, ready) = channel();
        for _ in 0..n_others {
            let send = send.clone();
            let (run, wait_for_empty) = (&run, &wait_for_empty);
            scope.spawn(move || {
                let mut scratch = S::default();
                while let Some(buffer) = wait_for_empty() {
                    // This thread's panic must not leave the writer waiting
                    let result = catch_unwind(AssertUnwindSafe(|| run(&mut scratch, buffer)));
                    let result = result.unwrap_or(Some((n_tasks, None)));
                    let Some(result) = result else {
                        break;
                    };
                    if send.send(result).is_err() {
                        break;
                    }
                }
            });
        }
        drop(send);
        // Threads stop when this is dropped
        let give = give;
        let (mut scratch, mut early) = (S::default(), BTreeMap::new());
        for i in 0..n_tasks {
            let buffer = loop {
                if let Some(x) = early.remove(&i) {
                    break x;
                }
                let done = ready.try_recv().ok();
                let done = done.or_else(|| run(&mut scratch, try_empty()?));
                let done = done.or_else(|| ready.recv().ok());
                let (i, buffer) = done.context("no thread compresses")?;
                early.insert(i, buffer.context("cannot compress a chunk")?);
            };
            write(i, &buffer)?;
            let _ = give.send(buffer);
        }
        Ok(())
    })
}

/// Of a chunk in a grid.
fn position(grid: &[usize], mut i: usize) -> Vec<usize> {
    let mut position = vec![0; grid.len()];
    for (x, n) in position.iter_mut().zip(grid).rev() {
        *x = i % n;
        i /= n;
    }
    position
}

impl Codec {
    /// Appends to `out`. Can be larger than `data`: HDF5 would store that as it is.
    fn compress<T: Pod>(self, data: &[T], out: &mut Vec<u8>) -> Option<()> {
        let item = size_of::<T>();
        let data: &[u8] = bytemuck::cast_slice(data);
        let size = match self {
            Self::Blosc(name, level, shuffle) => {
                out.reserve(data.len() + BLOSC_MAX_OVERHEAD as usize);
                let free = out.spare_capacity_mut();
                // SAFETY: valid buffers with these sizes.
                let size = unsafe {
                    blosc_src::blosc_compress_ctx(
                        level,
                        shuffle,
                        item,
                        data.len(),
                        data.as_ptr().cast(),
                        free.as_mut_ptr().cast(),
                        free.len(),
                        name.as_ptr(),
                        0,
                        1,
                    )
                };
                usize::try_from(size).ok().filter(|x| *x > 0)?
            }
            Self::Deflate(level) => {
                let len = data.len().try_into().ok()?;
                // SAFETY: just a calculation.
                let mut size = unsafe { libz_sys::compressBound(len) };
                out.reserve(size.try_into().ok()?);
                let free = out.spare_capacity_mut().as_mut_ptr().cast();
                // SAFETY: as above.
                let status =
                    unsafe { libz_sys::compress2(free, &raw mut size, data.as_ptr(), len, level) };
                (status == libz_sys::Z_OK).then_some(usize::try_from(size).ok()?)?
            }
        };
        // SAFETY: written above.
        unsafe { out.set_len(out.len() + size) };
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{H5, H5File, open_dataset};
    use super::*;
    use anndata::backend::{Backend, DatasetOp};
    use anndata::data::SelectInfoElem;
    use hdf5::Extents;
    use ndarray::{Array, ArrayD, s};

    fn create(
        file: &H5File,
        name: &str,
        shape: &[usize],
        chunk: &[usize],
        filter: &str,
    ) -> Dataset {
        let shape: Extents = hdf5::SimpleExtents::resizable(shape).into();
        let builder = file.file.new_dataset::<f32>().chunk(chunk);
        let builder = match filter {
            "gzip" => builder.deflate(4),
            "blosc" => builder.blosc_zstd(2, BloscShuffle::Byte),
            "bits" => builder.blosc_zstd(5, BloscShuffle::Bit),
            "lz4" => builder.blosc_lz4(5, BloscShuffle::Byte),
            _ => builder.shuffle().deflate(4),
        };
        builder.shape(shape).create(name).unwrap()
    }

    fn chunks(dataset: &Dataset) -> Vec<(Vec<u64>, u32, Vec<u8>)> {
        let path = std::path::PathBuf::from(dataset.filename());
        dataset.file().unwrap().flush().unwrap();
        let file = std::fs::read(path).unwrap();
        let mut chunks = Vec::new();
        let visit = |x: hdf5::dataset::ChunkInfoRef<'_>| {
            let start = usize::try_from(x.addr).unwrap();
            let end = start + usize::try_from(x.size).unwrap();
            chunks.push((x.offset.to_vec(), x.filter_mask, file[start..end].to_vec()));
            0
        };
        dataset.chunks_visit(visit).unwrap();
        chunks.sort();
        chunks
    }

    /// Same bytes as from HDF5.
    #[test]
    fn test_same_as_hdf5() {
        let dir = tempfile::tempdir().unwrap();
        let file = H5::new(dir.path().join("x.h5")).unwrap();
        let cases: [(&[usize], &[usize]); 6] = [
            (&[100_000], &[16_384]),
            (&[40_000], &[5_000]),
            (&[700, 300], &[128, 128]),
            (&[3_000, 50], &[128, 50]),
            (&[50_000, 1], &[999, 1]),
            (&[90, 40, 30], &[32, 40, 7]),
        ];
        for (i, (shape, chunk)) in cases.into_iter().enumerate() {
            for filter in ["blosc", "bits", "lz4", "gzip", "shuffle"] {
                for is_random in [false, true] {
                    let mut x = 1_u32;
                    let next = |j: usize| {
                        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let value = if is_random { x } else { x >> 29 };
                        #[expect(clippy::cast_precision_loss, reason = "any value")]
                        let small = value as f32 + (j / 1_000) as f32;
                        // Random bytes don't get smaller
                        if is_random {
                            f32::from_bits(x & 0xbfff_ffff)
                        } else {
                            small
                        }
                    };
                    let n = shape.iter().product::<usize>();
                    let array: Array<f32, _> = (0..n).map(next).collect();
                    let array: ArrayD<f32> = array.into_shape_with_order(shape).unwrap();

                    let name = format!("{i} {filter} {is_random}");
                    let theirs = create(&file, &format!("{name} theirs"), shape, chunk, filter);
                    theirs.write(&array).unwrap();
                    let select = vec![SelectInfoElem::full(); shape.len()];
                    let mut fortran = Array::zeros(ndarray::ShapeBuilder::f(array.raw_dim()));
                    fortran.assign(&array);
                    for (order, array) in [("c", array.view()), ("f", fortran.view())] {
                        let name = format!("{name} {order}");
                        create(&file, &name, shape, chunk, filter);
                        let ours = open_dataset(&file.file, &file.state, &name).unwrap();
                        ours.write_array_slice(array.clone().into(), &select)
                            .unwrap();
                        assert_eq!(ours.dataset.read_dyn::<f32>().unwrap(), array, "{name}");
                        // HDF5 leaves out filters that make a chunk larger
                        if !is_random {
                            assert!(chunks(&ours.dataset) == chunks(&theirs), "{name}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_in_order() {
        use std::{cell::RefCell, thread::sleep, time::Duration};

        let slow = |i: usize| sleep(Duration::from_micros(i as u64 * 7919 % 300));
        for n_threads in [1, 2, 3, 16] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n_threads);
            let run = |n_tasks, bad_task: Option<usize>, bad_write: Option<usize>, panics| {
                let written = RefCell::new(Vec::new());
                let prepare = |i: usize, n_done: &mut usize, buffer: &mut Vec<usize>| {
                    slow(i);
                    *n_done += 1;
                    buffer.clear();
                    buffer.push(i);
                    assert!(!panics || bad_task != Some(i), "expected");
                    (bad_task != Some(i)).then_some(())
                };
                let result = in_order(n_tasks, prepare, |i, buffer: &Vec<usize>| {
                    assert_eq!(buffer, &[i]);
                    slow(i + 1);
                    written.borrow_mut().push(i);
                    ensure!(bad_write != Some(i), "full");
                    Ok(())
                });
                (result, written.into_inner())
            };
            pool.build_scoped(rayon::ThreadBuilder::run, |pool| {
                pool.install(|| {
                    for n in [0, 1, 2, 5, 200] {
                        let (result, written) = run(n, None, None, false);
                        result.unwrap();
                        assert!(written.into_iter().eq(0..n));
                    }
                    for bad in [0, 1, 50, 199] {
                        let (result, written) = run(200, Some(bad), None, false);
                        assert!(result.is_err());
                        // Others can still be unfinished
                        assert!(written.len() <= bad);
                        assert!(written.iter().copied().eq(0..written.len()));
                        let (result, written) = run(200, None, Some(bad), false);
                        assert!(result.is_err());
                        assert!(written.into_iter().eq(0..=bad));
                    }
                    // In one of the threads, also in this one
                    let result = catch_unwind(AssertUnwindSafe(|| run(200, Some(77), None, true)));
                    assert!(result.map_or(true, |x| x.0.is_err()));
                });
            })
            .unwrap();
        }
    }

    /// Rows that begin and end within chunks, in a dataset that grows.
    #[test]
    fn test_partial_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let file = H5::new(dir.path().join("x.h5")).unwrap();
        create(&file, "x", &[10, 70], &[128, 32], "blosc");
        let mut dataset = open_dataset(&file.file, &file.state, "x").unwrap();
        #[expect(clippy::cast_precision_loss, reason = "small")]
        let array = Array::from_shape_fn((5_000, 70), |(i, j)| (i * 71 + j) as f32);
        let mut start = 0;
        for end in [700, 1_000, 1_024, 3_333, 3_334, 5_000] {
            // More space than needed, as in `ExtendableDataset`
            dataset.reshape(&(end + 300, 70).into()).unwrap();
            let rows = array.slice(s![start..end, ..]);
            let select: [SelectInfoElem; 2] = [(start..end).into(), SelectInfoElem::full()];
            dataset.write_array_slice(rows.into(), &select).unwrap();
            start = end;
        }
        // Overwrite complete chunks that HDF5 has in memory
        let part = array.slice(s![100..2_000, ..]).mapv(|x| -x);
        let select: [SelectInfoElem; 2] = [(100..2_000).into(), SelectInfoElem::full()];
        dataset
            .write_array_slice(part.view().into(), &select)
            .unwrap();
        dataset.reshape(&(5_000, 70).into()).unwrap();
        let mut expected = array.clone();
        expected.slice_mut(s![100..2_000, ..]).assign(&part);
        assert_eq!(dataset.dataset.read_2d::<f32>().unwrap(), expected);
        file.file.flush().unwrap();
        dataset.reshape(&(5_200, 70).into()).unwrap();
        let read = dataset.dataset.read_2d::<f32>().unwrap();
        assert_eq!(read.slice(s![..5_000, ..]), expected);
        assert!(read.slice(s![5_000.., ..]).iter().all(|x| *x == 0.0));
    }
}

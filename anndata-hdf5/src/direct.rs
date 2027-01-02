//! Parallel reads that bypass `H5Dread`.
//!
//! - HDF5 only gives the chunk locations.
//! - Chunks are read and decoded in parallel, into the output buffer.
//! - `None` means unsupported, failed or changed meanwhile: use `H5Dread`.
#![allow(
    clippy::single_range_in_vec_init,
    reason = "a list of row ranges, often only one"
)]

mod chunks;
mod codec;
mod file;
mod output;
mod source;
mod strings;

use crate::state::{DatasetState, Snapshot};
use anndata::backend::{MIN_HUGE_PAGES_BYTES, advise_huge_pages};
use bytemuck::Pod;
use hdf5::{Dataspace, H5Type, Selection, dataset::Dataset, datatype::Datatype};
use ndarray::{Array, Dimension, IxDyn};
use source::Source;
use std::{any::TypeId, ops::Range, sync::Arc};
pub(crate) use strings::read_strings;

/// Smaller datasets are faster with `H5Dread`.
const MIN_BYTES: usize = 64 * 1024;

/// Largest read without other threads, unless it has to be decoded.
const SERIAL_BYTES: usize = 1024 * 1024;
const SERIAL_BYTES_FILTERED: usize = 128 * 1024;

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

#[cfg(test)]
#[allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "test data"
)]
mod tests;

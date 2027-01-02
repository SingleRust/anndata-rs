//! Writes of arrays, in parts and on several threads.

use crate::{H5Dataset, compress::ChunkWriter, into_selection, read::selected_rows};
use anndata::{
    backend::DatasetOp,
    data::{SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds},
};
use anyhow::{Result, ensure};
use bytemuck::Pod;
use hdf5::{H5Type, dataset::Dataset};
use itertools::Itertools;
use ndarray::{ArrayView, Axis, CowArray, IxDyn};
use std::ops::Range;

/// More is written in parts.
pub(super) const WRITE_BYTES: usize = 1 << 26;

/// Parts of up to [`WRITE_BYTES`]. `None`: write at once.
fn split_rows<T>(
    dataset: &H5Dataset,
    bounds: &SelectInfoBounds,
) -> Option<impl Iterator<Item = Range<usize>> + use<T>> {
    let (rows, rest) = bounds.as_ref().split_first()?;
    let SelectInfoElemBounds::Slice(rows) = rows else {
        return None;
    };
    let row_bytes = size_of::<T>()
        * rest
            .iter()
            .map(SelectInfoElemBounds::len)
            .product::<usize>();
    if rows.step != 1 || rows.end.saturating_sub(rows.start) * row_bytes <= WRITE_BYTES {
        return None;
    }
    let chunk = dataset.dataset.chunk().map_or(1, |x| x[0]);
    let step = (WRITE_BYTES / row_bytes).max(1).next_multiple_of(chunk);
    let (start, end) = (rows.start, rows.end);
    Some(
        (start / step..end.div_ceil(step))
            .map(move |i| (i * step).max(start)..((i + 1) * step).min(end)),
    )
}

/// `more` counts bytes outside of the array.
pub(super) fn write_array_impl<T, S>(
    container: &H5Dataset,
    arr: &CowArray<'_, T, IxDyn>,
    selection: &[S],
    more: Option<fn(&T) -> usize>,
) -> Result<()>
where
    T: H5Type + Clone,
    S: AsRef<SelectInfoElem>,
{
    let bounds = SelectInfoBounds::new(&selection, &container.shape())?;
    ensure!(
        bounds
            .iter()
            .map(SelectInfoElemBounds::len)
            .eq(arr.shape().iter().copied()),
        "cannot write an array of shape {:?} to {} selected elements",
        arr.shape(),
        bounds.iter().map(SelectInfoElemBounds::len).join(" x ")
    );
    let Some(parts) = split_rows::<T>(container, &bounds) else {
        return write_part(container, &arr.view(), selection, &bounds, more);
    };
    let mut selection: Vec<_> = selection.iter().map(|x| x.as_ref().clone()).collect();
    let mut start = 0;
    for rows in parts {
        let end = start + rows.len();
        selection[0] = rows.into();
        let arr = arr.slice_axis(Axis(0), (start..end).into());
        let bounds = SelectInfoBounds::new(&selection, &container.shape())?;
        write_part(container, &arr, &selection, &bounds, more)?;
        start = end;
    }
    Ok(())
}

fn write_part<T, S>(
    container: &H5Dataset,
    arr: &ArrayView<'_, T, IxDyn>,
    selection: &[S],
    bounds: &SelectInfoBounds,
    more: Option<fn(&T) -> usize>,
) -> Result<()>
where
    T: H5Type + Clone,
    S: AsRef<SelectInfoElem>,
{
    // Small items can waste half of their space
    let more = more.map_or(0, |f| arr.iter().map(|x| 2 * f(x) + 64).sum());
    let bytes = written_bytes(&container.dataset, bounds, size_of::<T>()) + more as u64;
    let state = &container.state;
    state.file().reserve(&container.dataset, bytes)?;
    let (select, _) = into_selection(selection, container.shape())?;
    let _change = state.change();
    container
        .dataset
        .write_slice(&arr.as_standard_layout(), select)?;
    Ok(())
}

/// Compressed on all threads if possible.
pub(super) fn write_numeric<T, S>(
    container: &H5Dataset,
    arr: &CowArray<'_, T, IxDyn>,
    selection: &[S],
) -> Result<()>
where
    T: H5Type + Pod + Sync,
    S: AsRef<SelectInfoElem>,
{
    let dataset = &container.dataset;
    let shape = container.shape();
    if let Some(writer) = ChunkWriter::new::<T>(dataset, arr.len() * size_of::<T>())
        && let bounds = SelectInfoBounds::new(&selection, &shape)?
        && let Some(rows) = selected_rows(&bounds, &shape)
        && rows.len() == arr.len_of(Axis(0))
        && arr.shape()[1..] == shape.as_ref()[1..]
        && let whole = writer.whole_rows(&rows)
        && !whole.is_empty()
    {
        let mut selection: Vec<_> = selection.iter().map(|x| x.as_ref().clone()).collect();
        let get = |part: &Range<usize>| {
            let part = part.start - rows.start..part.end - rows.start;
            arr.slice_axis(Axis(0), part.into())
        };
        for part in [rows.start..whole.start, whole.end..rows.end] {
            if !part.is_empty() {
                let arr = get(&part).into();
                selection[0] = part.into();
                write_array_impl(container, &arr, &selection, None)?;
            }
        }
        let state = &container.state;
        for part in writer.parts(whole, size_of::<T>()) {
            selection[0] = part.clone().into();
            if !writer.is_new(&part) {
                write_array_impl(container, &get(&part).into(), &selection, None)?;
                continue;
            }
            let bounds = SelectInfoBounds::new(&selection, &shape)?;
            let bytes = written_bytes(dataset, &bounds, size_of::<T>());
            state.file().reserve(dataset, bytes)?;
            let _change = state.change();
            writer.write(&get(&part), part.start)?;
        }
        return Ok(());
    }
    write_array_impl(container, arr, selection, None)
}

/// The most that a write to these elements adds to the file.
fn written_bytes(dataset: &Dataset, bounds: &SelectInfoBounds, item: usize) -> u64 {
    let shape = dataset.shape();
    let Some(chunk) = dataset.chunk() else {
        return (shape.iter().product::<usize>() * item) as u64;
    };
    let n_chunks = |((x, &chunk), &n): ((&SelectInfoElemBounds, &usize), &usize)| match x {
        _ if x.is_empty() => 0,
        SelectInfoElemBounds::Slice(_) => {
            let (a, b) = (x.index(0) / chunk, x.index(x.len() - 1) / chunk);
            a.abs_diff(b) + 1
        }
        SelectInfoElemBounds::Index(x) => x.len().min(n.div_ceil(chunk)),
    };
    let n: usize = bounds
        .iter()
        .zip(&chunk)
        .zip(&shape)
        .map(n_chunks)
        .product();
    // Compression can add some, and each chunk is in an index
    let bytes = chunk.iter().product::<usize>() * item;
    (n * (bytes + bytes / 64 + 256)) as u64
}

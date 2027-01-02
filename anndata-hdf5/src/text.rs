//! Writes variable-length strings, which HDF5 converts one by one.
//!
//! A draft would need that twice. So it gets the bytes of each array as they are, and only
//! the commit writes the strings to their dataset.

use crate::{
    FileState, H5Dataset, OBJECT_BYTES,
    read::selected_rows,
    write::{WRITE_BYTES, write_array_impl},
};
use anndata::backend::DatasetOp;
use anndata::data::{SelectInfoBounds, SelectInfoElem};
use anyhow::{Context, Result, ensure};
use hdf5::{
    Dataset, Group, H5Type,
    types::{TypeDescriptor, VarLenUnicode},
};
use ndarray::{Array, ArrayView, Axis, CowArray, IxDyn};
use std::{ffi::CStr, ops::Range, os::raw::c_char};

/// Name in the draft, with a number after it.
const NAME: &str = "anndata-rs-text-";
/// Fewer strings are written as usual.
const MIN_STRINGS: usize = 64;

/// Strings of a draft that are not in their dataset yet.
pub(crate) struct Text {
    name: String,
    path: String,
    rows: Range<usize>,
}

/// For HDF5 this is the same as [`VarLenUnicode`], but it owns nothing.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct StrPointer(*const c_char);

// SAFETY: a pointer to a string that ends with zero.
unsafe impl H5Type for StrPointer {
    fn type_descriptor() -> TypeDescriptor {
        VarLenUnicode::type_descriptor()
    }
}

impl StrPointer {
    fn len(&self) -> usize {
        // SAFETY: made in `with_pointers`, which keeps the bytes.
        unsafe { CStr::from_ptr(self.0) }.count_bytes()
    }
}

/// Each string, with a zero after it.
fn join(strings: &ArrayView<'_, String, IxDyn>) -> Result<Vec<u8>> {
    let len = strings.iter().map(|x| x.len() + 1).sum();
    let mut bytes = Vec::with_capacity(len);
    for x in strings {
        ensure!(!x.as_bytes().contains(&0), "HDF5 cannot store {x:?}");
        bytes.extend_from_slice(x.as_bytes());
        bytes.push(0);
    }
    Ok(bytes)
}

/// `bytes` are from [`join`].
fn with_pointers(
    bytes: &[u8],
    shape: &[usize],
    write: impl FnOnce(CowArray<'_, StrPointer, IxDyn>) -> Result<()>,
) -> Result<()> {
    ensure!(bytes.last().is_none_or(|x| *x == 0), "invalid strings");
    let strings = bytes.split_inclusive(|x| *x == 0);
    let pointers = strings.map(|x| StrPointer(x.as_ptr().cast())).collect();
    write(Array::from_shape_vec(shape, pointers)?.into())
}

pub(super) fn write<S: AsRef<SelectInfoElem>>(
    dataset: &H5Dataset,
    strings: &ArrayView<'_, String, IxDyn>,
    selection: &[S],
) -> Result<()> {
    let shape = dataset.shape();
    let bounds = SelectInfoBounds::new(&selection, &shape)?;
    let rows = selected_rows(&bounds, &shape).filter(|rows| {
        rows.len() == strings.len_of(Axis(0)) && strings.shape()[1..] == shape.as_ref()[1..]
    });
    if let Some(rows) = rows
        && postpone(dataset, strings, &rows)?
    {
        return Ok(());
    }
    finish(&dataset.dataset, dataset.state.file())?;
    let bytes = join(strings)?;
    with_pointers(&bytes, strings.shape(), |strings| {
        write_array_impl(dataset, &strings, selection, Some(StrPointer::len))
    })
}

/// Only store the bytes, if this is a draft.
fn postpone(
    dataset: &H5Dataset,
    strings: &ArrayView<'_, String, IxDyn>,
    rows: &Range<usize>,
) -> Result<bool> {
    let state = dataset.state.file();
    let Some(mut texts) = state.postponed() else {
        return Ok(false);
    };
    // The order matters, so later strings have to follow
    if strings.is_empty() || (strings.len() < MIN_STRINGS && texts.is_empty()) {
        return Ok(false);
    }
    let dataset = &dataset.dataset;
    let (file, path) = (dataset.file()?, dataset.name());
    let is_linked = path.starts_with('/')
        && file.link_exists(&path)
        && file.loc_info_by_name(&path)?.token == dataset.loc_info()?.token;
    if !is_linked {
        return Ok(false);
    }
    let len: usize = strings.iter().map(String::len).sum();
    let step = strings
        .len_of(Axis(0))
        .div_ceil(len.div_ceil(WRITE_BYTES).max(1));
    for (i, part) in strings.axis_chunks_iter(Axis(0), step).enumerate() {
        let bytes = join(&part)?;
        state.reserve(&file, bytes.len() as u64 + OBJECT_BYTES)?;
        let _change = state.change();
        let start = rows.start + i * step;
        let text = Text {
            name: format!("{NAME}{}", texts.len()),
            path: path.clone(),
            rows: start..start + part.len_of(Axis(0)),
        };
        text.save(&file, &bytes)?;
        texts.push(text);
    }
    Ok(true)
}

/// Write postponed strings to their datasets in the draft. Call before anything that needs
/// them there, or that changes the datasets.
pub(super) fn finish(object: &hdf5::Location, state: &FileState) -> Result<()> {
    let Some(mut texts) = state.postponed() else {
        return Ok(());
    };
    if texts.is_empty() {
        return Ok(());
    }
    let file = object.file()?;
    state.reserve(&file, copied_bytes(&file)?)?;
    for text in texts.iter() {
        text.write(&file, &file, &text.path, state)?;
        file.unlink(&text.name)?;
    }
    texts.clear();
    Ok(())
}

/// Same before the dataset gets `n_rows`.
pub(super) fn finish_cut(dataset: &H5Dataset, shape: &[usize]) -> Result<()> {
    let state = dataset.state.file();
    let is_cut = state.postponed().is_some_and(|texts| {
        let old = dataset.dataset.shape();
        let is_same = shape.len() == old.len() && shape.get(1..) == old.get(1..);
        let path = dataset.dataset.name();
        let mut texts = texts.iter().filter(|x| x.path == path);
        texts.any(|x| !is_same || x.rows.end > shape[0])
    });
    if is_cut {
        finish(&dataset.dataset, state)?;
    }
    Ok(())
}

/// Write the postponed strings of the element `name` in a draft to its copy in `to`.
pub(super) fn copy(from: &Group, name: &str, to: &Group, state: &FileState) -> Result<()> {
    for i in 0.. {
        let text = format!("{NAME}{i}");
        if !from.link_exists(&text) {
            break;
        }
        let text = Text::load(from, text)?;
        let path = text.path.trim_start_matches('/');
        if path.split('/').next() == Some(name) {
            text.write(from, to, path, state)?;
        }
    }
    Ok(())
}

/// The most that [`copy`] adds to the file, for all elements.
pub(super) fn copied_bytes(from: &Group) -> Result<u64> {
    let mut total = 0;
    for i in 0.. {
        let text = format!("{NAME}{i}");
        if !from.link_exists(&text) {
            break;
        }
        let rows = Text::load(from, text.clone())?.rows.len() as u64;
        total += 2 * from.dataset(&text)?.size() as u64 + 64 * rows + OBJECT_BYTES;
    }
    Ok(total)
}

impl Text {
    fn save(&self, to: &Group, bytes: &[u8]) -> Result<()> {
        let dataset = to.new_dataset::<u8>().shape(bytes.len());
        let dataset = dataset.create(self.name.as_str())?;
        dataset.write_raw(bytes)?;
        let path = self.path.as_bytes();
        dataset.new_attr_builder().with_data(path).create("path")?;
        let rows = [self.rows.start as u64, self.rows.end as u64];
        dataset.new_attr_builder().with_data(&rows).create("rows")?;
        Ok(())
    }

    fn load(from: &Group, name: String) -> Result<Self> {
        let dataset = from.dataset(&name)?;
        let path = String::from_utf8(dataset.attr("path")?.read_raw()?)?;
        let rows = dataset.attr("rows")?.read_raw::<u64>()?;
        let [start, end] = rows[..].try_into().context("invalid rows")?;
        let rows = usize::try_from(start)?..usize::try_from(end)?;
        Ok(Self { name, path, rows })
    }

    /// Space was reserved before.
    fn write(&self, from: &Group, to: &Group, path: &str, state: &FileState) -> Result<()> {
        let dataset: Dataset = to.dataset(path)?;
        let bytes = from.dataset(&self.name)?.read_raw::<u8>()?;
        let mut shape = dataset.shape();
        ensure!(!shape.is_empty(), "strings without rows");
        shape[0] = self.rows.len();
        let dataset_state = state.dataset(&dataset);
        let _change = dataset_state.change();
        let rows = [SelectInfoElem::from(self.rows.clone())];
        let rest = std::iter::repeat_n(SelectInfoElem::full(), shape.len() - 1);
        let select: Vec<_> = rows.into_iter().chain(rest).collect();
        let (select, _) = super::into_selection(&select, dataset.shape().into())?;
        with_pointers(&bytes, &shape, |strings| {
            Ok(dataset.write_slice(&strings, select)?)
        })
    }
}

#[cfg(test)]
mod tests;

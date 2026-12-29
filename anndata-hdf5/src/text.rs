//! Writes variable-length strings, which HDF5 converts one by one.
//!
//! A draft would need that twice. So it gets the bytes of each array as they are, and only
//! the commit writes the strings to their dataset.

use super::{FileState, H5Dataset, OBJECT_BYTES, WRITE_BYTES, selected_rows, write_array_impl};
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
mod tests {
    use super::super::{H5, H5File};
    use super::*;
    use anndata::backend::{
        AttributeOp, Backend, DraftOp, GroupOp, Replacement, StoreOp, WriteConfig,
    };
    use ndarray::{Array1, Array2, s};

    fn strings(n: usize) -> Array1<String> {
        let one = |i: usize| match i % 5 {
            0 => String::new(),
            1 => "é".repeat(i % 300),
            _ => format!("name {i}"),
        };
        (0..n).map(one).collect()
    }

    fn n_postponed(file: &H5File) -> usize {
        file.state.postponed().unwrap().len()
    }

    fn commit(draft: super::super::H5Draft) {
        let change = Replacement {
            name: "0".into(),
            target: "x".into(),
            keep: None,
        };
        draft.commit(&[change]).unwrap();
    }

    /// Written once by the commit, unless something needs the strings before.
    #[test]
    fn test_drafts() {
        let dir = tempfile::tempdir().unwrap();
        let all = strings(5_000);
        let config = WriteConfig {
            compression: None,
            block_size: Some(1_000.into()),
        };
        for case in ["commit", "read", "cut", "delete", "few"] {
            let file = H5::new(dir.path().join(format!("{case}.h5"))).unwrap();
            file.new_array_dataset("x", strings(200).into(), config.clone())
                .unwrap();
            let draft = file.new_draft(None).unwrap();
            let group = draft.group().new_group("0").unwrap();
            let aside = H5File {
                file: group.group.file().unwrap(),
                state: group.state.clone(),
            };
            let mut new = group
                .new_empty_dataset::<String>("a", &6_000.into(), config.clone())
                .unwrap();
            for rows in [0..1_700, 1_700..4_990, 4_990..5_000] {
                let part = all.slice(s![rows.clone()]);
                let rows = SelectInfoElem::from(rows);
                new.write_array_slice(part.into(), &[rows]).unwrap();
            }
            assert_eq!(n_postponed(&aside), 3);
            new.reshape(&5_000.into()).unwrap();
            assert_eq!(n_postponed(&aside), 3);
            let mut expected = all.clone();
            match case {
                "read" => {
                    let read = new.read_array::<String, ndarray::Ix1>().unwrap();
                    assert_eq!(read, all);
                    assert_eq!(n_postponed(&aside), 0);
                }
                "cut" => {
                    new.reshape(&4_000.into()).unwrap();
                    assert_eq!(n_postponed(&aside), 0);
                    new.reshape(&5_000.into()).unwrap();
                    expected.slice_mut(s![4_000..]).fill(String::new());
                }
                "delete" => {
                    drop(new);
                    group.delete("a").unwrap();
                    expected = strings(300);
                    new = group
                        .new_array_dataset("a", expected.view().into(), config.clone())
                        .unwrap();
                    assert_eq!(n_postponed(&aside), 1);
                }
                "few" => {
                    // Over strings that are not in the dataset yet
                    let one = Array1::from_elem(1, "new".to_owned());
                    let rows = SelectInfoElem::from(2_000..2_001);
                    new.write_array_slice(one.view().into(), &[rows]).unwrap();
                    expected[2_000] = "new".to_owned();
                }
                _ => {}
            }
            new.new_attr("key", 1).unwrap();
            drop((new, group, aside));
            commit(draft);
            let new = file.open_dataset("x/a").unwrap();
            let read = new.read_array::<String, ndarray::Ix1>().unwrap();
            assert!(read == expected, "{case}");
            assert_eq!(new.get_attr::<i64>("key").unwrap(), 1);
            assert_eq!(file.file.member_names().unwrap(), ["x"]);
        }
    }

    #[test]
    fn test_shapes_and_errors() {
        let dir = tempfile::tempdir().unwrap();
        let file = H5::new(dir.path().join("x.h5")).unwrap();
        let config = WriteConfig {
            compression: None,
            block_size: Some((7, 3).into()),
        };
        file.new_scalar_dataset("x", &1).unwrap();
        let table: Array2<String> = strings(400).into_shape_with_order((100, 4)).unwrap();
        let draft = file.new_draft(None).unwrap();
        let group = draft.group();
        drop(
            group
                .new_array_dataset("0", table.view().into(), config.clone())
                .unwrap(),
        );
        commit(draft);
        let read = file.open_dataset("x").unwrap();
        let read = read.read_array::<String, ndarray::Ix2>().unwrap();
        assert_eq!(read, table);

        let mut bad = table.clone();
        bad[[50, 1]] = "a\0b".to_owned();
        let draft = file.new_draft(None).unwrap();
        for group in [draft.group(), &file.open_group("/").unwrap()] {
            let result = group.new_array_dataset("bad", bad.view().into(), config.clone());
            assert!(result.err().unwrap().to_string().contains("cannot store"));
        }
    }
}

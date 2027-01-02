use crate::data::instance::{is_none_slice, isinstance_of_arr};

use anndata::data::{SelectInfo, SelectInfoElem, Shape};
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;

/// Converts a Python index into a `SelectInfo` for the given `shape`.
///
/// # Errors
///
/// Returns an error if `ob` is neither a full slice nor a tuple, or one of its elements is not a valid index for its dimension.
pub fn to_select_info(ob: &Bound<'_, PyAny>, shape: &Shape) -> PyResult<SelectInfo> {
    let ndim = shape.ndim();
    if is_none_slice(ob)? {
        Ok(std::iter::repeat_n(SelectInfoElem::full(), ndim).collect())
    } else if ob.is_instance_of::<pyo3::types::PyTuple>() {
        ob.try_iter()?
            .zip(shape.as_ref())
            .map(|(x, len)| to_select_elem(&x?, *len))
            .collect()
    } else {
        Err(PyTypeError::new_err(format!(
            "indexing with {} is not supported yet",
            ob.get_type()
        )))
    }
}

/// Converts a Python object into a `SelectInfoElem` for array indexing.
///
/// This function handles multiple Python indexing types and converts them to a unified
/// `SelectInfoElem` representation:
///
/// - **`PySlice`**: Converts Python slice objects (e.g., `1:5:2`) into a `Slice` with
///   start, stop, and step values.
/// - **None**: Represents a full selection (equivalent to `:`).
/// - **An integer**: A single index, from the end if negative.
/// - **Boolean NumPy array**: Validates the array has dtype `bool` and matches the
///   expected length, then converts to indices via `boolean_mask_to_indices`.
/// - **Iterable of booleans**: Attempts to extract as a Python iterable of booleans.
///   If successful and length matches, converts to indices. If length is 0, returns
///   empty selection. If length mismatches, returns an error.
/// - **Iterable of integers**: Indices, from the end if negative.
///
/// # Arguments
///
/// * `ob` - A Python object to be interpreted as an index or mask.
/// * `length` - The expected length of the dimension being indexed.
///
/// # Errors
///
/// Returns an error if a boolean mask's length does not match the expected `length`, or an
/// index is out of bounds.
///
/// # Returns
///
/// A `SelectInfoElem` representing the selection operation.
pub fn to_select_elem(ob: &Bound<'_, PyAny>, length: usize) -> PyResult<SelectInfoElem> {
    let select = if let Ok(slice) = ob.cast::<pyo3::types::PySlice>() {
        let s = slice.indices(length.try_into()?)?;
        match s.slicelength.cast_signed() {
            0 => SelectInfoElem::empty(),
            // Like in `ndarray`, the range has the selected rows, and a negative step
            // goes through it from the end.
            n if s.step < 0 => ndarray::Slice {
                start: s.start + (n - 1) * s.step,
                end: Some(s.start + 1),
                step: s.step,
            }
            .into(),
            _ => ndarray::Slice {
                start: s.start,
                end: Some(s.stop),
                step: s.step,
            }
            .into(),
        }
    } else if is_none_slice(ob)? {
        SelectInfoElem::full()
    } else if let Ok(i) = ob.extract::<i64>() {
        position(i, length)?.into()
    } else if isinstance_of_arr(ob)? && kind_of(ob)? == "b" {
        let arr = ob.extract::<numpy::PyReadonlyArray1<bool>>()?;
        if arr.len()? == length {
            boolean_mask_to_indices(arr.as_array().into_iter().copied()).into()
        } else {
            return Err(mask_length_error(arr.len()?, length));
        }
    } else if isinstance_of_arr(ob)? && matches!(kind_of(ob)?.as_str(), "i" | "u") {
        let arr = ob.call_method1("astype", ("int64",))?;
        let arr = arr.extract::<numpy::PyReadonlyArray1<i64>>()?;
        positions(arr.as_array().iter().copied(), length)?.into()
    } else {
        let boolean_mask: PyResult<Vec<bool>> = ob.try_iter()?.map(|x| x?.extract()).collect();
        if let Ok(mask) = boolean_mask {
            if mask.len() == length {
                boolean_mask_to_indices(mask.into_iter()).into()
            } else if mask.is_empty() {
                Vec::new().into()
            } else {
                return Err(mask_length_error(mask.len(), length));
            }
        } else {
            let indices = ob.try_iter()?.map(|x| x?.extract());
            positions(indices.collect::<PyResult<Vec<_>>>()?, length)?.into()
        }
    };
    Ok(select)
}

/// The letter that numpy has for the type.
fn kind_of(arr: &Bound<'_, PyAny>) -> PyResult<String> {
    arr.getattr("dtype")?.getattr("kind")?.extract()
}

fn positions(indices: impl IntoIterator<Item = i64>, length: usize) -> PyResult<Vec<usize>> {
    indices.into_iter().map(|i| position(i, length)).collect()
}

/// Like in Python, negative ones are from the end.
fn position(i: i64, length: usize) -> PyResult<usize> {
    let from_start = usize::try_from(i).ok();
    from_start
        .or_else(|| length.checked_sub(usize::try_from(i.unsigned_abs()).ok()?))
        .filter(|x| *x < length)
        .ok_or_else(|| {
            let message = format!("index {i} is out of bounds for axis with size {length}");
            PyIndexError::new_err(message)
        })
}

fn mask_length_error(mask_len: usize, length: usize) -> PyErr {
    PyIndexError::new_err(format!(
        "boolean mask of length {mask_len} does not match dimension of length {length}"
    ))
}

fn boolean_mask_to_indices<I>(iter: I) -> Vec<usize>
where
    I: Iterator<Item = bool>,
{
    iter.enumerate()
        .filter_map(|(i, x)| if x { Some(i) } else { None })
        .collect()
}

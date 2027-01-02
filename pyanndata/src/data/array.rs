use crate::data::{isinstance_of_arr, isinstance_of_csr};

use anndata::{
    backend::{MIN_HUGE_PAGES_BYTES, advise_huge_pages, run_isolated},
    data::{CsrNonCanonical, DynArray, DynCsrNonCanonical, DynIndSparseMatrix, DynSparseMatrix},
};
use ndarray::{ArrayD, ArrayViewD, ShapeBuilder};
use numpy::{IntoPyArray, PyReadonlyArrayDyn};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{IntoPyDict, PyString},
};
use rayon::prelude::*;
use sprs::{
    CompressedStorage::{CSC, CSR},
    CsMatI, SpIndex,
};

macro_rules! proc_py_numeric {
    ($dtype:expr, $data:expr, $ty_anno:ident $(, $($gen:tt),*)?) => {
        match $dtype {
            "int8" => {
                let x: $ty_anno<i8 $(, $($gen),*)?> = $data;
                x.into()
            }
            "int16" => {
                let x: $ty_anno<i16 $(, $($gen),*)?> = $data;
                x.into()
            }
            "int32" => {
                let x: $ty_anno<i32 $(, $($gen),*)?> = $data;
                x.into()
            }
            "int64" => {
                let x: $ty_anno<i64 $(, $($gen),*)?> = $data;
                x.into()
            }
            "uint8" => {
                let x: $ty_anno<u8 $(, $($gen),*)?> = $data;
                x.into()
            }
            "uint16" => {
                let x: $ty_anno<u16 $(, $($gen),*)?> = $data;
                x.into()
            }
            "uint32" => {
                let x: $ty_anno<u32 $(, $($gen),*)?> = $data;
                x.into()
            }
            "uint64" => {
                let x: $ty_anno<u64 $(, $($gen),*)?> = $data;
                x.into()
            }
            "float32" => {
                let x: $ty_anno<f32 $(, $($gen),*)?> = $data;
                x.into()
            }
            "float64" => {
                let x: $ty_anno<f64 $(, $($gen),*)?> = $data;
                x.into()
            }
            "bool" => {
                let x: $ty_anno<bool $(, $($gen),*)?> = $data;
                x.into()
            }
            other => {
                return Err(PyTypeError::new_err(format!(
                    "converting python type '{other}' is not supported"
                )))
            }
        }
    };
}

/// Extract each element as a string, returning the first error.
fn extract_strings(py: Python<'_>, arr: &ArrayViewD<'_, Py<PyAny>>) -> PyResult<ArrayD<String>> {
    let mut err = None;
    let out = arr.map(|x| {
        x.extract::<String>(py).unwrap_or_else(|e| {
            err.get_or_insert(e);
            String::new()
        })
    });
    err.map_or(Ok(out), Err)
}

pub(super) fn to_array(ob: &Bound<'_, PyAny>) -> PyResult<DynArray> {
    let py = ob.py();
    let dtype = ob.getattr("dtype")?.getattr("char")?;
    let dtype = dtype.extract::<&str>()?;
    let arr = if dtype == "U" || dtype == "S" {
        let arr = ob
            .getattr("astype")?
            .call1(("object",))?
            .extract::<PyReadonlyArrayDyn<Py<PyAny>>>()?;
        extract_strings(py, &arr.as_array())?.into()
    } else if dtype == "O" {
        let arr = ob.extract::<PyReadonlyArrayDyn<Py<PyAny>>>()?;
        extract_strings(py, &arr.as_array())?.into()
    } else {
        let ty = ob.getattr("dtype")?.getattr("name")?;
        let ty = ty.extract::<&str>()?;
        proc_py_numeric!(
            ty,
            copy_array(&ob.extract::<PyReadonlyArrayDyn<_>>()?.as_array()),
            ArrayD
        )
    };
    Ok(arr)
}

fn astype<T: numpy::Element + Copy>(arr: &Bound<'_, PyAny>, dtype: &str) -> PyResult<Vec<T>> {
    let kwargs = [("copy", false)].into_py_dict(arr.py())?;
    data_vec(&arr.call_method("astype", (dtype,), Some(&kwargs))?)
}

fn data_vec<T: numpy::Element + Copy>(data: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    let data = data.extract::<PyReadonlyArrayDyn<T>>()?;
    let data = data.as_array();
    // `None`: with gaps, or in another order
    Ok(data
        .as_slice()
        .map_or_else(|| data.iter().copied().collect(), copy_slice))
}

/// Keeps the order of the axes in memory.
fn copy_array<T: Copy + Send + Sync>(data: &ArrayViewD<'_, T>) -> ArrayD<T> {
    let shape = data.raw_dim();
    let copy = if let Some(x) = data.as_slice() {
        ArrayD::from_shape_vec(shape, copy_slice(x))
    } else if let Some(x) = data.t().as_slice() {
        ArrayD::from_shape_vec(shape.f(), copy_slice(x))
    } else {
        Ok(data.to_owned())
    };
    copy.expect("as many items as before")
}

fn copy_slice<T: Copy + Send + Sync>(data: &[T]) -> Vec<T> {
    copy_slices(&[data])
}

/// One after the other, large ones in parallel.
fn copy_slices<T: Copy + Send + Sync>(slices: &[&[T]]) -> Vec<T> {
    const PART_BYTES: usize = 1 << 20;
    let n: usize = slices.iter().map(|x| x.len()).sum();
    if n * size_of::<T>() < MIN_HUGE_PAGES_BYTES {
        return slices.concat();
    }
    let mut copy = Vec::with_capacity(n);
    let part = (PART_BYTES / size_of::<T>()).max(1);
    let mut out = &mut copy.spare_capacity_mut()[..n];
    advise_huge_pages(out);
    let mut parts = Vec::new();
    for slice in slices {
        let (now, later) = out.split_at_mut(slice.len());
        parts.extend(now.chunks_mut(part).zip(slice.chunks(part)));
        out = later;
    }
    run_isolated(|| {
        parts.into_par_iter().for_each(|(out, data)| {
            for (out, x) in out.iter_mut().zip(data) {
                out.write(*x);
            }
        });
    });
    // SAFETY: all written above.
    unsafe { copy.set_len(n) };
    copy
}

/// Put the rows of arrays below each other, copying them once.
///
/// `None` if this needs more than that, e.g. for different types or unsorted columns.
pub(crate) fn stack<'py>(arrays: &[Bound<'py, PyAny>]) -> PyResult<Option<Bound<'py, PyAny>>> {
    type Is<'py> = fn(&Bound<'py, PyAny>) -> PyResult<bool>;
    let are_all = |is: Is<'py>| {
        arrays
            .iter()
            .try_fold(true, |all, x| Ok::<_, PyErr>(all && is(x)?))
    };
    let Some(first) = arrays.first() else {
        return Ok(None);
    };
    let is_csr = are_all(isinstance_of_csr)?;
    if !is_csr && !are_all(isinstance_of_arr)? {
        return Ok(None);
    }
    let dtype = first.getattr("dtype")?;
    for x in arrays {
        if !x.getattr("dtype")?.eq(&dtype)? {
            return Ok(None);
        }
    }
    let dtype = dtype.getattr("name")?;
    macro_rules! stack {
        ($($name:literal => $ty:ty),*) => {
            match dtype.extract::<&str>()? {
                $($name if is_csr => stack_csr::<$ty>(arrays),
                $name => stack_dense::<$ty>(arrays),)*
                _ => Ok(None),
            }
        };
    }
    stack!(
        "int8" => i8, "int16" => i16, "int32" => i32, "int64" => i64,
        "uint8" => u8, "uint16" => u16, "uint32" => u32, "uint64" => u64,
        "float32" => f32, "float64" => f64, "bool" => bool
    )
}

fn stack_dense<'py, T: numpy::Element + Copy>(
    arrays: &[Bound<'py, PyAny>],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let arrays = arrays
        .iter()
        .map(PyAnyMethods::extract::<PyReadonlyArrayDyn<T>>);
    let arrays: Vec<_> = arrays.collect::<Result<_, _>>()?;
    let views: Vec<_> = arrays.iter().map(|x| x.as_array()).collect();
    let mut shape = views[0].shape().to_vec();
    if shape.is_empty() || views.iter().any(|x| x.shape().get(1..) != shape.get(1..)) {
        return Ok(None);
    }
    shape[0] = views.iter().map(|x| x.shape()[0]).sum();
    // `None`: with gaps, or in another order
    let slices: Option<Vec<_>> = views.iter().map(|x| x.as_slice()).collect();
    let Some(slices) = slices else {
        return Ok(None);
    };
    let stacked = ArrayD::from_shape_vec(shape, copy_slices(&slices));
    let stacked = stacked.expect("as many items as before");
    Ok(Some(stacked.into_pyarray(arrays[0].py()).into_any()))
}

fn stack_csr<'py, T: numpy::Element + Copy>(
    arrays: &[Bound<'py, PyAny>],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let indices = arrays.iter().map(|x| x.getattr("indices"));
    let indices: Vec<_> = indices.collect::<PyResult<_>>()?;
    let types = indices
        .iter()
        .map(|x| x.getattr("dtype")?.getattr("name")?.extract());
    let types: Vec<String> = types.collect::<PyResult<_>>()?;
    match types[0].as_str() {
        x if types.iter().any(|y| y != x) => Ok(None),
        "int32" => stack_csr_with::<T, i32>(arrays, &indices),
        "int64" => stack_csr_with::<T, i64>(arrays, &indices),
        _ => Ok(None),
    }
}

fn stack_csr_with<'py, T, I>(
    arrays: &[Bound<'py, PyAny>],
    indices: &[Bound<'py, PyAny>],
) -> PyResult<Option<Bound<'py, PyAny>>>
where
    T: numpy::Element + Copy,
    I: numpy::Element + SpIndex + Send + Sync,
{
    let indices = indices
        .iter()
        .map(PyAnyMethods::extract::<PyReadonlyArrayDyn<I>>);
    let indices: Vec<_> = indices.collect::<Result<_, _>>()?;
    let data = arrays.iter().map(|x| {
        let data = x.getattr("data")?;
        PyResult::Ok(data.extract::<PyReadonlyArrayDyn<T>>()?)
    });
    let data: Vec<_> = data.collect::<PyResult<_>>()?;
    let (mut n_rows, mut n_cols) = (0, None);
    let mut indptr = vec![0_u64];
    let (mut all_indices, mut all_data) = (Vec::new(), Vec::new());
    for ((x, indices), data) in arrays.iter().zip(&indices).zip(&data) {
        let shape: (usize, usize) = x.getattr("shape")?.extract()?;
        let part: Vec<u64> = astype(&x.getattr("indptr")?, "uint64")?;
        let start = indptr[n_rows];
        let n = part.last().and_then(|x| usize::try_from(*x).ok());
        // There can be unused space at the end
        let values = n.and_then(|n| {
            let (indices, data) = (indices.as_slice().ok()?, data.as_slice().ok()?);
            Some((indices.get(..n)?, data.get(..n)?))
        });
        let Some((indices, data)) = values else {
            return Ok(None);
        };
        if *n_cols.get_or_insert(shape.1) != shape.1 || part[0] != 0 || part.len() != shape.0 + 1 {
            return Ok(None);
        }
        n_rows += shape.0;
        indptr.extend(part[1..].iter().map(|x| start + x));
        all_indices.push(indices);
        all_data.push(data);
    }
    let shape = (n_rows, n_cols.unwrap_or_default());
    let indices = copy_slices(&all_indices);
    if !is_valid(shape.0, shape.1, &indptr, &indices) {
        return Ok(None);
    }
    let parts = (indptr, indices, copy_slices(&all_data));
    scipy_sparse(arrays[0].py(), "csr", shape, parts).map(Some)
}

fn new_sparse<T, I: SpIndex + Send + Sync>(
    csr: bool,
    shape: (usize, usize),
    indptr: Vec<u64>,
    indices: Vec<I>,
    data: Vec<T>,
) -> PyResult<CsMatI<T, I, u64>> {
    let (outer, inner) = if csr { shape } else { (shape.1, shape.0) };
    if data.len() == indices.len() && is_valid(outer, inner, &indptr, &indices) {
        let order = if csr { CSR } else { CSC };
        // SAFETY: checked above.
        return Ok(unsafe { CsMatI::new_unchecked(order, shape, indptr, indices, data) });
    }
    // Usually to get the error
    let matrix = if csr {
        CsMatI::try_new(shape, indptr, indices, data)
    } else {
        CsMatI::try_new_csc(shape, indptr, indices, data)
    };
    matrix.map_err(|(.., e)| PyValueError::new_err(e.to_string()))
}

/// The checks of `sprs`, but in parallel.
fn is_valid<I: SpIndex + Send + Sync>(
    outer: usize,
    inner: usize,
    indptr: &[u64],
    indices: &[I],
) -> bool {
    let Some(inner) = I::from(inner) else {
        return false;
    };
    let is_sorted = |row: &[I]| row.windows(2).filter(|x| x[0] >= x[1]).count() == 0;
    let is_valid_row = |range: &[u64]| {
        let get = |x: u64| usize::try_from(x).ok();
        let row = get(range[0]).zip(get(range[1]));
        row.and_then(|(a, b)| indices.get(a..b))
            .is_some_and(|row| match row {
                [] => true,
                [first, .., last] => *first >= I::zero() && *last < inner && is_sorted(row),
                [only] => *only >= I::zero() && *only < inner,
            })
    };
    indptr.len() == outer + 1
        && indptr.first() == Some(&0)
        && indptr.last() == Some(&(indices.len() as u64))
        && run_isolated(|| {
            let rows = indptr.par_windows(2).with_min_len(1 << 10);
            rows.all(is_valid_row)
        })
}

/// Convert a canonical scipy `csr_matrix` (`csr`) or `csc_matrix`.
pub(super) fn to_sparse(ob: &Bound<'_, PyAny>, csr: bool) -> PyResult<DynIndSparseMatrix> {
    // sprs requires sorted indices, scipy doesn't
    let sorted;
    let ob = if ob.getattr("has_sorted_indices")?.extract()? {
        ob
    } else {
        sorted = ob.call_method0("sorted_indices")?;
        &sorted
    };
    let shape: (usize, usize) = ob.getattr("shape")?.extract()?;
    let indptr: Vec<u64> = astype(&ob.getattr("indptr")?, "uint64")?;
    let indices = ob.getattr("indices")?;
    let data = ob.getattr("data")?;
    let ty_ob = data.getattr("dtype")?.getattr("name")?;
    let ty = ty_ob.extract::<&str>()?;
    let ind_ty_ob = indices.getattr("dtype")?.getattr("name")?;

    macro_rules! build {
        ($ix:ty, $variant:ident, $np_ix:literal) => {{
            let indices: Vec<$ix> = astype(&indices, $np_ix)?;
            let mat = proc_py_numeric!(
                ty,
                new_sparse(csr, shape, indptr, indices, data_vec(&data)?)?,
                CsMatI,
                $ix,
                u64
            );
            Ok(DynIndSparseMatrix::$variant(mat))
        }};
    }
    if ind_ty_ob.extract::<&str>()? == "int32" {
        build!(i32, I32, "int32")
    } else {
        build!(i64, I64, "int64")
    }
}

pub(super) fn to_csr_noncanonical(ob: &Bound<'_, PyAny>) -> PyResult<DynCsrNonCanonical> {
    let shape: (usize, usize) = ob.getattr("shape")?.extract()?;
    let indices = astype(&ob.getattr("indices")?, "uint64")?;
    let indptr = astype(&ob.getattr("indptr")?, "uint64")?;
    let data = ob.getattr("data")?;
    let ty_ob = data.getattr("dtype")?.getattr("name")?;
    let ty = ty_ob.extract::<&str>()?;

    let csr = proc_py_numeric!(
        ty,
        CsrNonCanonical::from_csr_data(shape.0, shape.1, indptr, indices, data_vec(&data)?)?,
        CsrNonCanonical
    );
    Ok(csr)
}

pub(super) fn arr_to_py(arr: DynArray, py: Python<'_>) -> Bound<'_, PyAny> {
    match arr {
        DynArray::I8(arr) => arr.into_pyarray(py).into_any(),
        DynArray::I16(arr) => arr.into_pyarray(py).into_any(),
        DynArray::I32(arr) => arr.into_pyarray(py).into_any(),
        DynArray::I64(arr) => arr.into_pyarray(py).into_any(),
        DynArray::U8(arr) => arr.into_pyarray(py).into_any(),
        DynArray::U16(arr) => arr.into_pyarray(py).into_any(),
        DynArray::U32(arr) => arr.into_pyarray(py).into_any(),
        DynArray::U64(arr) => arr.into_pyarray(py).into_any(),
        DynArray::F32(arr) => arr.into_pyarray(py).into_any(),
        DynArray::F64(arr) => arr.into_pyarray(py).into_any(),
        DynArray::Bool(arr) => arr.into_pyarray(py).into_any(),
        DynArray::String(arr) => arr
            .mapv(|x| PyString::new(py, &x).into_any().unbind())
            .into_pyarray(py)
            .into_any(),
    }
}

/// Build a `scipy.sparse.{format}_matrix` from its raw parts.
fn scipy_sparse<'py, T: numpy::Element, Ix: numpy::Element>(
    py: Python<'py>,
    format: &str,
    shape: (usize, usize),
    (indptr, indices, data): (Vec<u64>, Vec<Ix>, Vec<T>),
) -> PyResult<Bound<'py, PyAny>> {
    PyModule::import(py, "scipy.sparse")?
        .getattr(format!("{format}_matrix"))?
        .call1((
            (
                data.into_pyarray(py),
                indices.into_pyarray(py),
                indptr.into_pyarray(py),
            ),
            shape,
        ))
}

/// Convert a CSR or CSC matrix to the matching scipy type.
pub(super) fn sparse_to_py(mat: DynIndSparseMatrix, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    fn helper<T: numpy::Element, Ix: numpy::Element + sprs::SpIndex>(
        mat: CsMatI<T, Ix, u64>,
        py: Python<'_>,
    ) -> PyResult<Bound<'_, PyAny>> {
        let format = if mat.is_csr() { "csr" } else { "csc" };
        let shape = mat.shape();
        let (mut offsets, indices, data) = mat.into_raw_storage();
        // A part of a larger matrix
        let first = offsets.first().copied().unwrap_or(0);
        if first != 0 {
            for x in &mut offsets {
                *x -= first;
            }
        }
        scipy_sparse(py, format, shape, (offsets, indices, data))
    }
    macro_rules! match_inner {
        ($mat:expr) => {
            match $mat {
                DynSparseMatrix::I8(m) => helper(m, py),
                DynSparseMatrix::I16(m) => helper(m, py),
                DynSparseMatrix::I32(m) => helper(m, py),
                DynSparseMatrix::I64(m) => helper(m, py),
                DynSparseMatrix::U8(m) => helper(m, py),
                DynSparseMatrix::U16(m) => helper(m, py),
                DynSparseMatrix::U32(m) => helper(m, py),
                DynSparseMatrix::U64(m) => helper(m, py),
                DynSparseMatrix::F32(m) => helper(m, py),
                DynSparseMatrix::F64(m) => helper(m, py),
                DynSparseMatrix::Bool(m) => helper(m, py),
                DynSparseMatrix::String(_) => Err(no_string_sparse()),
            }
        };
    }
    match mat {
        DynIndSparseMatrix::I16(m) => match_inner!(m),
        DynIndSparseMatrix::I32(m) => match_inner!(m),
        DynIndSparseMatrix::I64(m) => match_inner!(m),
        DynIndSparseMatrix::U16(m) => match_inner!(m),
        DynIndSparseMatrix::U32(m) => match_inner!(m),
        DynIndSparseMatrix::U64(m) => match_inner!(m),
    }
}

pub(super) fn csr_noncanonical_to_py(
    csr: DynCsrNonCanonical,
    py: Python<'_>,
) -> PyResult<Bound<'_, PyAny>> {
    fn helper<T: numpy::Element>(
        csr: CsrNonCanonical<T>,
        py: Python<'_>,
    ) -> PyResult<Bound<'_, PyAny>> {
        let shape = (csr.nrows(), csr.ncols());
        scipy_sparse(py, "csr", shape, csr.disassemble())
    }

    match csr {
        DynCsrNonCanonical::I8(csr) => helper(csr, py),
        DynCsrNonCanonical::I16(csr) => helper(csr, py),
        DynCsrNonCanonical::I32(csr) => helper(csr, py),
        DynCsrNonCanonical::I64(csr) => helper(csr, py),
        DynCsrNonCanonical::U8(csr) => helper(csr, py),
        DynCsrNonCanonical::U16(csr) => helper(csr, py),
        DynCsrNonCanonical::U32(csr) => helper(csr, py),
        DynCsrNonCanonical::U64(csr) => helper(csr, py),
        DynCsrNonCanonical::F32(csr) => helper(csr, py),
        DynCsrNonCanonical::F64(csr) => helper(csr, py),
        DynCsrNonCanonical::Bool(csr) => helper(csr, py),
        DynCsrNonCanonical::String(_) => Err(no_string_sparse()),
    }
}

fn no_string_sparse() -> PyErr {
    PyTypeError::new_err("scipy.sparse does not support string matrices")
}

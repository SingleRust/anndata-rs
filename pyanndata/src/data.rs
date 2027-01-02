mod array;
mod instance;
mod slice;

pub(crate) use array::stack;
pub(crate) use instance::*;
use pyo3_polars::PyDataFrame;
pub use slice::{to_select_elem, to_select_info};

use anndata::data::{ArrayData, Data, DataFrameIndex, DynScalar, Mapping};
use anyhow::Result;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::{collections::HashMap, ops::Deref};

pub struct PyArrayData {
    data: ArrayData,
    /// Of the rows, if it was a pandas data frame that has some.
    names: Option<Vec<String>>,
}

impl PyArrayData {
    /// Data frames in `obsm` and `varm` have the names of `obs` and `var`.
    /// These are only read if they are needed.
    ///
    /// # Errors
    ///
    /// Returns an error if the data has other names, or another order.
    pub(crate) fn check_names(
        &self,
        key: &str,
        expected: impl FnOnce() -> Result<Option<DataFrameIndex>>,
    ) -> Result<()> {
        let Some(names) = &self.names else {
            return Ok(());
        };
        let expected = expected()?.filter(|x| !x.is_empty());
        if expected.is_none_or(|x| x.into_vec() == *names) {
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "the index of the data frame '{key}' does not match the names of the rows"
        ))
        .into())
    }
}

impl Deref for PyArrayData {
    type Target = ArrayData;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl From<ArrayData> for PyArrayData {
    fn from(data: ArrayData) -> Self {
        PyArrayData { data, names: None }
    }
}

impl From<PyArrayData> for ArrayData {
    fn from(val: PyArrayData) -> Self {
        val.data
    }
}

/// The index of a pandas data frame, if it has texts. Others are numbers of rows.
pub(crate) fn row_names(table: &Bound<'_, PyAny>) -> PyResult<Option<Vec<String>>> {
    let index = table.getattr("index")?;
    if index.getattr("inferred_type")?.extract::<String>()? != "string" {
        return Ok(None);
    }
    index.call_method0("tolist")?.extract().map(Some)
}

impl FromPyObject<'_, '_> for PyArrayData {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if isinstance_of_arr(&ob)? {
            Ok(ArrayData::from(array::to_array(&ob)?).into())
        } else if isinstance_of_csr(&ob)? {
            if ob.getattr("has_canonical_format")?.extract()? {
                Ok(ArrayData::from(array::to_sparse(&ob, true)?).into())
            } else {
                Ok(ArrayData::from(array::to_csr_noncanonical(&ob)?).into())
            }
        } else if isinstance_of_csc(&ob)? {
            Ok(ArrayData::from(array::to_sparse(&ob, false)?).into())
        } else if isinstance_of_pandas(&ob)? {
            let names = row_names(&ob)?;
            let ob = ob
                .py()
                .import("polars")?
                .call_method1("from_pandas", (ob,))?;
            let data = ob.extract::<PyDataFrame>()?.0.into();
            Ok(PyArrayData { data, names })
        } else if isinstance_of_polars(&ob)? {
            Ok(ArrayData::from(ob.extract::<PyDataFrame>()?.0).into())
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "Could not convert Python type {} to Rust data",
                ob.get_type()
            )))?
        }
    }
}

impl<'py> IntoPyObject<'py> for PyArrayData {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self.data {
            ArrayData::CscMatrix(m) | ArrayData::CsrMatrix(m) => array::sparse_to_py(m, py),
            ArrayData::Array(arr) => Ok(array::arr_to_py(arr, py)),
            ArrayData::CsrNonCanonical(csr) => array::csr_noncanonical_to_py(csr, py),
            ArrayData::DataFrame(df) => PyDataFrame(df).into_pyobject(py),
        }
    }
}

pub struct PyData(Data);

impl From<Data> for PyData {
    fn from(value: Data) -> Self {
        PyData(value)
    }
}

impl From<PyData> for Data {
    fn from(val: PyData) -> Self {
        val.0
    }
}

impl FromPyObject<'_, '_> for PyData {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let data = if let Ok(s) = to_scalar(&ob) {
            PyData(Data::Scalar(s))
        } else if ob.is_instance_of::<pyo3::types::PyDict>() {
            let m = to_mapping(&ob)?;
            PyData(Data::Mapping(m))
        } else {
            let arr: PyArrayData = ob.extract()?;
            PyData(Data::ArrayData(arr.data))
        };
        Ok(data)
    }
}

fn to_scalar(ob: &Bound<'_, PyAny>) -> PyResult<DynScalar> {
    if ob.is_instance_of::<pyo3::types::PyBool>() {
        ob.extract::<bool>().map(Into::into)
    } else if ob.is_instance_of::<pyo3::types::PyInt>() {
        ob.extract::<i64>().map(Into::into)
    } else if ob.is_instance_of::<pyo3::types::PyString>() {
        ob.extract::<String>().map(Into::into)
    } else if ob.is_instance_of::<pyo3::types::PyFloat>() {
        ob.extract::<f64>().map(Into::into)
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "Could not convert to Scalar",
        ))
    }
}

fn to_mapping(ob: &Bound<'_, PyAny>) -> PyResult<Mapping> {
    let data: HashMap<String, PyData> = ob.extract()?;
    let mapping = data
        .into_iter()
        .map(|(k, v)| (k, v.0))
        .collect::<HashMap<_, _>>()
        .into();
    Ok(mapping)
}

impl<'py> IntoPyObject<'py> for PyData {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self.0 {
            Data::ArrayData(arr) => PyArrayData::from(arr).into_pyobject(py),
            Data::Mapping(m) => mapping_to_python(m, py),
            Data::Scalar(s) => scalar_to_py(s, py),
        }
    }
}

fn scalar_to_py(s: DynScalar, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    match s {
        DynScalar::I8(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::I16(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::I32(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::I64(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::U8(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::U16(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::U32(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::U64(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::F32(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::F64(s) => Ok(s.into_pyobject(py)?.into_any()),
        DynScalar::Bool(s) => Ok(s.into_pyobject(py)?.to_owned().into_any()),
        DynScalar::String(s) => Ok(s.into_pyobject(py)?.into_any()),
    }
}

fn mapping_to_python(d: Mapping, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let dict = PyDict::new(py);
    let data: HashMap<String, Data> = d.into();
    data.into_iter()
        .try_for_each(|(k, v)| dict.set_item(k, PyData(v).into_pyobject(py)?))?;
    Ok(dict.into_any())
}

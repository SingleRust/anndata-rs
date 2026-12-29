use std::ops::Deref;

use crate::data::{PyArrayData, PyData, is_none_slice, to_select_info};

use anndata::backend::DataType;
use anndata::container::{ChunkedArrayElem, StackedChunkedArrayElem};
use anndata::data::SelectInfoElem;
use anndata::{
    ArrayData, ArrayElem, AxisArrays, AxisArraysOp, Backend, Data, DataFrameElem, Elem,
    ElemCollection, ElemCollectionOp, StackedArrayElem, StackedAxisArrays, StackedDataFrame,
};
use anyhow::{Result, bail};
use polars::series::Series;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3_polars::{PyDataFrame, PySeries};
use rand::Rng;
use rand::SeedableRng;

use super::{PyArrayElem, PyChunkedArray, PyElem};

fn no_such_key(key: &str) -> PyErr {
    PyKeyError::new_err(key.to_owned())
}

fn random_rows(length: usize, size: usize, replace: bool, seed: u64) -> PyResult<Vec<usize>> {
    if size > 0 && (length == 0 || !replace && size > length) {
        let message = format!("cannot take {size} of {length} rows");
        return Err(PyValueError::new_err(message));
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    Ok(if replace {
        std::iter::repeat_with(|| rng.random_range(0..length))
            .take(size)
            .collect()
    } else {
        rand::seq::index::sample(&mut rng, length, size).into_vec()
    })
}

/// Trait for `Elem` to abtract over different backends.
pub trait ElemTrait: Send + Sync {
    fn enable_cache(&self);
    fn disable_cache(&self);
    fn is_scalar(&self) -> Result<bool>;
    fn get(&self, subscript: &Bound<'_, PyAny>) -> Result<PyData>;
    fn show(&self) -> String;
}

impl<B: Backend> ElemTrait for Elem<B> {
    fn enable_cache(&self) {
        if let Some(x) = self.lock().as_mut() {
            x.enable_cache();
        }
    }

    fn disable_cache(&self) {
        if let Some(x) = self.lock().as_mut() {
            x.disable_cache();
        }
    }

    fn is_scalar(&self) -> Result<bool> {
        Ok(matches!(self.inner()?.dtype(), DataType::Scalar(_)))
    }

    fn get(&self, slice: &Bound<'_, PyAny>) -> Result<PyData> {
        if is_none_slice(slice)? {
            Ok(self.inner()?.data()?.into())
        } else {
            bail!("Please use None slice to retrieve data.")
        }
    }

    fn show(&self) -> String {
        format!("{self}")
    }
}

pub trait ArrayElemTrait: Send + Sync {
    fn enable_cache(&self);
    fn disable_cache(&self);
    fn show(&self) -> String;
    fn get(&self, subscript: &Bound<'_, PyAny>) -> Result<PyArrayData>;
    fn take(&self) -> Result<PyArrayData>;
    fn shape(&self) -> Result<Vec<usize>>;
    fn chunk(&self, size: usize, replace: bool, seed: u64) -> Result<ArrayData>;
    fn chunked(&self, chunk_size: usize) -> Result<PyChunkedArray>;
}

impl<B: Backend + 'static> ArrayElemTrait for ArrayElem<B> {
    fn enable_cache(&self) {
        if let Some(x) = self.lock().as_mut() {
            x.enable_cache();
        }
    }

    fn disable_cache(&self) {
        if let Some(x) = self.lock().as_mut() {
            x.disable_cache();
        }
    }

    fn get(&self, subscript: &Bound<'_, PyAny>) -> Result<PyArrayData> {
        // Python code runs here, so not with a lock
        let slice = to_select_info(subscript, &self.shape()?.into())?;
        self.inner()?.select::<_>(slice.as_ref()).map(Into::into)
    }

    fn take(&self) -> Result<PyArrayData> {
        self.inner()?.take().map(Into::into)
    }

    fn show(&self) -> String {
        format!("{self}")
    }

    fn shape(&self) -> Result<Vec<usize>> {
        Ok(self.inner()?.shape().as_ref().to_vec())
    }

    fn chunk(&self, size: usize, replace: bool, seed: u64) -> Result<ArrayData> {
        let rows = random_rows(self.shape()?[0], size, replace, seed)?;
        self.inner()?
            .select_axis::<_>(0, &SelectInfoElem::from(rows))
    }

    fn chunked(&self, chunk_size: usize) -> Result<PyChunkedArray> {
        Ok(self.chunked(chunk_size)?.into())
    }
}

impl<B: Backend + 'static> ArrayElemTrait for StackedArrayElem<B> {
    fn enable_cache(&self) {
        self.deref().enable_cache();
    }

    fn disable_cache(&self) {
        self.deref().disable_cache();
    }

    fn get(&self, subscript: &Bound<'_, PyAny>) -> Result<PyArrayData> {
        let slice = to_select_info(subscript, self.deref().shape())?;
        Ok(self.select::<ArrayData, _>(slice.as_ref())?.into())
    }

    fn take(&self) -> Result<PyArrayData> {
        Ok(self.deref().data::<ArrayData>()?.into())
    }

    fn show(&self) -> String {
        format!("{self}")
    }

    fn shape(&self) -> Result<Vec<usize>> {
        Ok(self.deref().shape().as_ref().to_vec())
    }

    fn chunk(&self, size: usize, replace: bool, seed: u64) -> Result<ArrayData> {
        let rows = random_rows(self.shape()?[0], size, replace, seed)?;
        self.select_axis::<ArrayData, _>(0, &SelectInfoElem::from(rows))
    }

    fn chunked(&self, chunk_size: usize) -> Result<PyChunkedArray> {
        Ok(self.chunked(chunk_size)?.into())
    }
}

pub trait DataFrameElemTrait: Send + Sync {
    fn get<'py>(&self, subscript: &Bound<'py, PyAny>) -> Result<Bound<'py, PyAny>>;
    fn set(&self, key: &str, data: Series) -> Result<()>;
    fn contains(&self, key: &str) -> bool;
    fn show(&self) -> String;
}

impl<B: Backend> DataFrameElemTrait for DataFrameElem<B> {
    fn get<'py>(&self, subscript: &Bound<'py, PyAny>) -> Result<Bound<'py, PyAny>> {
        let py = subscript.py();
        // Without a lock while Python code runs
        if let Ok(key) = subscript.extract::<&str>() {
            if !self.contains(key) {
                return Err(no_such_key(key).into());
            }
            let column = self.inner()?.column(key)?.clone();
            Ok(PySeries(column.take_materialized_series()).into_pyobject(py)?)
        } else {
            let shape = self.inner().map(|x| (x.height(), x.width()).into())?;
            let slice = to_select_info(subscript, &shape)?;
            let df = self.inner()?.select(slice.as_ref())?;
            Ok(PyDataFrame(df).into_pyobject(py)?)
        }
    }

    fn set(&self, key: &str, mut data: Series) -> Result<()> {
        data.rename(key.into());
        self.inner()?.set_column(key, data)
    }

    fn contains(&self, key: &str) -> bool {
        self.lock()
            .as_ref()
            .is_some_and(|x| x.get_column_names().contains(key))
    }

    fn show(&self) -> String {
        format!("{self}")
    }
}

impl<B: Backend> DataFrameElemTrait for StackedDataFrame<B> {
    fn get<'py>(&self, subscript: &Bound<'py, PyAny>) -> Result<Bound<'py, PyAny>> {
        let py = subscript.py();
        if let Ok(key) = subscript.extract::<&str>() {
            if !self.contains(key) {
                return Err(no_such_key(key).into());
            }
            Ok(PySeries(self.column(key)?.clone().take_materialized_series()).into_pyobject(py)?)
        } else {
            let shape = (self.height(), self.width()).into();
            let slice = to_select_info(subscript, &shape)?;
            let df = self.select(slice.as_ref())?;
            Ok(PyDataFrame(df).into_pyobject(py)?)
        }
    }

    fn set(&self, _: &str, _: Series) -> Result<()> {
        bail!("Cannot set column in stacked dataframe")
    }

    fn contains(&self, key: &str) -> bool {
        self.get_column_names().contains(key)
    }

    fn show(&self) -> String {
        format!("{self}")
    }
}

pub trait AxisArrayTrait: Send + Sync {
    fn keys(&self) -> Result<Vec<String>>;
    fn contains(&self, key: &str) -> Result<bool>;
    fn get(&self, key: &str) -> Result<PyArrayData>;
    fn el(&self, key: &str) -> Result<PyArrayElem>;
    fn set(&self, key: &str, data: PyArrayData) -> Result<()>;
    fn show(&self) -> String;
}

impl<B: Backend + 'static> AxisArrayTrait for AxisArrays<B> {
    fn keys(&self) -> Result<Vec<String>> {
        AxisArraysOp::keys(&self)
    }

    fn contains(&self, key: &str) -> Result<bool> {
        Ok(AxisArraysOp::get(&self, key)?.is_some())
    }

    fn get(&self, key: &str) -> Result<PyArrayData> {
        Ok(AxisArraysOp::get(&self, key)?
            .ok_or_else(|| no_such_key(key))?
            .inner()?
            .data()?
            .into())
    }

    fn el(&self, key: &str) -> Result<PyArrayElem> {
        Ok(AxisArraysOp::get(&self, key)?
            .ok_or_else(|| no_such_key(key))?
            .into())
    }

    fn set(&self, key: &str, data: PyArrayData) -> Result<()> {
        if let Some(names) = self.axis_names()? {
            data.check_names(key, &names)?;
        }
        (&self).add::<ArrayData>(key, data.into())
    }

    fn show(&self) -> String {
        format!("{self}")
    }
}

impl<B: Backend + 'static> AxisArrayTrait for StackedAxisArrays<B> {
    fn keys(&self) -> Result<Vec<String>> {
        Ok(self.deref().keys().cloned().collect())
    }

    fn contains(&self, key: &str) -> Result<bool> {
        Ok(self.deref().contains_key(key))
    }

    fn get(&self, key: &str) -> Result<PyArrayData> {
        Ok(self
            .deref()
            .get(key)
            .ok_or_else(|| no_such_key(key))?
            .data::<ArrayData>()?
            .into())
    }

    fn el(&self, key: &str) -> Result<PyArrayElem> {
        Ok(self
            .deref()
            .get(key)
            .ok_or_else(|| no_such_key(key))?
            .clone()
            .into())
    }

    fn set(&self, _: &str, _: PyArrayData) -> Result<()> {
        bail!("mutations are not allowed on stacked axis arrays")
    }

    fn show(&self) -> String {
        format!("{self}")
    }
}

pub trait ElemCollectionTrait: Send + Sync {
    fn keys(&self) -> Result<Vec<String>>;
    fn contains(&self, key: &str) -> Result<bool>;
    fn get(&self, key: &str) -> Result<PyData>;
    fn el(&self, key: &str) -> Result<PyElem>;
    fn set(&self, key: &str, data: PyData) -> Result<()>;
    fn show(&self) -> String;
}

impl<B: Backend + 'static> ElemCollectionTrait for ElemCollection<B> {
    fn keys(&self) -> Result<Vec<String>> {
        ElemCollectionOp::keys(&self)
    }

    fn contains(&self, key: &str) -> Result<bool> {
        Ok(ElemCollectionOp::get(&self, key)?.is_some())
    }

    fn get(&self, key: &str) -> Result<PyData> {
        Ok(ElemCollectionOp::get(&self, key)?
            .ok_or_else(|| no_such_key(key))?
            .inner()?
            .data()?
            .into())
    }

    fn el(&self, key: &str) -> Result<PyElem> {
        Ok(ElemCollectionOp::get(&self, key)?
            .ok_or_else(|| no_such_key(key))?
            .into())
    }

    fn set(&self, key: &str, data: PyData) -> Result<()> {
        (&self).add::<Data>(key, data.into())
    }

    fn show(&self) -> String {
        format!("{self}")
    }
}

pub trait ChunkedArrayTrait:
    ExactSizeIterator<Item = Result<(ArrayData, usize, usize)>> + Send + Sync
{
}

impl<B: Backend> ChunkedArrayTrait for ChunkedArrayElem<B, ArrayData> {}
impl<B: Backend> ChunkedArrayTrait for StackedChunkedArrayElem<B, ArrayData> {}
/// For an `AnnDataSet` without X.
impl ChunkedArrayTrait for std::iter::Empty<Result<(ArrayData, usize, usize)>> {}

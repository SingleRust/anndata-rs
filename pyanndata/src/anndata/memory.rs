use crate::data::{
    PyArrayData, PyData, isinstance_of_arr, isinstance_of_csc, isinstance_of_csr,
    isinstance_of_pyanndata, stack,
};

use anndata::backend::{DataType, ScalarType};
use anndata::concat::Field;
use anndata::data::{
    ArrayChunk, ArrayConvert, CategoricalArray, DataFrameIndex, ReadableArray, SelectInfoElem,
    SelectInfoElemBounds, Shape, Stackable, Table,
};
use anndata::{self, ArrayElemOp, ElemCollectionOp, ElemOp, Selectable};
use anndata::{AnnDataOp, ArrayData, AxisArraysOp, Backend, Data, DataFrameElem, HasShape};
use anyhow::{Result, bail};
use numpy::IntoPyArray;
use polars::prelude::DataFrame;
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyDict};
use pyo3_polars::{PyDataFrame, PySeries};
use std::collections::{HashMap, HashSet};

use std::ops::Deref;

/// A pandas data frame. `DataFrame.to_pandas` uses the thread pool of polars and hangs in forked
/// processes. It also has no way to say what the categories are, and turns integers with missing
/// values into floats.
fn to_pandas(
    py: Python<'_>,
    mut data: DataFrame,
    categories: Vec<(String, CategoricalArray)>,
) -> Result<Bound<'_, PyAny>> {
    let (pandas, pyarrow) = (py.import("pandas")?, py.import("pyarrow")?);
    let mut categories: HashMap<_, _> = categories.into_iter().collect();
    data.rechunk_mut();
    let plain = PyDict::new(py);
    let mut others = Vec::new();
    for (i, column) in data.columns().iter().enumerate() {
        let name = column.name().as_str();
        if let Some(x) = categories.remove(name) {
            let codes = x.codes.map(|x| x.map_or(-1, i64::from));
            let options = PyDict::new(py);
            options.set_item("categories", x.categories.to_vec())?;
            options.set_item("ordered", x.ordered)?;
            let values = pandas.getattr("Categorical")?.call_method(
                "from_codes",
                (codes.into_pyarray(py),),
                Some(&options),
            )?;
            others.push((i, name, values));
            continue;
        }
        let ty = column.dtype();
        let is_whole = ty.is_integer() || ty.is_bool();
        let has_missing = is_whole && column.null_count() > 0;
        let series = PySeries(column.as_materialized_series().clone()).into_pyobject(py)?;
        let values = series.call_method0("to_arrow")?;
        if has_missing {
            let name_in_pandas = format!("{}Dtype", series.getattr("dtype")?.str()?);
            let types = PyDict::new(py);
            types.set_item(
                values.getattr("type")?,
                pandas.getattr(name_in_pandas)?.call0()?,
            )?;
            let options = [("types_mapper", types.getattr("get")?)].into_py_dict(py)?;
            let values = values.call_method("to_pandas", (), Some(&options))?;
            others.push((i, name, values));
        } else {
            plain.set_item(name, values)?;
        }
    }
    let table = if plain.is_empty() {
        pandas.call_method0("DataFrame")?
    } else {
        let options = [("date_as_object", false)].into_py_dict(py)?;
        pyarrow
            .call_method1("table", (plain,))?
            .call_method("to_pandas", (), Some(&options))?
    };
    for (i, name, values) in others {
        table.call_method1("insert", (i, name, values))?;
    }
    Ok(table)
}

pub struct PyAnnData<'py>(Bound<'py, PyAny>);

impl<'py> Deref for PyAnnData<'py> {
    type Target = Bound<'py, PyAny>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'py> FromPyObject<'_, 'py> for PyAnnData<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if isinstance_of_pyanndata(&obj)? {
            Ok(PyAnnData(obj.to_owned()))
        } else {
            Err(PyTypeError::new_err("Not a Python AnnData object"))
        }
    }
}

impl<'py> IntoPyObject<'py> for PyAnnData<'py> {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
        Ok(self.0)
    }
}

impl<'py> PyAnnData<'py> {
    /// Create an empty in-memory Python `AnnData`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `anndata` Python package cannot be imported or `anndata.AnnData()` fails.
    pub fn new(py: Python<'py>) -> PyResult<Self> {
        PyModule::import(py, "anndata")?
            .call_method0("AnnData")?
            .extract()
    }

    /// Copy a backed `AnnData` (or the fields selected by `partial`) into a Python `AnnData`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading from `inner` fails or setting a field on the Python `AnnData` fails.
    pub fn from_anndata<B: Backend>(
        py: Python<'py>,
        inner: &anndata::AnnData<B>,
        partial: Option<HashSet<String>>,
    ) -> Result<Self> {
        let partial = partial.unwrap_or_default();
        Self::copy_from(py, inner, inner, None, |field| {
            partial.is_empty() || partial.contains(field)
        })
    }

    /// Put the arrays of `parts` below each other, without a copy in Rust. `false` if that is not possible.
    pub(crate) fn stack(&self, parts: &[Self], field: Field<'_>) -> Result<bool> {
        let arrays = parts.iter().map(|x| match field {
            Field::X => x.getattr("X"),
            Field::Layer(key) => x.getattr("layers")?.get_item(key),
            Field::Obsm(key) => x.getattr("obsm")?.get_item(key),
        });
        let Some(array) = stack(&arrays.collect::<PyResult<Vec<_>>>()?)? else {
            return Ok(false);
        };
        let shape: Vec<usize> = array.getattr("shape")?.extract()?;
        self.set_n_obs(shape[0])?;
        match field {
            Field::X => {
                self.set_n_vars(shape[1])?;
                self.setattr("X", array)?;
            }
            Field::Layer(key) => {
                self.set_n_vars(shape[1])?;
                self.getattr("layers")?.set_item(key, array)?;
            }
            Field::Obsm(key) => self.getattr("obsm")?.set_item(key, array)?,
        }
        Ok(true)
    }

    /// Call while there are no rows yet: `names` of `obs` or `var`.
    fn set_first_names(&self, table: &str, names: Vec<String>) -> Result<()> {
        // Before 0.10, the number is kept besides the names
        let number = format!("_n_{table}{}", if table == "var" { "s" } else { "" });
        if self.hasattr(&number)? {
            self.setattr(&number, names.len())?;
        }
        self.getattr(table)?.setattr("index", names)?;
        Ok(())
    }

    /// Set `obs` or `var`, and keep its index.
    fn set_table(
        &self,
        name: &str,
        data: DataFrame,
        categories: Vec<(String, CategoricalArray)>,
    ) -> Result<()> {
        let is_empty = data.height() == 0 || data.width() == 0;
        let index = self.getattr(name)?.getattr("index")?;
        let table = to_pandas(self.py(), data, categories)?;
        let set = if is_empty { "reindex" } else { "set_index" };
        self.setattr(name, table.call_method1(set, (index,))?)?;
        Ok(())
    }

    /// The data frame is already there, but without row names and categories.
    fn set_table_in_uns(&self, path: &[String], table: Table) -> Result<()> {
        let Some((name, parents)) = path.split_last() else {
            return Ok(());
        };
        let mut parent = self.getattr("uns")?;
        for x in parents {
            parent = parent.get_item(x)?;
        }
        let categories = table.encode_categories();
        let index = PyArrayData::from(ArrayData::Array(table.index));
        let table = to_pandas(self.py(), table.data, categories)?;
        table.setattr("index", index)?;
        parent.set_item(name, table)?;
        Ok(())
    }

    /// Copy the fields that `wants` accepts, all of them or the selected rows and columns.
    /// `tables` has `obs` and `var` of `from`.
    pub(crate) fn copy_from<A: AnnDataOp, B: Backend>(
        py: Python<'py>,
        from: &A,
        tables: &anndata::AnnData<B>,
        select: Option<&[SelectInfoElem]>,
        wants: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let adata = PyAnnData::new(py)?;
        let (rows, cols) = select.map_or((None, None), |x| (Some(&x[0]), Some(&x[1])));
        let len = |n: usize, select: Option<&SelectInfoElem>| match select {
            Some(x) => Ok(SelectInfoElemBounds::new(x, n)?.len()),
            None => anyhow::Ok(n),
        };
        adata.set_n_obs(len(from.n_obs()?, rows)?)?;
        adata.set_n_vars(len(from.n_vars()?, cols)?)?;

        if wants("X") {
            let x = match select {
                Some(x) => from.x()?.slice::<ArrayData, _>(x)?,
                None => from.x()?.read::<ArrayData>()?,
            };
            x.map_or(Ok(()), |x| adata.set_x(x))?;
        }
        // Without names, there is no table
        let names = from.obs_names()?;
        if wants("obs") && !names.is_empty() {
            let (names, obs) = select_table(names, from.read_obs()?, rows)?;
            let categories = encode_categories(tables.get_obs(), &obs);
            adata.set_obs_names(names)?;
            adata.set_table("obs", obs, categories)?;
        }
        let names = from.var_names()?;
        if wants("var") && !names.is_empty() {
            let (names, var) = select_table(names, from.read_var()?, cols)?;
            let categories = encode_categories(tables.get_var(), &var);
            adata.set_var_names(names)?;
            adata.set_table("var", var, categories)?;
        }
        if wants("uns") {
            for item in from.uns()?.iter_item::<Data>()? {
                let (key, data) = item?;
                adata.uns()?.add(&key, data)?;
            }
            for (path, table) in tables.uns()?.tables()? {
                adata.set_table_in_uns(&path, table)?;
            }
        }
        if wants("obsm") {
            copy_axis_arrays(&from.obsm()?, &adata.obsm()?, [rows, None])?;
        }
        if wants("obsp") {
            copy_axis_arrays(&from.obsp()?, &adata.obsp()?, [rows, rows])?;
        }
        if wants("varm") {
            copy_axis_arrays(&from.varm()?, &adata.varm()?, [cols, None])?;
        }
        if wants("varp") {
            copy_axis_arrays(&from.varp()?, &adata.varp()?, [cols, cols])?;
        }
        if wants("layers") {
            copy_axis_arrays(&from.layers()?, &adata.layers()?, [rows, cols])?;
        }
        Ok(adata)
    }
}

fn encode_categories<B: Backend>(
    table: &DataFrameElem<B>,
    data: &DataFrame,
) -> Vec<(String, CategoricalArray)> {
    let table = table.inner();
    table.map_or(vec![], |x| x.encode_categories(data))
}

fn select_table(
    names: DataFrameIndex,
    table: DataFrame,
    select: Option<&SelectInfoElem>,
) -> Result<(DataFrameIndex, DataFrame)> {
    Ok(match select {
        Some(x) => (names.select(x)?, table.select_axis(0, x)?),
        None => (names, table),
    })
}

/// Copy all arrays, with `select[i]` of axis `i` if it is given.
fn copy_axis_arrays(
    from: &impl AxisArraysOp,
    to: &impl AxisArraysOp,
    select: [Option<&SelectInfoElem>; 2],
) -> Result<()> {
    for (key, elem) in from.elems()? {
        let data = if select.iter().all(Option::is_none) {
            elem.read::<ArrayData>()?
        } else {
            let Some(shape) = elem.shape() else {
                continue;
            };
            let mut full = vec![SelectInfoElem::full(); shape.ndim()];
            for (axis, s) in full.iter_mut().zip(select) {
                if let Some(s) = s {
                    *axis = s.clone();
                }
            }
            elem.slice::<ArrayData, _>(full)?
        };
        if let Some(data) = data {
            to.add(&key, data)?;
        }
    }
    Ok(())
}

impl<'py> AnnDataOp for PyAnnData<'py> {
    type X = ArrayElem<'py>;
    type ElemCollectionRef<'a>
        = ElemCollection<'a>
    where
        Self: 'a;
    type AxisArraysRef<'a>
        = AxisArrays<'a>
    where
        Self: 'a;

    fn x(&self) -> Result<Self::X> {
        Ok(ArrayElem(self.0.getattr("X")?))
    }

    fn set_x_from_iter<I, D>(&self, iter: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: Into<ArrayData>,
    {
        let array = Stackable::vstack(iter.map(Into::into))?;
        let shape = array.shape();
        self.set_n_obs(shape[0])?;
        self.set_n_vars(shape[1])?;
        self.setattr("X", PyArrayData::from(array))?;
        Ok(())
    }

    fn set_x<D: Into<ArrayData>>(&self, data: D) -> Result<()> {
        let data = data.into();
        let shape = data.shape();
        self.set_n_obs(shape[0])?;
        self.set_n_vars(shape[1])?;
        self.setattr("X", PyArrayData::from(data))?;
        Ok(())
    }

    fn del_x(&self) -> Result<()> {
        self.setattr("X", None::<Py<PyAny>>)?;
        Ok(())
    }

    fn n_obs(&self) -> Result<usize> {
        Ok(self.0.getattr("n_obs")?.extract()?)
    }
    fn n_vars(&self) -> Result<usize> {
        Ok(self.0.getattr("n_vars")?.extract()?)
    }

    fn set_n_obs(&self, n_obs: usize) -> Result<()> {
        let n = self.n_obs()?;
        if n == n_obs {
            Ok(())
        } else if n == 0 {
            self.set_first_names("obs", (0..n_obs).map(|x| x.to_string()).collect())
        } else {
            bail!("cannot set n_obs unless n_obs == 0")
        }
    }

    fn set_n_vars(&self, n_vars: usize) -> Result<()> {
        let n = self.n_vars()?;
        if n == n_vars {
            Ok(())
        } else if n == 0 {
            self.set_first_names("var", (0..n_vars).map(|x| x.to_string()).collect())
        } else {
            bail!("cannot set n_vars unless n_vars == 0")
        }
    }

    fn obs_names(&self) -> Result<DataFrameIndex> {
        Ok(self
            .0
            .getattr("obs_names")?
            .call_method0("tolist")?
            .extract::<Vec<String>>()?
            .into())
    }
    fn var_names(&self) -> Result<DataFrameIndex> {
        Ok(self
            .0
            .getattr("var_names")?
            .call_method0("tolist")?
            .extract::<Vec<String>>()?
            .into())
    }

    fn set_obs_names(&self, index: DataFrameIndex) -> Result<()> {
        if self.n_obs()? == 0 {
            return self.set_first_names("obs", index.into_vec());
        }
        self.set_n_obs(index.len())?;
        if self.getattr("obs")?.getattr("empty")?.is_truthy()? {
            let py = self.py();
            let df = py.import("pandas")?.call_method(
                "DataFrame",
                (),
                Some(&[("index", index.into_vec())].into_py_dict(py)?),
            )?;
            self.setattr("obs", df)?;
        } else {
            self.setattr("obs_names", index.into_vec())?;
        }
        Ok(())
    }
    fn set_var_names(&self, index: DataFrameIndex) -> Result<()> {
        if self.n_vars()? == 0 {
            return self.set_first_names("var", index.into_vec());
        }
        self.set_n_vars(index.len())?;
        if self.getattr("var")?.getattr("empty")?.is_truthy()? {
            let py = self.py();
            let df = py.import("pandas")?.call_method(
                "DataFrame",
                (),
                Some(&[("index", index.into_vec())].into_py_dict(py)?),
            )?;
            self.setattr("var", df)?;
        } else {
            self.setattr("var_names", index.into_vec())?;
        }
        Ok(())
    }

    fn obs_ix<'a, I: IntoIterator<Item = &'a str>>(&self, _names: I) -> Result<Vec<usize>> {
        bail!("obs_ix is not supported for in-memory AnnData yet")
    }
    fn var_ix<'a, I: IntoIterator<Item = &'a str>>(&self, _names: I) -> Result<Vec<usize>> {
        bail!("var_ix is not supported for in-memory AnnData yet")
    }

    fn read_obs(&self) -> Result<DataFrame> {
        let df: PyDataFrame = self
            .py()
            .import("polars")?
            .call_method1("from_pandas", (self.0.getattr("obs")?,))?
            .extract()?;
        Ok(df.into())
    }
    fn read_var(&self) -> Result<DataFrame> {
        let df: PyDataFrame = self
            .py()
            .import("polars")?
            .call_method1("from_pandas", (self.0.getattr("var")?,))?
            .extract()?;
        Ok(df.into())
    }

    fn set_obs(&self, obs: DataFrame) -> Result<()> {
        self.set_table("obs", obs, vec![])
    }

    fn set_var(&self, var: DataFrame) -> Result<()> {
        self.set_table("var", var, vec![])
    }

    fn del_obs(&self) -> Result<()> {
        self.0.setattr("obs", None::<Py<PyAny>>)?;
        Ok(())
    }

    fn del_var(&self) -> Result<()> {
        self.0.setattr("var", None::<Py<PyAny>>)?;
        Ok(())
    }

    fn uns(&self) -> Result<Self::ElemCollectionRef<'_>> {
        Ok(ElemCollection(self.getattr("uns")?))
    }
    fn obsm(&self) -> Result<Self::AxisArraysRef<'_>> {
        Ok(AxisArrays {
            arrays: self.getattr("obsm")?,
            adata: self,
            axis: 0,
        })
    }
    fn obsp(&self) -> Result<Self::AxisArraysRef<'_>> {
        Ok(AxisArrays {
            arrays: self.getattr("obsp")?,
            adata: self,
            axis: 0,
        })
    }
    fn varm(&self) -> Result<Self::AxisArraysRef<'_>> {
        Ok(AxisArrays {
            arrays: self.getattr("varm")?,
            adata: self,
            axis: 1,
        })
    }
    fn varp(&self) -> Result<Self::AxisArraysRef<'_>> {
        Ok(AxisArrays {
            arrays: self.getattr("varp")?,
            adata: self,
            axis: 1,
        })
    }

    fn layers(&self) -> Result<Self::AxisArraysRef<'_>> {
        Ok(AxisArrays {
            arrays: self.getattr("layers")?,
            adata: self,
            axis: 2,
        })
    }

    fn del_uns(&self) -> Result<()> {
        self.0.setattr("uns", pyo3::types::PyDict::new(self.py()))?;
        Ok(())
    }

    fn del_obsm(&self) -> Result<()> {
        self.0.setattr("obsm", None::<Py<PyAny>>)?;
        Ok(())
    }

    fn del_obsp(&self) -> Result<()> {
        self.0.setattr("obsp", None::<Py<PyAny>>)?;
        Ok(())
    }

    fn del_varm(&self) -> Result<()> {
        self.0.setattr("varm", None::<Py<PyAny>>)?;
        Ok(())
    }

    fn del_varp(&self) -> Result<()> {
        self.0.setattr("varp", None::<Py<PyAny>>)?;
        Ok(())
    }

    fn del_layers(&self) -> Result<()> {
        self.0.setattr("layers", None::<Py<PyAny>>)?;
        Ok(())
    }
}

pub struct PyArrayIterator<D> {
    array: PyArrayData,
    chunk_size: usize,
    total_rows: usize,
    current_row: usize,
    /// Converts each chunk.
    convert: fn(ArrayData) -> Result<D>,
}

impl<D> PyArrayIterator<D> {
    pub(crate) fn new(
        array: PyArrayData,
        chunk_size: usize,
        convert: fn(ArrayData) -> Result<D>,
    ) -> PyResult<Self> {
        let Some(&total_rows) = array.shape().as_ref().iter().next() else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot iterate 0D array",
            ));
        };
        Ok(Self {
            array,
            chunk_size,
            total_rows,
            current_row: 0,
            convert,
        })
    }
}

impl<D> Iterator for PyArrayIterator<D>
where
    D: TryFrom<ArrayData>,
    <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
{
    type Item = Result<(D, usize, usize)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_row >= self.total_rows {
            None
        } else {
            let i = self.current_row;
            let j = std::cmp::min(self.total_rows, self.current_row + self.chunk_size);
            self.current_row = j;
            let slice = SelectInfoElem::from(i..j);
            let data = self.array.select_axis(0, slice).and_then(self.convert);
            Some(data.map(|x| (x, i, j)))
        }
    }
}

impl<D> ExactSizeIterator for PyArrayIterator<D>
where
    D: TryFrom<ArrayData>,
    <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
{
    fn len(&self) -> usize {
        let n = self.total_rows / self.chunk_size;
        if self.total_rows.is_multiple_of(self.chunk_size) {
            n
        } else {
            n + 1
        }
    }
}

/// Snapshot of the items of a Python mapping.
fn mapping_items<'py>(mapping: &Bound<'py, PyAny>) -> Result<Vec<(String, Bound<'py, PyAny>)>> {
    // `layers[None]` is `X` since anndata 0.13
    let keys: Vec<String> = mapping
        .call_method0("keys")?
        .try_iter()?
        .filter(|k| !k.as_ref().is_ok_and(PyAnyMethods::is_none))
        .map(|k| k?.extract())
        .collect::<PyResult<_>>()?;
    keys.into_iter()
        .map(|k| {
            let v = mapping.get_item(&k)?;
            Ok((k, v))
        })
        .collect()
}

/// `mapping[key]`, or `None` if there is no such key.
fn mapping_get<'py>(mapping: &Bound<'py, PyAny>, key: &str) -> Result<Option<Bound<'py, PyAny>>> {
    match mapping.get_item(key) {
        Ok(x) => Ok(Some(x)),
        Err(e) if e.is_instance_of::<PyKeyError>(mapping.py()) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub struct Elem<'a>(Bound<'a, PyAny>);

impl ElemOp for Elem<'_> {
    fn read<D>(&self) -> Result<D>
    where
        D: TryFrom<Data>,
        <D as TryFrom<Data>>::Error: Into<anyhow::Error>,
    {
        let data: Data = self.0.extract::<PyData>()?.into();
        data.try_into().map_err(Into::into)
    }
}

pub struct ElemCollection<'a>(Bound<'a, PyAny>);

impl<'py> ElemCollectionOp for ElemCollection<'py> {
    type Elem = Elem<'py>;

    fn elems(&self) -> Result<impl Iterator<Item = (String, Self::Elem)>> {
        Ok(mapping_items(&self.0)?
            .into_iter()
            .map(|(k, v)| (k, Elem(v))))
    }

    fn get(&self, key: &str) -> Result<Option<Self::Elem>> {
        Ok(mapping_get(&self.0, key)?.map(Elem))
    }

    fn add<D: Into<Data>>(&self, key: &str, data: D) -> Result<()> {
        let py = self.0.py();
        let new_d = match data.into() {
            Data::ArrayData(ArrayData::DataFrame(x)) => to_pandas(py, x, vec![])?,
            x => PyData::from(x).into_pyobject(py)?,
        };
        self.0.call_method1("__setitem__", (key, new_d))?;
        Ok(())
    }

    fn remove(&self, key: &str) -> Result<()> {
        self.0.call_method1("__delitem__", (key,))?;
        Ok(())
    }
}

pub struct AxisArrays<'a> {
    arrays: Bound<'a, PyAny>,
    adata: &'a PyAnnData<'a>,
    axis: u8,
}

impl<'py> AxisArraysOp for AxisArrays<'py> {
    type ArrayElem = ArrayElem<'py>;

    fn elems(&self) -> Result<impl Iterator<Item = (String, Self::ArrayElem)>> {
        Ok(mapping_items(&self.arrays)?
            .into_iter()
            .map(|(k, v)| (k, ArrayElem(v))))
    }

    fn get(&self, key: &str) -> Result<Option<Self::ArrayElem>> {
        Ok(mapping_get(&self.arrays, key)?.map(ArrayElem))
    }

    fn add<D: Into<ArrayData>>(&self, key: &str, data: D) -> Result<()> {
        let data = data.into();
        let py = self.arrays.py();
        let shape = data.shape();
        if self.axis == 0 {
            self.adata.set_n_obs(shape[0])?;
        } else if self.axis == 1 {
            self.adata.set_n_vars(shape[0])?;
        } else {
            self.adata.set_n_obs(shape[0])?;
            self.adata.set_n_vars(shape[1])?;
        }
        let new_d = if let ArrayData::DataFrame(x) = data {
            let df = to_pandas(py, x, vec![])?;
            // Python requires matching row names
            let names = if self.axis == 1 {
                "var_names"
            } else {
                "obs_names"
            };
            df.setattr("index", self.adata.getattr(names)?)?;
            df
        } else {
            PyArrayData::from(data).into_pyobject(py)?
        };
        self.arrays.call_method1("__setitem__", (key, new_d))?;
        Ok(())
    }

    fn add_iter<I, D>(&self, key: &str, data: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: ArrayChunk + Into<ArrayData>,
    {
        let array = Stackable::vstack(data.map(Into::into))?;
        let shape = array.shape();
        if self.axis == 0 {
            self.adata.set_n_obs(shape[0])?;
        } else if self.axis == 1 {
            self.adata.set_n_vars(shape[0])?;
        } else {
            self.adata.set_n_obs(shape[0])?;
            self.adata.set_n_vars(shape[1])?;
        }
        self.arrays
            .call_method1("__setitem__", (key, PyArrayData::from(array)))?;
        Ok(())
    }

    fn remove(&self, key: &str) -> Result<()> {
        self.arrays.call_method1("__delitem__", (key,))?;
        Ok(())
    }
}

pub struct ArrayElem<'a>(Bound<'a, PyAny>);

impl ArrayElemOp for ArrayElem<'_> {
    type ArrayIter<D>
        = PyArrayIterator<D>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>;

    fn is_none(&self) -> bool {
        self.0.is_none()
    }

    fn is_cached(&self) -> bool {
        true
    }

    fn enable_cache(&self) {}
    fn disable_cache(&self) {}

    fn dtype(&self) -> Option<DataType> {
        if self.is_none() {
            return None;
        }

        let py_dtype = self.0.getattr("dtype").ok()?;
        let ty_name = py_dtype.getattr("name").ok()?.extract::<String>().ok()?;
        let scalar_type = match ty_name.as_str() {
            "int8" => ScalarType::I8,
            "int16" => ScalarType::I16,
            "int32" => ScalarType::I32,
            "int64" => ScalarType::I64,
            "uint8" => ScalarType::U8,
            "uint16" => ScalarType::U16,
            "uint32" => ScalarType::U32,
            "uint64" => ScalarType::U64,
            "float32" => ScalarType::F32,
            "float64" => ScalarType::F64,
            "bool" => ScalarType::Bool,
            _ => return None,
        };

        if isinstance_of_arr(&self.0).unwrap_or(false) {
            Some(DataType::Array(scalar_type))
        } else if isinstance_of_csr(&self.0).unwrap_or(false) {
            Some(DataType::CsrMatrix {
                dtype: scalar_type,
                index_dtype: ScalarType::U64,
            })
        } else if isinstance_of_csc(&self.0).unwrap_or(false) {
            Some(DataType::CscMatrix {
                dtype: scalar_type,
                index_dtype: ScalarType::U64,
            })
        } else {
            None
        }
    }

    fn shape(&self) -> Option<Shape> {
        let shape: Vec<usize> = self.0.getattr("shape").ok()?.extract().ok()?;
        Some(shape.into())
    }

    fn read<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        let data: Option<ArrayData> = self.0.extract::<Option<PyArrayData>>()?.map(Into::into);
        data.map(|x| x.try_into().map_err(Into::into)).transpose()
    }

    fn slice<D, S>(&self, slice: S) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<[SelectInfoElem]>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        if let Some(data) = self.read::<ArrayData>()? {
            data.try_select(slice.as_ref())?
                .try_into()
                .map_err(Into::into)
                .map(Some)
        } else {
            Ok(None)
        }
    }

    fn chunks<D>(&self, chunk_size: usize) -> Result<Option<Self::ArrayIter<D>>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.0
            .extract::<Option<PyArrayData>>()?
            .map(|array| {
                Ok(PyArrayIterator::new(array, chunk_size, |x| {
                    x.try_into().map_err(Into::into)
                })?)
            })
            .transpose()
    }

    fn chunks_cast<D>(&self, chunk_size: usize) -> Result<Option<Self::ArrayIter<D>>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        self.0
            .extract::<Option<PyArrayData>>()?
            .map(|array| {
                Ok(PyArrayIterator::new(
                    array,
                    chunk_size,
                    ArrayConvert::try_convert,
                )?)
            })
            .transpose()
    }
}

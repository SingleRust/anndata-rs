use crate::container::{
    PyArrayElem, PyAxisArrays, PyChunkedArray, PyDataFrameElem, PyElemCollection,
};
use crate::data::{PyArrayData, PyData};
use crate::{AnnData, PyAnnData};

use anndata::container::Slot;
use anndata::data::{DataFrameIndex, SelectInfoElem, utils::check_output};
use anndata::{self, AnnDataOp, Backend};
use anyhow::{Context, Result};
use downcast_rs::{Downcast, impl_downcast};
use pyo3::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;

use super::backed::StackedAnnData;
use super::{
    SplitKey, check_names, extract_strings, extract_table, get_backend, lock, open_store,
    select_by_names, wait_for,
};

/** Similar to `AnnData`, `AnnDataSet` contains annotations of
    observations `obs` (`obsm`, `obsp`), variables `var` (`varm`, `varp`),
    and unstructured annotations `uns`. Additionally it provides lazy access to
    concatenated component `AnnData` objects, including `X`, `obs`, `obsm`, `obsp`.

    Parameters
    ----------
    adatas: list[(str, Path)] | list[(str, AnnData)]
        List of key and file name (or backed `AnnData` object) pairs.
    filename: Path
        File name of the output file containing the `AnnDataSet` object.
    add_key: str
        The column name in obs to store the keys
    use_abolute_path: bool
        Whether to store absolute paths of the component anndata files.
    backend: Literal['hdf5', 'zarr'] | None
        The backend of the `AnnDataSet` object and all `AnnData` objects in it.
        If None, zarr for `.zarr` and `.zarrs` names, folders and URLs, else HDF5.

    Note
    ----
    - `AnnDataSet` does not copy underlying `AnnData` objects. It stores the references
      to individual anndata files. If you move the anndata files to a new location,
      remember to update the anndata file locations when opening an `AnnDataSet` object.
    - `AnnDataSet` requires all component anndata files to have the same set of var names.
      To concatenate `AnnData` objects with different var names, please use `concat` function.

    See Also
    --------
    read_dataset
    concat
*/
#[pyclass(from_py_object)]
#[repr(transparent)]
pub struct AnnDataSet(Box<dyn AnnDataSetTrait>);

impl Clone for AnnDataSet {
    fn clone(&self) -> Self {
        AnnDataSet(self.0.clone_ref())
    }
}

impl<B: Backend> From<anndata::AnnDataSet<B>> for AnnDataSet {
    fn from(adata: anndata::AnnDataSet<B>) -> Self {
        AnnDataSet(Box::new(Slot::new(adata)))
    }
}

impl AnnDataSet {
    #[must_use]
    pub fn take_inner<B: Backend>(&self) -> Option<anndata::AnnDataSet<B>> {
        let slot = self.slot();
        wait_for(slot);
        slot.extract()
    }

    /// Borrow the inner Rust `AnnDataSet` for the backend `B`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object has been closed.
    pub fn inner_ref<B: Backend>(
        &self,
    ) -> Result<anndata::container::Inner<'_, anndata::AnnDataSet<B>>> {
        lock(self.slot())
    }

    fn slot<B: Backend>(&self) -> &Slot<anndata::AnnDataSet<B>> {
        let slot = self.0.downcast_ref();
        slot.expect("the caller knows the backend")
    }

    fn select_obs(&self, ix: &Bound<'_, PyAny>) -> PyResult<SelectInfoElem> {
        select_by_names(ix, || self.0.obs_names(), self.n_obs()?)
    }

    fn select_var(&self, ix: &Bound<'_, PyAny>) -> PyResult<SelectInfoElem> {
        select_by_names(ix, || self.0.var_names(), self.n_vars()?)
    }
}

#[derive(FromPyObject)]
pub enum AnnDataFile<'py> {
    Path(PathBuf),
    Data(Bound<'py, AnnData>),
}

#[pymethods]
impl AnnDataSet {
    #[new]
    #[pyo3(signature = (adatas, *, filename, add_key="sample", use_absolute_path=false, backend=None))]
    pub fn new(
        adatas: Vec<(String, AnnDataFile)>,
        filename: PathBuf,
        add_key: &str,
        use_absolute_path: bool,
        backend: Option<&str>,
    ) -> Result<Self> {
        with_backend!(get_backend(&filename, backend), B => {
            // Errors must not close the objects, so check them all before taking the first
            for (_, data_file) in &adatas {
                match data_file {
                    AnnDataFile::Data(data) => {
                        let data = data.borrow();
                        check_output(&data.inner_ref::<B>()?.filename(), &filename)?;
                    }
                    AnnDataFile::Path(path) => check_output(path, &filename)?,
                }
            }
            let mut anndatas = Vec::new();
            let mut taken = Vec::new();
            let result = adatas
                .into_iter()
                .try_for_each(|(key, data_file)| {
                    let adata = match data_file {
                        AnnDataFile::Data(data) => {
                            let data = data.borrow().clone();
                            let adata = data.take_inner::<B>().context("AnnData object is closed")?;
                            taken.push((anndatas.len(), data));
                            adata
                        }
                        AnnDataFile::Path(path) => {
                            anndata::AnnData::open(open_store::<B>(&path, "r")?)?
                        }
                    };
                    anndatas.push((key, adata));
                    Ok(())
                })
                .and_then(|()| {
                    let anndatas = &mut anndatas;
                    anndata::AnnDataSet::from_open(anndatas, filename, add_key, use_absolute_path)
                });
            if result.is_err() {
                for (i, (_, adata)) in anndatas.into_iter().enumerate() {
                    if let Some((_, data)) = taken.iter().find(|x| x.0 == i) {
                        data.put_back(adata)?;
                    }
                }
            }
            Ok(result?.into())
        })
    }

    /// Shape of data matrix (`n_obs`, `n_vars`).
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    #[getter]
    pub fn shape(&self) -> Result<(usize, usize)> {
        self.0.shape()
    }

    /// Number of observations.
    ///
    /// Returns
    /// -------
    /// int
    #[getter]
    pub fn n_obs(&self) -> Result<usize> {
        Ok(self.shape()?.0)
    }

    /// Number of variables/features.
    ///
    /// Returns
    /// -------
    /// int
    #[getter]
    pub fn n_vars(&self) -> Result<usize> {
        Ok(self.shape()?.1)
    }

    /// Names of observations.
    ///
    /// Returns
    /// -------
    /// list[str]
    #[getter]
    pub fn obs_names(&self) -> Result<Vec<String>> {
        Ok(self.0.obs_names()?.into_vec())
    }
    #[setter(obs_names)]
    pub fn set_obs_names(&self, names: Bound<'_, PyAny>) -> Result<()> {
        self.0.set_obs_names(names)
    }

    #[pyo3(text_signature = "($self, names)")]
    fn obs_ix(&self, names: &Bound<'_, PyAny>) -> Result<Vec<usize>> {
        self.0.obs_ix(names)
    }

    /// Names of variables.
    ///
    /// Returns
    /// -------
    /// list[str]
    #[getter]
    pub fn var_names(&self) -> Result<Vec<String>> {
        Ok(self.0.var_names()?.into_vec())
    }
    #[setter(var_names)]
    pub fn set_var_names(&self, names: Bound<'_, PyAny>) -> Result<()> {
        self.0.set_var_names(names)
    }

    #[pyo3(text_signature = "($self, names)")]
    fn var_ix(&self, names: Bound<'_, PyAny>) -> Result<Vec<usize>> {
        self.0.var_ix(names)
    }

    /// Data matrix of shape n_obs × n_vars.
    ///
    /// Returns
    /// -------
    /// PyArrayElem
    #[getter(X)]
    pub fn get_x(&self) -> Result<Option<PyArrayElem>> {
        self.0.get_x()
    }

    /// Observation annotations.
    ///
    /// Returns
    /// -------
    /// PyDataFrameElem
    #[getter(obs)]
    fn get_obs(&self) -> Result<Option<PyDataFrameElem>> {
        self.0.get_obs()
    }
    #[setter(obs)]
    fn set_obs(&self, obs: Option<Bound<'_, PyAny>>) -> Result<()> {
        self.0.set_obs(obs)
    }

    /// Variable annotations.
    ///
    /// Returns
    /// -------
    /// PyDataFrameElem
    #[getter(var)]
    fn get_var(&self) -> Result<Option<PyDataFrameElem>> {
        self.0.get_var()
    }
    #[setter(var)]
    fn set_var(&self, var: Option<Bound<'_, PyAny>>) -> Result<()> {
        self.0.set_var(var)
    }

    /// Unstructured annotation (ordered dictionary).
    ///
    /// Returns
    /// -------
    /// PyElemCollection
    #[getter(uns)]
    pub fn get_uns(&self) -> Result<PyElemCollection> {
        self.0.get_uns()
    }
    #[setter(uns)]
    pub fn set_uns(&self, uns: Option<HashMap<String, PyData>>) -> Result<()> {
        self.0.set_uns(uns)
    }

    #[getter(obsm)]
    pub fn get_obsm(&self) -> Result<PyAxisArrays> {
        self.0.get_obsm()
    }
    #[setter(obsm)]
    pub fn set_obsm(&self, obsm: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        self.0.set_obsm(obsm)
    }

    #[getter(obsp)]
    pub fn get_obsp(&self) -> Result<PyAxisArrays> {
        self.0.get_obsp()
    }
    #[setter(obsp)]
    pub fn set_obsp(&self, obsp: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        self.0.set_obsp(obsp)
    }

    #[getter(varm)]
    pub fn get_varm(&self) -> Result<PyAxisArrays> {
        self.0.get_varm()
    }
    #[setter(varm)]
    pub fn set_varm(&self, varm: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        self.0.set_varm(varm)
    }

    #[getter(varp)]
    pub fn get_varp(&self) -> Result<PyAxisArrays> {
        self.0.get_varp()
    }
    #[setter(varp)]
    pub fn set_varp(&self, varp: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        self.0.set_varp(varp)
    }

    /// View into the component `AnnData` objects.
    ///
    /// Returns
    /// -------
    /// StackedAnnData
    #[getter(adatas)]
    pub fn adatas(&self) -> Result<StackedAnnData> {
        self.0.get_adatas()
    }

    /// Convert `AnnDataSet` to `AnnData` object.
    #[pyo3(
        signature = (obs_indices=None, var_indices=None, copy_x=true, file=None, backend=None),
        text_signature = "($self, obs_indices=None, var_indices=None, copy_x=True, file=None, backend=None)",
    )]
    pub fn to_adata<'py>(
        &self,
        py: Python<'py>,
        obs_indices: Option<&Bound<'_, PyAny>>,
        var_indices: Option<&Bound<'_, PyAny>>,
        copy_x: bool,
        file: Option<PathBuf>,
        backend: Option<&str>,
    ) -> Result<Bound<'py, PyAny>> {
        let i = obs_indices
            .map(|x| self.select_obs(x))
            .transpose()?
            .unwrap_or(SelectInfoElem::full());
        let j = var_indices
            .map(|x| self.select_var(x))
            .transpose()?
            .unwrap_or(SelectInfoElem::full());
        self.0.to_adata(py, &[i, j], copy_x, file, backend)
    }

    /// Split the `AnnDataSet` object into multiple `AnnData` objects based on grouping keys.
    /// The length of the grouping keys must match the number of observations.
    ///
    /// Parameters
    /// ----------
    /// key: str | list[str]
    ///     Grouping key(s). Can be a single column name or a list of column names in `obs`.
    ///     The grouping keys may contain `None` values, in which case the corresponding
    ///     observations are ignored.
    /// out_dir: Path
    ///     Output directory to save the split `AnnData` files.
    ///
    /// Returns
    /// -------
    /// dict[str, AnnData]
    ///     A dictionary mapping each unique key to its corresponding `AnnData` object.
    #[pyo3(
        signature = (key, out_dir="./".into()),
        text_signature = "($self, key, out_dir='./')",
    )]
    pub fn split_obs_by(
        &self,
        key: Bound<'_, PyAny>,
        out_dir: PathBuf,
    ) -> Result<HashMap<String, AnnData>> {
        self.0.split_obs_by(key, out_dir)
    }

    /// Parameters
    /// ----------
    /// chunk_size : int
    ///     Row size of a single chunk. Default: 500.
    #[pyo3(
        signature = (chunk_size=500, /),
        text_signature = "($self, chunk_size=500, /)",
        name = "chunked_X",
    )]
    pub fn chunked_x(&self, chunk_size: usize) -> Result<PyChunkedArray> {
        self.0.chunked_x(chunk_size)
    }

    /// Whether the `AnnDataSet` object is backed. This is always true.
    ///
    /// Returns
    /// -------
    /// bool
    #[getter]
    #[must_use]
    pub fn isbacked(&self) -> bool {
        true
    }

    /// Close the `AnnDataSet` object.
    #[pyo3(text_signature = "($self)")]
    pub fn close(&self) -> Result<()> {
        self.0.close()
    }

    /// If the `AnnDataSet` object has been closed.
    ///
    /// Returns
    /// -------
    /// bool
    #[pyo3(text_signature = "($self)")]
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.0.is_closed()
    }

    #[getter]
    #[must_use]
    pub fn backend(&self) -> String {
        self.0.backend().to_string()
    }

    fn __repr__(&self) -> String {
        self.0.show()
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

/*
/// Lazily concatenated AnnData objects.
#[pyclass]
#[repr(transparent)]
pub struct StackedAnnData(pub Slot<anndata::StackedAnnData>);
*/

trait AnnDataSetTrait: Send + Sync + Downcast {
    fn shape(&self) -> Result<(usize, usize)>;
    fn obs_names(&self) -> Result<DataFrameIndex>;
    fn set_obs_names(&self, names: Bound<'_, PyAny>) -> Result<()>;
    fn obs_ix(&self, index: &Bound<'_, PyAny>) -> Result<Vec<usize>>;
    fn var_names(&self) -> Result<DataFrameIndex>;
    fn set_var_names(&self, names: Bound<'_, PyAny>) -> Result<()>;
    fn var_ix(&self, index: Bound<'_, PyAny>) -> Result<Vec<usize>>;

    fn get_x(&self) -> Result<Option<PyArrayElem>>;
    fn get_obs(&self) -> Result<Option<PyDataFrameElem>>;
    fn get_var(&self) -> Result<Option<PyDataFrameElem>>;
    fn get_uns(&self) -> Result<PyElemCollection>;
    fn get_obsm(&self) -> Result<PyAxisArrays>;
    fn get_obsp(&self) -> Result<PyAxisArrays>;
    fn get_varm(&self) -> Result<PyAxisArrays>;
    fn get_varp(&self) -> Result<PyAxisArrays>;

    fn set_obs(&self, obs: Option<Bound<'_, PyAny>>) -> Result<()>;
    fn set_var(&self, var: Option<Bound<'_, PyAny>>) -> Result<()>;
    fn set_uns(&self, uns: Option<HashMap<String, PyData>>) -> Result<()>;
    fn set_obsm(&self, obsm: Option<HashMap<String, PyArrayData>>) -> Result<()>;
    fn set_obsp(&self, obsp: Option<HashMap<String, PyArrayData>>) -> Result<()>;
    fn set_varm(&self, varm: Option<HashMap<String, PyArrayData>>) -> Result<()>;
    fn set_varp(&self, varp: Option<HashMap<String, PyArrayData>>) -> Result<()>;

    fn get_adatas(&self) -> Result<StackedAnnData>;

    fn to_adata<'py>(
        &self,
        py: Python<'py>,
        slice: &[SelectInfoElem],
        copy_x: bool,
        file: Option<PathBuf>,
        backend: Option<&str>,
    ) -> Result<Bound<'py, PyAny>>;

    fn split_obs_by(
        &self,
        key: Bound<'_, PyAny>,
        out_dir: PathBuf,
    ) -> Result<HashMap<String, AnnData>>;

    fn chunked_x(&self, chunk_size: usize) -> Result<PyChunkedArray>;

    fn backend(&self) -> &str;
    fn is_closed(&self) -> bool;
    fn show(&self) -> String;

    fn close(&self) -> Result<()>;
    fn clone_ref(&self) -> Box<dyn AnnDataSetTrait>;
}
impl_downcast!(AnnDataSetTrait);

impl<B: Backend> AnnDataSetTrait for Slot<anndata::AnnDataSet<B>> {
    fn shape(&self) -> Result<(usize, usize)> {
        let inner = lock(self)?;
        Ok((inner.n_obs()?, inner.n_vars()?))
    }

    fn obs_names(&self) -> Result<DataFrameIndex> {
        lock(self)?.obs_names()
    }

    fn set_obs_names(&self, names: Bound<'_, PyAny>) -> Result<()> {
        let obs_names: Result<DataFrameIndex> = Ok(extract_strings(&names)?.into());
        lock(self)?.set_obs_names(obs_names?)
    }

    fn obs_ix(&self, index: &Bound<'_, PyAny>) -> Result<Vec<usize>> {
        let names = extract_strings(index)?;
        lock(self)?.obs_ix(names.iter().map(String::as_str))
    }

    fn var_names(&self) -> Result<DataFrameIndex> {
        lock(self)?.var_names()
    }

    fn set_var_names(&self, names: Bound<'_, PyAny>) -> Result<()> {
        let var_names: Result<DataFrameIndex> = Ok(extract_strings(&names)?.into());
        lock(self)?.set_var_names(var_names?)
    }

    fn var_ix(&self, index: Bound<'_, PyAny>) -> Result<Vec<usize>> {
        let names = extract_strings(&index)?;
        lock(self)?.var_ix(names.iter().map(String::as_str))
    }

    fn get_x(&self) -> Result<Option<PyArrayElem>> {
        Ok(lock(self)?.x()?.map(Into::into))
    }
    fn get_obs(&self) -> Result<Option<PyDataFrameElem>> {
        let inner = lock(self)?;
        let obs = inner.get_anno().get_obs();
        Ok((!obs.is_none()).then(|| obs.clone().into()))
    }
    fn get_var(&self) -> Result<Option<PyDataFrameElem>> {
        let inner = lock(self)?;
        let var = inner.get_anno().get_var();
        Ok((!var.is_none()).then(|| var.clone().into()))
    }
    fn get_uns(&self) -> Result<PyElemCollection> {
        let inner = lock(self)?;
        let uns = inner.get_anno().uns()?;
        Ok(uns.clone().into())
    }
    fn get_obsm(&self) -> Result<PyAxisArrays> {
        let inner = lock(self)?;
        let obsm = inner.get_anno().obsm()?;
        Ok(obsm.clone().into())
    }
    fn get_obsp(&self) -> Result<PyAxisArrays> {
        let inner = lock(self)?;
        let obsp = inner.get_anno().obsp()?;
        Ok(obsp.clone().into())
    }
    fn get_varm(&self) -> Result<PyAxisArrays> {
        let inner = lock(self)?;
        let varm = inner.get_anno().varm()?;
        Ok(varm.clone().into())
    }
    fn get_varp(&self) -> Result<PyAxisArrays> {
        let inner = lock(self)?;
        let varp = inner.get_anno().varp()?;
        Ok(varp.clone().into())
    }

    fn set_obs(&self, obs: Option<Bound<'_, PyAny>>) -> Result<()> {
        let table = obs.map(extract_table).transpose()?;
        let inner = lock(self)?;
        match table {
            Some((table, Some(names))) => inner.get_anno().set_obs_with_names(table, names),
            Some((table, None)) => inner.set_obs(table),
            None => inner.del_obs(),
        }
    }
    fn set_var(&self, var: Option<Bound<'_, PyAny>>) -> Result<()> {
        let table = var.map(extract_table).transpose()?;
        let inner = lock(self)?;
        match table {
            Some((table, Some(names))) => inner.get_anno().set_var_with_names(table, names),
            Some((table, None)) => inner.set_var(table),
            None => inner.del_var(),
        }
    }
    fn set_uns(&self, uns: Option<HashMap<String, PyData>>) -> Result<()> {
        let inner = lock(self)?;
        if let Some(u) = uns {
            inner.set_uns(u)?;
        } else {
            inner.del_uns()?;
        }
        Ok(())
    }
    fn set_obsm(&self, obsm: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        let inner = lock(self)?;
        if let Some(o) = obsm {
            check_names(&o, || inner.obs_names())?;
            inner.set_obsm(o)?;
        } else {
            inner.del_obsm()?;
        }
        Ok(())
    }
    fn set_obsp(&self, obsp: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        let inner = lock(self)?;
        if let Some(o) = obsp {
            inner.set_obsp(o)?;
        } else {
            inner.del_obsp()?;
        }
        Ok(())
    }
    fn set_varm(&self, varm: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        let inner = lock(self)?;
        if let Some(v) = varm {
            check_names(&v, || inner.var_names())?;
            inner.set_varm(v)?;
        } else {
            inner.del_varm()?;
        }
        Ok(())
    }
    fn set_varp(&self, varp: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        let inner = lock(self)?;
        if let Some(v) = varp {
            inner.set_varp(v)?;
        } else {
            inner.del_varp()?;
        }
        Ok(())
    }

    fn get_adatas(&self) -> Result<StackedAnnData> {
        Ok(lock(self)?.adatas().clone().into())
    }

    fn to_adata<'py>(
        &self,
        py: Python<'py>,
        slice: &[SelectInfoElem],
        copy_x: bool,
        file: Option<PathBuf>,
        backend: Option<&str>,
    ) -> Result<Bound<'py, PyAny>> {
        let inner = lock(self)?;
        if let Some(file) = file {
            with_backend!(get_backend(&file, backend), O => {
                let adata = inner.to_adata_select::<O, _, _>(slice, file, copy_x)?;
                Ok(AnnData::from(adata).into_pyobject(py)?.into_any())
            })
        } else {
            let adata = PyAnnData::copy_from(py, &*inner, inner.get_anno(), Some(slice), |x| {
                copy_x || x != "X"
            })?;
            Ok(adata.into_pyobject(py)?)
        }
    }

    fn split_obs_by(
        &self,
        key: Bound<'_, PyAny>,
        out_dir: PathBuf,
    ) -> Result<HashMap<String, AnnData>> {
        let key = SplitKey::extract(&key)?;
        let inner = lock(self)?;
        let keys = key.rows(&*inner)?;
        let split_data = inner.split_obs_by::<B, _>(&keys, &out_dir)?;
        split_data
            .into_iter()
            .map(|(k, v)| Ok((k, AnnData::from(v))))
            .collect()
    }

    fn chunked_x(&self, chunk_size: usize) -> Result<PyChunkedArray> {
        Ok(match lock(self)?.x()? {
            Some(x) => x.chunked(chunk_size)?.into(),
            None => std::iter::empty().into(),
        })
    }

    fn backend(&self) -> &str {
        B::NAME
    }

    fn is_closed(&self) -> bool {
        wait_for(self);
        self.is_none()
    }

    fn show(&self) -> String {
        if self.is_closed() {
            "Closed AnnDataSet object".to_string()
        } else {
            format!("{self}")
        }
    }

    fn close(&self) -> Result<()> {
        wait_for(self);
        if let Some(inner) = self.extract() {
            inner.close()?;
        }
        Ok(())
    }

    fn clone_ref(&self) -> Box<dyn AnnDataSetTrait> {
        Box::new(self.clone())
    }
}

/// Evaluate `$body` with `$B` as the backend called `$name`.
macro_rules! with_backend {
    ($name:expr, $B:ident => $body:expr) => {
        match $name {
            <anndata_hdf5::H5 as anndata::Backend>::NAME => {
                type $B = anndata_hdf5::H5;
                $body
            }
            <anndata_zarr::Zarr as anndata::Backend>::NAME => {
                type $B = anndata_zarr::Zarr;
                $body
            }
            x => anyhow::bail!("Unknown backend: {x}"),
        }
    };
}

mod backed;
mod dataset;
pub mod memory;

pub use backed::AnnData;
pub use dataset::AnnDataSet;
pub use memory::PyAnnData;

use crate::data::to_select_elem;
use anndata;
use anndata::concat::JoinType;
use anndata::data::{DataFrameIndex, SelectInfoElem, utils::check_output};
use anndata::{AnnDataOp, ArrayData, ArrayElemOp, AxisArraysOp, Backend, Data, ElemCollectionOp};
use anndata_hdf5::H5;
use anndata_zarr::{Zarr, is_remote};
use anyhow::{Result, bail};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

/// The backend for a file, by its name if not given.
pub(crate) fn get_backend<'a>(filename: &Path, backend: Option<&'a str>) -> &'a str {
    backend.unwrap_or_else(|| {
        let is_zarr = filename
            .extension()
            .is_some_and(|x| x == "zarr" || x == "zarrs");
        if is_zarr || is_remote(filename) || filename.is_dir() {
            Zarr::NAME
        } else {
            H5::NAME
        }
    })
}

/// Open a file in the given mode.
pub(crate) fn open_store<B: Backend>(filename: &Path, mode: &str) -> Result<B::Store> {
    match mode {
        "r" => B::open(filename),
        "r+" => B::open_rw(filename),
        _ => bail!("Unknown mode: {mode}"),
    }
}

/// Extract an iterable of strings.
pub(crate) fn extract_strings(ob: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    ob.try_iter()?.map(|x| x?.extract()).collect()
}

/// Parse the `partial` argument: a field name or an iterable of field names.
pub(crate) fn parse_partial(
    partial: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<HashSet<String>>> {
    partial
        .map(|p| match p.extract::<String>() {
            Ok(field) => Ok(HashSet::from([field])),
            Err(_) => Ok(extract_strings(&p)?.into_iter().collect()),
        })
        .transpose()
}

/// Select by names from `index` if `ix` is an iterable of strings, else by position, slice or mask.
pub(crate) fn select_by_names(
    ix: &Bound<'_, PyAny>,
    index: impl FnOnce() -> Result<DataFrameIndex>,
    n: usize,
) -> PyResult<SelectInfoElem> {
    let Ok(names) = extract_strings(ix) else {
        return to_select_elem(ix, n);
    };
    let index = index()?;
    names
        .iter()
        .map(|name| {
            index
                .get_index(name)
                .ok_or_else(|| PyKeyError::new_err(format!("unknown name: {name}")))
        })
        .collect::<PyResult<Vec<_>>>()
        .map(Into::into)
}

/// Copy all items of an element collection.
#[expect(
    clippy::needless_pass_by_value,
    reason = "single-use views, can’t be `Copy` because of `Bound`"
)]
pub(crate) fn copy_uns(src: impl ElemCollectionOp, dst: impl ElemCollectionOp) -> Result<()> {
    for item in src.iter_item::<Data>()? {
        let (key, data) = item?;
        dst.add(&key, data)?;
    }
    Ok(())
}

/// Copy all arrays, selecting `select[i]` (if given) along axis `i`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "single-use views, can’t be `Copy` because of `Bound`"
)]
pub(crate) fn copy_axis_arrays(
    src: impl AxisArraysOp,
    dst: impl AxisArraysOp,
    select: [Option<&SelectInfoElem>; 2],
) -> Result<()> {
    for (key, elem) in src.elems()? {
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
            dst.add(&key, data)?;
        }
    }
    Ok(())
}

/// Python's reader is for local stores, and needs `zarr` 3 for format 3.
fn python_can_read_zarr(py: Python<'_>, path: &Path) -> PyResult<bool> {
    if !path.join("zarr.json").exists() {
        return Ok(path.exists());
    }
    let version: String = PyModule::import(py, "zarr")?
        .getattr("__version__")?
        .extract()?;
    Ok(!version.starts_with("2."))
}

/// Read a `.h5ad` file or a zarr store.
///
/// Parameters
/// ----------
///
/// filename: Path
///     File name of data file. Zarr stores can also be `s3://` or `https://` URLs.
///     For these, credentials, region and endpoint are read from the `AWS_*` environment variables.
/// backed: Literal['r', 'r+'] | None
///     Default is `r+`.
///     If `'r'`, the file is opened in read-only mode.
///     If `'r+'`, the file is opened in read/write mode.
///     If `None`, the `AnnData` object is read into memory.
/// backend: Literal['hdf5', 'zarr'] | None
///     If `None`, zarr for `.zarr` names, folders and URLs, else HDF5.
#[pyfunction]
#[pyo3(
    signature = (filename, backed="r+", backend=None),
    text_signature = "(filename, backed='r+', backend=None)",
)]
pub fn read<'py>(
    py: Python<'py>,
    filename: PathBuf,
    backed: Option<&str>,
    backend: Option<&str>,
) -> Result<Bound<'py, PyAny>> {
    let backend = get_backend(&filename, backend);
    if let Some(mode) = backed {
        let adata = AnnData::new_from(&filename, mode, backend)?;
        return Ok(adata.into_pyobject(py)?.into_any());
    }
    let read = match backend {
        H5::NAME => "read_h5ad",
        Zarr::NAME if python_can_read_zarr(py, &filename)? => "read_zarr",
        Zarr::NAME => {
            let adata = AnnData::new_from(&filename, "r", backend)?;
            return Ok(adata.to_memory(py, None)?.into_pyobject(py)?);
        }
        x => bail!("Unknown backend: {x}"),
    };
    let anndata = PyModule::import(py, "anndata")?;
    Ok(anndata.getattr(read)?.call1((filename,))?)
}

/// Concatenates `AnnData` objects.
///
/// When `file` is provided, this function saves the merged `AnnData` object on disk
/// in a streaming fashion. This is memory efficient and allows merging large datasets
/// that do not fit into memory.
///
/// Parameters
/// ----------
///
/// adatas: list[AnnData]
///     List of `AnnData` objects to concatenate.
/// join: Literal['inner', 'outer']
///     How to handle observations and variables that are not shared between all `AnnData` objects.
/// label: str | None
///     Column in axis annotation (i.e. .obs or .var) to place batch information in. If it’s None, no column is added.
/// keys
///     Names for each object being added. These values are used for column values for label.
/// file: Path | None
///     If provided, the concatenated `AnnData` will be saved to this file.
/// backend: Literal['hdf5', 'zarr'] | None
///     Backend to use for writing the output file. If `None`, chosen by the file name.
///
/// Returns
/// -------
///
/// AnnData
///     The concatenated `AnnData` object.
///
/// See Also
/// --------
/// AnnDataSet
#[pyfunction]
#[pyo3(
    signature = (adatas, *, join="inner", label=None, keys=None, file=None, backend=None),
    text_signature = "(adatas, *, join='inner', label=None, keys=None, file=None, backend=None)",
)]
pub fn concat<'py>(
    py: Python<'py>,
    adatas: Vec<Py<PyAny>>,
    join: &str,
    label: Option<&str>,
    #[allow(clippy::needless_pass_by_value)] keys: Option<Vec<String>>,
    file: Option<PathBuf>,
    backend: Option<&str>,
) -> Result<Bound<'py, PyAny>> {
    let join = match join {
        "inner" => JoinType::Inner,
        "outer" => JoinType::Outer,
        _ => bail!("Unknown join type: {join}"),
    };
    let keys = keys.as_deref();

    let Some(file) = file else {
        let out = PyAnnData::new(py)?;
        concat_into(py, adatas, join, label, keys, &out)?;
        return Ok(out.into_pyobject(py)?);
    };
    for adata in &adatas {
        if let Ok(adata) = adata.extract::<AnnData>(py) {
            check_output(&adata.filename(), &file)?;
        }
    }
    with_backend!(get_backend(&file, backend), B => {
        let out = anndata::AnnData::<B>::new(file)?;
        concat_into(py, adatas, join, label, keys, &out)?;
        Ok(AnnData::from(out).into_pyobject(py)?.into_any())
    })
}

fn concat_into(
    py: Python<'_>,
    adatas: Vec<Py<PyAny>>,
    join: JoinType,
    label: Option<&str>,
    keys: Option<&[String]>,
    out: &impl AnnDataOp,
) -> Result<()> {
    let Some(first) = adatas.first() else {
        return Ok(());
    };
    let Ok(first) = first.extract::<AnnData>(py) else {
        let adatas = adatas
            .into_iter()
            .map(|x| x.extract::<PyAnnData>(py))
            .collect::<PyResult<Vec<_>>>()?;
        return anndata::concat::concat(&adatas, join, label, keys, out);
    };
    let adatas = adatas
        .into_iter()
        .map(|x| x.extract::<AnnData>(py).map_err(PyErr::from))
        .collect::<PyResult<Vec<_>>>()?;
    with_backend!(first.backend().as_str(), B => {
        // The same object can be there twice, but is locked while borrowed
        let mut borrowed = Vec::new();
        let mut places = Vec::new();
        for (i, adata) in adatas.iter().enumerate() {
            let place = (0..i).find(|x| adatas[*x].is_same::<B>(adata));
            places.push(place.map_or(borrowed.len(), |x| places[x]));
            if place.is_none() {
                borrowed.push(adata.inner_ref::<B>()?);
            }
        }
        let adatas: Vec<_> = places.iter().map(|x| &*borrowed[*x]).collect();
        anndata::concat::concat(&adatas, join, label, keys, out)
    })
}

/// Read Matrix Market file.
///
/// Parameters
/// ----------
///
/// mtx_file
///     File name of the input matrix market file.
/// obs_names
///     File that stores the observation names.
/// var_names
///     File that stores the variable names.
/// file
///     File name of the output ".h5ad" or ".zarr" file.
/// backend: Literal['hdf5', 'zarr'] | None
///     Backend to use for writing the output file. If `None`, chosen by the file name.
/// sorted
///     If true, the input matrix is assumed to be sorted by rows.
///     With `file`, this needs less memory, as the output is written while reading.
#[pyfunction]
#[pyo3(
    signature = (mtx_file, *, obs_names=None, var_names=None, file=None, backend=None, sorted=false),
    text_signature = "(mtx_file, *, obs_names=None, var_names=None, file=None, backend=None, sorted=False)",
)]
pub fn read_mtx<'py>(
    py: Python<'py>,
    mtx_file: PathBuf,
    obs_names: Option<PathBuf>,
    var_names: Option<PathBuf>,
    file: Option<PathBuf>,
    backend: Option<&str>,
    sorted: bool,
) -> Result<Bound<'py, PyAny>> {
    let mut reader = anndata::reader::MMReader::from_path(mtx_file)?;
    if let Some(obs_names) = obs_names {
        reader = reader.obs_names(obs_names)?;
    }
    if let Some(var_names) = var_names {
        reader = reader.var_names(var_names)?;
    }
    if sorted {
        reader = reader.is_sorted();
    }
    if let Some(file) = file {
        with_backend!(get_backend(&file, backend), B => {
            let adata = anndata::AnnData::<B>::new(file)?;
            reader.finish(&adata)?;
            Ok(AnnData::from(adata).into_pyobject(py)?.into_any())
        })
    } else {
        let adata = PyAnnData::new(py)?;
        reader.finish(&adata)?;
        Ok(adata.into_pyobject(py)?)
    }
}

/// Read `AnnDataSet` object.
///
/// Read `AnnDataSet` from .h5ads file or zarr store. If the file paths stored in `AnnDataSet`
/// object are relative paths, it will look for component files in the parent directory of `filename`.
///
/// Parameters
/// ----------
/// filename: Path
///     File name.
/// adata_files_update: Mapping[str, Path] | Path | None
///     `AnnDataSet` internally stores links to component anndata files.
///     You can find this information in `.uns['AnnDataSet']`.
///     These links may be invalid if the anndata files are moved to a different location.
///     This parameter provides a way to update the locations of component anndata files.
///     The value of this parameter can be either a mapping from component anndata file names to their new locations,
///     or a directory containing component anndata files.
/// mode: str
///     "r": Read-only mode; "r+": can modify annotation file but not component anndata files.
/// backend: Literal['hdf5', 'zarr'] | None
///     Backend to use for reading the annotation and component files. If `None`, chosen by the file name.
///
/// Returns
/// -------
/// AnnDataSet
#[pyfunction]
#[pyo3(
    signature = (filename, *, adata_files_update=None, mode="r+", backend=None),
    text_signature = "(filename, *, adata_files_update=None, mode='r+', backend=None)",
)]
pub fn read_dataset(
    #[allow(clippy::needless_pass_by_value)] filename: PathBuf,
    adata_files_update: Option<LocationUpdate>,
    mode: &str,
    backend: Option<&str>,
) -> Result<AnnDataSet> {
    let adata_files_update = match adata_files_update {
        Some(LocationUpdate::Map(map)) => Some(Ok(map)),
        Some(LocationUpdate::Dir(dir)) => Some(Err(dir)),
        None => None,
    };
    with_backend!(get_backend(&filename, backend), B => {
        let file = open_store::<B>(&filename, mode)?;
        Ok(anndata::AnnDataSet::<B>::open(file, adata_files_update)?.into())
    })
}

#[derive(FromPyObject)]
pub enum LocationUpdate {
    Map(HashMap<String, PathBuf>),
    Dir(PathBuf),
}

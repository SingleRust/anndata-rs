use anndata::backend::{
    Compression, get_default_write_config, keeps_old, set_default_write_config, set_keep_old,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// How to compress new data.
///
/// - `auto()`: the default, `zstd` with a fast level that suits the format
/// - `lz4()`: faster to write with few cores, larger files
/// - `zstd(9)`: slightly smaller files, much slower to write
/// - `gzip()`: `.h5ad` files that need no plugin in other programs
/// - `None` instead of one of these: no compression
#[pyclass(from_py_object, name = "Compression")]
#[derive(Clone, PartialEq, Eq)]
pub struct PyCompression {
    inner: Compression,
}

#[pymethods]
impl PyCompression {
    /// The default: Zstandard with a fast level that suits the format
    #[staticmethod]
    const fn auto() -> Self {
        Self {
            inner: Compression::Auto,
        }
    }

    /// LZ4 with a level from 1 to 9. The level changes little.
    #[staticmethod]
    #[pyo3(signature = (level = 5))]
    fn lz4(level: u8) -> PyResult<Self> {
        if !(1..=9).contains(&level) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "LZ4 compression level must be between 1 and 9",
            ));
        }
        Ok(Self {
            inner: Compression::Lz4(level),
        })
    }

    /// Create a Gzip compression with the specified level (1-9)
    #[staticmethod]
    #[pyo3(signature = (level = 4))]
    fn gzip(level: u8) -> PyResult<Self> {
        if !(1..=9).contains(&level) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Gzip compression level must be between 1 and 9",
            ));
        }
        Ok(PyCompression {
            inner: Compression::Gzip(level),
        })
    }

    /// Create a Zstandard compression with the specified level (1-22)
    ///
    /// `.h5ad` files and integers in zarr have nine levels: 1, 3, 5, ... 15 and 22. The closest
    /// one is used.
    #[staticmethod]
    #[pyo3(signature = (level = 2))]
    fn zstd(level: u8) -> PyResult<Self> {
        if !(1..=22).contains(&level) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Zstd compression level must be between 1 and 22",
            ));
        }
        Ok(PyCompression {
            inner: Compression::Zst(level),
        })
    }

    fn __eq__(&self, other: &PyCompression) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            Compression::Auto => "Compression.auto()".to_owned(),
            Compression::Lz4(level) => format!("Compression.lz4({level})"),
            Compression::Gzip(level) => format!("Compression.gzip({level})"),
            Compression::Zst(level) => format!("Compression.zstd({level})"),
        }
    }
}

/// Set the default write configuration for all subsequent write operations.
///
/// This configuration is stored in thread-local storage and applies to all
/// dataset write operations that don't explicitly specify a configuration.
///
/// Parameters
/// ----------
/// config : dict, optional
///     Dictionary with optional keys:
///     - "compression": Compression or None, which doesn't compress. Elements that are already in
///       a file keep theirs until they are replaced.
///     - "block_size": list of int or None
///     - "keep_old": bool, default True. Whether old data stays until the new data is complete.
///       False is faster for large arrays in .h5ad files: they are deleted first, and written once
///       instead of twice. If the write fails or the program is killed, this array is gone, but
///       nothing else. Only for X, layers, obsm, obsp, varm and varp. No effect with zarr, which
///       writes once anyway.
///
/// Examples
/// --------
/// >>> import anndata_rs
/// >>> # Set Gzip compression with custom block size
/// >>> anndata_rs.set_write_options({
/// ...     "compression": anndata_rs.Compression.gzip(9),
/// ...     "block_size": [1024, 1024],
/// ... })
/// >>> # Write faster with few cores, for larger files
/// >>> anndata_rs.set_write_options({"compression": anndata_rs.Compression.lz4()})
/// >>> # Set only compression
/// >>> anndata_rs.set_write_options({
/// ...     "compression": anndata_rs.Compression.zstd(10)
/// ... })
/// >>> # Replace large arrays in .h5ad files faster
/// >>> anndata_rs.set_write_options({"keep_old": False})
#[pyfunction]
#[pyo3(name = "set_write_options", signature = (config))]
pub fn py_set_default_write_config(config: &Bound<'_, PyDict>) -> PyResult<()> {
    let mut new_config = get_default_write_config();

    if let Some(value) = config.get_item("compression")? {
        new_config.compression = value.extract::<Option<PyCompression>>()?.map(|c| c.inner);
    }

    if let Some(value) = config.get_item("block_size")? {
        new_config.block_size = value.extract::<Option<Vec<usize>>>()?.map(Into::into);
    }

    if let Some(value) = config.get_item("keep_old")? {
        set_keep_old(value.extract()?);
    }

    set_default_write_config(new_config);
    Ok(())
}

/// Get the current default write configuration.
///
/// Returns the thread-local default configuration used for dataset writes.
///
/// Returns
/// -------
/// dict
///     Dictionary with keys "compression", "block_size" and "keep_old".
///
/// Examples
/// --------
/// >>> import anndata_rs
/// >>> config = anndata_rs.get_write_options()
/// >>> print(config["compression"])
/// Compression.auto()
/// >>> print(config["block_size"])
/// None
#[pyfunction]
#[pyo3(name = "get_write_options")]
pub fn py_get_default_write_config(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let config = get_default_write_config();

    let compression: Option<PyCompression> = config.compression.map(|c| PyCompression { inner: c });
    let block_size: Option<Vec<usize>> = config.block_size.map(|s| s.as_ref().to_vec());

    let dict = PyDict::new(py);
    dict.set_item("compression", compression)?;
    dict.set_item("block_size", block_size)?;
    dict.set_item("keep_old", keeps_old())?;

    Ok(dict)
}

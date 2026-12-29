mod logger;

use pyo3::pymodule;

#[pymodule]
mod anndata_rs {
    use pyo3::types::PyModule;
    use pyo3::{Bound, PyResult};

    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        crate::logger::init(module.py())
    }

    #[pymodule_export]
    use pyanndata::{AnnData, AnnDataSet, PyCompression};

    #[pymodule_export]
    use pyanndata::{
        concat, py_get_default_write_config, py_set_default_write_config, read, read_dataset,
        read_mtx,
    };

    /*
    #[pymodule_export]
    use pyanndata::StackedAnnData;

    #[pymodule_export]
    use pyanndata::element::{PyElemCollection,PyAxisArrays,PyElem,PyMatrixElem,PyDataFrameElem,PyStackedMatrixElem,PyStackedAxisArrays,PyStackedDataFrame};

    #[pymodule_export]
    use pyanndata::read_csv;
    */
}

use std::sync::Mutex;

use arrow_pyarrow::PyArrowType;
use kernel::arrow::record_batch::RecordBatch;
use kernel::engine::arrow_data::EngineDataArrowExt;
use kernel::{EngineData, ResultIterator};
use pyo3::prelude::*;

use crate::engine::{Engine, error};

/// A reusable scan of a fixed table version.
#[pyclass(frozen, module = "delta_kernel")]
pub(crate) struct Scan {
    pub(crate) inner: kernel::scan::Scan,
    pub(crate) engine: Engine,
}

#[pymethods]
impl Scan {
    /// Start a fresh iterator over logical PyArrow record batches.
    fn execute(&self, py: Python<'_>) -> PyResult<Batches> {
        let rows = py
            .detach(|| self.inner.execute(self.engine.clone()))
            .map_err(error)?;
        Ok(Batches {
            rows: Mutex::new(Box::new(rows)),
        })
    }
}

#[pyclass(module = "delta_kernel")]
struct Batches {
    rows: Mutex<Box<dyn ResultIterator<Box<dyn EngineData>>>>,
}

#[pymethods]
impl Batches {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyArrowType<RecordBatch>>> {
        py.detach(|| {
            self.rows
                .get_mut()
                .map_err(error)?
                .next()
                .map(|data| {
                    data.map_err(error)?
                        .try_into_record_batch()
                        .map(PyArrowType)
                        .map_err(error)
                })
                .transpose()
        })
    }
}

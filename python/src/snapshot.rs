use std::path::PathBuf;

use arrow_pyarrow::PyArrowType;
use kernel::SnapshotRef;
use kernel::arrow::datatypes::Schema;
use kernel::engine::arrow_conversion::TryIntoArrow;
use pyo3::prelude::*;

use crate::engine::{Engine, error, local_engine};
use crate::scan::Scan;
use crate::transaction::Transaction;

/// An immutable version of a local Delta table. Omit version for the latest commit.
#[pyclass(frozen, module = "delta_kernel")]
pub(crate) struct Snapshot {
    inner: SnapshotRef,
    engine: Engine,
}

#[pymethods]
impl Snapshot {
    #[new]
    #[pyo3(signature = (path, version=None))]
    fn new(py: Python<'_>, path: PathBuf, version: Option<u64>) -> PyResult<Self> {
        py.detach(move || {
            let (url, engine) = local_engine(path)?;
            let mut builder = kernel::Snapshot::builder_for(url);
            if let Some(version) = version {
                builder = builder.at_version(version);
            }
            let inner = builder.build(engine.as_ref()).map_err(error)?;
            Ok(Self { inner, engine })
        })
    }

    /// Plan a scan, optionally selecting top-level columns in the requested order.
    #[pyo3(signature = (columns=None))]
    fn scan(&self, columns: Option<Vec<String>>) -> PyResult<Scan> {
        let mut builder = self.inner.clone().scan_builder();
        if let Some(names) = columns {
            let schema = self.inner.schema().project(&names).map_err(error)?;
            builder = builder.with_schema(schema);
        }
        let inner = builder.build().map_err(error)?;
        Ok(Scan {
            inner,
            engine: self.engine.clone(),
        })
    }

    /// Start an append transaction on an unpartitioned table.
    fn transaction(&self, py: Python<'_>) -> PyResult<Transaction> {
        py.detach(|| Transaction::new(self.inner.clone(), self.engine.clone()))
    }

    /// Logical table schema as a PyArrow schema.
    #[getter]
    fn schema(&self) -> PyResult<PyArrowType<Schema>> {
        self.inner
            .schema()
            .as_ref()
            .try_into_arrow()
            .map(PyArrowType)
            .map_err(error)
    }

    /// The version read by this snapshot.
    #[getter]
    fn version(&self) -> u64 {
        self.inner.version()
    }

    /// The absolute file URL of the table directory.
    #[getter]
    fn table_root(&self) -> &str {
        self.inner.table_root().as_str()
    }

    /// Logical partition column names in table order.
    #[getter]
    fn partition_columns(&self) -> Vec<String> {
        self.inner
            .table_configuration()
            .logical_partition_columns()
            .to_vec()
    }
}

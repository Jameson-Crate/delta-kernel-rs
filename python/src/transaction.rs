use std::sync::Mutex;

use arrow_pyarrow::PyArrowType;
use kernel::SnapshotRef;
use kernel::arrow::record_batch::RecordBatch;
use kernel::committer::FileSystemCommitter;
use kernel::transaction::{CommitResult, UpdateTableOperation};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tokio::runtime::Builder;

use crate::engine::{Engine, KernelError, error};
use crate::write::Writer;

pyo3::create_exception!(delta_kernel, CommitConflictError, KernelError);
pyo3::create_exception!(delta_kernel, RetryableCommitError, KernelError);

/// A single commit attempt. Create one with Snapshot.transaction().
#[pyclass(module = "delta_kernel")]
pub(crate) struct Transaction {
    inner: Mutex<Option<kernel::transaction::Transaction>>,
    writer: Writer,
    engine: Engine,
}

fn closed() -> PyErr {
    PyRuntimeError::new_err("Transaction already consumed")
}

impl Transaction {
    pub(crate) fn new(snapshot: SnapshotRef, engine: Engine) -> PyResult<Self> {
        if !snapshot
            .table_configuration()
            .logical_partition_columns()
            .is_empty()
        {
            return Err(PyValueError::new_err(
                "Partitioned appends are not supported",
            ));
        }
        let txn = snapshot
            .update_table(
                UpdateTableOperation::Custom("INSERT".into()),
                concat!("delta-kernel-python/", env!("CARGO_PKG_VERSION")),
                true,
            )
            .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))
            .map_err(error)?;
        let writer = Writer::new(&txn)?;
        Ok(Self {
            inner: Mutex::new(Some(txn)),
            writer,
            engine,
        })
    }
}

#[pymethods]
impl Transaction {
    /// Write a batch to a new file. Rows become visible only after commit.
    fn append(&mut self, py: Python<'_>, batch: PyArrowType<RecordBatch>) -> PyResult<()> {
        py.detach(|| {
            let txn = self
                .inner
                .get_mut()
                .map_err(error)?
                .as_mut()
                .ok_or_else(closed)?;
            let data = self.writer.prepare(batch)?;
            let runtime = Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(error)?;
            let files = runtime
                .block_on(self.engine.write_parquet(&data, &self.writer.context))
                .map_err(error)?;
            txn.add_files(files);
            Ok(())
        })
    }

    /// Consume this transaction and return the committed version. Never retries.
    fn commit(&mut self, py: Python<'_>) -> PyResult<u64> {
        let txn = self
            .inner
            .get_mut()
            .map_err(error)?
            .take()
            .ok_or_else(closed)?;
        py.detach(|| match txn.commit(self.engine.as_ref()).map_err(error)? {
            CommitResult::Committed(done) => Ok(done.commit_version()),
            CommitResult::Conflicted(conflict) => Err(CommitConflictError::new_err(format!(
                "Conflict at version {}",
                conflict.conflict_version()
            ))),
            CommitResult::Retryable(retry) => {
                Err(RetryableCommitError::new_err(retry.error.to_string()))
            }
        })
    }
}

use pyo3::prelude::*;

mod engine;
mod scan;
mod snapshot;
mod transaction;
mod write;

#[pymodule]
fn delta_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<snapshot::Snapshot>()?;
    m.add_class::<scan::Scan>()?;
    m.add_class::<transaction::Transaction>()?;
    m.add(
        "CommitConflictError",
        m.py().get_type::<transaction::CommitConflictError>(),
    )?;
    m.add(
        "RetryableCommitError",
        m.py().get_type::<transaction::RetryableCommitError>(),
    )?;
    m.add("KernelError", m.py().get_type::<engine::KernelError>())
}

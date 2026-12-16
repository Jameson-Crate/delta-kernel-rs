use pyo3::prelude::*;

mod engine;
mod scan;
mod snapshot;
mod write;

#[pymodule]
fn delta_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<snapshot::Snapshot>()?;
    m.add_class::<scan::Scan>()?;
    m.add("KernelError", m.py().get_type::<engine::KernelError>())
}

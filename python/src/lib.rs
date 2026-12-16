use pyo3::prelude::*;

mod engine;
mod snapshot;

#[pymodule]
fn delta_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<snapshot::Snapshot>()?;
    m.add("KernelError", m.py().get_type::<engine::KernelError>())
}

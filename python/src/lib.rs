use pyo3::prelude::*;

mod engine;

#[pymodule]
fn delta_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("KernelError", m.py().get_type::<engine::KernelError>())
}

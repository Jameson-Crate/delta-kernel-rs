use std::path::PathBuf;
use std::sync::Arc;

use delta_kernel_default_engine::DefaultEngine;
use delta_kernel_default_engine::executor::tokio::TokioBackgroundExecutor;
use delta_kernel_default_engine::storage::store_from_url;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use url::Url;

pyo3::create_exception!(delta_kernel, KernelError, PyException);

pub(crate) type Engine = Arc<DefaultEngine<TokioBackgroundExecutor>>;

pub(crate) fn error(err: impl std::fmt::Display) -> PyErr {
    KernelError::new_err(err.to_string())
}

pub(crate) fn local_engine(path: PathBuf) -> PyResult<(Url, Engine)> {
    let path = path
        .to_str()
        .ok_or_else(|| PyValueError::new_err("Expected a UTF-8 path"))?;
    let url = kernel::try_parse_uri(path).map_err(error)?;
    if url.scheme() != "file" || url.host().is_some() {
        return Err(PyValueError::new_err("Expected a local path or file URL"));
    }
    let store = store_from_url(&url).map_err(error)?;
    Ok((url, Arc::new(DefaultEngine::builder(store).build())))
}

use arrow_pyarrow::PyArrowType;
use kernel::arrow::datatypes::Schema;
use kernel::arrow::record_batch::RecordBatch;
use kernel::engine::arrow_conversion::TryIntoArrow;
use kernel::engine::arrow_data::ArrowEngineData;
use kernel::transaction::{BoundWriteContext, Transaction};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::engine::error;

pub(crate) struct Writer {
    pub(crate) context: BoundWriteContext,
    schema: Schema,
}

impl Writer {
    pub(crate) fn new(txn: &Transaction) -> PyResult<Self> {
        let state = txn.write_state().map_err(error)?;
        let context = state.write_context_builder().build().map_err(error)?;
        let schema = context
            .logical_data_schema()
            .as_ref()
            .try_into_arrow()
            .map_err(error)?;
        Ok(Self { context, schema })
    }

    pub(crate) fn prepare(
        &self,
        PyArrowType(batch): PyArrowType<RecordBatch>,
    ) -> PyResult<ArrowEngineData> {
        if batch.schema().fields() != self.schema.fields() {
            return Err(PyValueError::new_err(format!(
                "Expected fields {}, got {}",
                self.schema,
                batch.schema()
            )));
        }
        Ok(ArrowEngineData::new(batch))
    }
}

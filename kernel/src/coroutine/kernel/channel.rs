//! Kernel-side construction of coroutines and typed connector operations.
//!
//! Kernel operations are async functions that receive a [`Channel`]. [`ChannelExt`] methods post
//! the corresponding [`Request`] and suspend until the connector completes its reply. The
//! [`workflow!`] and [`coroutine!`] macros, and their `static_` forms, wrap such a function in a
//! connector-driven [`Workflow`](super::Workflow) or [`Coroutine`](super::Coroutine) that owns
//! its channel.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use delta_kernel_derive::internal_api;
use url::Url;

#[cfg(feature = "declarative-plans")]
use super::PlanRequest;
use super::request::{
    CopyAtomic, CreateEngineData, CreateExpressionEvaluator, CreatePredicateEvaluator,
    EvaluateExpression, EvaluatePredicate, ExpressionEvaluatorHandle, ForwardListing,
    ListingBounds, PredicateEvaluatorHandle, ReadJsonFiles, ReadParquetFiles, WriteBytes,
    WriteJsonFile, WriteParquetFile, WriteParquetFiles, WriteParquetFilesResult,
};
use super::{Request, StaticCoroutine};
use crate::committer::{Commit, CommitResponse, PublishMetadata};
use crate::coroutine::generator::{
    self, BoundGenerator, FilterMap, Flatten, Generator, GeneratorExt as _, Map,
};
use crate::coroutine::{
    ChannelExchange, Cursor, KernelFuture, Page, PageGenerator, PageRequest, PagedOperation,
};
use crate::engine_data::FilteredEngineData;
use crate::expressions::{ExpressionRef, PredicateRef};
#[cfg(feature = "declarative-plans")]
use crate::plans::{Operation, Plan};
use crate::schema::{DataType, SchemaRef};
#[cfg(feature = "declarative-plans")]
use crate::utils::require;
use crate::{
    EngineData, EngineResult, FileIndex, FileMeta, FileSize, KernelError, ParquetFooter,
    ParquetMultiFileWrite, Result, Scalar,
};

/// Kernel's [`crate::coroutine::Channel`] specialized to [`Request`].
///
/// Workflow and coroutine bodies take this as an async-function argument. Child generators borrow
/// it for the lifetime of their [`GeneratorBody`].
#[internal_api]
pub(crate) type Channel = crate::coroutine::Channel<Request>;

type FlattenedPages<Op, T = Box<dyn EngineData>> = FilterMap<
    Flatten<PageGenerator<Op>, std::vec::IntoIter<EngineResult<T>>>,
    Map<fn(EngineResult<T>) -> Result<T>>,
>;

fn page_items<Op, T>(cursor: Cursor<Op>) -> FlattenedPages<Op, T>
where
    Op: PagedOperation<Page = Vec<EngineResult<T>>>,
{
    PageGenerator::Next(cursor)
        .flatten()
        .map(|item| item.map_err(Into::into))
}

/// Typed Kernel operations posted through a request channel.
///
/// Paged reads initialize the connector operation before returning an unbound generator, so
/// initialization errors surface at the call and callers can compose the stream before
/// [`Self::bind`].
#[internal_api]
#[allow(async_fn_in_trait)]
pub(crate) trait ChannelExt: ChannelExchange<Request> {
    /// Lists every object beneath directory `prefix` via [`Request::ListForward`].
    async fn list_directory(
        &self,
        prefix: Url,
    ) -> Result<impl BoundGenerator<Item = Result<FileMeta>, Output = ()> + Unpin + '_> {
        let Some(dir) = prefix.path().strip_suffix('/') else {
            return Err(KernelError::generic(format!(
                "directory listing prefix must end in '/': {prefix}"
            ))
            .into());
        };
        // `0` is the byte after `/`, so `<dir>0` sorts after every path beneath `<dir>/`.
        let mut high = prefix.clone();
        high.set_path(&format!("{dir}0"));
        let bounds = ListingBounds { low: prefix, high };
        let cursor = self.prepare_paged(ForwardListing::new(bounds)).await?;
        Ok(self.bind(page_items(cursor)))
    }

    /// Read one small file, or one half-open byte range, completely into memory via
    /// [`Request::ReadSmallFile`].
    fn read_small_file(
        &self,
        url: Url,
        range: Option<Range<FileIndex>>,
    ) -> impl KernelFuture<Option<Bytes>> {
        self.exchange_result((url, range), Request::ReadSmallFile)
    }

    /// Reads one Parquet file footer via [`Request::ReadParquetFooter`].
    fn read_parquet_footer(&self, file: &FileMeta) -> impl KernelFuture<ParquetFooter> {
        self.exchange_result(file.clone(), Request::ReadParquetFooter)
    }

    /// Fetches metadata for one object via [`Request::Head`].
    fn head(&self, url: &Url) -> impl KernelFuture<FileMeta> {
        self.exchange_result(url.clone(), Request::Head)
    }

    /// Reports whether the connector provides a declarative plan executor.
    #[cfg(feature = "declarative-plans")]
    fn has_plan_executor(&self) -> impl KernelFuture<bool> {
        self.exchange_result((), |(), reply| {
            Request::ExecutePlan(PlanRequest::Available(reply))
        })
    }

    /// Verifies that the connector provides a declarative plan executor.
    #[cfg(feature = "declarative-plans")]
    async fn require_plan_executor(&self) -> Result<()> {
        require!(
            self.has_plan_executor().await?,
            KernelError::unsupported("this engine does not provide a PlanExecutor").into()
        );
        Ok(())
    }

    /// Executes `plan`, streaming its output batches.
    #[cfg(feature = "declarative-plans")]
    async fn execute_query_plan(
        &self,
        plan: Plan,
    ) -> Result<impl BoundGenerator<Item = Result<Box<dyn EngineData>>, Output = ()> + Unpin + '_>
    {
        let query = self.prepare_query_plan(plan).await?;
        Ok(self.bind(query))
    }

    /// Prepares a declarative query as an unbound stream of result batches.
    #[cfg(feature = "declarative-plans")]
    async fn prepare_query_plan(&self, plan: Plan) -> Result<FlattenedPages<Operation>> {
        let cursor = self.prepare_paged(Operation::QueryPlan(plan)).await?;
        Ok(page_items(cursor))
    }

    /// Reads one Parquet footer through the declarative plan executor.
    #[cfg(feature = "declarative-plans")]
    fn read_plan_parquet_footer(&self, file: FileMeta) -> impl KernelFuture<ParquetFooter> {
        self.exchange_result(file, |file, reply| {
            Request::ExecutePlan(PlanRequest::ParquetFooter(file, reply))
        })
    }

    /// Reads JSON files via [`Request::ReadJson`] as a stream of result batches.
    async fn read_json_files<'a>(
        &'a self,
        files: impl Into<Vec<FileMeta>> + 'a,
        physical_schema: SchemaRef,
        predicate: Option<PredicateRef>,
    ) -> Result<impl BoundGenerator<Item = Result<Box<dyn EngineData>>, Output = ()> + Unpin + 'a>
    {
        let prepare_json_files = self.prepare_json_files(files, physical_schema, predicate);
        Ok(self.bind(prepare_json_files.await?))
    }

    /// Prepares a JSON read as an unbound stream of result batches.
    async fn prepare_json_files(
        &self,
        files: impl Into<Vec<FileMeta>>,
        physical_schema: SchemaRef,
        predicate: Option<PredicateRef>,
    ) -> Result<FlattenedPages<ReadJsonFiles>> {
        let operation = ReadJsonFiles::new(files, physical_schema, predicate);
        let cursor = self.prepare_paged(operation).await?;
        Ok(page_items(cursor))
    }

    /// Prepares a Parquet read as an unbound stream of result batches.
    async fn prepare_parquet_files(
        &self,
        files: impl Into<Vec<FileMeta>>,
        physical_schema: SchemaRef,
        predicate: Option<PredicateRef>,
    ) -> Result<FlattenedPages<ReadParquetFiles>> {
        let operation = ReadParquetFiles::new(files, physical_schema, predicate);
        let cursor = self.prepare_paged(operation).await?;
        Ok(page_items(cursor))
    }

    /// Materializes owned scalar rows as one engine-data batch via [`Request::CreateEngineData`].
    fn create_many(
        &self,
        schema: SchemaRef,
        rows: Vec<Vec<Scalar>>,
    ) -> impl KernelFuture<Box<dyn EngineData>> {
        let operation = CreateEngineData::new(schema, rows);
        self.exchange_result(operation, Request::CreateEngineData)
    }

    /// Prepares `expression` for repeated evaluation.
    fn create_expression_evaluator(
        &self,
        input_schema: SchemaRef,
        expression: ExpressionRef,
        output_type: DataType,
    ) -> impl KernelFuture<ExpressionEvaluatorHandle> {
        let evaluator = CreateExpressionEvaluator::new(input_schema, expression, output_type);
        self.exchange_result(evaluator, Request::CreateExpressionEvaluator)
    }

    /// Prepares `predicate` for repeated evaluation.
    fn create_predicate_evaluator(
        &self,
        input_schema: SchemaRef,
        predicate: PredicateRef,
    ) -> impl KernelFuture<PredicateEvaluatorHandle> {
        let evaluator = CreatePredicateEvaluator::new(input_schema, predicate);
        self.exchange_result(evaluator, Request::CreatePredicateEvaluator)
    }

    /// Evaluates a prepared expression against `input`.
    fn evaluate_expression(
        &self,
        evaluator: &ExpressionEvaluatorHandle,
        input: Box<dyn EngineData>,
    ) -> impl KernelFuture<Box<dyn EngineData>> {
        let evaluation = EvaluateExpression::new(Arc::clone(evaluator), input);
        self.exchange_result(evaluation, Request::EvaluateExpression)
    }

    /// Evaluates a prepared predicate against `input`.
    fn evaluate_predicate(
        &self,
        evaluator: &PredicateEvaluatorHandle,
        input: Box<dyn EngineData>,
    ) -> impl KernelFuture<Box<dyn EngineData>> {
        let evaluation = EvaluatePredicate::new(Arc::clone(evaluator), input);
        self.exchange_result(evaluation, Request::EvaluatePredicate)
    }

    /// Writes generated row batches to one newline-delimited JSON file.
    fn write_json_file(
        &self,
        url: &Url,
        input: StaticCoroutine<Result<FilteredEngineData>>,
        overwrite: bool,
    ) -> impl KernelFuture<FileSize> {
        let operation = WriteJsonFile::new(url.clone(), input, overwrite);
        self.exchange_result(Box::new(operation), Request::WriteJson)
    }

    /// Writes generated row batches to one Parquet file.
    fn write_parquet_file(
        &self,
        url: Url,
        input: StaticCoroutine<Result<Box<dyn EngineData>>>,
    ) -> impl KernelFuture<FileSize> {
        let operation = WriteParquetFile::new(url, input);
        self.exchange_result(Box::new(operation), Request::WriteParquet)
    }

    /// Writes generated row batches to connector-selected Parquet files.
    fn write_parquet_files(
        &self,
        write: ParquetMultiFileWrite,
        input: StaticCoroutine<Result<Box<dyn EngineData>>>,
    ) -> impl KernelFuture<WriteParquetFilesResult> {
        let operation = WriteParquetFiles::new(write, input);
        self.exchange_result(Box::new(operation), Request::WriteParquetFiles)
    }

    /// Writes `data` as one complete object via [`Request::WriteBytes`].
    fn write_bytes(&self, url: &Url, data: Bytes, overwrite: bool) -> impl KernelFuture<()> {
        let operation = WriteBytes::new(url.clone(), data, overwrite);
        self.exchange_result(operation, Request::WriteBytes)
    }

    /// Atomically copies `source` to a new `destination`.
    #[cfg_attr(not(feature = "internal-api"), expect(dead_code))]
    fn copy_atomic(&self, source: &Url, destination: &Url) -> impl KernelFuture<()> {
        let operation = CopyAtomic::new(source.clone(), destination.clone());
        self.exchange_result(operation, Request::CopyAtomic)
    }

    /// Delegates a prepared transaction to the connector's committer.
    fn commit(&self, commit: Commit) -> impl KernelFuture<CommitResponse> {
        self.exchange_result(Box::new(commit), Request::Commit)
    }

    /// Verifies that the connector selected a catalog committer.
    fn require_catalog_committer(&self) -> impl KernelFuture<()> {
        self.exchange_result((), |(), reply| Request::RequireCatalogCommitter(reply))
    }

    /// Publishes catalog commits through the connector's committer.
    fn publish(&self, metadata: PublishMetadata) -> impl KernelFuture<()> {
        self.exchange_result(metadata, Request::Publish)
    }

    /// Initialize `operation` via [`PageRequest::Prepare`] without fetching its first page.
    fn prepare_paged<Op>(&self, operation: Op) -> impl KernelFuture<Cursor<Op>>
    where
        Op: PagedOperation,
        PageRequest<Op>: Into<Request>,
    {
        self.exchange_result(operation, PageRequest::Prepare)
    }

    /// Fetch the next page for `cursor` via [`PageRequest::Next`].
    fn next_page<Op>(&self, cursor: Cursor<Op>) -> impl KernelFuture<Page<Op>>
    where
        Op: PagedOperation,
        PageRequest<Op>: Into<Request>,
    {
        self.exchange_result(cursor, PageRequest::Next)
    }

    /// Bind `generator` so its connector requests post through this channel.
    fn bind<'a, G>(
        &'a self,
        generator: G,
    ) -> impl BoundGenerator<Item = G::Item, Output = G::Output> + Unpin + 'a
    where
        G: Generator<Request> + 'a,
        G::Item: 'a;
}

impl ChannelExt for Channel {
    fn bind<'a, G>(
        &'a self,
        generator: G,
    ) -> impl BoundGenerator<Item = G::Item, Output = G::Output> + Unpin + 'a
    where
        G: Generator<Request> + 'a,
        G::Item: 'a,
    {
        generator.bind(self)
    }
}

/// Active streaming Kernel operation using an existing request channel.
///
/// Connector requests surface through the driver that owns the channel. The `'a` lifetime covers
/// that channel and any state captured by the operation.
#[internal_api]
#[cfg_attr(not(feature = "internal-api"), expect(dead_code))]
pub(crate) type GeneratorBody<'a, Y, O = ()> = generator::GeneratorBody<'a, Y, O>;

/// Creates a [`Coroutine`](super::Coroutine) that may borrow captured state.
#[internal_api]
macro_rules! coroutine {
    ($($body:tt)+) => {
        $crate::coroutine::coroutine!($crate::coroutine::kernel::Request, $($body)+)
    };
}

/// Creates an unpolled [`StaticCoroutine`](super::StaticCoroutine) from a static generator body.
#[internal_api]
macro_rules! static_coroutine {
    ($($body:tt)+) => {
        $crate::coroutine::static_coroutine!($crate::coroutine::kernel::Request,$($body)+)
    };
}

/// Creates a [`Workflow`](super::Workflow) that may borrow captured state.
#[internal_api]
macro_rules! workflow {
    ($($body:tt)+) => {
        $crate::coroutine::workflow!($crate::coroutine::kernel::Request, $($body)+)
    };
}

/// Creates an unpolled [`StaticWorkflow`](super::StaticWorkflow) from a static workflow body.
#[internal_api]
macro_rules! static_workflow {
    ($($body:tt)+) => {
        $crate::coroutine::static_workflow!($crate::coroutine::kernel::Request, $($body)+)
    };
}

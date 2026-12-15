//! Engine failures with typed conditions and diagnostic causes.

use std::backtrace::{Backtrace, BacktraceStatus};
use std::error::Error as StdError;
use std::fmt;

use self::EngineErrorCondition as Condition;
use super::{BoxedError, KernelError};
use crate::schema::DataType;

/// A failure reported by an engine, retaining its original diagnostic cause.
///
/// Match on [`Self::condition`] to classify the failure. Diagnostic messages and values are not
/// stable classification keys and are not redacted. Connectors are responsible for redacting
/// telemetry.
///
/// [`fmt::Display`] renders only the condition's message. The original cause is available through
/// [`StdError::source`] for downcasting, and [`fmt::Debug`] includes the message and every field.
///
/// ```
/// use delta_kernel::{EngineError, EngineErrorCondition, EngineResult, Error, Result};
///
/// fn propagate(result: EngineResult<()>) -> Result<()> {
///     result?;
///     Ok(())
/// }
///
/// let engine_error = EngineError::new(
///     EngineErrorCondition::FileNotFound { path: "missing.parquet".into() },
///     None,
/// );
/// let error = propagate(Err(engine_error)).unwrap_err();
/// let Error::Engine(error) = error else { panic!("expected an engine error") };
/// assert!(matches!(error.condition(), EngineErrorCondition::FileNotFound { path }
///     if path == "missing.parquet"));
/// # Ok::<(), delta_kernel::Error>(())
/// ```
pub struct EngineError {
    condition: EngineErrorCondition,
    pub(super) input_error: bool,
    source: Option<BoxedError>,
    backtrace: Option<Box<Backtrace>>,
}

/// Classifies an engine failure and carries the diagnostic values for its message.
///
/// Match on variants rather than formatted messages. Paths, values, and messages describe the
/// particular failure and are not stable classification keys.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum EngineErrorCondition {
    /// A requested file does not exist.
    FileNotFound {
        /// The path of the missing file.
        path: String,
    },
    /// A file could not be created because it already exists.
    FileAlreadyExists {
        /// The path of the existing file.
        path: String,
    },
    /// A file could not be decoded because its contents are corrupt.
    CorruptFile {
        /// The path of the corrupt file.
        path: String,
    },
    /// The operation was cancelled.
    Cancelled,
    /// A value could not be parsed as the requested type.
    ParseError {
        /// The value that could not be parsed.
        value: String,
        /// The requested type.
        data_type: DataType,
    },
    /// An I/O failure. The caller decides whether the operation can be retried.
    Io {
        /// The underlying I/O diagnostic.
        message: String,
    },
    /// An engine failure without a more specific condition.
    External {
        /// A description of the failure.
        message: String,
    },
}

impl EngineError {
    /// Constructs an engine failure and captures its backtrace.
    ///
    /// `source` retains the original error for diagnostics and downcasting. Passing `None` leaves
    /// the source chain empty without changing the condition or message.
    pub fn new(condition: EngineErrorCondition, source: Option<BoxedError>) -> Self {
        let backtrace = Backtrace::capture();
        let backtrace =
            (backtrace.status() == BacktraceStatus::Captured).then(|| Box::new(backtrace));
        Self {
            condition,
            input_error: false,
            source,
            backtrace,
        }
    }

    /// Retains an unclassified engine failure as a downcastable source.
    pub fn external(source: impl StdError + Send + Sync + 'static) -> Self {
        Self::new(
            EngineErrorCondition::External {
                message: source.to_string(),
            },
            Some(Box::new(source)),
        )
    }

    /// Adapts a failure reported by an imperative engine handler.
    ///
    /// Only use this at the handler boundary. A failure from a Kernel callback or input iterator
    /// must pass through unchanged, even if it has the same type as a handler failure.
    pub fn from_legacy(error: KernelError) -> Self {
        let condition = match error.without_backtrace() {
            KernelError::FileNotFound(path) => Condition::FileNotFound { path: path.clone() },
            KernelError::FileAlreadyExists(path) => {
                Condition::FileAlreadyExists { path: path.clone() }
            }
            KernelError::Cancelled => Condition::Cancelled,
            KernelError::ParseError(value, data_type) => Condition::ParseError {
                value: value.clone(),
                data_type: data_type.clone(),
            },
            KernelError::IOError(e) => Condition::Io {
                message: e.to_string(),
            },
            #[cfg(feature = "default-engine-base")]
            KernelError::ObjectStore(crate::object_store::Error::NotFound { path, .. }) => {
                Condition::FileNotFound { path: path.clone() }
            }
            #[cfg(feature = "default-engine-base")]
            KernelError::ObjectStore(crate::object_store::Error::AlreadyExists {
                path, ..
            }) => Condition::FileAlreadyExists { path: path.clone() },
            #[cfg(feature = "default-engine-base")]
            KernelError::Parquet(crate::parquet::errors::ParquetError::External(source))
                if let Some(crate::object_store::Error::NotFound { path, .. }) =
                    source.downcast_ref::<crate::object_store::Error>() =>
            {
                Condition::FileNotFound { path: path.clone() }
            }
            other => Condition::External {
                message: other.to_string(),
            },
        };
        let mut cause = error;
        let mut trace = None;
        while let KernelError::Backtraced { source, backtrace } = cause {
            trace = Some(backtrace);
            cause = *source;
        }
        let source: BoxedError = match cause {
            KernelError::GenericError { source } => source,
            KernelError::IOError(e) => Box::new(e),
            KernelError::MalformedJson(e) => Box::new(e),
            #[cfg(feature = "default-engine-base")]
            KernelError::Arrow(e) => Box::new(e),
            #[cfg(feature = "default-engine-base")]
            KernelError::Parquet(e) => Box::new(e),
            #[cfg(feature = "default-engine-base")]
            KernelError::ObjectStore(e) => Box::new(e),
            #[cfg(feature = "default-engine-base")]
            KernelError::Reqwest(e) => Box::new(e),
            other => Box::new(other),
        };
        match trace {
            Some(backtrace) => Self {
                condition,
                input_error: false,
                source: Some(source),
                backtrace: Some(backtrace),
            },
            None => Self::new(condition, Some(source)),
        }
    }

    /// Returns the failure's typed condition and diagnostic values.
    pub fn condition(&self) -> &EngineErrorCondition {
        &self.condition
    }

    /// Returns whether this failure came from work consumed by a writer or committer.
    ///
    /// A collision or I/O failure in the input says nothing about the destination write.
    pub fn is_input_error(&self) -> bool {
        self.input_error
    }

    /// Returns the backtrace captured when this error was constructed, if capture succeeded.
    ///
    /// Capture follows [`Backtrace::capture`]. Set `RUST_LIB_BACKTRACE` (or `RUST_BACKTRACE` when
    /// it is unset) before the first capture, since Rust caches the environment setting.
    /// Returns `None` when capture is disabled or unsupported.
    pub fn backtrace(&self) -> Option<&Backtrace> {
        self.backtrace.as_deref()
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.condition.fmt(formatter)
    }
}

impl fmt::Debug for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EngineError")
            .field("message", &self.to_string())
            .field("condition", &self.condition)
            .field("input_error", &self.input_error)
            .field("source", &self.source)
            .field("backtrace", &self.backtrace)
            .finish()
    }
}

impl StdError for EngineError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source.as_deref().map(|source| source as _)
    }
}

impl fmt::Display for EngineErrorCondition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileNotFound { path } => write!(formatter, "file not found: {path}"),
            Self::FileAlreadyExists { path } => write!(formatter, "file already exists: {path}"),
            Self::CorruptFile { path } => write!(formatter, "corrupt file: {path}"),
            Self::Cancelled => formatter.write_str("operation cancelled"),
            Self::ParseError { value, data_type } => {
                write!(formatter, "failed to parse '{value}' as {data_type}")
            }
            Self::Io { message } => formatter.write_str(message),
            Self::External { message } => write!(formatter, "External engine error: {message}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    #[test]
    fn legacy_io_retains_native_source_and_original_trace() {
        let trace = Box::new(Backtrace::force_capture());
        let original = std::ptr::from_ref(&*trace);
        let error = EngineError::from_legacy(KernelError::Backtraced {
            source: Box::new(KernelError::IOError(io::Error::from(
                io::ErrorKind::TimedOut,
            ))),
            backtrace: trace,
        });
        assert!(matches!(error.condition(), Condition::Io { .. }));
        assert_eq!(std::ptr::from_ref(error.backtrace().unwrap()), original);
        let cause = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(cause.kind(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn legacy_external_retains_source_without_classifying_its_message() {
        let cause = io::Error::other("file already exists: commit.json");
        let error = EngineError::from_legacy(KernelError::generic_err(cause));
        assert!(matches!(error.condition(), Condition::External { .. }));
        assert!(error.source().unwrap().is::<io::Error>());
    }
}

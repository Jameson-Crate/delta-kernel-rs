use std::error::Error as StdError;
use std::io;
use std::num::{IntErrorKind, ParseIntError};

use delta_kernel::{
    DeltaError, DeltaErrorParameter, Error, KernelError, KernelErrorCondition, KernelResult,
    KernelResultIterator, Result,
};
use rstest::rstest;

#[rstest]
#[case::without_source(KernelError::file_not_found("missing.parquet"))]
#[case::with_source(KernelError::generic_err(io::Error::other("read failed")))]
#[case::with_backtrace((KernelError::file_not_found("missing.parquet")).with_backtrace())]
fn test_error_preserves_kernel_display_and_source(#[case] kernel: KernelError) {
    let expected_display = kernel.to_string();
    let error = Error::from(kernel);
    assert_eq!(error.to_string(), expected_display);

    let Error::Kernel(kernel) = &error else {
        panic!("expected a kernel error");
    };
    match (error.source(), kernel.source()) {
        (Some(actual), Some(expected)) => assert!(std::ptr::eq(actual, expected)),
        (None, None) => {}
        _ => panic!("source changed when wrapping the kernel error"),
    }
    if let KernelErrorCondition::GenericError { .. } = kernel.condition() {
        let source = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(source.to_string(), "read failed");
    }
}

#[test]
fn test_question_mark_converts_kernel_result_into_error() {
    let propagate = |result: KernelResult<()>| -> Result<()> {
        result?;
        Ok(())
    };

    assert!(propagate(Ok(())).is_ok());
    let error = propagate(Err(KernelError::file_not_found("missing.parquet"))).unwrap_err();
    assert!(matches!(
        &(error),
        Error::Kernel(kernel_error) if matches!(
            kernel_error.condition(),
            KernelErrorCondition::FileNotFound(path) if path == "missing.parquet"
        )
    ));
}

#[test]
fn test_kernel_result_preserves_custom_error() {
    let result: KernelResult<u64, ParseIntError> = "invalid".parse();
    assert_eq!(result.unwrap_err().kind(), &IntErrorKind::InvalidDigit);
}

#[test]
fn test_kernel_result_iterator_explicitly_maps_into_error() {
    let kernel: Box<dyn KernelResultIterator<()>> = Box::new(std::iter::once(Err(
        KernelError::file_not_found("missing.parquet"),
    )));
    let mut result = kernel.map(|item| item.map_err(Error::Kernel));
    assert!(matches!(
        &(result.next().unwrap()),
        Err(Error::Kernel(kernel_error)) if matches!(
            kernel_error.condition(),
            KernelErrorCondition::FileNotFound(path) if path == "missing.parquet"
        )
    ));
    assert!(result.next().is_none());
}

#[rstest]
#[case::unwrapped(0)]
#[case::one_request(1)]
#[case::repeated_requests(2)]
fn test_kernel_error_condition_survives_repeated_capture_requests(#[case] capture_requests: usize) {
    let mut error = KernelError::file_not_found("missing.parquet");
    for _ in 0..capture_requests {
        error = (error).with_backtrace();
    }

    assert!(matches!(
        error.condition(),
        KernelErrorCondition::FileNotFound(path) if path == "missing.parquet"
    ));
}

#[test]
fn test_error_trait_bounds() {
    fn assert_error<T: StdError + Send + Sync + 'static>() {}
    fn assert_parameter<T: Clone + std::fmt::Debug + Eq + Send + Sync + 'static>() {}
    assert_error::<Error>();
    assert_error::<DeltaError>();
    assert_parameter::<DeltaErrorParameter>();
}

#[test]
fn test_condition_ignores_backtrace() {
    let error = (KernelError::file_not_found("missing.parquet")).with_backtrace();
    assert!(matches!(
        error.condition(),
        KernelErrorCondition::FileNotFound(path) if path == "missing.parquet"
    ));
}

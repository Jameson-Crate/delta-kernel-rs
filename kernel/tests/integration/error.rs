use std::error::Error as StdError;
use std::io;
use std::num::{IntErrorKind, ParseIntError};
use std::process::Command;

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

#[test]
fn test_error_trait_bounds() {
    fn assert_error<T: StdError + Send + Sync + 'static>() {}
    fn assert_parameter<T: Clone + std::fmt::Debug + Eq + Send + Sync + 'static>() {}
    assert_error::<Error>();
    assert_error::<DeltaError>();
    assert_error::<KernelError>();
    assert_error::<KernelErrorCondition>();
    assert_parameter::<DeltaErrorParameter>();
}

#[test]
fn test_kernel_error_chain_survives_delta_error_extraction() {
    // GIVEN: a higher-level Kernel error wrapping a lower-level error and its foreign cause.
    let lower = KernelError::generic_err(io::Error::other("storage unavailable"));
    let higher = KernelError::new(
        KernelErrorCondition::MissingData("file statistics".into()),
        Some(Box::new(lower)),
    );
    let expected_message = higher.to_string();
    let source_address = std::ptr::from_ref(higher.source().unwrap());
    let delta = DeltaError::path_does_not_exist("table", Some(Box::new(higher)));

    // WHEN: the caller recovers the Kernel error from its Delta diagnostic envelope.
    let recovered = delta.try_into_kernel_error().unwrap();

    // THEN: classification, message, and both levels of the original cause chain remain intact.
    assert!(
        matches!(recovered.condition(), KernelErrorCondition::MissingData(value) if value == "file statistics")
    );
    assert_eq!(recovered.to_string(), expected_message);
    assert!(std::ptr::eq(recovered.source().unwrap(), source_address));
    let lower = recovered
        .source()
        .unwrap()
        .downcast_ref::<KernelError>()
        .unwrap();
    assert!(matches!(
        lower.condition(),
        KernelErrorCondition::GenericError { .. }
    ));
    let foreign = lower.source().unwrap().downcast_ref::<io::Error>().unwrap();
    assert_eq!(foreign.to_string(), "storage unavailable");
}

#[rstest]
#[case::disabled("0")]
#[case::enabled("1")]
fn test_backtrace_capture_policy_in_subprocess(#[case] setting: &str) {
    // GIVEN: a fresh process so Rust has not cached the backtrace environment settings.
    let executable = std::env::current_exe().unwrap();

    // WHEN: the same constructors run with capture enabled or disabled.
    let output = Command::new(executable)
        .args([
            "--exact",
            "error::test_backtrace_capture_policy_child",
            "--nocapture",
        ])
        .env("KERNEL_ERROR_TEST_BACKTRACE", setting)
        .env("RUST_LIB_BACKTRACE", setting)
        .env("RUST_BACKTRACE", "0")
        .output()
        .unwrap();

    // THEN: the child validates classification, selective capture, and trace preservation.
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_backtrace_capture_policy_child() {
    let Ok(setting) = std::env::var("KERNEL_ERROR_TEST_BACKTRACE") else {
        return;
    };
    let enabled = setting == "1";

    // GIVEN: ordinary construction does not request a trace, even when capture is enabled.
    let error = KernelError::file_not_found("missing.parquet");
    assert!(error.backtrace().is_none());
    assert!(KernelError::generic("message").backtrace().is_none());
    assert!(
        KernelError::new(KernelErrorCondition::Cancelled, None)
            .backtrace()
            .is_none()
    );
    assert!(
        KernelError::from(KernelErrorCondition::IOError(io::Error::other("read")))
            .backtrace()
            .is_none()
    );

    // WHEN: a caller requests capture repeatedly on an error carrying a diagnostic cause.
    let source = KernelError::generic_err(io::Error::other("storage failure"));
    let error = KernelError::new(
        KernelErrorCondition::FileNotFound("missing.parquet".into()),
        Some(Box::new(source)),
    );
    let source_address = std::ptr::from_ref(error.source().unwrap());
    let error = error.with_backtrace();
    let trace_address = error.backtrace().map(std::ptr::from_ref);
    let message = error.to_string();
    let error = error.with_backtrace();

    // THEN: capture never changes classification or replaces existing diagnostic allocations.
    assert!(
        matches!(error.condition(), KernelErrorCondition::FileNotFound(path) if path == "missing.parquet")
    );
    assert_eq!(error.backtrace().is_some(), enabled);
    assert!(std::ptr::eq(error.source().unwrap(), source_address));
    assert_eq!(error.backtrace().map(std::ptr::from_ref), trace_address);
    assert_eq!(error.to_string(), message);
    if enabled {
        assert!(message.starts_with("File not found: missing.parquet\n"));
        assert!(format!("{error:?}").contains("storage failure"));
    } else {
        assert_eq!(message, "File not found: missing.parquet");
    }

    // THEN: constructors and foreign conversions never request capture, even when enabled.
    assert!(KernelError::missing_column("column").backtrace().is_none());
    assert!(KernelError::internal_error("bug").backtrace().is_none());
    assert!(
        KernelError::from(io::Error::other("read"))
            .backtrace()
            .is_none()
    );
    let json = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
    assert!(KernelError::from(json).backtrace().is_none());
    let arrow = delta_kernel::arrow::error::ArrowError::ComputeError("compute".into());
    assert!(KernelError::from(arrow).backtrace().is_none());

    // WHEN: the captured Kernel error is wrapped and recovered through a Delta error.
    let delta = DeltaError::path_does_not_exist("table", Some(Box::new(error)));
    let recovered = delta.try_into_kernel_error().unwrap();

    // THEN: recovery retains both the captured trace and the original cause.
    assert_eq!(recovered.backtrace().map(std::ptr::from_ref), trace_address);
    assert!(std::ptr::eq(recovered.source().unwrap(), source_address));
    let recovered = recovered.with_source(io::Error::other("replacement cause"));
    assert_eq!(recovered.backtrace().map(std::ptr::from_ref), trace_address);
    assert_eq!(recovered.source().unwrap().to_string(), "replacement cause");
    assert!(matches!(
        recovered.condition(),
        KernelErrorCondition::FileNotFound(_)
    ));
}

#[test]
fn test_explicit_source_preserves_typed_condition_payload() {
    let error = KernelError::new(
        KernelErrorCondition::GenericError {
            source: Box::new(io::Error::other("typed cause")),
        },
        Some(Box::new(io::Error::other("diagnostic cause"))),
    );
    assert_eq!(error.source().unwrap().to_string(), "diagnostic cause");
    let KernelErrorCondition::GenericError { source } = error.condition() else {
        panic!("expected GenericError");
    };
    assert_eq!(source.to_string(), "typed cause");
}

#[test]
fn test_with_source_preserves_condition_and_replaces_explicit_cause() {
    // GIVEN: an error with a typed payload and an explicitly attached cause.
    let error = KernelError::missing_version(7).with_source(io::Error::other("first cause"));

    // WHEN: another diagnostic cause is attached.
    let error = error.with_source(io::Error::other("replacement cause"));

    // THEN: the condition and message are unchanged, and the new cause is exposed.
    assert!(matches!(
        error.condition(),
        KernelErrorCondition::MissingVersion(7)
    ));
    assert_eq!(error.source().unwrap().to_string(), "replacement cause");
    assert_eq!(
        error.to_string(),
        "Table version 7 is missing or unavailable for this log operation."
    );
    assert!(error.backtrace().is_none());
}

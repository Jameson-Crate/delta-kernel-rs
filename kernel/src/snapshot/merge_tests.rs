use std::collections::HashMap;
use std::sync::Arc;

use rstest::rstest;
use test_utils::table_builder::{LogState, TestTableBuilder};

use super::snapshot_crc::SnapshotCrc;
use super::{IncrementalReplay, Snapshot, SnapshotRef};
use crate::actions::SetTransaction;
use crate::checkpoint::SelectedCheckpointType;
use crate::crc::{Crc, DomainMetadataState, SetTransactionState};
use crate::engine::sync::SyncEngine;
use crate::last_checkpoint_hint::LastCheckpointHint;
use crate::log_segment::LogSegment;
use crate::log_segment_files::LogSegmentFiles;
use crate::object_store::ObjectStoreExt as _;
use crate::object_store::path::Path;
use crate::path::ParsedLogPath;
use crate::table_configuration::TableConfiguration;
use crate::unit_test_utils::{MockTableConfigurationBuilder, create_log_path};
use crate::{KernelError, Version};

fn snapshot(
    configuration: &TableConfiguration,
    version: Version,
    checkpoint: Option<Version>,
    crc: Option<Version>,
) -> Snapshot {
    let root = configuration.table_root();
    let commits: Vec<_> = (checkpoint.map_or(0, |v| v + 1)..=version)
        .map(|v| {
            create_log_path(
                root.join(&format!("_delta_log/{v:020}.json"))
                    .unwrap()
                    .as_str(),
            )
        })
        .collect();
    let latest_commit_file = Some(create_log_path(
        root.join(&format!("_delta_log/{version:020}.json"))
            .unwrap()
            .as_str(),
    ));
    let checkpoint_parts = checkpoint
        .into_iter()
        .map(|v| {
            create_log_path(
                root.join(&format!("_delta_log/{v:020}.checkpoint.parquet"))
                    .unwrap()
                    .as_str(),
            )
        })
        .collect();
    let segment = LogSegment::try_new(
        LogSegmentFiles {
            ascending_commit_files: commits,
            checkpoint_parts,
            latest_commit_file,
            ..Default::default()
        },
        root.join("_delta_log/").unwrap(),
        Some(version),
        checkpoint.map(|version| LastCheckpointHint {
            version,
            size: 123,
            ..Default::default()
        }),
    )
    .unwrap();
    let configuration =
        TableConfiguration::new_post_commit(configuration, version, None, None).unwrap();
    let crc = crc.map(|version| {
        Arc::new(Crc {
            version,
            metadata: configuration.metadata().clone(),
            protocol: configuration.protocol().clone(),
            ..Default::default()
        })
    });
    Snapshot::new_with_crc(segment, configuration, crc, false, false).unwrap()
}

#[rstest]
fn combines_writer_and_checkpoint_progress(#[values(false, true)] reverse: bool) {
    let config = MockTableConfigurationBuilder::new().build();
    // GIVEN: the writer has the latest CRC and maintenance has the newer checkpoint.
    let mut writer = snapshot(&config, 5, Some(1), Some(5));
    writer.built_as_latest = true;
    writer.max_catalog_version = Some(5);
    writer.log_segment.listed.ascending_compaction_files = [(2, 5), (5, 5)]
        .map(|(lo, hi)| {
            create_log_path(&format!(
                "file:///_delta_log/{lo:020}.{hi:020}.compacted.json"
            ))
        })
        .to_vec();
    let writer = Arc::new(writer);
    let mut maintenance = snapshot(&config, 4, Some(4), Some(4));
    maintenance.retained_checkpoint_type = Some(SelectedCheckpointType::V1);
    maintenance.log_segment.listed.latest_crc_file =
        Some(ParsedLogPath::create_parsed_crc(config.table_root(), 4));
    let maintenance = Arc::new(maintenance);
    // WHEN: the snapshots arrive in either order.
    let merged = if reverse {
        merge(&maintenance, &writer)
    } else {
        merge(&writer, &maintenance)
    }
    .unwrap();
    // THEN: only replay files above checkpoint 4 survive, along with the computed CRC at 5.
    assert_eq!(merged.version(), 5);
    assert_eq!(merged.log_segment.checkpoint_version, Some(4));
    assert_eq!(merged.log_segment.checkpoint_hint().unwrap().size, 123);
    assert_eq!(
        merged
            .log_segment
            .listed
            .ascending_commit_files
            .iter()
            .map(|p| p.version)
            .collect::<Vec<_>>(),
        vec![5]
    );
    assert_eq!(
        merged.log_segment.listed.ascending_compaction_files.len(),
        1
    );
    assert_eq!(
        merged.log_segment.listed.ascending_compaction_files[0].version,
        5
    );
    assert!(Arc::ptr_eq(
        merged.crc_at_version().unwrap(),
        writer.crc_at_version().unwrap()
    ));
    assert_eq!(
        merged
            .log_segment
            .listed
            .latest_crc_file
            .as_ref()
            .unwrap()
            .version,
        4
    );
    assert_eq!(merged.max_catalog_version, Some(5));
    assert!(merged.is_built_as_latest());
    assert_eq!(writer.log_segment.checkpoint_version, Some(1));
    assert_eq!(maintenance.version(), 4);
}

#[rstest]
#[case(None, Some(3))]
#[case(Some(0), Some(3))]
#[case(Some(3), Some(3))]
#[case(Some(4), None)]
fn keeps_only_replayable_crc_bases(
    #[case] checkpoint: Option<Version>,
    #[case] expected: Option<Version>,
) {
    let config = MockTableConfigurationBuilder::new().build();
    let mut writer = snapshot(&config, 5, None, Some(3));
    writer.log_segment.listed.latest_crc_file =
        Some(ParsedLogPath::create_parsed_crc(config.table_root(), 2));
    let writer = Arc::new(writer);
    let maintenance = Arc::new(snapshot(&config, 4, checkpoint, None));
    let merged = merge(&writer, &maintenance).unwrap();
    assert_eq!(merged.base_crc().map(|crc| crc.version), expected);
    assert!(merged.crc_at_version().is_none());
    assert_eq!(merged.log_segment.checkpoint_version, checkpoint);
    assert_eq!(
        merged
            .log_segment
            .listed
            .latest_crc_file
            .as_ref()
            .map(|p| p.version),
        if checkpoint.is_none_or(|k| k <= 2) {
            Some(2)
        } else {
            None
        }
    );
    if expected.is_some() {
        assert!(Arc::ptr_eq(
            merged.base_crc().unwrap(),
            writer.base_crc().unwrap()
        ));
    }
}

#[test]
fn checkpoint_at_snapshot_version_preserves_latest_commit_and_computed_crc() {
    let config = MockTableConfigurationBuilder::new().build();
    let writer = Arc::new(snapshot(&config, 0, None, Some(0)));
    let maintenance = Arc::new(snapshot(&config, 0, Some(0), None));
    let merged = merge(&writer, &maintenance).unwrap();
    assert_eq!(merged.log_segment.checkpoint_version, Some(0));
    assert!(merged.log_segment.listed.ascending_commit_files.is_empty());
    assert_eq!(
        merged.log_segment.listed.latest_commit_file,
        writer.log_segment.listed.latest_commit_file
    );
    assert!(merged.log_segment.listed.latest_crc_file.is_none());
    assert!(Arc::ptr_eq(
        merged.crc_at_version().unwrap(),
        writer.crc_at_version().unwrap()
    ));
}

#[rstest]
fn version_tie_keeps_cached_paths_and_combines_publication(#[values(false, true)] reverse: bool) {
    let config = MockTableConfigurationBuilder::new().build();
    let mut staged = snapshot(&config, 2, Some(0), None);
    staged.log_segment.listed.ascending_commit_files = (1..=2)
        .map(|v| ParsedLogPath::create_parsed_staged_commit(config.table_root(), v))
        .collect();
    staged.log_segment.listed.latest_commit_file = staged
        .log_segment
        .listed
        .ascending_commit_files
        .last()
        .cloned();
    staged.log_segment.listed.max_published_version = Some(0);
    let mut published = snapshot(&config, 2, Some(0), None);
    published.log_segment.listed.max_published_version = Some(2);
    published.built_as_latest = true;
    let (cached, incoming) = if reverse {
        (Arc::new(published), Arc::new(staged))
    } else {
        (Arc::new(staged), Arc::new(published))
    };
    let merged = merge(&cached, &incoming).unwrap();
    assert_eq!(
        merged.log_segment.listed.ascending_commit_files,
        cached.log_segment.listed.ascending_commit_files
    );
    assert_eq!(
        merged.log_segment.listed.latest_commit_file,
        cached.log_segment.listed.latest_commit_file
    );
    assert_eq!(merged.log_segment.listed.max_published_version, Some(2));
    assert!(merged.is_built_as_latest());
}

#[test]
fn older_latest_evidence_does_not_make_newer_snapshot_latest() {
    let config = MockTableConfigurationBuilder::new().build();
    let mut older = snapshot(&config, 1, None, None);
    older.built_as_latest = true;
    older.max_catalog_version = Some(7);
    let newer = Arc::new(snapshot(&config, 2, None, None));
    let merged = merge(&newer, &Arc::new(older)).unwrap();
    assert!(!merged.is_built_as_latest());
    assert_eq!(merged.max_catalog_version, Some(7));
}

#[rstest]
#[case(false, true)]
#[case(true, false)]
fn equal_version_crc_prefers_compatible_complete_state(
    #[case] conflict: bool,
    #[case] select_incoming: bool,
) {
    let config = MockTableConfigurationBuilder::new().build();
    let mut cached = snapshot(&config, 2, None, Some(2));
    let mut incoming = snapshot(&config, 2, None, None);
    let txn = |version| SetTransaction {
        app_id: "app".into(),
        version,
        last_updated: None,
    };
    let mut a = cached.base_crc().unwrap().as_ref().clone();
    a.set_transaction_state = SetTransactionState::Partial(HashMap::from([("app".into(), txn(1))]));
    let mut b = a.clone();
    b.set_transaction_state = SetTransactionState::Complete(HashMap::from([(
        "app".into(),
        txn(if conflict { 2 } else { 1 }),
    )]));
    b.domain_metadata_state = DomainMetadataState::Complete(HashMap::new());
    cached.crc = SnapshotCrc::try_new(Some(Arc::new(a)), 2, None).unwrap();
    incoming.crc = SnapshotCrc::try_new(Some(Arc::new(b)), 2, None).unwrap();
    let cached = Arc::new(cached);
    let incoming = Arc::new(incoming);
    let merged = merge(&cached, &incoming).unwrap();
    let expected = if select_incoming { &incoming } else { &cached };
    assert!(Arc::ptr_eq(
        merged.base_crc().unwrap(),
        expected.base_crc().unwrap()
    ));
}

#[test]
fn rejects_different_table_ids() {
    let a = MockTableConfigurationBuilder::new().build();
    let b = MockTableConfigurationBuilder::new().build();
    let a = Arc::new(snapshot(&a, 0, None, None));
    let b = Arc::new(snapshot(&b, 0, None, None));
    assert!(
        merge(&a, &b)
            .unwrap_err()
            .to_string()
            .contains("different tables")
    );
}

#[rstest]
#[case(false)]
#[case(true)]
fn rejects_missing_history(#[case] internal_gap: bool) {
    let config = MockTableConfigurationBuilder::new().build();
    let mut broken = snapshot(&config, 3, None, None);
    broken
        .log_segment
        .listed
        .ascending_commit_files
        .remove(if internal_gap { 1 } else { 0 });
    let incoming = Arc::new(snapshot(&config, 0, None, None));
    let error = merge(&Arc::new(broken), &incoming).unwrap_err();
    assert!(matches!(
        error.without_backtrace(),
        KernelError::MissingVersion(_) | KernelError::StartVersionNotFound { .. }
    ));
}

#[test]
fn merged_snapshot_scans_after_checkpoint_prefix_is_deleted() {
    // GIVEN: a writer skipped checkpoint 4 while advancing to version 5.
    let table = TestTableBuilder::new()
        .with_log_state(LogState::with_latest_version(5).with_checkpoint_at([4]))
        .build()
        .unwrap();
    let engine = Arc::new(SyncEngine::new_with_store(table.store().clone()));
    let seed = Snapshot::builder_for(table.table_root())
        .at_version(0)
        .with_max_catalog_version(5)
        .build(engine.as_ref())
        .unwrap();
    let writer = Snapshot::builder_from(seed)
        .skip_new_checkpoints()
        .build(engine.as_ref())
        .unwrap();
    assert_eq!(writer.log_segment.checkpoint_version, None);
    assert_eq!(writer.max_catalog_version(), Some(5));
    let maintenance = Snapshot::builder_for(table.table_root())
        .at_version(4)
        .build(engine.as_ref())
        .unwrap();
    let expected: usize = writer
        .clone()
        .scan_builder()
        .build()
        .unwrap()
        .execute(engine.clone())
        .unwrap()
        .map(|batch| batch.unwrap().len())
        .sum();
    let merged = merge(&writer, &maintenance).unwrap();
    assert_eq!(merged.max_catalog_version(), Some(5));
    // WHEN: cleanup removes the history below the adopted checkpoint.
    for version in 0..4 {
        futures::executor::block_on(
            table
                .store()
                .delete(&Path::from(format!("_delta_log/{version:020}.json"))),
        )
        .unwrap();
    }
    // THEN: a scan still returns the original rows.
    let actual: usize = merged
        .scan_builder()
        .build()
        .unwrap()
        .execute(engine)
        .unwrap()
        .map(|batch| batch.unwrap().len())
        .sum();
    assert!(actual > 0);
    assert_eq!(actual, expected);
}

#[test]
fn checkpoint_tie_keeps_one_uuid_instance_and_its_hint() {
    let config = MockTableConfigurationBuilder::new().build();
    let make = |uuid: &str| {
        let mut snapshot = snapshot(&config, 2, Some(1), None);
        snapshot.log_segment.listed.checkpoint_parts = vec![create_log_path(&format!(
            "file:///_delta_log/00000000000000000001.checkpoint.{uuid}.json"
        ))];
        snapshot.retained_checkpoint_type = Some(SelectedCheckpointType::V2);
        snapshot.log_segment.last_checkpoint_metadata = Some(
            serde_json::from_value(serde_json::json!({
                "version": 1,
                "size": 123,
                "v2Checkpoint": { "path": snapshot.log_segment.listed.checkpoint_parts[0].filename }
            }))
            .unwrap(),
        );
        Arc::new(snapshot)
    };
    let cached = make("3a0d65cd-4056-49b8-937b-95f9e3ee90e5");
    let incoming = make("80a083e8-7026-4e79-81be-64bd76c43a11");
    let merged = merge(&cached, &incoming).unwrap();
    assert_eq!(
        merged.log_segment.listed.checkpoint_parts,
        cached.log_segment.listed.checkpoint_parts
    );
    assert_eq!(
        merged.known_checkpoint_type(),
        Some(SelectedCheckpointType::V2)
    );
    assert_eq!(
        merged.log_segment.checkpoint_hint(),
        cached.log_segment.checkpoint_hint()
    );
    assert!(merged.log_segment.checkpoint_hint().is_some());
}

#[test]
fn rejects_different_table_roots() {
    let config = MockTableConfigurationBuilder::new().build();
    let a = Arc::new(snapshot(&config, 0, None, None));
    let mut b = a.clone_state();
    b.log_segment.log_root = url::Url::parse("memory:///other/_delta_log/").unwrap();
    assert!(merge(&a, &Arc::new(b)).is_err());
}

#[cfg(feature = "adaptive-metadata-in-dev")]
#[test]
fn rejects_adaptive_metadata() {
    let config = crate::unit_test_utils::adaptive_metadata_table_configuration(
        crate::unit_test_utils::test_schema_flat_with_column_mapping(),
        &[],
    );
    let a = Arc::new(snapshot(&config, 0, None, None));
    assert!(
        merge(&a, &a)
            .unwrap_err()
            .to_string()
            .contains("adaptive metadata")
    );
}

fn replay_inputs(checkpoint: u64) -> (SyncEngine, SnapshotRef, SnapshotRef) {
    let table = TestTableBuilder::new()
        .with_log_state(
            LogState::with_latest_version(5)
                .with_crc_at([2])
                .with_checkpoint_at([checkpoint]),
        )
        .build()
        .unwrap();
    let engine = SyncEngine::new_with_store(table.store().clone());
    let base = Snapshot::builder_for(table.table_root())
        .at_version(2)
        .build(&engine)
        .unwrap();
    let latest = Snapshot::builder_for(table.table_root())
        .build(&engine)
        .unwrap();
    assert_eq!(base.crc_at_version().unwrap().version, 2);
    assert_eq!(latest.log_segment.checkpoint_version, Some(checkpoint));
    assert!(latest.crc_at_version().is_none());
    (engine, base, latest)
}

#[rstest]
fn advances_crc_across_checkpoint_within_budget(
    #[values(2, 3)] checkpoint: u64,
    #[values(false, true)] reverse: bool,
) {
    // GIVEN: CRC 2 and a newer snapshot, possibly missing the reference to commit 3.
    let (engine, base, latest) = replay_inputs(checkpoint);
    let (a, b) = if reverse {
        (&latest, &base)
    } else {
        (&base, &latest)
    };

    // WHEN: replay can read exactly the three intervening commits.
    let merged = replay(a, b, &engine, IncrementalReplay::UpToCommits(3)).unwrap();

    // THEN: the CRC agrees with an independent build and the checkpoint still trims the tail.
    let expected = Snapshot::builder_from(base.clone())
        .skip_new_checkpoints()
        .with_incremental_crc_replay(IncrementalReplay::Unlimited)
        .build(&engine)
        .unwrap();
    assert_eq!(
        merged.crc_at_version().unwrap(),
        expected.crc_at_version().unwrap()
    );
    assert!(merged.get_file_stats_if_present().is_some());
    assert_eq!(merged.log_segment.checkpoint_version, Some(checkpoint));
    assert_eq!(
        merged.log_segment.listed.ascending_commit_files[0].version,
        checkpoint + 1
    );
    assert!(
        merged
            .log_segment
            .listed
            .latest_crc_file
            .as_ref()
            .is_none_or(|f| f.version == 2)
    );
    assert!(latest.crc_at_version().is_none());
    assert_eq!(base.version(), 2);
}

#[rstest]
fn over_budget_replay_skips_reads_and_retains_only_usable_bases(#[values(2, 3)] checkpoint: u64) {
    // GIVEN: an engine with no files, so any attempted replay would fail.
    let (_, base, latest) = replay_inputs(checkpoint);
    let empty = SyncEngine::in_memory();

    // WHEN: the three-commit replay exceeds the budget.
    let merged = replay(&base, &latest, &empty, IncrementalReplay::UpToCommits(2)).unwrap();

    // THEN: only a CRC at or above the new checkpoint survives.
    assert_eq!(
        merged.base_crc().map(|crc| crc.version),
        (checkpoint == 2).then_some(2)
    );
    assert!(replay(&base, &latest, &empty, IncrementalReplay::Unlimited).is_err());
}

#[test]
fn does_not_guess_a_missing_unpublished_path() {
    let (engine, base, mut latest) = replay_inputs(3);
    Arc::get_mut(&mut latest)
        .unwrap()
        .log_segment
        .listed
        .max_published_version = None;
    let error = replay(&base, &latest, &engine, IncrementalReplay::Unlimited).unwrap_err();
    assert!(error.to_string().contains("publication evidence"));
}

fn merge(a: &SnapshotRef, b: &SnapshotRef) -> crate::KernelResult<SnapshotRef> {
    Snapshot::merge_builder(a, b).build_without_replay()
}

fn replay(
    a: &SnapshotRef,
    b: &SnapshotRef,
    engine: &SyncEngine,
    mode: IncrementalReplay,
) -> crate::KernelResult<SnapshotRef> {
    Snapshot::merge_builder(a, b)
        .with_incremental_crc_replay(mode)
        .build(engine)
}

#[test]
fn builder_replay_is_opt_in() {
    let (_, base, latest) = replay_inputs(3);
    let merged = Snapshot::merge_builder(&base, &latest)
        .build(&SyncEngine::in_memory())
        .unwrap();
    assert!(merged.base_crc().is_none());
    let pure = Snapshot::merge_builder(&base, &latest)
        .with_incremental_crc_replay(IncrementalReplay::Unlimited)
        .build_without_replay()
        .unwrap();
    assert!(pure.base_crc().is_none());
}

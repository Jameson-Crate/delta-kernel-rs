//! Combines reconstruction state already held by snapshots.

use std::collections::HashMap;
use std::sync::Arc;

use super::{IncrementalReplay, Snapshot, SnapshotCrc, SnapshotRef};
use crate::crc::{Crc, DomainMetadataState, FileStatsState, SetTransactionState};
use crate::{Engine, KernelError, KernelResult};

/// Combines snapshots from the same committed history. The higher version supplies commit
/// references and configuration (cached wins ties). The newest checkpoint, publication
/// watermark and compatible CRC are selected independently. Repair catalog paths before merging.
#[derive(Debug)]
pub struct SnapshotMergeBuilder<'a> {
    cached: &'a SnapshotRef,
    incoming: &'a SnapshotRef,
    replay: IncrementalReplay,
}

impl Snapshot {
    /// Starts a merge with CRC replay disabled. Both snapshots remain unchanged.
    pub fn merge_builder<'a>(
        cached: &'a SnapshotRef,
        incoming: &'a SnapshotRef,
    ) -> SnapshotMergeBuilder<'a> {
        SnapshotMergeBuilder {
            cached,
            incoming,
            replay: IncrementalReplay::Disabled,
        }
    }
}

impl SnapshotMergeBuilder<'_> {
    /// Bound CRC replay by the number of commits between the base and the target.
    #[must_use]
    pub fn with_incremental_crc_replay(mut self, replay: IncrementalReplay) -> Self {
        self.replay = replay;
        self
    }

    /// Combine known state without I/O, ignoring any replay budget. A CRC below the
    /// selected checkpoint is dropped. A later stale CRC remains a replay base.
    ///
    /// # Errors
    ///
    /// Rejects incompatible snapshots, adaptive metadata and invalid log coverage.
    pub fn build_without_replay(self) -> KernelResult<SnapshotRef> {
        combine(self.cached, self.incoming).map(Arc::new)
    }

    /// Advance an in-memory CRC within budget. Over budget, use the same rules as
    /// [Self::build_without_replay]. Replay can read commit JSON and issue HEAD requests
    /// for missing published paths. It never lists storage or writes checksums.
    ///
    /// # Errors
    ///
    /// In addition to merge errors, propagates missing publication evidence or failed reads.
    pub fn build(self, engine: &dyn Engine) -> KernelResult<SnapshotRef> {
        merge_with_replay(self.cached, self.incoming, engine, self.replay)
    }
}

fn merge_with_replay(
    cached: &SnapshotRef,
    incoming: &SnapshotRef,
    engine: &dyn Engine,
    replay: IncrementalReplay,
) -> KernelResult<SnapshotRef> {
    let mut merged = combine(cached, incoming)?;
    let Some(base) = newest_crc(cached, incoming) else {
        return Ok(Arc::new(merged));
    };
    if base.version == merged.version() || !replay.should_advance(base.version, merged.version())? {
        return Ok(Arc::new(merged));
    }

    // The final segment starts after K. Replay may also need commits through K that were
    // trimmed by checkpoint selection. Keep those paths local to this computation.
    let segment = &merged.log_segment;
    let advanced = if segment.checkpoint_version.is_some_and(|k| base.version < k) {
        segment
            .crc_replay_segment(
                engine,
                base.version,
                &cached.log_segment,
                &incoming.log_segment,
            )?
            .build_crc_from_base(engine, base)?
    } else {
        segment.build_crc_from_base(engine, base)?
    };
    let crc = SnapshotCrc::try_new(
        Some(Arc::new(advanced)),
        merged.version(),
        segment.checkpoint_version,
    )?;
    merged.crc = crc;
    Ok(Arc::new(merged))
}

fn combine(cached: &SnapshotRef, incoming: &SnapshotRef) -> KernelResult<Snapshot> {
    if cached.table_root() != incoming.table_root()
        || cached.table_configuration.metadata().id()
            != incoming.table_configuration.metadata().id()
    {
        return Err(KernelError::generic(
            "Cannot merge snapshots from different tables",
        ));
    }
    if cached.has_adaptive_metadata() || incoming.has_adaptive_metadata() {
        return Err(KernelError::generic(
            "Snapshot merge does not support adaptive metadata",
        ));
    }
    if cached.version() == incoming.version()
        && cached.table_configuration != incoming.table_configuration
    {
        return Err(KernelError::generic(
            "Cannot merge conflicting table configurations at the same version",
        ));
    }
    let (source, other) = if incoming.version() > cached.version() {
        (incoming, cached)
    } else {
        (cached, incoming)
    };
    let checkpoint =
        if incoming.log_segment.checkpoint_version > cached.log_segment.checkpoint_version {
            incoming
        } else {
            cached
        };
    let log_segment = source
        .log_segment
        .merge_snapshot_segment(&checkpoint.log_segment, &other.log_segment)?;
    let lower = log_segment.checkpoint_version.unwrap_or(0);
    let crc = newest_crc(cached, incoming)
        .filter(|c| c.version >= lower)
        .cloned();
    let crc = SnapshotCrc::try_new(crc, source.version(), log_segment.checkpoint_version)?;
    let built_as_latest = [cached, incoming]
        .into_iter()
        .any(|snapshot| snapshot.version() == source.version() && snapshot.built_as_latest);
    let mut merged = source.clone_with_segment(log_segment);
    merged.crc = crc;
    merged.built_as_latest = built_as_latest;
    if checkpoint.log_segment.checkpoint_version > source.log_segment.checkpoint_version {
        merged.skipped_new_checkpoints = false;
    }
    merged.max_catalog_version = cached.max_catalog_version.max(incoming.max_catalog_version);
    merged.retained_checkpoint_type = checkpoint.known_checkpoint_type();
    // Discovery depends on both the checkpoint instance and the snapshot's table configuration.
    #[cfg(feature = "declarative-plans")]
    {
        merged.checkpoint_info = if source.table_configuration == checkpoint.table_configuration {
            checkpoint.checkpoint_info.clone()
        } else {
            Default::default()
        };
    }
    Ok(merged)
}

/// Prefer a strictly richer CRC only when it preserves every known value in `base`.
fn crc_dominates(candidate: &Crc, base: &Crc) -> bool {
    let file_stats = match (&candidate.file_stats_state, &base.file_stats_state) {
        (FileStatsState::Complete(a), FileStatsState::Complete(b)) => {
            a.num_files == b.num_files
                && a.table_size_bytes == b.table_size_bytes
                && option_dominates(&a.file_size_histogram, &b.file_size_histogram)
        }
        (FileStatsState::Complete(_), FileStatsState::Indeterminate { .. }) => true,
        (a, b) => a == b,
    };
    let transactions = match (
        &candidate.set_transaction_state,
        &base.set_transaction_state,
    ) {
        (SetTransactionState::Complete(a), SetTransactionState::Partial(b)) => {
            contains_entries(a, b)
        }
        (a, b) => a == b,
    };
    let domains = match (
        &candidate.domain_metadata_state,
        &base.domain_metadata_state,
    ) {
        (DomainMetadataState::Complete(a), DomainMetadataState::Partial(b)) => {
            contains_entries(a, b)
        }
        (a, b) => a == b,
    };
    candidate.metadata == base.metadata
        && candidate.protocol == base.protocol
        && file_stats
        && transactions
        && domains
        && option_dominates(
            &candidate.in_commit_timestamp_opt,
            &base.in_commit_timestamp_opt,
        )
        && option_dominates(&candidate.all_files, &base.all_files)
        && option_dominates(&candidate.txn_id, &base.txn_id)
        && option_dominates(
            &candidate.num_deleted_records_opt,
            &base.num_deleted_records_opt,
        )
        && option_dominates(
            &candidate.num_deletion_vectors_opt,
            &base.num_deletion_vectors_opt,
        )
        && option_dominates(
            &candidate.deleted_record_counts_histogram_opt,
            &base.deleted_record_counts_histogram_opt,
        )
        && {
            #[cfg(feature = "adaptive-metadata-in-dev")]
            {
                candidate.last_manifest_commit_opt == base.last_manifest_commit_opt
            }
            #[cfg(not(feature = "adaptive-metadata-in-dev"))]
            {
                true
            }
        }
        && candidate != base
}

fn option_dominates<T: PartialEq>(candidate: &Option<T>, base: &Option<T>) -> bool {
    base.is_none() || candidate == base
}

fn contains_entries<T: PartialEq>(
    candidate: &HashMap<String, T>,
    base: &HashMap<String, T>,
) -> bool {
    base.iter()
        .all(|(key, value)| candidate.get(key) == Some(value))
}

fn newest_crc<'a>(cached: &'a Snapshot, incoming: &'a Snapshot) -> Option<&'a Arc<Crc>> {
    match (cached.base_crc(), incoming.base_crc()) {
        (Some(a), Some(b))
            if b.version > a.version || (b.version == a.version && crc_dominates(b, a)) =>
        {
            Some(b)
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    }
}

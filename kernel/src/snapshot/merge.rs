//! Combines reconstruction state already held by snapshots.

use std::collections::HashMap;
use std::sync::Arc;

use super::{Snapshot, SnapshotCrc, SnapshotRef};
use crate::crc::{Crc, DomainMetadataState, FileStatsState, SetTransactionState};
use crate::{KernelError, KernelResult};

/// The caller decides whether to accept losing a CRC when adopting a checkpoint.
#[derive(Debug)]
#[must_use]
pub enum MergeOutcome {
    /// No CRC was lost to checkpoint adoption. A stale CRC may remain a replay base.
    Merged(SnapshotRef),
    /// The best CRC predates the checkpoint. To keep it, advance the input with that
    /// CRC to the target with [crate::snapshot::IncrementalSnapshotBuilder::skip_new_checkpoints]
    /// and incremental CRC replay, then merge again. Keep the original inputs until then.
    RequiresCrcReplay {
        /// Version of the CRC before checkpoint adoption.
        base_version: crate::Version,
        /// First version at which the CRC could be retained.
        checkpoint_version: crate::Version,
        /// Table version of the merged snapshot.
        target_version: crate::Version,
        /// Valid merged snapshot if the caller chooses to drop the CRC instead.
        without_crc: SnapshotRef,
    },
}

/// Combine two snapshots with the same committed history without I/O. Prefer the higher
/// version's configuration and paths (cached wins ties), the newest complete checkpoint,
/// and the greatest publication watermark. Repair catalog references before merging.
///
/// Returns [MergeOutcome::RequiresCrcReplay] only if checkpoint adoption would discard
/// the last available CRC. Neither input is modified.
///
/// # Errors
///
/// Rejects incompatible snapshots, adaptive metadata and invalid log coverage.
pub fn merge_snapshots(cached: &SnapshotRef, incoming: &SnapshotRef) -> KernelResult<MergeOutcome> {
    let merged = Arc::new(combine(cached, incoming)?);
    if let (Some(base), Some(checkpoint)) = (
        newest_crc(cached, incoming),
        merged.log_segment.checkpoint_version,
    ) && base.version < checkpoint
    {
        return Ok(MergeOutcome::RequiresCrcReplay {
            base_version: base.version,
            checkpoint_version: checkpoint,
            target_version: merged.version(),
            without_crc: merged,
        });
    }
    Ok(MergeOutcome::Merged(merged))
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

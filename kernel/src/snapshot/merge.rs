//! Combines reconstruction state already held by snapshots.

use std::collections::HashMap;
use std::sync::Arc;

use super::{Snapshot, SnapshotCrc, SnapshotRef};
use crate::crc::{Crc, DomainMetadataState, FileStatsState, SetTransactionState};
use crate::{KernelError, KernelResult};

/// Combines two snapshots with the same committed history without I/O.
///
/// Keeps the higher version's table configuration and commit references, preferring `cached` on
/// a version tie. Selects the newest complete checkpoint known to either input, and independently
/// retains the newest usable in-memory CRC and observed CRC file. A stale CRC remains a replay
/// base, not authoritative state at the returned version. CRCs below the selected checkpoint are
/// dropped because the commits needed to advance them are no longer retained.
///
/// Equal-version CRCs prefer compatible, more complete state, otherwise `cached` wins. Checkpoint
/// ties also prefer `cached`. Publication progress does not authorize replacing staged paths.
/// Callers must repair references using catalog or publication evidence before merging.
///
/// The inputs remain unchanged. The caller owns atomic cache installation, checkpoint discovery,
/// and recovery if a retained file no longer exists.
///
/// # Errors
///
/// Rejects adaptive metadata, different roots or table IDs, conflicting configurations at
/// the same version and incomplete replay coverage.
pub fn merge_snapshots(cached: &SnapshotRef, incoming: &SnapshotRef) -> KernelResult<SnapshotRef> {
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
    let usable = |snapshot: &Snapshot| {
        snapshot
            .base_crc()
            .filter(|crc| (lower..=source.version()).contains(&crc.version))
            .cloned()
    };
    let crc = match (usable(cached), usable(incoming)) {
        (Some(a), Some(b))
            if b.version > a.version || (b.version == a.version && crc_dominates(&b, &a)) =>
        {
            Some(b)
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    };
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
    Ok(Arc::new(merged))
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

impl Snapshot {
    /// Advance a retained CRC to this snapshot's version using only the intervening commit JSON.
    /// Returns the original snapshot when the CRC is current, absent or outside the replay budget.
    /// Does not list storage, read checkpoints or write a checksum. A CRC discarded by a previous
    /// merge cannot be recovered here. Advance it before adopting a newer checkpoint if needed.
    ///
    /// # Errors
    ///
    /// Returns an error for adaptive metadata or failed replay.
    pub fn advance_crc(
        self: &SnapshotRef,
        engine: &dyn crate::Engine,
        replay: super::IncrementalReplay,
    ) -> KernelResult<SnapshotRef> {
        if self.has_adaptive_metadata() {
            return Err(KernelError::unsupported(
                "CRC advancement with adaptive metadata",
            ));
        }
        if self.crc_at_version().is_some() {
            return Ok(self.clone());
        }
        let Some((crc, _)) =
            self.log_segment
                .try_build_crc_within_budget(engine, self.base_crc(), replay)?
        else {
            return Ok(self.clone());
        };
        let mut updated = self.clone_state();
        updated.crc = SnapshotCrc::try_new(
            Some(crc),
            self.version(),
            self.log_segment.checkpoint_version,
        )?;
        Ok(Arc::new(updated))
    }
}

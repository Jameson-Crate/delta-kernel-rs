//! In-memory reconstruction of a snapshot's log segment.

use super::{LogSegment, validate_start_version_available};
use crate::{KernelError, KernelResult};

impl LogSegment {
    /// Combines `self`'s replay references with one complete checkpoint instance from `checkpoint`.
    pub(crate) fn merge_snapshot_segment(
        &self,
        checkpoint: &Self,
        other: &Self,
    ) -> KernelResult<Self> {
        if self.log_root != checkpoint.log_root || self.log_root != other.log_root {
            return Err(KernelError::invalid_log_segment(
                "Cannot merge log segments from different tables",
            ));
        }
        let lower = checkpoint.checkpoint_version.unwrap_or(0);
        let mut listed = self.listed.clone();
        listed.checkpoint_parts = checkpoint.listed.checkpoint_parts.clone();
        listed.latest_crc_file = [
            self.listed.latest_crc_file.as_ref(),
            other.listed.latest_crc_file.as_ref(),
        ]
        .into_iter()
        .flatten()
        .filter(|crc| (lower..=self.end_version).contains(&crc.version))
        .max_by_key(|crc| crc.version)
        .cloned();
        listed.max_published_version = self
            .listed
            .max_published_version
            .max(other.listed.max_published_version)
            .map(|version| version.min(self.end_version));
        let segment = Self::try_new(
            listed,
            self.log_root.clone(),
            Some(self.end_version),
            checkpoint.checkpoint_hint().cloned(),
        )?;
        if segment.checkpoint_version.is_none() {
            validate_start_version_available(0, segment.listed.ascending_commit_files.first())?;
        }
        Ok(segment)
    }
}

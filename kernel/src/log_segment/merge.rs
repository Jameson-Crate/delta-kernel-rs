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

    /// Collect only the original commits needed to advance a CRC past a newer checkpoint.
    /// A missing reference can be recovered by name only for a known published version.
    pub(crate) fn crc_replay_segment(
        &self,
        engine: &dyn crate::Engine,
        base: crate::Version,
        cached: &Self,
        incoming: &Self,
    ) -> KernelResult<Self> {
        use crate::log_segment_files::LogSegmentFiles;
        use crate::path::{ParsedLogPath, published_commit_file_name};

        let mut commits = Vec::new();
        for version in (base + 1)..=self.end_version {
            let known = [self, cached, incoming].into_iter().find_map(|segment| {
                let files = &segment.listed.ascending_commit_files;
                files
                    .binary_search_by_key(&version, |file| file.version)
                    .ok()
                    .map(|index| &files[index])
                    .or_else(|| {
                        segment
                            .listed
                            .latest_commit_file
                            .as_ref()
                            .filter(|f| f.version == version)
                    })
            });
            if let Some(file) = known {
                commits.push(file.clone());
                continue;
            }
            if self.listed.max_published_version < Some(version) {
                return Err(KernelError::invalid_log_segment(format!(
                    "Cannot replay commit {version} without a known path or publication evidence"
                )));
            }
            let path = self.log_root.join(&published_commit_file_name(version))?;
            let meta = engine.storage_handler().head(&path)?;
            commits.push(ParsedLogPath::parse_commit(meta)?);
        }
        Self::try_new(
            LogSegmentFiles {
                latest_commit_file: commits.last().cloned(),
                ascending_commit_files: commits,
                ..Default::default()
            },
            self.log_root.clone(),
            Some(self.end_version),
            None,
        )
    }
}

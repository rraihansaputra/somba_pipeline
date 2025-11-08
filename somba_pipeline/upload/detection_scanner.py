"""
Detection frame scanner for SOMBA edge detection-based recording.

This module scans the /detections directory for new JPEG files that have
corresponding JSON metadata and haven't been uploaded yet.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Set

LOG = logging.getLogger(__name__.split('.')[-1])


class DetectionFrameScanner:
    """
    Scans detection frames directory for new files to upload.

    This scanner is designed for efficient batched discovery of detection frames
    with the following characteristics:
    - Scans /detections directory for new JPEG files every 5 seconds
    - Only returns files that have corresponding JSON metadata (ensures complete write)
    - Tracks uploaded event IDs to prevent re-upload
    - Target performance: < 100ms scan time for 5000 files
    - Thread-safe for single-threaded use (documented limitation)

    Directory structure scanned:
    /var/lib/somba-edge/detections/<camera_uuid>/<YYYY>/<MM>/<DD>/<event_id>.jpg
    """

    def __init__(self, detections_dir: Path):
        """
        Initialize the detection frame scanner.

        Args:
            detections_dir: Path to the detections directory (e.g., /var/lib/somba-edge/detections)
        """
        self.detections_dir = Path(detections_dir)
        self._uploaded: Set[str] = set()  # Track uploaded event IDs to prevent re-upload

        # Performance tracking
        self._last_scan_count = 0
        self._last_scan_duration_ms = 0
        self._total_scans = 0

        LOG.debug("Initialized DetectionFrameScanner with directory: %s", self.detections_dir)

    def scan(self) -> List[Path]:
        """
        Scan for new JPEG files not yet uploaded.

        This method performs an efficient scan of the detections directory,
        looking for JPEG files that:
        1. Are not already in the _uploaded set (avoid re-upload)
        2. Have corresponding JSON metadata files (ensures complete write)
        3. Follow the expected directory structure

        Returns:
            List of Path objects for new JPEG files ready for upload

        Performance:
            - Target: < 100ms for 5000 files
            - Uses rglob with efficient filtering
            - Minimal filesystem calls per file
        """
        scan_start = time.perf_counter()
        new_frames = []
        files_checked = 0
        json_missing = 0
        already_uploaded = 0

        if not self.detections_dir.exists():
            LOG.debug("Detections directory does not exist: %s", self.detections_dir)
            self._update_scan_stats(0, scan_start)
            return new_frames

        if not self.detections_dir.is_dir():
            LOG.warning("Detections path is not a directory: %s", self.detections_dir)
            self._update_scan_stats(0, scan_start)
            return new_frames

        # Use rglob for efficient recursive directory traversal
        # Filter by .jpg extension early to reduce processing
        for jpg_path in self.detections_dir.rglob("*.jpg"):
            files_checked += 1

            # Extract event_id from filename (stem removes .jpg extension)
            event_id = jpg_path.stem

            # Skip if already uploaded (O(1) set lookup)
            if event_id in self._uploaded:
                already_uploaded += 1
                continue

            # Check if corresponding JSON exists (ensures complete write)
            # This is critical to avoid uploading incomplete frames
            json_path = jpg_path.with_suffix('.json')
            if not json_path.exists():
                json_missing += 1
                continue

            # Verify JPEG file exists and is readable
            if not jpg_path.is_file():
                LOG.debug("JPEG path is not a file, skipping: %s", jpg_path)
                continue

            # File is ready for upload
            new_frames.append(jpg_path)

        # Update performance statistics
        self._update_scan_stats(len(new_frames), scan_start)

        # Log scan statistics for monitoring
        LOG.info(
            "Scan completed: found=%d new, checked=%d files, skipped=%d uploaded, missing_json=%d, duration=%.1fms",
            len(new_frames),
            files_checked,
            already_uploaded,
            json_missing,
            self._last_scan_duration_ms
        )

        # Performance warning if scan is slow
        if self._last_scan_duration_ms > 100:
            LOG.warning(
                "Slow scan detected: %.1fms for %d files (target: <100ms)",
                self._last_scan_duration_ms,
                files_checked
            )

        return new_frames

    def mark_uploaded(self, jpg_path: Path) -> None:
        """
        Mark a frame as uploaded to prevent re-upload.

        This method should be called after successful upload to ensure
        the same frame is not uploaded again.

        Args:
            jpg_path: Path to the uploaded JPEG file
        """
        if not isinstance(jpg_path, Path):
            jpg_path = Path(jpg_path)

        event_id = jpg_path.stem
        if event_id not in self._uploaded:
            self._uploaded.add(event_id)
            LOG.debug("Marked frame as uploaded: %s", event_id)
        else:
            LOG.debug("Frame already marked as uploaded: %s", event_id)

    def reset_state(self) -> None:
        """
        Reset uploaded tracking state.

        This method clears the internal set of uploaded event IDs.
        Use with caution - clearing state will cause all previously
        uploaded frames to be re-scanned and potentially re-uploaded.

        Typical use cases:
        - Service restart with persistent storage cleanup
        - Manual intervention to re-upload failed frames
        - Testing and development scenarios
        """
        count = len(self._uploaded)
        self._uploaded.clear()
        LOG.info("Reset uploaded tracking state: cleared %d event IDs", count)

    def get_scan_statistics(self) -> dict:
        """
        Get scanner performance and usage statistics.

        Returns:
            Dictionary containing scan statistics:
            - total_scans: Total number of scans performed
            - last_scan_count: Number of new files found in last scan
            - last_scan_duration_ms: Duration of last scan in milliseconds
            - uploaded_count: Number of event IDs tracked as uploaded
            - detections_dir: Configured detections directory
        """
        return {
            "total_scans": self._total_scans,
            "last_scan_count": self._last_scan_count,
            "last_scan_duration_ms": self._last_scan_duration_ms,
            "uploaded_count": len(self._uploaded),
            "detections_dir": str(self.detections_dir),
        }

    def _update_scan_stats(self, new_files_count: int, scan_start: float) -> None:
        """
        Update internal scan performance statistics.

        Args:
            new_files_count: Number of new files found in this scan
            scan_start: Start time from time.perf_counter()
        """
        scan_end = time.perf_counter()
        self._last_scan_duration_ms = (scan_end - scan_start) * 1000
        self._last_scan_count = new_files_count
        self._total_scans += 1

    def is_healthy(self) -> bool:
        """
        Check if the scanner is healthy.

        Returns:
            True if scanner appears to be functioning normally
        """
        # Check if detections directory exists and is accessible
        if not self.detections_dir.exists():
            return False

        if not self.detections_dir.is_dir():
            return False

        # Check scan performance (last scan should complete in reasonable time)
        if self._last_scan_duration_ms > 5000:  # 5 seconds is too slow
            return False

        return True

    def get_uploaded_event_ids(self) -> Set[str]:
        """
        Get the set of event IDs that have been marked as uploaded.

        Returns:
            Set of uploaded event IDs (for debugging/monitoring)
        """
        return self._uploaded.copy()

    def __repr__(self) -> str:
        """String representation of the scanner."""
        return (
            f"DetectionFrameScanner("
            f"detections_dir='{self.detections_dir}', "
            f"uploaded_count={len(self._uploaded)})"
        )
"""
Segment indexer for SOMBA edge loop recording.

This module provides the high-level interface for indexing video segments.
It watches the recordings directory, maintains the SQLite database,
and provides lookup services for the upload system.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

from .database import SegmentDatabase

LOG = logging.getLogger(__name__)


class SegmentIndexer:
    """Indexes video segments for quick lookup and upload deduplication."""

    def __init__(
        self,
        record_dir: Path,
        db_path: Path,
        watch_interval_seconds: float = 10.0,
    ):
        self.record_dir = Path(record_dir)
        self.db = SegmentDatabase(db_path)
        self.watch_interval = watch_interval_seconds
        self._stop_event = asyncio.Event()
        self._known_files: Dict[str, float] = {}  # file_path -> mtime
        self._processing = False

        # Pattern to match segment files: camera_uuid_YYYYMMDDTHHMM.mp4
        self.segment_pattern = re.compile(
            r"(?P<camera_uuid>[^_/]+)_(?P<timestamp>\d{8}T\d{4})\.mp4"
        )

    async def start_watching(self) -> None:
        """Start the background directory watching loop."""
        LOG.info(
            "Starting segment indexer for %s -> %s (interval=%.1fs)",
            self.record_dir,
            self.db.db_path,
            self.watch_interval,
        )
        self._stop_event.clear()

        # Initial scan
        await self._scan_recordings()

        try:
            await self._watching_loop()
        except asyncio.CancelledError:
            LOG.debug("Segment indexer cancelled")
            raise
        finally:
            LOG.info("Segment indexer stopped")

    def stop_watching(self) -> None:
        """Signal the watching loop to stop."""
        self._stop_event.set()

    async def _watching_loop(self) -> None:
        """Main watching loop that scans for changes."""
        while not self._stop_event.is_set():
            try:
                await self._scan_recordings()
            except Exception:
                LOG.exception("Failed to scan recordings")

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.watch_interval)
            except asyncio.TimeoutError:
                continue
            break  # stop_event was set

    async def _scan_recordings(self) -> None:
        """Scan the recordings directory and update the database."""
        if self._processing:
            LOG.debug("Scan already in progress, skipping")
            return

        self._processing = True
        try:
            start_time = time.monotonic()
            current_files = set()

            if not self.record_dir.exists():
                LOG.debug("Recordings directory does not exist: %s", self.record_dir)
                return

            # Walk through camera directories
            for camera_dir in self.record_dir.iterdir():
                if not camera_dir.is_dir():
                    continue

                camera_uuid = camera_dir.name

                # Walk through date hierarchy: YYYY/MM/DD/
                for year_dir in camera_dir.iterdir():
                    if not year_dir.is_dir() or not year_dir.name.isdigit():
                        continue

                    for month_dir in year_dir.iterdir():
                        if not month_dir.is_dir() or not month_dir.name.isdigit():
                            continue

                        for day_dir in month_dir.iterdir():
                            if not day_dir.is_dir() or not day_dir.name.isdigit():
                                continue

                            # Process segment files in this day directory
                            for segment_file in day_dir.glob("*.mp4"):
                                if await self._process_segment_file(segment_file, camera_uuid):
                                    current_files.add(str(segment_file))

            # Clean up known files that no longer exist
            self._cleanup_missing_files(current_files)

            scan_duration = time.monotonic() - start_time
            LOG.debug(
                "Scanned recordings in %.3fs, tracking %d files",
                scan_duration,
                len(self._known_files),
            )

        finally:
            self._processing = False

    async def _process_segment_file(self, file_path: Path, camera_uuid: str) -> bool:
        """Process a single segment file and update the database."""
        try:
            # Check if file is ready (not being written)
            if not self._is_file_ready(file_path):
                return False

            # Parse filename to extract timestamp
            start_minute = self._parse_filename_timestamp(file_path.name)
            if not start_minute:
                LOG.debug("Ignoring non-segment file: %s", file_path.name)
                return False

            # Get file stats
            stat = file_path.stat()
            file_size = stat.st_size
            mtime = stat.st_mtime

            file_key = str(file_path)
            known_mtime = self._known_files.get(file_key, 0)

            # Skip if file hasn't changed
            if mtime <= known_mtime:
                return True

            # Calculate SHA256 hash (for upload deduplication)
            sha256_hash = await self._calculate_sha256(file_path)

            # Update database
            updated = self.db.add_or_update_segment(
                camera_uuid=camera_uuid,
                start_minute_utc=start_minute,
                file_path=file_path,
                file_size_bytes=file_size,
                sha256_hash=sha256_hash,
                duration_seconds=60,  # Default, could be refined
            )

            if updated:
                LOG.debug(
                    "Indexed segment: %s/%s -> %s (%d bytes)",
                    camera_uuid,
                    start_minute.strftime("%Y-%m-%dT%H:%M"),
                    file_path.name,
                    file_size,
                )

            # Track the file
            self._known_files[file_key] = mtime
            return True

        except Exception as exc:
            LOG.warning("Failed to process segment file %s: %s", file_path, exc)
            return False

    def _is_file_ready(self, file_path: Path) -> bool:
        """Check if a file is ready for processing (not being written)."""
        try:
            # File should exist and have content
            if not file_path.exists() or file_path.stat().st_size == 0:
                return False

            # Check modification time (file should be stable for at least 2 seconds)
            current_time = time.time()
            mtime = file_path.stat().st_mtime
            return (current_time - mtime) >= 2.0

        except (OSError, IOError):
            return False

    def _parse_filename_timestamp(self, filename: str) -> Optional[datetime]:
        """Parse timestamp from segment filename."""
        match = self.segment_pattern.match(filename)
        if not match:
            return None

        try:
            timestamp_str = match.group("timestamp")
            # Parse timestamp: YYYYMMDDTHHMM
            dt = datetime.strptime(timestamp_str, "%Y%m%dT%H%M")
            return dt.replace(tzinfo=timezone.utc)

        except ValueError:
            LOG.warning("Invalid timestamp in filename: %s", filename)
            return None

    async def _calculate_sha256(self, file_path: Path) -> str:
        """Calculate SHA256 hash of a file."""
        def _calc_hash() -> str:
            sha256 = hashlib.sha256()
            try:
                with open(file_path, "rb") as f:
                    # Read file in chunks to handle large files
                    for chunk in iter(lambda: f.read(8192), b""):
                        sha256.update(chunk)
                return sha256.hexdigest()
            except (OSError, IOError):
                LOG.warning("Failed to calculate hash for %s", file_path)
                return ""

        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _calc_hash)

    def _cleanup_missing_files(self, current_files: Set[str]) -> None:
        """Remove files from tracking that no longer exist."""
        missing_files = set(self._known_files.keys()) - current_files
        for file_key in missing_files:
            LOG.debug("File no longer exists, removing from tracking: %s", file_key)
            del self._known_files[file_key]

    def get_segment(self, camera_uuid: str, start_minute_utc: datetime) -> Optional[Dict]:
        """Get a specific segment."""
        return self.db.get_segment(camera_uuid, start_minute_utc)

    def covering_segments(self, camera_uuid: str, t0: datetime, t1: datetime) -> List[str]:
        """Get list of start minutes that cover the time window [t0..t1]."""
        return self.db.covering_segments(camera_uuid, t0, t1)

    def list_segments(
        self,
        camera_uuid: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict]:
        """List segments with optional camera filter and pagination."""
        return self.db.list_segments(camera_uuid, limit, offset)

    def get_statistics(self) -> Dict:
        """Get indexer statistics."""
        stats = self.db.get_statistics()
        stats.update({
            "recordings_dir": str(self.record_dir),
            "tracking_files": len(self._known_files),
            "watcher_active": not self._stop_event.is_set(),
            "processing": self._processing,
        })
        return stats

    def is_healthy(self) -> bool:
        """Check if the indexer is healthy."""
        if not self.record_dir.exists():
            return False

        # Consider healthy if we've processed files recently or directory exists
        return len(self._known_files) > 0 or self._processing

    def get_health_summary(self) -> Dict:
        """Get a health summary for diagnostics."""
        return {
            "healthy": self.is_healthy(),
            "recordings_dir_exists": self.record_dir.exists(),
            "tracking_files": len(self._known_files),
            "watcher_active": not self._stop_event.is_set(),
            "processing": self._processing,
            "database_stats": self.get_statistics(),
        }
"""
Recording monitor for SOMBA edge loop recording.

This module monitors the go2rtc recording directory, tracks segment creation,
and provides metrics for the edge gateway diagnostics.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RecordingSegment:
    """Represents a recorded video segment."""
    camera_uuid: str
    start_time: datetime
    end_time: datetime
    file_path: Path
    size_bytes: int
    duration_seconds: int


@dataclass(frozen=True, slots=True)
class RecordingStats:
    """Statistics about recording for a camera."""
    camera_uuid: str
    segments_count: int
    total_size_mb: float
    last_segment_time: Optional[datetime]
    segments_per_minute: float
    disk_usage_percent: float


class RecordingMonitor:
    """Monitors go2rtc recording activity and provides statistics."""

    def __init__(
        self,
        record_dir: Path,
        segment_duration_seconds: int = 60,
        watch_interval_seconds: float = 10.0,
    ):
        self.record_dir = Path(record_dir)
        self.segment_duration = segment_duration_seconds
        self.watch_interval = watch_interval_seconds
        self._stop_event = asyncio.Event()
        self._camera_stats: Dict[str, RecordingStats] = {}
        self._total_disk_usage_bytes = 0
        self._last_scan_time: Optional[datetime] = None

        # Pattern to match segment files: camera_uuid_YYYYMMDDTHHMM.mp4
        self.segment_pattern = re.compile(
            r"(?P<camera_uuid>[^_/]+)_(?P<timestamp>\d{8}T\d{4})\.mp4"
        )

    async def start_monitoring(self) -> None:
        """Start the background monitoring loop."""
        LOG.info(
            "Starting recording monitor for %s (interval=%.1fs)",
            self.record_dir,
            self.watch_interval,
        )
        self._stop_event.clear()
        try:
            await self._monitoring_loop()
        except asyncio.CancelledError:
            LOG.debug("Recording monitor cancelled")
            raise
        finally:
            LOG.info("Recording monitor stopped")

    def stop_monitoring(self) -> None:
        """Signal the monitoring loop to stop."""
        self._stop_event.set()

    async def _monitoring_loop(self) -> None:
        """Main monitoring loop that scans for new segments."""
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
        """Scan the recordings directory and update statistics."""
        if not self.record_dir.exists():
            LOG.debug("Recordings directory does not exist: %s", self.record_dir)
            return

        start_time = time.monotonic()
        camera_segments: Dict[str, List[RecordingSegment]] = {}
        total_size = 0

        # Walk through camera directories
        for camera_dir in self.record_dir.iterdir():
            if not camera_dir.is_dir():
                continue

            camera_uuid = camera_dir.name
            segments = []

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
                            segment = self._parse_segment_file(segment_file, camera_uuid)
                            if segment:
                                segments.append(segment)
                                total_size += segment.size_bytes

            if segments:
                camera_segments[camera_uuid] = segments

        # Update statistics
        self._update_camera_stats(camera_segments, total_size)
        self._total_disk_usage_bytes = total_size
        self._last_scan_time = datetime.now(timezone.utc)

        scan_duration = time.monotonic() - start_time
        LOG.debug(
            "Scanned %d cameras, %d segments, %.1f MB in %.3fs",
            len(camera_segments),
            sum(len(segs) for segs in camera_segments.values()),
            total_size / (1024 * 1024),
            scan_duration,
        )

    def _parse_segment_file(self, file_path: Path, camera_uuid: str) -> Optional[RecordingSegment]:
        """Parse a segment file and extract metadata."""
        match = self.segment_pattern.match(file_path.name)
        if not match:
            LOG.debug("Ignoring non-segment file: %s", file_path.name)
            return None

        try:
            timestamp_str = match.group("timestamp")
            # Parse timestamp: YYYYMMDDTHHMM
            start_time = datetime.strptime(timestamp_str, "%Y%m%dT%H%M")
            start_time = start_time.replace(tzinfo=timezone.utc)

            # Get file size
            size_bytes = file_path.stat().st_size

            # Assume standard segment duration (could be refined by reading video metadata)
            end_time = start_time + timedelta(seconds=self.segment_duration)

            return RecordingSegment(
                camera_uuid=camera_uuid,
                start_time=start_time,
                end_time=end_time,
                file_path=file_path,
                size_bytes=size_bytes,
                duration_seconds=self.segment_duration,
            )

        except Exception as exc:
            LOG.warning("Failed to parse segment file %s: %s", file_path, exc)
            return None

    def _update_camera_stats(
        self,
        camera_segments: Dict[str, List[RecordingSegment]],
        total_size: int,
    ) -> None:
        """Update recording statistics for all cameras."""
        now = datetime.now(timezone.utc)

        for camera_uuid, segments in camera_segments.items():
            if not segments:
                continue

            segments_count = len(segments)
            camera_size = sum(seg.size_bytes for seg in segments)
            last_segment_time = max(seg.start_time for seg in segments)

            # Calculate segments per minute (for the last hour)
            one_hour_ago = now - timedelta(hours=1)
            recent_segments = [seg for seg in segments if seg.start_time >= one_hour_ago]
            segments_per_minute = len(recent_segments) / 60.0

            # Estimate disk usage percentage (rough estimate)
            # This would need actual disk size for accurate calculation
            disk_usage_percent = min(100.0, (camera_size / (1024 * 1024 * 1024)) * 10)  # Rough estimate

            self._camera_stats[camera_uuid] = RecordingStats(
                camera_uuid=camera_uuid,
                segments_count=segments_count,
                total_size_mb=camera_size / (1024 * 1024),
                last_segment_time=last_segment_time,
                segments_per_minute=segments_per_minute,
                disk_usage_percent=disk_usage_percent,
            )

    def get_camera_stats(self, camera_uuid: str) -> Optional[RecordingStats]:
        """Get recording statistics for a specific camera."""
        return self._camera_stats.get(camera_uuid)

    def get_all_camera_stats(self) -> Dict[str, RecordingStats]:
        """Get recording statistics for all cameras."""
        return dict(self._camera_stats)

    def get_total_disk_usage_mb(self) -> float:
        """Get total disk usage in megabytes."""
        return self._total_disk_usage_bytes / (1024 * 1024)

    def is_healthy(self) -> bool:
        """Check if recording is healthy (recent activity)."""
        if not self._last_scan_time:
            return False

        # Consider healthy if we've seen a segment in the last 5 minutes
        five_minutes_ago = datetime.now(timezone.utc) - timedelta(minutes=5)
        for stats in self._camera_stats.values():
            if stats.last_segment_time and stats.last_segment_time >= five_minutes_ago:
                return True

        return False

    def get_health_summary(self) -> Dict[str, any]:
        """Get a health summary for diagnostics."""
        return {
            "monitoring_active": not self._stop_event.is_set(),
            "last_scan_time": self._last_scan_time.isoformat() if self._last_scan_time else None,
            "recordings_dir_exists": self.record_dir.exists(),
            "total_cameras": len(self._camera_stats),
            "total_disk_usage_mb": self.get_total_disk_usage_mb(),
            "healthy": self.is_healthy(),
            "cameras": {
                camera_uuid: {
                    "segments_count": stats.segments_count,
                    "total_size_mb": round(stats.total_size_mb, 2),
                    "last_segment_time": stats.last_segment_time.isoformat() if stats.last_segment_time else None,
                    "segments_per_minute": round(stats.segments_per_minute, 2),
                    "disk_usage_percent": round(stats.disk_usage_percent, 1),
                }
                for camera_uuid, stats in self._camera_stats.items()
            },
        }


# Import missing timedelta
from datetime import timedelta
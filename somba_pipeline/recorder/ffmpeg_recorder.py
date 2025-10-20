"""
FFmpeg-based segment recorder for SOMBA edge loop recording.

Minimal wrapper around ffmpeg for recording fixed-length segments from go2rtc streams.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional, List

LOG = logging.getLogger(__name__)


class FfmpegRecorder:
    """
    Minimal ffmpeg-based segment recorder.

    Records fixed-length segments from go2rtc streams using ffmpeg stream copy.
    """

    def __init__(
        self,
        camera_uuid: str,
        record_dir: Path,
        segment_duration_seconds: int = 60,
        timezone_str: str = "UTC",
        go2rtc_url: str = "http://localhost:1984",
    ):
        self.camera_uuid = camera_uuid
        self.record_dir = record_dir
        self.segment_duration = segment_duration_seconds
        self.timezone = timezone.utc if timezone_str.upper() == "UTC" else timezone.utc
        self.go2rtc_url = go2rtc_url

        self._stop_event = asyncio.Event()
        self._current_process: Optional[subprocess.Popen] = None

    async def start_recording(self) -> None:
        """Start the recording loop."""
        LOG.info(
            "Starting ffmpeg recorder for camera %s (duration: %ds)",
            self.camera_uuid,
            self.segment_duration
        )

        self._stop_event.clear()

        try:
            await self._recording_loop()
        except asyncio.CancelledError:
            LOG.info("Recording cancelled for camera %s", self.camera_uuid)
            raise
        except Exception as exc:
            LOG.exception("Recording failed for camera %s: %s", self.camera_uuid, exc)
            raise
        finally:
            await self._stop_current_segment()
            LOG.info("Ffmpeg recorder stopped for camera %s", self.camera_uuid)

    def stop_recording(self) -> None:
        """Signal the recording loop to stop."""
        LOG.info("Stopping recording for camera %s", self.camera_uuid)
        self._stop_event.set()

    async def _recording_loop(self) -> None:
        """Main recording loop aligned to minute boundaries."""
        while not self._stop_event.is_set():
            try:
                # Calculate next minute boundary
                now = datetime.now(self.timezone)
                next_minute = (now + timedelta(minutes=1)).replace(second=0, microsecond=0)

                # Calculate delay until next minute
                delay = (next_minute - now).total_seconds()
                if delay > 0:
                    await asyncio.sleep(delay)

                # Check if we should stop while waiting
                if self._stop_event.is_set():
                    break

                # Record the segment
                segment_start = datetime.now(self.timezone)
                await self._record_segment(segment_start)

            except Exception as exc:
                LOG.error("Error in recording loop for camera %s: %s", self.camera_uuid, exc)
                # Wait a bit before retrying
                await asyncio.sleep(5)

    async def _record_segment(self, start_time: datetime) -> None:
        """Record a single segment using ffmpeg."""
        # Generate file path with UTC timestamp scheme
        file_path = self._generate_file_path(start_time)

        # Ensure the directory structure exists
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # Build go2rtc stream URL - use the camera UUID directly as stream name
        # go2rtc streams are named like "cam-b4b00f5-ch1", not "cam-b4b00f5-ch1_main"
        stream_url = f"{self.go2rtc_url}/api/stream.mp4?src={self.camera_uuid}"

        # Build ffmpeg command for stream copy
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output files
            "-i", stream_url,
            "-t", str(self.segment_duration),  # Duration
            "-c", "copy",  # Stream copy (no re-encoding)
            "-f", "mp4",
            "-movflags", "+faststart",  # Optimize for web playback
            str(file_path)
        ]

        LOG.info(
            "Recording segment: %s (duration: %ds) from %s",
            file_path.name,
            self.segment_duration,
            stream_url
        )

        try:
            # Start ffmpeg process
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            self._current_process = process

            # Wait for completion with timeout
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.segment_duration + 30  # Add buffer time
                )

                if process.returncode == 0:
                    if file_path.exists():
                        file_size = file_path.stat().st_size
                        LOG.info(
                            "Segment completed: %s (%.1f MB)",
                            file_path.name,
                            file_size / (1024 * 1024)
                        )
                    else:
                        LOG.error("Segment file not created: %s", file_path.name)
                else:
                    LOG.error(
                        "ffmpeg failed for %s: %s",
                        file_path.name,
                        stderr.decode('utf-8', errors='replace')
                    )

            except asyncio.TimeoutError:
                LOG.warning("Recording timeout for %s, terminating process", file_path.name)
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=10)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()

        except Exception as exc:
            LOG.error("Failed to record segment %s: %s", file_path.name, exc)

        finally:
            self._current_process = None

    def _generate_file_path(self, start_time: datetime) -> Path:
        """Generate the file path according to the UTC scheme."""
        # Format: /var/lib/somba-edge/recordings/<camera_uuid>/YYYY/MM/DD/<camera_uuid>_YYYYMMDDTHHMM.mp4
        year = start_time.strftime("%Y")
        month = start_time.strftime("%m")
        day = start_time.strftime("%d")
        timestamp = start_time.strftime("%Y%m%dT%H%M")

        return (
            self.record_dir /
            self.camera_uuid /
            year /
            month /
            day /
            f"{self.camera_uuid}_{timestamp}.mp4"
        )

    async def _stop_current_segment(self) -> None:
        """Stop the currently recording segment if any."""
        if self._current_process:
            try:
                LOG.debug("Stopping current recording process for camera %s", self.camera_uuid)
                self._current_process.terminate()

                # Wait for graceful shutdown
                try:
                    await asyncio.wait_for(self._current_process.wait(), timeout=10)
                except asyncio.TimeoutError:
                    LOG.warning("Force killing recording process for camera %s", self.camera_uuid)
                    self._current_process.kill()
                    await self._current_process.wait()

            except Exception as exc:
                LOG.error("Error stopping recording process: %s", exc)
            finally:
                self._current_process = None

    def get_status(self) -> Dict[str, any]:
        """Get current recording status."""
        return {
            "camera_uuid": self.camera_uuid,
            "recording": not self._stop_event.is_set(),
            "current_process": self._current_process is not None,
            "segment_duration": self.segment_duration,
            "stream_url": f"{self.go2rtc_url}/api/stream.mp4?src={self.camera_uuid}",
            "record_dir": str(self.record_dir),
        }


class MultiCameraFfmpegRecorder:
    """Manages multiple ffmpeg recorders for different cameras."""

    def __init__(
        self,
        cameras_config: List[Dict[str, str]],
        record_dir: Path,
        segment_duration_seconds: int = 60,
        timezone_str: str = "UTC",
        go2rtc_url: str = "http://localhost:1984",
    ):
        self.cameras_config = cameras_config
        self.record_dir = record_dir
        self.segment_duration = segment_duration_seconds
        self.timezone_str = timezone_str
        self.go2rtc_url = go2rtc_url

        self._recorders: Dict[str, FfmpegRecorder] = {}

        # Create recorders for each camera
        for camera in cameras_config:
            camera_uuid = camera["camera_uuid"]

            recorder = FfmpegRecorder(
                camera_uuid=camera_uuid,
                record_dir=self.record_dir,
                segment_duration_seconds=segment_duration_seconds,
                timezone_str=timezone_str,
                go2rtc_url=self.go2rtc_url,
            )

            self._recorders[camera_uuid] = recorder

    async def start_all(self) -> None:
        """Start recording for all cameras."""
        LOG.info("Starting ffmpeg recording for %d cameras", len(self._recorders))

        # Start all recorders concurrently
        tasks = []
        for camera_uuid, recorder in self._recorders.items():
            task = asyncio.create_task(
                recorder.start_recording(),
                name=f"ffmpeg-recorder-{camera_uuid}"
            )
            tasks.append(task)

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            LOG.info("Multi-camera ffmpeg recording cancelled")
            raise

    async def stop_all(self) -> None:
        """Stop recording for all cameras."""
        LOG.info("Stopping ffmpeg recording for all cameras")

        # Stop all recorders
        for recorder in self._recorders.values():
            recorder.stop_recording()

    def get_all_status(self) -> Dict[str, Dict[str, any]]:
        """Get status for all recorders."""
        return {
            camera_uuid: recorder.get_status()
            for camera_uuid, recorder in self._recorders.items()
        }
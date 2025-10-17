"""
Upload producer for SOMBA edge loop recording.

This module listens to Step-6 inference events and enqueues upload requests
for the time windows covered by detections. It handles deduplication to
ensure each camera minute is enqueued only once.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, Set

from ..events import AmqpPublisher
from ..core import EdgeConfig

LOG = logging.getLogger(__name__.split('.')[-1])


class UploadProducer:
    """
    Listens to inference events and produces upload requests.

    For each detection window [ts_start..ts_end], computes covering minutes
    and enqueues unique minute starts to the upload queue.
    """

    def __init__(self, config: EdgeConfig):
        self.config = config
        self.publisher = AmqpPublisher(config)
        self._edge_id = config.edge_id
        self._enqueued_minutes: Dict[str, Set[str]] = {}  # camera_uuid -> set of minute strings
        self._lock = asyncio.Lock()
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        """Start the upload producer."""
        LOG.info("Starting upload producer for edge_id=%s", self._edge_id)
        await self.publisher.connect()
        self._stop_event.clear()

    async def stop(self) -> None:
        """Stop the upload producer."""
        LOG.info("Stopping upload producer")
        self._stop_event.set()
        await self.publisher.close()

    async def handle_inference_event(self, inference_payload: Dict) -> None:
        """
        Handle an inference event and enqueue upload requests for covered minutes.

        Args:
            inference_payload: Inference event payload from Step-6 worker
        """
        if self._stop_event.is_set():
            return

        try:
            camera_uuid = inference_payload.get("camera_uuid")
            if not camera_uuid:
                LOG.warning("Inference event missing camera_uuid: %s", inference_payload)
                return

            # Extract detection window time
            frame_info = inference_payload.get("frame", {})
            frame_timestamp = frame_info.get("index", 0)

            # For now, we'll create a small window around the frame timestamp
            # In a more sophisticated implementation, we might track object
            # trajectories or use detection timing
            frame_time_str = inference_payload.get("ts_utc")
            if not frame_time_str:
                LOG.warning("Inference event missing timestamp: %s", inference_payload)
                return

            frame_time = datetime.fromisoformat(frame_time_str.replace("Z", "+00:00"))

            # Create a 2-minute window around the detection (1 minute before, 1 minute after)
            window_start = frame_time - timedelta(minutes=1)
            window_end = frame_time + timedelta(minutes=1)

            await self._enqueue_covering_minutes(camera_uuid, window_start, window_end)

        except Exception as exc:
            LOG.exception("Failed to handle inference event: %s", exc)

    async def _enqueue_covering_minutes(self, camera_uuid: str, t0: datetime, t1: datetime) -> None:
        """
        Enqueue upload requests for minutes covering the time window.

        Args:
            camera_uuid: Camera identifier
            t0: Start of time window
            t1: End of time window
        """
        async with self._lock:
            if camera_uuid not in self._enqueued_minutes:
                self._enqueued_minutes[camera_uuid] = set()

            # Calculate covering minutes (normalize to minute boundaries)
            start_minute = t0.replace(second=0, microsecond=0)
            end_minute = t1.replace(second=0, microsecond=0)

            current_minute = start_minute
            enqueued_count = 0

            while current_minute <= end_minute:
                minute_str = current_minute.strftime("%Y-%m-%dT%H:%M:00Z")

                # Check if already enqueued (deduplication)
                if minute_str not in self._enqueued_minutes[camera_uuid]:
                    await self._enqueue_upload_request(camera_uuid, current_minute)
                    self._enqueued_minutes[camera_uuid].add(minute_str)
                    enqueued_count += 1
                    LOG.debug(
                        "Enqueued upload request: %s/%s",
                        camera_uuid,
                        minute_str
                    )

                current_minute += timedelta(minutes=1)

            if enqueued_count > 0:
                LOG.info(
                    "Enqueued %d upload request(s) for camera %s covering %s to %s",
                    enqueued_count,
                    camera_uuid,
                    start_minute.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    end_minute.strftime("%Y-%m-%dT%H:%M:%SZ")
                )

    async def _enqueue_upload_request(self, camera_uuid: str, start_minute: datetime) -> None:
        """
        Enqueue a single upload request to the upload queue.

        Args:
            camera_uuid: Camera identifier
            start_minute: Start minute of the segment to upload
        """
        segment_start = start_minute.isoformat().replace("+00:00", "Z")
        segment_end = (start_minute + timedelta(minutes=1)).isoformat().replace("+00:00", "Z")

        upload_request = {
            "schema_version": "v1",
            "edge_id": self._edge_id,
            "camera_uuid": camera_uuid,
            "segment_start": segment_start,
            "segment_end": segment_end,
        }

        # Publish to video.upload.requests queue via soma.video exchange
        try:
            # Use the correct routing key as defined in RabbitMQ init
            routing_key = "video.upload.request"

            # Publish to video exchange which routes to upload queue
            await self.publisher.publish_video_event(routing_key, upload_request, camera_uuid)

            LOG.debug("Published upload request for %s/%s", camera_uuid, segment_start)

        except Exception as exc:
            LOG.error("Failed to publish upload request: %s", exc)

    async def enqueue_manual_upload(
        self,
        camera_uuid: str,
        start_time: datetime,
        end_time: datetime
    ) -> int:
        """
        Manually enqueue upload requests for a time window.

        Used by edge gateway for manual QC uploads.

        Args:
            camera_uuid: Camera identifier
            start_time: Start of upload window
            end_time: End of upload window

        Returns:
            Number of upload requests enqueued
        """
        if self._stop_event.is_set():
            return 0

        # Use the same logic as _enqueue_covering_minutes but without double-locking
        async with self._lock:
            if camera_uuid not in self._enqueued_minutes:
                self._enqueued_minutes[camera_uuid] = set()

            # Calculate covering minutes (normalize to minute boundaries)
            start_minute = start_time.replace(second=0, microsecond=0)
            end_minute = end_time.replace(second=0, microsecond=0)

            current_minute = start_minute
            enqueued_count = 0

            while current_minute <= end_minute:
                minute_str = current_minute.strftime("%Y-%m-%dT%H:%M:00Z")

                # Check if already enqueued (deduplication)
                if minute_str not in self._enqueued_minutes[camera_uuid]:
                    await self._enqueue_upload_request(camera_uuid, current_minute)
                    self._enqueued_minutes[camera_uuid].add(minute_str)
                    enqueued_count += 1
                    LOG.debug(
                        "Manually enqueued upload request: %s/%s",
                        camera_uuid,
                        minute_str
                    )

                current_minute += timedelta(minutes=1)

            if enqueued_count > 0:
                LOG.info(
                    "Manually enqueued %d upload request(s) for camera %s covering %s to %s",
                    enqueued_count,
                    camera_uuid,
                    start_minute.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    end_minute.strftime("%Y-%m-%dT%H:%M:%SZ")
                )

            return enqueued_count

    def get_enqueued_minutes_count(self, camera_uuid: str) -> int:
        """Get the number of enqueued minutes for a camera."""
        return len(self._enqueued_minutes.get(camera_uuid, set()))

    def clear_enqueued_minutes(self, camera_uuid: str, older_than_minutes: int = 60) -> int:
        """
        Clear old enqueued minutes to prevent memory buildup.

        Args:
            camera_uuid: Camera identifier
            older_than_minutes: Clear minutes older than this many minutes

        Returns:
            Number of minutes cleared
        """
        # This would need the current time to compare
        # For now, just clear all to prevent memory issues
        if camera_uuid in self._enqueued_minutes:
            count = len(self._enqueued_minutes[camera_uuid])
            self._enqueued_minutes[camera_uuid].clear()
            return count
        return 0

    async def handle_detection_batch(self, detection_payloads: list[Dict]) -> None:
        """
        Handle a batch of detection events efficiently.

        Args:
            detection_payloads: List of inference event payloads
        """
        if not detection_payloads:
            return

        # Group by camera to minimize lock contention
        camera_windows: Dict[str, list[tuple[datetime, datetime]]] = {}

        for payload in detection_payloads:
            try:
                camera_uuid = payload.get("camera_uuid")
                if not camera_uuid:
                    continue

                frame_time_str = payload.get("ts_utc")
                if not frame_time_str:
                    continue

                frame_time = datetime.fromisoformat(frame_time_str.replace("Z", "+00:00"))
                window_start = frame_time - timedelta(minutes=1)
                window_end = frame_time + timedelta(minutes=1)

                if camera_uuid not in camera_windows:
                    camera_windows[camera_uuid] = []
                camera_windows[camera_uuid].append((window_start, window_end))

            except Exception as exc:
                LOG.warning("Failed to process detection in batch: %s", exc)

        # Process each camera's windows
        for camera_uuid, windows in camera_windows.items():
            # Merge overlapping windows to minimize enqueues
            merged_windows = self._merge_time_windows(windows)

            for window_start, window_end in merged_windows:
                await self._enqueue_covering_minutes(camera_uuid, window_start, window_end)

    def _merge_time_windows(self, windows: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
        """
        Merge overlapping or adjacent time windows.

        Args:
            windows: List of (start, end) tuples

        Returns:
            List of merged (start, end) tuples
        """
        if not windows:
            return []

        # Sort windows by start time
        sorted_windows = sorted(windows, key=lambda w: w[0])

        merged = [sorted_windows[0]]

        for current_start, current_end in sorted_windows[1:]:
            last_start, last_end = merged[-1]

            # If windows overlap or are adjacent (within 1 minute), merge them
            if current_start <= last_end + timedelta(minutes=1):
                merged[-1] = (last_start, max(last_end, current_end))
            else:
                merged.append((current_start, current_end))

        return merged
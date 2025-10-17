"""
Upload worker for SOMBA edge loop recording.

This module consumes upload requests from the queue and uploads segments
to S3/MinIO using rclone with throttling and retries.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from ..events import AmqpPublisher
from ..segment_indexer.indexer import SegmentIndexer
from ..core import EdgeConfig

LOG = logging.getLogger(__name__.split('.')[-1])


class UploadWorker:
    """
    Consumes upload requests and uploads segments using rclone.

    Features:
    - Configurable bandwidth limits and concurrency
    - Retry logic with exponential backoff
    - Remote verification before upload (idempotency)
    - AMQP event publishing on successful uploads
    - Integration with segment indexer for file resolution
    """

    def __init__(
        self,
        config: EdgeConfig,
        indexer: SegmentIndexer,
        max_concurrent_uploads: int = 1,
        bandwidth_limit: Optional[str] = None,
    ):
        self.config = config
        self.indexer = indexer
        self.publisher = AmqpPublisher(config)
        self.max_concurrent_uploads = max_concurrent_uploads
        self.bandwidth_limit = bandwidth_limit
        self._edge_id = config.edge_id

        # Upload configuration from environment
        self.upload_enabled = os.getenv("SOMBA_UPLOAD_ENABLED", "true").lower() == "true"
        self.upload_dest = os.getenv("SOMBA_UPLOAD_DEST", "s3:somba-raw")
        self.upload_prefix = os.getenv("SOMBA_UPLOAD_PREFIX", f"edge/{self._edge_id}")
        self.upload_verify = os.getenv("SOMBA_UPLOAD_VERIFY", "etag")
        self.upload_retry_max = int(os.getenv("SOMBA_UPLOAD_RETRY_MAX", "0"))
        self.upload_retry_backoff = int(os.getenv("SOMBA_UPLOAD_RETRY_BACKOFF_S", "5"))

        # Upload state
        self._stop_event = asyncio.Event()
        self._active_uploads: Dict[str, asyncio.Task] = {}
        self._upload_semaphore = asyncio.Semaphore(max_concurrent_uploads)

    async def start(self) -> None:
        """Start the upload worker."""
        LOG.info(
            "Starting upload worker (enabled=%s, dest=%s, concurrency=%d, bandwidth=%s)",
            self.upload_enabled,
            self.upload_dest,
            self.max_concurrent_uploads,
            self.bandwidth_limit or "unlimited",
        )

        if self.upload_enabled:
            await self.publisher.connect()
            self._stop_event.clear()
        else:
            LOG.info("Upload disabled via SOMBA_UPLOAD_ENABLED=false")

    async def stop(self) -> None:
        """Stop the upload worker."""
        LOG.info("Stopping upload worker")
        self._stop_event.set()

        # Wait for active uploads to complete
        if self._active_uploads:
            LOG.info("Waiting for %d active uploads to complete", len(self._active_uploads))
            await asyncio.gather(*self._active_uploads.values(), return_exceptions=True)

        await self.publisher.close()

    async def process_upload_request(self, upload_request: Dict) -> bool:
        """
        Process a single upload request.

        Args:
            upload_request: Upload request payload

        Returns:
            True if upload succeeded, False otherwise
        """
        if not self.upload_enabled:
            LOG.debug("Upload disabled, ignoring request: %s", upload_request)
            return True  # Consider it successful to avoid retries

        camera_uuid = upload_request.get("camera_uuid")
        segment_start_str = upload_request.get("segment_start")

        if not camera_uuid or not segment_start_str:
            LOG.error("Invalid upload request: %s", upload_request)
            return False

        try:
            # Parse segment start time if it's a string
            if isinstance(segment_start_str, str):
                segment_start = datetime.fromisoformat(segment_start_str.replace("Z", "+00:00"))
            else:
                segment_start = segment_start_str

            # Get segment info from indexer
            segment = self.indexer.get_segment(camera_uuid, segment_start)
            if not segment:
                LOG.warning(
                    "Segment not found in indexer: %s/%s",
                    camera_uuid,
                    segment_start_str
                )
                return False

            return await self._upload_segment(segment, upload_request)

        except Exception as exc:
            LOG.exception("Failed to process upload request: %s", exc)
            return False

    async def _upload_segment(self, segment: Dict, upload_request: Dict) -> bool:
        """
        Upload a specific segment file.

        Args:
            segment: Segment metadata from indexer
            upload_request: Original upload request

        Returns:
            True if upload succeeded, False otherwise
        """
        camera_uuid = segment["camera_uuid"]
        file_path = segment["file_path"]
        start_minute = segment["start_minute_utc"]

        upload_key = self._generate_s3_key(camera_uuid, start_minute)
        upload_id = f"{camera_uuid}/{start_minute}"

        LOG.info(
            "Starting upload: %s -> %s (%d bytes)",
            file_path.name,
            upload_key,
            segment["file_size_bytes"]
        )

        # Check if already uploaded (idempotency)
        if await self._check_remote_exists(upload_key, segment):
            LOG.info("Segment already exists remotely: %s", upload_key)
            await self._emit_upload_success(segment, upload_request, upload_key)
            return True

        async with self._upload_semaphore:
            try:
                success = await self._upload_with_rclone(file_path, upload_key, segment)
                if success:
                    await self._emit_upload_success(segment, upload_request, upload_key)
                    return True
                else:
                    LOG.error("Upload failed: %s", upload_key)
                    return False

            except Exception as exc:
                LOG.exception("Upload failed with exception: %s", upload_key)
                return False

    def _generate_s3_key(self, camera_uuid: str, start_minute: datetime) -> str:
        """
        Generate S3 object key following the frozen contract.

        Format: <prefix>/<edge_id>/<camera_uuid>/<YYYY>/<MM>/<DD>/main/<camera_uuid>_<YYYYMMDD>T<HHMM>.mp4
        """
        prefix = self.upload_prefix.rstrip("/")

        # Handle prefix that might already contain edge_id
        if f"/{self._edge_id}" in prefix:
            # Edge ID already in prefix, use as-is
            base_path = prefix
        else:
            # Add edge_id to prefix
            base_path = f"{prefix}/{self._edge_id}"

        year = start_minute.strftime("%Y")
        month = start_minute.strftime("%m")
        day = start_minute.strftime("%d")
        timestamp = start_minute.strftime("%Y%m%dT%H%M")

        return f"{base_path}/{camera_uuid}/{year}/{month}/{day}/main/{camera_uuid}_{timestamp}.mp4"

    async def _check_remote_exists(self, upload_key: str, segment: Dict) -> bool:
        """
        Check if the object already exists remotely.

        Args:
            upload_key: S3 object key
            segment: Segment metadata

        Returns:
            True if object exists and matches, False otherwise
        """
        try:
            # Use rclone to check if remote object exists
            cmd = [
                "rclone",
                "lsjson",
                f"{self.upload_dest}/{upload_key}",
            ]

            result = await self._run_rclone_command(cmd, timeout=30)

            if result.returncode == 0:
                # Object exists, verify size/hash if needed
                remote_objects = json.loads(result.stdout)
                if remote_objects:
                    remote_obj = remote_objects[0]
                    remote_size = remote_obj.get("Size", 0)

                    if remote_size == segment["file_size_bytes"]:
                        LOG.debug("Remote object matches size: %s", upload_key)
                        return True
                    else:
                        LOG.warning(
                            "Remote object size mismatch: local=%d, remote=%d",
                            segment["file_size_bytes"],
                            remote_size
                        )

            return False

        except Exception as exc:
            LOG.warning("Failed to check remote existence: %s", exc)
            return False

    async def _upload_with_rclone(self, file_path: Path, upload_key: str, segment: Dict) -> bool:
        """
        Upload file using rclone with retry logic.

        Args:
            file_path: Local file to upload
            upload_key: Remote object key
            segment: Segment metadata

        Returns:
            True if upload succeeded, False otherwise
        """
        remote_path = f"{self.upload_dest}/{upload_key}"

        # Build rclone command
        cmd = [
            "rclone",
            "copyto",
            str(file_path),
            remote_path,
        ]

        # Add bandwidth limit if specified
        if self.bandwidth_limit:
            cmd.extend(["--bwlimit", self.bandwidth_limit])

        # Add verification
        if self.upload_verify == "sha256":
            cmd.extend(["--checksum"])
        elif self.upload_verify == "etag":
            cmd.extend(["--check-first"])  # Simpler verification

        # Add progress for large files
        if segment["file_size_bytes"] > 50 * 1024 * 1024:  # 50MB+
            cmd.extend(["--progress"])

        # Retry logic
        for attempt in range(self.upload_retry_max + 1):
            try:
                if attempt > 0:
                    backoff = self.upload_retry_backoff * (2 ** (attempt - 1))
                    LOG.info(
                        "Upload attempt %d/%d for %s (retrying in %ds)",
                        attempt + 1,
                        self.upload_retry_max + 1,
                        upload_key,
                        backoff
                    )
                    await asyncio.sleep(backoff)

                LOG.debug("Running rclone command: %s", " ".join(cmd))

                # Calculate timeout based on file size (1 min per 10MB, max 30 min)
                size_mb = segment["file_size_bytes"] / (1024 * 1024)
                timeout = min(1800, max(300, int(size_mb * 6)))  # 5s per MB, 5-30 min

                result = await self._run_rclone_command(cmd, timeout=timeout)

                if result.returncode == 0:
                    LOG.info("Upload completed successfully: %s", upload_key)
                    return True
                else:
                    LOG.error(
                        "Upload failed (attempt %d): %s - %s",
                        attempt + 1,
                        upload_key,
                        result.stderr or result.stdout
                    )

            except asyncio.TimeoutError:
                LOG.error(
                    "Upload timeout (attempt %d): %s",
                    attempt + 1,
                    upload_key
                )
            except Exception as exc:
                LOG.error(
                    "Upload exception (attempt %d): %s - %s",
                    attempt + 1,
                    upload_key,
                    exc
                )

        return False

    async def _run_rclone_command(
        self,
        cmd: list[str],
        timeout: int = 300,
    ) -> subprocess.CompletedProcess:
        """
        Run rclone command asynchronously.

        Args:
            cmd: Command to run
            timeout: Timeout in seconds

        Returns:
            Completed process result

        Raises:
            asyncio.TimeoutError: If command times out
        """
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout,
            )

            return subprocess.CompletedProcess(
                args=cmd,
                returncode=process.returncode,
                stdout=stdout.decode("utf-8", errors="replace"),
                stderr=stderr.decode("utf-8", errors="replace"),
            )

        except asyncio.TimeoutError:
            # Kill the process on timeout
            try:
                process.kill()
                await process.wait()
            except:
                pass
            raise

    async def _emit_upload_success(
        self,
        segment: Dict,
        upload_request: Dict,
        upload_key: str,
    ) -> None:
        """
        Emit AMQP event for successful upload.

        Args:
            segment: Segment metadata
            upload_request: Original upload request
            upload_key: S3 object key
        """
        try:
            # Calculate SHA256 if not already present
            sha256_hash = segment.get("sha256_hash")
            if not sha256_hash and segment["file_path"].exists():
                sha256_hash = await self._calculate_sha256(segment["file_path"])

            uploaded_event = {
                "schema_version": "v1",
                "ts_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "edge_id": self._edge_id,
                "camera_uuid": segment["camera_uuid"],
                "segment_start": upload_request["segment_start"],
                "segment_end": upload_request["segment_end"],
                "object_key": upload_key,
                "sha256": sha256_hash,
                "size_bytes": segment["file_size_bytes"],
            }

            # Publish to somba.video exchange with routing key
            routing_key = f"video.segment.uploaded.{self._edge_id}.{segment['camera_uuid']}"

            await self.publisher.publish_video_event(
                routing_key,
                uploaded_event,
                camera_uuid=segment["camera_uuid"],
            )

            LOG.info(
                "Published upload success event: %s -> %s",
                segment["camera_uuid"],
                upload_key
            )

        except Exception as exc:
            LOG.error("Failed to publish upload success event: %s", exc)

    async def _calculate_sha256(self, file_path: Path) -> str:
        """Calculate SHA256 hash of a file."""
        import hashlib

        def _calc_hash() -> str:
            sha256 = hashlib.sha256()
            try:
                with open(file_path, "rb") as f:
                    for chunk in iter(lambda: f.read(8192), b""):
                        sha256.update(chunk)
                return sha256.hexdigest()
            except (OSError, IOError):
                return ""

        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _calc_hash)

    async def get_upload_statistics(self) -> Dict:
        """Get upload worker statistics."""
        return {
            "upload_enabled": self.upload_enabled,
            "upload_destination": self.upload_dest,
            "upload_prefix": self.upload_prefix,
            "max_concurrent_uploads": self.max_concurrent_uploads,
            "bandwidth_limit": self.bandwidth_limit,
            "active_uploads": len(self._active_uploads),
            "upload_semaphore_available": self._upload_semaphore._value,
        }

    def is_healthy(self) -> bool:
        """Check if the upload worker is healthy."""
        if not self.upload_enabled:
            return True  # Disabled is considered healthy

        # Check if we're not stuck
        return not self._stop_event.is_set()
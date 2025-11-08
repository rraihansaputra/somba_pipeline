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

    def _generate_detection_s3_key(self, camera_uuid: str, event_id: str) -> str:
        """
        Generate S3 object key for detection frames following the specification.

        Format: <prefix>/<edge_id>/<camera_uuid>/detections/YYYY/MM/DD/<event_id>.jpg

        Args:
            camera_uuid: Camera identifier (e.g., "cam-abc123")
            event_id: Event ID with timestamp (e.g., "cam-abc_20251031T143052123_a4f9")

        Returns:
            S3 object key string

        Raises:
            ValueError: If event_id format is invalid
        """
        # Parse timestamp from event_id format: cam-abc_20251031T143052123_a4f9
        # Extract the timestamp part (middle component)
        try:
            # Split from right, assuming timestamp and random are last 2 parts
            # This handles camera_uuid containing underscores (e.g., "cam_front_left")
            parts = event_id.rsplit('_', 2)
            if len(parts) != 3:
                raise ValueError(f"Invalid event_id format: {event_id}")

            timestamp_part = parts[1]  # e.g., "20251031T143052123"

            # Parse timestamp to get date components
            timestamp_dt = datetime.strptime(timestamp_part, "%Y%m%dT%H%M%S%f")

        except ValueError as exc:
            # Re-raise ValueError with more specific message
            if "does not match format" in str(exc):
                raise ValueError(f"Invalid event_id format: {event_id}") from exc
            raise ValueError(f"Failed to parse event_id '{event_id}': {exc}") from exc
        except IndexError as exc:
            raise ValueError(f"Invalid event_id format: {event_id}") from exc

        prefix = self.upload_prefix.rstrip("/")

        # Handle prefix that might already contain edge_id
        if f"/{self._edge_id}" in prefix:
            base_path = prefix
        else:
            base_path = f"{prefix}/{self._edge_id}"

        # Format date components from parsed timestamp
        year = timestamp_dt.strftime("%Y")
        month = timestamp_dt.strftime("%m")
        day = timestamp_dt.strftime("%d")

        # Return S3 key for detection frame
        return f"{base_path}/{camera_uuid}/detections/{year}/{month}/{day}/{event_id}.jpg"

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

    async def _upload_file_with_rclone(self, local_path: Path, s3_key: str) -> bool:
        """
        Upload a single file to S3 using rclone with existing infrastructure.

        This helper method reuses the existing rclone infrastructure, bandwidth limiting,
        and retry logic from the video segment upload functionality.

        Args:
            local_path: Local file path to upload
            s3_key: S3 object key (destination path)

        Returns:
            True if upload succeeded, False otherwise
        """
        remote_path = f"{self.upload_dest}/{s3_key}"
        file_size = local_path.stat().st_size if local_path.exists() else 0

        LOG.info(
            "Starting file upload: %s -> %s (%d bytes)",
            local_path.name,
            s3_key,
            file_size
        )

        # Build rclone command using existing infrastructure
        cmd = [
            "rclone",
            "copyto",
            str(local_path),
            remote_path,
        ]

        # Add bandwidth limit if specified (reuse existing config)
        if self.bandwidth_limit:
            cmd.extend(["--bwlimit", self.bandwidth_limit])

        # Add verification (reuse existing config)
        if self.upload_verify == "sha256":
            cmd.extend(["--checksum"])
        elif self.upload_verify == "etag":
            cmd.extend(["--check-first"])

        # Add progress for larger files (same logic as segment uploads)
        if file_size > 50 * 1024 * 1024:  # 50MB+
            cmd.extend(["--progress"])

        # Retry logic using existing configuration
        for attempt in range(self.upload_retry_max + 1):
            try:
                if attempt > 0:
                    backoff = self.upload_retry_backoff * (2 ** (attempt - 1))
                    LOG.info(
                        "File upload attempt %d/%d for %s (retrying in %ds)",
                        attempt + 1,
                        self.upload_retry_max + 1,
                        s3_key,
                        backoff
                    )
                    await asyncio.sleep(backoff)

                LOG.debug("Running rclone command: %s", " ".join(cmd))

                # Calculate timeout based on file size (reuse existing logic)
                size_mb = file_size / (1024 * 1024)
                timeout = min(1800, max(300, int(size_mb * 6)))  # 5s per MB, 5-30 min

                result = await self._run_rclone_command(cmd, timeout=timeout)

                if result.returncode == 0:
                    LOG.info("File upload completed successfully: %s", s3_key)
                    return True
                else:
                    LOG.error(
                        "File upload failed (attempt %d): %s - %s",
                        attempt + 1,
                        s3_key,
                        result.stderr or result.stdout
                    )

            except asyncio.TimeoutError:
                LOG.error(
                    "File upload timeout (attempt %d): %s",
                    attempt + 1,
                    s3_key
                )
            except Exception as exc:
                LOG.error(
                    "File upload exception (attempt %d): %s - %s",
                    attempt + 1,
                    s3_key,
                    exc
                )

        return False

    async def _upload_detection_frame(self, jpg_path: Path, json_path: Path) -> bool:
        """
        Upload detection frame (JPEG + JSON) to S3 atomically.

        This method uploads both the JPEG frame and its corresponding JSON metadata
        to S3. The upload is atomic - both files must succeed or neither is considered
        successfully uploaded. If JPEG upload fails, JSON upload is skipped. If JSON
        upload fails after successful JPEG upload, a warning is logged.

        Args:
            jpg_path: Path to JPEG frame file
            json_path: Path to JSON metadata file

        Returns:
            True if both files uploaded successfully, False otherwise
        """
        if not jpg_path.exists():
            LOG.error("JPEG file does not exist: %s", jpg_path)
            return False

        if not json_path.exists():
            LOG.error("JSON file does not exist: %s", json_path)
            return False

        # Extract camera_uuid and event_id from filename
        try:
            event_id = jpg_path.stem
            # Split from right, assuming timestamp and random are last 2 parts
            # This handles camera_uuid containing underscores (e.g., "cam_front_left")
            parts = event_id.rsplit('_', 2)
            if len(parts) != 3:
                LOG.error("Invalid event_id format in filename: %s", event_id)
                return False

            camera_uuid = parts[0]

        except (ValueError, IndexError) as exc:
            LOG.error("Failed to extract camera_uuid and event_id from paths: %s", exc)
            return False

        # Generate S3 keys for both files
        try:
            jpg_s3_key = self._generate_detection_s3_key(camera_uuid, event_id)
            json_s3_key = jpg_s3_key.replace('.jpg', '.json')
        except ValueError as exc:
            LOG.error("Failed to generate S3 keys: %s", exc)
            return False

        LOG.info(
            "Starting detection frame upload: %s -> %s",
            event_id,
            jpg_s3_key
        )

        # Upload JPEG first (primary file)
        jpg_success = await self._upload_file_with_rclone(jpg_path, jpg_s3_key)
        if not jpg_success:
            LOG.error("JPEG upload failed, skipping JSON upload: %s", event_id)
            return False

        # Upload JSON metadata (secondary file)
        json_success = await self._upload_file_with_rclone(json_path, json_s3_key)
        if not json_success:
            # JPEG was uploaded but JSON failed - this is a failed upload
            # Both files must succeed for atomic upload requirement
            LOG.error(
                "JSON upload failed after successful JPEG upload: %s (JPEG uploaded, JSON failed) - upload failed, will retry",
                event_id
            )
            # Return False since the upload is not complete without both files
            return False

        LOG.info(
            "Detection frame upload completed successfully: %s (JPEG + JSON)",
            event_id
        )
        return True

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
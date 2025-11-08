from __future__ import annotations
import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


class FrameCapturer:
    """Captures detection frames and saves them as JPEG with metadata."""

    def __init__(self, base_dir: Path, jpeg_quality: int = 85):
        """
        Initialize frame capturer.

        Args:
            base_dir: Base directory for detection frames
            jpeg_quality: JPEG quality (1-100), default 85
        """
        self.base_dir = base_dir
        self.jpeg_quality = jpeg_quality

    def _validate_camera_uuid(self, camera_uuid: str) -> None:
        """
        Validate camera_uuid to prevent path traversal attacks.

        SECURITY: This method prevents path traversal attacks by ensuring camera_uuid
        contains only safe characters (alphanumeric, dash, underscore) and no path
        traversal sequences.

        Args:
            camera_uuid: Camera identifier to validate

        Raises:
            ValueError: If camera_uuid contains unsafe characters or path traversal sequences
        """
        if not isinstance(camera_uuid, str):
            raise ValueError(f"camera_uuid must be string, got {type(camera_uuid)}")

        # Prevent path traversal sequences
        if '..' in camera_uuid:
            raise ValueError(f"Invalid camera_uuid: contains path traversal sequence '..': {camera_uuid}")

        # Prevent path separators that could be used for traversal
        if '/' in camera_uuid or '\\' in camera_uuid:
            raise ValueError(f"Invalid camera_uuid: contains path separators: {camera_uuid}")

        # Reasonable length limits to prevent path length issues
        if len(camera_uuid) == 0:
            raise ValueError("Invalid camera_uuid: cannot be empty")

        if len(camera_uuid) > 100:
            raise ValueError(f"Invalid camera_uuid: too long (max 100 chars): {camera_uuid}")

        # Prevent hidden files/directories
        if camera_uuid.startswith('.'):
            raise ValueError(f"Invalid camera_uuid: starts with dot (hidden file): {camera_uuid}")

        # Validate format: alphanumeric, dash, underscore only
        if not re.match(r'^[a-zA-Z0-9_-]+$', camera_uuid):
            raise ValueError(f"Invalid camera_uuid format: only alphanumeric, dash, underscore allowed: {camera_uuid}")

    def generate_event_id(self, camera_uuid: str, timestamp: datetime) -> str:
        """
        Generate unique event ID: <camera_uuid>_<timestamp_ms>_<random>

        Args:
            camera_uuid: Camera identifier
            timestamp: UTC timestamp

        Returns:
            Event ID string in format: <camera_uuid>_<timestamp_ms>_<random_hex>

        Example:
            cam-abc123_20251031T143052123_a4f9
        """
        ts_str = timestamp.strftime("%Y%m%dT%H%M%S") + f"{timestamp.microsecond // 1000:03d}"
        random_suffix = secrets.token_hex(2)  # 4-char hex
        return f"{camera_uuid}_{ts_str}_{random_suffix}"

    def save_frame(
        self,
        camera_uuid: str,
        frame_bgr: np.ndarray,
        detections: List[Dict[str, Any]],
        metadata: Dict[str, Any]
    ) -> Tuple[Path, str]:
        """
        Save detection frame and metadata to disk.

        Args:
            camera_uuid: Camera identifier
            frame_bgr: Frame as numpy BGR array
            detections: List of detection dictionaries
            metadata: Metadata dictionary

        Returns:
            Tuple of (jpg_path, event_id)

        Raises:
            IOError: If JPEG saving fails
            OSError: If directory creation fails
            ValueError: If frame is invalid
        """
        # Validate inputs
        if not isinstance(frame_bgr, np.ndarray):
            raise ValueError("frame_bgr must be numpy array")
        if frame_bgr.size == 0:
            raise ValueError("frame_bgr cannot be empty")
        if len(frame_bgr.shape) != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must be BGR array with shape (H, W, 3)")
        if not isinstance(detections, list):
            raise ValueError("detections must be list")
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be dict")

        # SECURITY: Validate camera_uuid to prevent path traversal attacks
        self._validate_camera_uuid(camera_uuid)

        timestamp = datetime.now(timezone.utc)
        event_id = self.generate_event_id(camera_uuid, timestamp)

        # Build directory structure: <camera>/<YYYY>/<MM>/<DD>/
        date_path = self.base_dir / camera_uuid / timestamp.strftime("%Y/%m/%d")
        date_path.mkdir(parents=True, exist_ok=True)

        # Save JPEG
        jpg_path = date_path / f"{event_id}.jpg"
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        success = cv2.imwrite(str(jpg_path), frame_bgr, encode_params)

        if not success:
            raise IOError(f"Failed to save JPEG: {jpg_path}")

        # Save metadata JSON
        json_path = date_path / f"{event_id}.json"
        metadata_with_frame = {
            **metadata,
            "detections": detections,  # Use detections parameter instead of metadata's detections
            "event_id": event_id,
            "frame_file": jpg_path.name,
            "local_path": str(jpg_path),
        }

        with open(json_path, 'w') as f:
            json.dump(metadata_with_frame, f, indent=2)

        return jpg_path, event_id
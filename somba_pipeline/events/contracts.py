"""
Frozen AMQP contract definitions for the SOMBA edge pipeline.
"""
from __future__ import annotations

from typing import Final

SCHEMA_VERSION: Final[str] = "v1"

STATUS_EXCHANGE: Final[str] = "somba.events.status"
INFERENCE_EXCHANGE: Final[str] = "somba.events.inference"
VIDEO_EXCHANGE: Final[str] = "somba.video"
DETECTIONS_EXCHANGE: Final[str] = "somba.detections"

# Upload queue (direct, durable)
UPLOAD_QUEUE: Final[str] = "video.upload.requests"


def status_edge_routing_key(edge_id: str) -> str:
    return f"status.edge.{edge_id}"


def status_camera_routing_key(edge_id: str, camera_uuid: str) -> str:
    return f"status.camera.{edge_id}.{camera_uuid}"


def inference_routing_key(edge_id: str, camera_uuid: str) -> str:
    return f"inference.{edge_id}.{camera_uuid}"


def video_segment_uploaded_routing_key(edge_id: str, camera_uuid: str) -> str:
    return f"video.segment.uploaded.{edge_id}.{camera_uuid}"


def upload_request_routing_key(edge_id: str, camera_uuid: str) -> str:
    return f"video.upload.request.{edge_id}.{camera_uuid}"


def detection_frame_uploaded_routing_key(edge_id: str, camera_uuid: str) -> str:
    return f"detection.frame.uploaded.{edge_id}.{camera_uuid}"


STATUS_STATES: Final[set[str]] = {"up", "down", "connecting", "error"}


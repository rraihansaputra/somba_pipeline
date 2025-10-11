"""
Frozen AMQP contract definitions for the SOMBA edge pipeline.
"""
from __future__ import annotations

from typing import Final

SCHEMA_VERSION: Final[str] = "v1"

STATUS_EXCHANGE: Final[str] = "somba.events.status"
INFERENCE_EXCHANGE: Final[str] = "somba.events.inference"


def status_edge_routing_key(edge_id: str) -> str:
    return f"status.edge.{edge_id}"


def status_camera_routing_key(edge_id: str, camera_uuid: str) -> str:
    return f"status.camera.{edge_id}.{camera_uuid}"


def inference_routing_key(edge_id: str, camera_uuid: str) -> str:
    return f"inference.{edge_id}.{camera_uuid}"


STATUS_STATES: Final[set[str]] = {"up", "down", "connecting", "error"}


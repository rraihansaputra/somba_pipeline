"""AMQP event publishing helpers for the SOMBA edge pipeline."""

from .contracts import (
    SCHEMA_VERSION,
    STATUS_EXCHANGE,
    INFERENCE_EXCHANGE,
    DETECTIONS_EXCHANGE,
    STATUS_STATES,
    status_edge_routing_key,
    status_camera_routing_key,
    inference_routing_key,
    detection_frame_uploaded_routing_key,
)
from .publisher import AmqpPublisher, PublishError

__all__ = [
    "SCHEMA_VERSION",
    "STATUS_EXCHANGE",
    "INFERENCE_EXCHANGE",
    "DETECTIONS_EXCHANGE",
    "STATUS_STATES",
    "status_edge_routing_key",
    "status_camera_routing_key",
    "inference_routing_key",
    "detection_frame_uploaded_routing_key",
    "AmqpPublisher",
    "PublishError",
]


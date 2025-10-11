from __future__ import annotations

from dataclasses import dataclass

from aiohttp import web
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    REGISTRY,
    generate_latest,
)


@dataclass(slots=True)
class MetricsRegistry:
    """
    Wrapper around Prometheus collectors used by the edge worker.
    """

    rtsp_frames_total: Counter
    rtsp_reconnects_total: Counter
    inference_frames_total: Counter
    inference_latency_ms: Histogram
    amqp_publish_total: Counter
    build_info: Gauge

    def record_rtsp_frame(self, camera_uuid: str) -> None:
        self.rtsp_frames_total.labels(camera_uuid=camera_uuid).inc()

    def record_rtsp_reconnect(self, camera_uuid: str) -> None:
        self.rtsp_reconnects_total.labels(camera_uuid=camera_uuid).inc()

    def record_inference_frame(self, camera_uuid: str, latency_ms: float | None = None) -> None:
        self.inference_frames_total.labels(camera_uuid=camera_uuid).inc()
        if latency_ms is not None:
            self.inference_latency_ms.labels(camera_uuid=camera_uuid).observe(latency_ms)

    def record_amqp_publish(self, exchange: str, result: str) -> None:
        self.amqp_publish_total.labels(exchange=exchange, result=result).inc()

    def set_build_info(self, version: str, accel: str) -> None:
        self.build_info.labels(version=version, accel=accel).set(1)


def create_metrics_registry() -> MetricsRegistry:
    registry = MetricsRegistry(
        rtsp_frames_total=Counter(
            "somba_rtsp_frames_total",
            "Total RTSP frames ingested per camera",
            ("camera_uuid",),
            registry=REGISTRY,
        ),
        rtsp_reconnects_total=Counter(
            "somba_rtsp_reconnects_total",
            "Total RTSP reconnect attempts per camera",
            ("camera_uuid",),
            registry=REGISTRY,
        ),
        inference_frames_total=Counter(
            "somba_inference_frames_total",
            "Total frames processed by the inference pipeline per camera",
            ("camera_uuid",),
            registry=REGISTRY,
        ),
        inference_latency_ms=Histogram(
            "somba_inference_latency_ms",
            "Inference latency per camera in milliseconds",
            ("camera_uuid",),
            buckets=(5, 10, 20, 50, 100, 200, 400, 800, 1600),
            registry=REGISTRY,
        ),
        amqp_publish_total=Counter(
            "somba_amqp_publish_total",
            "AMQP publish attempts grouped by exchange and result",
            ("exchange", "result"),
            registry=REGISTRY,
        ),
        build_info=Gauge(
            "somba_build_info",
            "Build metadata for the running worker",
            ("version", "accel"),
            registry=REGISTRY,
        ),
    )
    return registry


METRICS = create_metrics_registry()


async def metrics_handler(_request: web.Request) -> web.Response:
    payload = generate_latest(REGISTRY)
    return web.Response(body=payload, headers={"Content-Type": CONTENT_TYPE_LATEST})

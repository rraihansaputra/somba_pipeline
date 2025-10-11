from __future__ import annotations

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from prometheus_client import CONTENT_TYPE_LATEST

from somba_pipeline.health import HealthReporter, health_handler
from somba_pipeline.metrics import METRICS, metrics_handler


@pytest.mark.asyncio
async def test_health_handler_returns_healthy_snapshot() -> None:
    reporter = HealthReporter("edge-demo")
    reporter.set_roboflow(True, "roboflow ready")
    reporter.set_amqp(True, "amqp connected")
    reporter.set_camera_state(
        "cam-1",
        "up",
        reason="stream stable",
        last_frame_ts="2025-01-01T00:00:00Z",
        fps_in=12.0,
        fps_inferred=5.0,
    )

    app = web.Application()
    app["health_reporter"] = reporter
    request = make_mocked_request("GET", "/healthz", app=app)

    response = await health_handler(request)
    assert response.status == 200
    payload = json.loads(response.text)
    assert payload["ok"] is True
    cameras = payload["components"]["cameras"]
    assert cameras["cam-1"]["state"] == "up"
    assert cameras["cam-1"]["fps_in"] == 12.0
    assert cameras["cam-1"]["fps_inferred"] == 5.0


@pytest.mark.asyncio
async def test_health_handler_returns_unhealthy_on_camera_error() -> None:
    reporter = HealthReporter("edge-demo")
    reporter.set_roboflow(True, "roboflow ready")
    reporter.set_amqp(True, "amqp connected")
    reporter.set_camera_state("cam-1", "error", reason="rtsp failure")

    app = web.Application()
    app["health_reporter"] = reporter
    request = make_mocked_request("GET", "/healthz", app=app)

    response = await health_handler(request)
    assert response.status == 503
    payload = json.loads(response.text)
    assert payload["ok"] is False
    assert any("camera:cam-1" in reason for reason in payload["reasons"])


@pytest.mark.asyncio
async def test_metrics_handler_uses_prometheus_content_type() -> None:
    # Touch a metric so the payload is non-empty.
    METRICS.record_amqp_publish("somba.events.status", "ok")

    request = make_mocked_request("GET", "/metrics")
    response = await metrics_handler(request)
    assert response.status == 200
    assert response.headers["Content-Type"] == CONTENT_TYPE_LATEST
    body = response.body.decode("utf-8")
    assert "somba_amqp_publish_total" in body

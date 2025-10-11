from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from aiohttp import web

from .core import ConfigError, EdgeConfig, format_config_report, load_edge_config
from .events import (
    AmqpPublisher,
    INFERENCE_EXCHANGE,
    STATUS_EXCHANGE,
    PublishError,
    inference_routing_key,
    status_camera_routing_key,
    status_edge_routing_key,
)
from .health import HealthReporter, health_handler
from .metrics import METRICS, metrics_handler


LOG = logging.getLogger("somba.worker")


class EdgeWorker:
    """
    Main worker orchestrator.  The implementation is layered to make it easy
    to exercise specific behaviours (config validation, smoke publishing,
    full pipeline) independently during staged development.
    """

    def __init__(self, config: EdgeConfig):
        self.config = config
        self.metrics = METRICS
        self.health = HealthReporter(config.edge_id)
        for camera in config.cameras.cameras:
            self.health.set_camera_state(
                camera_uuid=camera["camera_uuid"],
                state="connecting",
                reason="pipeline not initialised",
            )
        self.metrics.set_build_info(
            version=f"somba_pipeline@{config.package_version}",
            accel=config.roboflow.accel,
        )
        self._stop_event = asyncio.Event()
        self._app = web.Application()
        self._app["health_reporter"] = self.health
        self._app.add_routes(
            [
                web.get("/metrics", metrics_handler),
                web.get("/healthz", health_handler),
            ]
        )
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None

    async def run(self) -> None:
        await self._start_http()
        LOG.info(
            "Worker ready on edge_id=%s listening for metrics on port %s",
            self.config.edge_id,
            self.config.metrics_port,
        )
        try:
            await self._stop_event.wait()
        except asyncio.CancelledError:
            self._stop_event.set()
            raise
        finally:
            await self._shutdown_http()
            LOG.info("Worker shutdown complete.")

    def request_stop(self) -> None:
        if not self._stop_event.is_set():
            self._stop_event.set()

    async def _start_http(self) -> None:
        if self._runner is not None:
            return
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(
            self._runner,
            host="0.0.0.0",
            port=self.config.metrics_port,
        )
        await self._site.start()

    async def _shutdown_http(self) -> None:
        if self._site is not None:
            await self._site.stop()
            self._site = None
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None


async def _run_smoke_publish(config: EdgeConfig) -> None:
    now = datetime.now(timezone.utc)
    ts = now.isoformat().replace("+00:00", "Z")
    cameras = config.cameras.cameras

    camera_statuses: list[Dict[str, Any]] = [
        {
            "camera_uuid": cam["camera_uuid"],
            "state": "up",
            "last_frame_ts": ts,
            "fps_in": 12.3,
            "fps_inferred": 5.2,
        }
        for cam in cameras
    ]

    heartbeat = {
        "schema_version": "v1",
        "ts_utc": ts,
        "edge": {
            "edge_id": config.edge_id,
            "hostname": config.hostname,
            "version": f"somba_pipeline@{config.package_version}",
        },
        "pipeline": {
            "roboflow": {
                "workspace": config.roboflow.workspace,
                "workflow_id": config.roboflow.workflow_id,
            },
            "accel": config.roboflow.accel,
            "uptime_s": 0,
        },
        "amqp": {"state": "up"},
        "cameras": camera_statuses,
    }

    async with AmqpPublisher(config) as publisher:
        heartbeat_routing_key = status_edge_routing_key(config.edge_id)
        try:
            await publisher.publish_status(heartbeat_routing_key, heartbeat)
        except PublishError:
            METRICS.record_amqp_publish(STATUS_EXCHANGE, "fail")
            LOG.exception("Failed to publish heartbeat to %s", heartbeat_routing_key)
            raise
        else:
            METRICS.record_amqp_publish(STATUS_EXCHANGE, "ok")
            LOG.info("Published heartbeat to %s", heartbeat_routing_key)

        for status in camera_statuses:
            routing_key = status_camera_routing_key(config.edge_id, status["camera_uuid"])
            payload = dict(heartbeat)
            payload["cameras"] = [status]
            try:
                await publisher.publish_status(routing_key, payload)
            except PublishError:
                METRICS.record_amqp_publish(STATUS_EXCHANGE, "fail")
                LOG.exception("Failed to publish camera status to %s", routing_key)
                raise
            else:
                METRICS.record_amqp_publish(STATUS_EXCHANGE, "ok")
                LOG.info("Published camera status to %s", routing_key)

        for idx, cam in enumerate(cameras, start=1):
            camera_uuid = cam["camera_uuid"]
            inference_route = inference_routing_key(config.edge_id, camera_uuid)
            inference_payload = {
                "schema_version": "v1",
                "ts_utc": ts,
                "edge_id": config.edge_id,
                "camera_uuid": camera_uuid,
                "frame": {"w": 1920, "h": 1080, "fps": 12.0, "index": idx},
                "detections": [
                    {
                        "label": "person",
                        "conf": 0.91,
                        "bbox_xywh_norm": {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
                        "zone": "demo",
                        "track_id": f"track-{idx}",
                    }
                ],
                "pipeline": {
                    "roboflow": {"workflow_id": config.roboflow.workflow_id},
                    "accel": config.roboflow.accel,
                },
            }
            try:
                await publisher.publish_inference(
                    inference_route,
                    inference_payload,
                    camera_uuid=camera_uuid,
                )
            except PublishError:
                METRICS.record_amqp_publish(INFERENCE_EXCHANGE, "fail")
                LOG.exception("Failed to publish inference message to %s", inference_route)
                raise
            else:
                METRICS.record_amqp_publish(INFERENCE_EXCHANGE, "ok")
                LOG.info("Published inference message to %s", inference_route)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s - %(name)s - %(message)s",
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SOMBA edge worker (manual config, Roboflow-only)",
    )
    parser.add_argument(
        "--dry-config",
        action="store_true",
        help="Load configuration, emit the config report, and exit",
    )
    parser.add_argument(
        "--smoke-publish",
        action="store_true",
        help="Publish synthetic status and inference envelopes to RabbitMQ and exit",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    try:
        config = load_edge_config()
    except ConfigError as exc:
        print(f"[somba] configuration error: {exc}", file=sys.stderr)
        return 2

    _configure_logging(config.log_level)
    LOG.info("\n%s", format_config_report(config))

    if args.dry_config:
        LOG.info("Dry config validation complete; exiting as requested.")
        return 0

    if args.smoke_publish:
        LOG.info("Running smoke publish mode")
        try:
            asyncio.run(_run_smoke_publish(config))
        except Exception:
            LOG.exception("Smoke publish failed")
            return 1
        return 0

    worker = EdgeWorker(config)
    try:
        asyncio.run(worker.run())
    except KeyboardInterrupt:
        LOG.info("Received shutdown signal")
    except Exception:
        LOG.exception("Worker terminated with an unexpected error")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import argparse
import asyncio
import contextlib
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
        self.health.set_roboflow(True, "roboflow configuration loaded")
        self.health.set_amqp(False, "amqp connection not yet established")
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
        self._amqp_retry_seconds = max(2.0, min(30.0, config.shovel.reconnect_ms / 1000))
        self._publisher = AmqpPublisher(config)
        self._background_tasks: list[asyncio.Task[None]] = []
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
        await self.start()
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
            await self.stop()
            LOG.info("Worker shutdown complete.")

    def request_stop(self) -> None:
        if not self._stop_event.is_set():
            self._stop_event.set()

    @property
    def publisher(self) -> AmqpPublisher:
        return self._publisher

    async def start(self) -> None:
        if self._stop_event.is_set():
            self._stop_event.clear()
        self.health.set_amqp(False, "amqp connection not yet established")
        await self._start_http()
        if not any(task.get_name() == "amqp-monitor" for task in self._background_tasks):
            task = asyncio.create_task(self._amqp_monitor_loop(), name="amqp-monitor")
            self._background_tasks.append(task)

    async def stop(self) -> None:
        self.health.set_amqp(False, "worker stopping")
        for task in list(self._background_tasks):
            task.cancel()
        for task in list(self._background_tasks):
            with contextlib.suppress(asyncio.CancelledError):
                await task
            self._background_tasks.remove(task)
        await self._publisher.close()
        await self._shutdown_http()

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

    async def _amqp_monitor_loop(self) -> None:
        LOG.info(
            "Starting AMQP monitor (host=%s port=%s vhost=%s retry=%.1fs)",
            self.config.amqp.host,
            self.config.amqp.port,
            self.config.amqp.vhost,
            self._amqp_retry_seconds,
        )
        try:
            while not self._stop_event.is_set():
                try:
                    await self._publisher.connect()
                except PublishError as exc:
                    msg = f"amqp connection failed: {exc}"
                    LOG.warning("%s", msg)
                    self.health.set_amqp(False, msg)
                    triggered = await self._wait_for_stop(self._amqp_retry_seconds)
                    if triggered:
                        break
                    continue

                self.health.set_amqp(True, "amqp connected")
                LOG.info("AMQP connection established to %s:%s", self.config.amqp.host, self.config.amqp.port)

                try:
                    while not self._stop_event.is_set():
                        triggered = await self._wait_for_stop(self._amqp_retry_seconds)
                        if triggered:
                            break
                        if not self._publisher.is_connected:
                            LOG.warning("AMQP connection lost; attempting reconnect")
                            self.health.set_amqp(False, "amqp connection lost; reconnecting")
                            break
                    if self._stop_event.is_set():
                        break
                finally:
                    await self._publisher.close()
        except asyncio.CancelledError:
            LOG.debug("AMQP monitor cancelled")
            raise
        finally:
            LOG.info("AMQP monitor loop exiting")

    async def _wait_for_stop(self, timeout: float) -> bool:
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return False
        return True


def _build_smoke_payloads(
    config: EdgeConfig,
) -> tuple[str, list[Dict[str, Any]], Dict[str, Any]]:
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

    heartbeat: Dict[str, Any] = {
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

    return ts, camera_statuses, heartbeat


async def _publish_smoke_messages(
    config: EdgeConfig,
    ts_utc: str,
    camera_statuses: list[Dict[str, Any]],
    heartbeat: Dict[str, Any],
) -> None:
    cameras = config.cameras.cameras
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
                "ts_utc": ts_utc,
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


async def _run_smoke_publish(config: EdgeConfig) -> None:
    ts, camera_statuses, heartbeat = _build_smoke_payloads(config)
    await _publish_smoke_messages(config, ts, camera_statuses, heartbeat)


async def _run_smoke_publish_demo(config: EdgeConfig, hold_seconds: float) -> None:
    hold_seconds = max(0.0, hold_seconds)
    worker = EdgeWorker(config)
    await worker.start()
    ts, camera_statuses, heartbeat = _build_smoke_payloads(config)
    try:
        await _publish_smoke_messages(config, ts, camera_statuses, heartbeat)
        for status in camera_statuses:
            worker.health.set_camera_state(
                camera_uuid=status["camera_uuid"],
                state=status["state"],
                reason="synthetic smoke demo",
                last_frame_ts=status.get("last_frame_ts"),
                fps_in=status.get("fps_in"),
                fps_inferred=status.get("fps_inferred"),
            )
        worker.health.set_amqp(True, "amqp connected (smoke demo)")
        if hold_seconds > 0:
            LOG.info(
                "Smoke publish complete; metrics and health available on http://localhost:%s for %.1fs",
                config.metrics_port,
                hold_seconds,
            )
            try:
                await asyncio.sleep(hold_seconds)
            except asyncio.CancelledError:
                LOG.info("Smoke publish demo interrupted; shutting down")
                raise
    finally:
        worker.request_stop()
        await worker.stop()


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
    parser.add_argument(
        "--smoke-hold-seconds",
        type=float,
        default=5.0,
        help=(
            "When used with --smoke-publish, keep /metrics and /healthz alive for "
            "this many seconds so they can be inspected (default: 5)"
        ),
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
        LOG.info("Running smoke publish mode (hold %.1fs for diagnostics)", args.smoke_hold_seconds)
        try:
            asyncio.run(_run_smoke_publish_demo(config, args.smoke_hold_seconds))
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

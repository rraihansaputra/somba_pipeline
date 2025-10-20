#!/usr/bin/env python3
"""
SOMBA Recorder Service

Monitors go2rtc recording activity and provides HTTP endpoints for diagnostics.
Integrates with the edge gateway for recording status and metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from aiohttp import web

from .recorder.monitor import RecordingMonitor
from .recorder.ffmpeg_recorder import MultiCameraFfmpegRecorder
from .core import load_edge_config

LOG = logging.getLogger("somba.recorder_service")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s - %(name)s - %(message)s",
    )


class RecorderService:
    """HTTP service for recording monitoring and diagnostics."""

    def __init__(
        self,
        record_dir: Path,
        monitor: RecordingMonitor,
        ffmpeg_recorder: Optional[MultiCameraFfmpegRecorder],
        metrics_port: int
    ):
        self.record_dir = record_dir
        self.monitor = monitor
        self.ffmpeg_recorder = ffmpeg_recorder
        self.metrics_port = metrics_port
        self.app = web.Application()
        self._setup_routes()

    def _setup_routes(self) -> None:
        """Setup HTTP routes for the service."""
        self.app.add_routes([
            web.get("/healthz", self.health_handler),
            web.get("/metrics", self.metrics_handler),
            web.get("/api/recorder/status", self.recording_status_handler),
            web.get("/api/recorder/stats", self.recording_stats_handler),
            web.get("/api/recorder/cameras/{camera_uuid}", self.camera_stats_handler),
            web.get("/api/recorder/gc", self.gc_status_handler),
        ])

    async def health_handler(self, request: web.Request) -> web.Response:
        """Health check endpoint."""
        monitor_healthy = self.monitor.is_healthy()
        ffmpeg_healthy = (
            self.ffmpeg_recorder is None or
            any(not recorder._stop_event.is_set() for recorder in self.ffmpeg_recorder._recorders.values())
        )

        healthy = monitor_healthy and (self.ffmpeg_recorder is None or ffmpeg_healthy)
        status = 200 if healthy else 503

        health_data = {
            "status": "healthy" if healthy else "unhealthy",
            "monitoring": {
                "active": not self.monitor._stop_event.is_set(),
                "recordings_dir": str(self.record_dir),
                "dir_exists": self.record_dir.exists(),
            },
            "ffmpeg_recording": {
                "enabled": self.ffmpeg_recorder is not None,
                "active": ffmpeg_healthy if self.ffmpeg_recorder else False,
                "cameras": len(self.ffmpeg_recorder._recorders) if self.ffmpeg_recorder else 0,
            }
        }

        return web.json_response(health_data, status=status)

    async def metrics_handler(self, request: web.Request) -> web.Response:
        """Prometheus metrics endpoint."""
        metrics = [
            "# HELP somba_recording_segments_total Total number of recorded segments per camera",
            "# TYPE somba_recording_segments_total gauge",
        ]

        for stats in self.monitor.get_all_camera_stats().values():
            metrics.append(
                f'somba_recording_segments_total{{camera_uuid="{stats.camera_uuid}"}} {stats.segments_count}'
            )

        # Add disk usage metrics
        total_mb = self.monitor.get_total_disk_usage_mb()
        metrics.extend([
            "",
            "# HELP somba_recording_disk_usage_bytes Total disk usage of recordings",
            "# TYPE somba_recording_disk_usage_bytes gauge",
            f"somba_recording_disk_usage_bytes {int(total_mb * 1024 * 1024)}",
            "",
            "# HELP somba_recording_healthy Recording health status (1=healthy, 0=unhealthy)",
            "# TYPE somba_recording_healthy gauge",
            f"somba_recording_healthy {1 if self.monitor.is_healthy() else 0}",
        ])

        return web.Response(text="\n".join(metrics), content_type="text/plain")

    async def recording_status_handler(self, request: web.Request) -> web.Response:
        """Overall recording status endpoint."""
        summary = self.monitor.get_health_summary()
        return web.json_response(summary)

    async def recording_stats_handler(self, request: web.Request) -> web.Response:
        """All camera recording statistics endpoint."""
        all_stats = self.monitor.get_all_camera_stats()
        stats_data = {}

        for camera_uuid, stats in all_stats.items():
            stats_data[camera_uuid] = {
                "segments_count": stats.segments_count,
                "total_size_mb": round(stats.total_size_mb, 2),
                "last_segment_time": stats.last_segment_time.isoformat() if stats.last_segment_time else None,
                "segments_per_minute": round(stats.segments_per_minute, 2),
                "disk_usage_percent": round(stats.disk_usage_percent, 1),
            }

        return web.json_response({
            "total_disk_usage_mb": round(self.monitor.get_total_disk_usage_mb(), 2),
            "cameras": stats_data,
            "last_scan_time": self.monitor._last_scan_time.isoformat() if self.monitor._last_scan_time else None,
        })

    async def camera_stats_handler(self, request: web.Request) -> web.Response:
        """Individual camera statistics endpoint."""
        camera_uuid = request.match_info["camera_uuid"]
        stats = self.monitor.get_camera_stats(camera_uuid)

        if not stats:
            return web.json_response({"error": "Camera not found"}, status=404)

        return web.json_response({
            "camera_uuid": stats.camera_uuid,
            "segments_count": stats.segments_count,
            "total_size_mb": round(stats.total_size_mb, 2),
            "last_segment_time": stats.last_segment_time.isoformat() if stats.last_segment_time else None,
            "segments_per_minute": round(stats.segments_per_minute, 2),
            "disk_usage_percent": round(stats.disk_usage_percent, 1),
        })

    async def gc_status_handler(self, request: web.Request) -> web.Response:
        """Garbage collection status endpoint."""
        gc_status = self.monitor.get_gc_status()
        return web.json_response(gc_status)

    async def start(self) -> None:
        """Start the recorder service."""
        # Start monitoring in background
        monitor_task = asyncio.create_task(self.monitor.start_monitoring(), name="recording-monitor")

        # Start ffmpeg recording if enabled
        ffmpeg_task = None
        if self.ffmpeg_recorder:
            ffmpeg_task = asyncio.create_task(
                self.ffmpeg_recorder.start_all(),
                name="ffmpeg-recording"
            )

        # Start HTTP server
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.metrics_port)
        await site.start()

        LOG.info(
            "Recorder service started on port %d, monitoring %s",
            self.metrics_port,
            self.record_dir,
        )

        if self.ffmpeg_recorder:
            LOG.info("FFmpeg recording enabled for %d cameras", len(self.ffmpeg_recorder._recorders))

        # Keep running until interrupted
        try:
            if ffmpeg_task:
                await asyncio.gather(monitor_task, ffmpeg_task)
            else:
                await monitor_task
        except asyncio.CancelledError:
            LOG.info("Recorder service shutting down")
        finally:
            monitor_task.cancel()
            if ffmpeg_task:
                ffmpeg_task.cancel()
            try:
                if ffmpeg_task:
                    await asyncio.gather(monitor_task, ffmpeg_task, return_exceptions=True)
            except asyncio.CancelledError:
                pass
            await runner.cleanup()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SOMBA Recorder Service")
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path("/var/lib/somba-edge/recordings"),
        help="Recordings directory to monitor",
    )
    parser.add_argument(
        "--segment-duration",
        type=int,
        default=60,
        help="Expected segment duration in seconds",
    )
    parser.add_argument(
        "--gc-retention-hours",
        type=int,
        default=72,
        help="Garbage collection retention period in hours (0 to disable)",
    )
    parser.add_argument(
        "--gc-retention-size-gb",
        type=int,
        default=20,
        help="Garbage collection size limit in GB per camera (0 to disable)",
    )
    parser.add_argument(
        "--gc-interval-seconds",
        type=int,
        default=3600,
        help="Garbage collection run interval in seconds",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=9109,
        help="Port for metrics and health endpoints",
    )
    parser.add_argument(
        "--watch-interval",
        type=float,
        default=10.0,
        help="Directory scanning interval in seconds",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Log level (DEBUG, INFO, WARNING, ERROR)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    _configure_logging(args.log_level)

    # Override with environment variables if set
    segment_duration = int(os.getenv("SOMBA_RECORD_SEGMENT_S", args.segment_duration))
    gc_retention_hours = int(os.getenv("SOMBA_RECORD_RETENTION_H", args.gc_retention_hours))
    gc_retention_size_gb = int(os.getenv("SOMBA_RECORD_RETENTION_SIZE_GB", args.gc_retention_size_gb))
    gc_interval_seconds = int(os.getenv("SOMBA_RECORD_GC_INTERVAL_S", args.gc_interval_seconds))

    # Ensure recordings directory exists
    args.record_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("Starting SOMBA recorder service")
    LOG.info("Recordings directory: %s", args.record_dir)
    LOG.info("Metrics port: %d", args.metrics_port)
    LOG.info("Segment duration: %ds", segment_duration)
    LOG.info("GC retention: %dh or %dGB, interval: %ds", gc_retention_hours, gc_retention_size_gb, gc_interval_seconds)

    # Create and start the monitor
    monitor = RecordingMonitor(
        record_dir=args.record_dir,
        segment_duration_seconds=segment_duration,
        watch_interval_seconds=args.watch_interval,
        gc_retention_hours=gc_retention_hours,
        gc_retention_size_gb=gc_retention_size_gb,
        gc_interval_seconds=gc_interval_seconds,
    )

    # Load camera configuration and create ffmpeg recorder if cameras are configured
    ffmpeg_recorder = None
    try:
        edge_config = load_edge_config()
        cameras = edge_config.cameras.cameras

        if cameras:
            # Construct go2rtc URL from host and port environment variables
            g2rtc_host = os.getenv("SOMBA_G2RTC_HOST", "127.0.0.1")
            g2rtc_port = os.getenv("SOMBA_G2RTC_API_PORT", "1984")

            # Use host.docker.internal if host is set to localhost/127.0.0.1 to access host services
            if g2rtc_host in {"127.0.0.1", "localhost"}:
                g2rtc_host = "host.docker.internal"

            go2rtc_url = f"http://{g2rtc_host}:{g2rtc_port}"
            LOG.info("Found %d cameras, enabling ffmpeg recording from go2rtc at %s", len(cameras), go2rtc_url)

            ffmpeg_recorder = MultiCameraFfmpegRecorder(
                cameras_config=cameras,
                record_dir=args.record_dir,
                segment_duration_seconds=segment_duration,
                go2rtc_url=go2rtc_url,
            )
        else:
            LOG.info("No cameras configured in edge config, ffmpeg recording disabled")

    except Exception as exc:
        LOG.warning("Failed to load camera configuration for ffmpeg recording: %s", exc)
        LOG.info("Continuing with monitoring only")

    # Create and start the service
    service = RecorderService(
        record_dir=args.record_dir,
        monitor=monitor,
        ffmpeg_recorder=ffmpeg_recorder,
        metrics_port=args.metrics_port,
    )

    try:
        asyncio.run(service.start())
    except KeyboardInterrupt:
        LOG.info("Received shutdown signal")
        return 0
    except Exception:
        LOG.exception("Recorder service failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

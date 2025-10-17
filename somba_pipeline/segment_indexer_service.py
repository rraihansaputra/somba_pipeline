#!/usr/bin/env python3
"""
SOMBA Segment Indexer Service

Maintains a SQLite database of recorded video segments for quick lookups
and upload deduplication. Provides HTTP endpoints for querying the index.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import web

from .segment_indexer.indexer import SegmentIndexer

LOG = logging.getLogger("somba.segment_indexer_service")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s - %(name)s - %(message)s",
    )


class SegmentIndexerService:
    """HTTP service for segment indexing and querying."""

    def __init__(
        self,
        record_dir: Path,
        db_path: Path,
        indexer: SegmentIndexer,
        metrics_port: int,
    ):
        self.record_dir = record_dir
        self.db_path = db_path
        self.indexer = indexer
        self.metrics_port = metrics_port
        self.app = web.Application()
        self._setup_routes()

    def _setup_routes(self) -> None:
        """Setup HTTP routes for the service."""
        self.app.add_routes([
            web.get("/healthz", self.health_handler),
            web.get("/metrics", self.metrics_handler),
            web.get("/api/indexer/status", self.indexer_status_handler),
            web.get("/api/indexer/stats", self.indexer_stats_handler),
            web.get("/api/indexer/segments", self.list_segments_handler),
            web.get("/api/indexer/segments/{camera_uuid}/{timestamp}", self.get_segment_handler),
            web.get("/api/indexer/covering", self.covering_segments_handler),
            web.post("/api/indexer/reindex", self.reindex_handler),
        ])

    async def health_handler(self, request: web.Request) -> web.Response:
        """Health check endpoint."""
        healthy = self.indexer.is_healthy()
        status = 200 if healthy else 503

        health_data = {
            "status": "healthy" if healthy else "unhealthy",
            "recordings_dir": str(self.record_dir),
            "database_path": str(self.db_path),
            "recordings_dir_exists": self.record_dir.exists(),
            "database_exists": self.db_path.exists(),
            "tracking_files": len(self.indexer._known_files),
            "watcher_active": not self.indexer._stop_event.is_set(),
        }

        return web.json_response(health_data, status=status)

    async def metrics_handler(self, request: web.Request) -> web.Response:
        """Prometheus metrics endpoint."""
        stats = self.indexer.get_statistics()

        metrics = [
            "# HELP somba_indexed_segments_total Total number of indexed segments",
            "# TYPE somba_indexed_segments_total gauge",
            f"somba_indexed_segments_total {stats['total_segments']}",
            "",
            "# HELP somba_indexed_segments_size_bytes Total size of indexed segments",
            "# TYPE somba_indexed_segments_size_bytes gauge",
            f"somba_indexed_segments_size_bytes {stats['total_size_bytes']}",
            "",
            "# HELP somba_indexed_cameras_total Number of cameras with indexed segments",
            "# TYPE somba_indexed_cameras_total gauge",
            f"somba_indexed_cameras_total {stats['camera_count']}",
            "",
            "# HELP somba_indexer_healthy Indexer health status (1=healthy, 0=unhealthy)",
            "# TYPE somba_indexer_healthy gauge",
            f"somba_indexer_healthy {1 if self.indexer.is_healthy() else 0}",
            "",
            "# HELP somba_indexer_tracking_files Number of files being tracked",
            "# TYPE somba_indexer_tracking_files gauge",
            f"somba_indexer_tracking_files {len(self.indexer._known_files)}",
        ]

        return web.Response(text="\n".join(metrics), content_type="text/plain")

    async def indexer_status_handler(self, request: web.Request) -> web.Response:
        """Overall indexer status endpoint."""
        summary = self.indexer.get_health_summary()
        return web.json_response(summary)

    async def indexer_stats_handler(self, request: web.Request) -> web.Response:
        """Indexer statistics endpoint."""
        stats = self.indexer.get_statistics()
        return web.json_response(stats)

    async def list_segments_handler(self, request: web.Request) -> web.Response:
        """List segments with optional filtering."""
        camera_uuid = request.query.get("camera_uuid")
        limit = int(request.query.get("limit", 100))
        offset = int(request.query.get("offset", 0))

        # Validate parameters
        if limit > 1000:
            limit = 1000
        if offset < 0:
            offset = 0

        segments = self.indexer.list_segments(camera_uuid, limit, offset)

        # Convert Path objects to strings for JSON serialization
        json_segments = []
        for segment in segments:
            json_segment = dict(segment)
            json_segment["file_path"] = str(segment["file_path"])
            json_segments.append(json_segment)

        return web.json_response({
            "segments": json_segments,
            "camera_filter": camera_uuid,
            "limit": limit,
            "offset": offset,
            "total_count": len(json_segments),
        })

    async def get_segment_handler(self, request: web.Request) -> web.Response:
        """Get a specific segment by camera and timestamp."""
        camera_uuid = request.match_info["camera_uuid"]
        timestamp_str = request.match_info["timestamp"]

        try:
            # Parse timestamp: YYYYMMDDTHHMM
            start_minute = datetime.strptime(timestamp_str, "%Y%m%dT%H%M")
            start_minute = start_minute.replace(tzinfo=timezone.utc)
        except ValueError:
            return web.json_response(
                {"error": "Invalid timestamp format, expected YYYYMMDDTHHMM"},
                status=400,
            )

        segment = self.indexer.get_segment(camera_uuid, start_minute)

        if not segment:
            return web.json_response(
                {"error": "Segment not found"},
                status=404,
            )

        # Convert Path to string for JSON serialization
        segment_data = dict(segment)
        segment_data["file_path"] = str(segment["file_path"])

        return web.json_response(segment_data)

    async def covering_segments_handler(self, request: web.Request) -> web.Response:
        """Get segments that cover a time window."""
        camera_uuid = request.query.get("camera_uuid")
        t0_str = request.query.get("t0")
        t1_str = request.query.get("t1")

        if not all([camera_uuid, t0_str, t1_str]):
            return web.json_response(
                {"error": "Missing required parameters: camera_uuid, t0, t1"},
                status=400,
            )

        try:
            # Parse ISO 8601 timestamps
            t0 = datetime.fromisoformat(t0_str.replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(t1_str.replace("Z", "+00:00"))
        except ValueError:
            return web.json_response(
                {"error": "Invalid timestamp format, expected ISO 8601"},
                status=400,
            )

        covering_minutes = self.indexer.covering_segments(camera_uuid, t0, t1)

        return web.json_response({
            "camera_uuid": camera_uuid,
            "t0": t0_str,
            "t1": t1_str,
            "covering_minutes": covering_minutes,
            "count": len(covering_minutes),
        })

    async def reindex_handler(self, request: web.Request) -> web.Response:
        """Trigger a reindex of the recordings directory."""
        if self.indexer._processing:
            return web.json_response(
                {"status": "reindex already in progress"},
                status=409,
            )

        # Trigger reindex in background
        async def background_reindex():
            await self.indexer._scan_recordings()

        asyncio.create_task(background_reindex(), name="manual-reindex")

        return web.json_response({
            "status": "reindex started",
            "recordings_dir": str(self.record_dir),
        })

    async def start(self) -> None:
        """Start the indexer service."""
        # Start indexer in background
        indexer_task = asyncio.create_task(self.indexer.start_watching(), name="segment-indexer")

        # Start HTTP server
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.metrics_port)
        await site.start()

        LOG.info(
            "Segment indexer service started on port %d, indexing %s to %s",
            self.metrics_port,
            self.record_dir,
            self.db_path,
        )

        # Keep running until interrupted
        try:
            await indexer_task
        except asyncio.CancelledError:
            LOG.info("Segment indexer service shutting down")
        finally:
            indexer_task.cancel()
            try:
                await indexer_task
            except asyncio.CancelledError:
                pass
            await runner.cleanup()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SOMBA Segment Indexer Service")
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path(os.getenv("SOMBA_RECORD_DIR", "/var/lib/somba-edge/recordings")),
        help="Recordings directory to index",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(os.getenv("SOMBA_INDEX_DB", "/var/lib/somba-edge/segment_index.db")),
        help="SQLite database path",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=int(os.getenv("SOMBA_INDEXER_METRICS_PORT", "9110")),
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

    # Ensure recordings directory exists
    args.record_dir.mkdir(parents=True, exist_ok=True)

    # Ensure database directory exists
    args.db_path.parent.mkdir(parents=True, exist_ok=True)

    LOG.info("Starting SOMBA segment indexer service")
    LOG.info("Recordings directory: %s", args.record_dir)
    LOG.info("Database path: %s", args.db_path)
    LOG.info("Metrics port: %d", args.metrics_port)

    # Create and start the indexer
    indexer = SegmentIndexer(
        record_dir=args.record_dir,
        db_path=args.db_path,
        watch_interval_seconds=args.watch_interval,
    )

    # Create and start the service
    service = SegmentIndexerService(
        record_dir=args.record_dir,
        db_path=args.db_path,
        indexer=indexer,
        metrics_port=args.metrics_port,
    )

    try:
        asyncio.run(service.start())
    except KeyboardInterrupt:
        LOG.info("Received shutdown signal")
        return 0
    except Exception:
        LOG.exception("Segment indexer service failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
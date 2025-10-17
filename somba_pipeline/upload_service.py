#!/usr/bin/env python3
"""
SOMBA Upload Service

Integrates upload producer and worker with AMQP for processing upload requests.
Listens to inference events, queues upload requests, and processes uploads
using rclone with throttling and retries.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from aiohttp import web
import aio_pika

from .upload.producer import UploadProducer
from .upload.worker import UploadWorker
from .segment_indexer.indexer import SegmentIndexer
from .core import load_edge_config

LOG = logging.getLogger("somba.upload_service")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s - %(name)s - %(message)s",
    )


class UploadService:
    """Integrated upload service with producer, worker, and HTTP endpoints."""

    def __init__(
        self,
        config,
        indexer: SegmentIndexer,
        metrics_port: int,
    ):
        self.config = config
        self.indexer = indexer
        self.metrics_port = metrics_port

        # Initialize upload producer and worker
        self.producer = UploadProducer(config)
        self.worker = UploadWorker(
            config,
            indexer,
            max_concurrent_uploads=int(os.getenv("SOMBA_UPLOAD_CONCURRENCY", "1")),
            bandwidth_limit=os.getenv("SOMBA_UPLOAD_BWLIMIT"),
        )

        # HTTP app for metrics and health
        self.app = web.Application()
        self._setup_routes()

        # AMQP subscription tasks
        self._upload_consumer_task: Optional[asyncio.Task] = None
        self._inference_consumer_task: Optional[asyncio.Task] = None

    def _setup_routes(self) -> None:
        """Setup HTTP routes for the service."""
        self.app.add_routes([
            web.get("/healthz", self.health_handler),
            web.get("/metrics", self.metrics_handler),
            web.get("/api/upload/status", self.upload_status_handler),
            web.post("/api/upload/enqueue", self.enqueue_upload_handler),
            web.get("/api/upload/stats", self.upload_stats_handler),
        ])

    async def health_handler(self, request: web.Request) -> web.Response:
        """Health check endpoint."""
        producer_healthy = not self.producer._stop_event.is_set()
        worker_healthy = self.worker.is_healthy()
        indexer_healthy = self.indexer.is_healthy()

        overall_healthy = producer_healthy and worker_healthy and indexer_healthy
        status = 200 if overall_healthy else 503

        health_data = {
            "status": "healthy" if overall_healthy else "unhealthy",
            "components": {
                "producer": {
                    "healthy": producer_healthy,
                    "active": not self.producer._stop_event.is_set(),
                },
                "worker": {
                    "healthy": worker_healthy,
                    "enabled": self.worker.upload_enabled,
                    "active_uploads": len(self.worker._active_uploads),
                },
                "indexer": {
                    "healthy": indexer_healthy,
                    "tracking_files": len(self.indexer._known_files),
                },
            },
        }

        return web.json_response(health_data, status=status)

    async def metrics_handler(self, request: web.Request) -> web.Response:
        """Prometheus metrics endpoint."""
        stats = await self.worker.get_upload_statistics()
        indexer_stats = self.indexer.get_statistics()

        metrics = [
            "# HELP somba_upload_enabled Upload system enabled status (1=enabled, 0=disabled)",
            "# TYPE somba_upload_enabled gauge",
            f"somba_upload_enabled {1 if stats['upload_enabled'] else 0}",
            "",
            "# HELP somba_upload_active_uploads Number of currently active uploads",
            "# TYPE somba_upload_active_uploads gauge",
            f"somba_upload_active_uploads {stats['active_uploads']}",
            "",
            "# HELP somba_upload_semaphore_available Available upload semaphore slots",
            "# TYPE somba_upload_semaphore_available gauge",
            f"sumba_upload_semaphore_available {stats['upload_semaphore_available']}",
            "",
            "# HELP somba_upload_producer_enqueued_total Total number of upload requests enqueued",
            "# TYPE somba_upload_producer_enqueued_total counter",
        ]

        # Add per-camera enqueued counts
        for camera_uuid in self.producer._enqueued_minutes:
            count = len(self.producer._enqueued_minutes[camera_uuid])
            metrics.append(f"somba_upload_producer_enqueued_total{{camera_uuid=\"{camera_uuid}\"}} {count}")

        metrics.extend([
            "",
            "# HELP somba_upload_indexed_segments_total Total number of indexed segments",
            "# TYPE somba_upload_indexed_segments_total gauge",
            f"somba_upload_indexed_segments_total {indexer_stats['total_segments']}",
            "",
            "# HELP somba_upload_healthy Upload system health status (1=healthy, 0=unhealthy)",
            "# TYPE somba_upload_healthy gauge",
            f"somba_upload_healthy {1 if self.is_healthy() else 0}",
        ])

        return web.Response(text="\n".join(metrics), content_type="text/plain")

    async def upload_status_handler(self, request: web.Request) -> web.Response:
        """Overall upload status endpoint."""
        producer_stats = {
            "active": not self.producer._stop_event.is_set(),
            "enqueued_minutes": {
                camera: len(minutes)
                for camera, minutes in self.producer._enqueued_minutes.items()
            },
        }

        worker_stats = await self.worker.get_upload_statistics()

        return web.json_response({
            "producer": producer_stats,
            "worker": worker_stats,
            "indexer": self.indexer.get_health_summary(),
        })

    async def upload_stats_handler(self, request: web.Request) -> web.Response:
        """Upload statistics endpoint."""
        worker_stats = await self.worker.get_upload_statistics()
        return web.json_response(worker_stats)

    async def enqueue_upload_handler(self, request: web.Request) -> web.Response:
        """Manual upload enqueue endpoint for QC."""
        try:
            data = await request.json()

            camera_uuid = data.get("camera_uuid")
            start_time_str = data.get("start_time")
            end_time_str = data.get("end_time")

            if not all([camera_uuid, start_time_str, end_time_str]):
                return web.json_response(
                    {"error": "Missing required fields: camera_uuid, start_time, end_time"},
                    status=400,
                )

            # Parse timestamps
            from datetime import datetime, timezone
            start_time = datetime.fromisoformat(start_time_str.replace("Z", "+00:00"))
            end_time = datetime.fromisoformat(end_time_str.replace("Z", "+00:00"))

            # Enqueue upload
            enqueued_count = await self.producer.enqueue_manual_upload(
                camera_uuid, start_time, end_time
            )

            return web.json_response({
                "status": "enqueued",
                "camera_uuid": camera_uuid,
                "start_time": start_time_str,
                "end_time": end_time_str,
                "enqueued_count": enqueued_count,
            })

        except Exception as exc:
            LOG.exception("Failed to enqueue manual upload")
            return web.json_response(
                {"error": str(exc)},
                status=500,
            )

    async def start(self) -> None:
        """Start the upload service."""
        LOG.info("Starting upload service on port %d", self.metrics_port)

        # Start producer and worker
        await self.producer.start()
        await self.worker.start()

        # Start AMQP consumers
        self._upload_consumer_task = asyncio.create_task(
            self._consume_upload_requests(),
            name="upload-request-consumer"
        )
        self._inference_consumer_task = asyncio.create_task(
            self._subscribe_to_inference_events(),
            name="inference-subscriber"
        )

        # Start HTTP server
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.metrics_port)
        await site.start()

        LOG.info("Upload service started successfully")

        # Keep running until interrupted
        try:
            await asyncio.gather(
                self._upload_consumer_task,
                self._inference_consumer_task,
                return_exceptions=True
            )
        except asyncio.CancelledError:
            LOG.info("Upload service shutting down")
        finally:
            # Cancel consumer tasks
            for task in [self._upload_consumer_task, self._inference_consumer_task]:
                if task and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            await runner.cleanup()

    async def _consume_upload_requests(self) -> None:
        """
        Consume upload requests from the video.upload.requests queue.
        """
        LOG.info("Starting upload request consumer")

        try:
            # Connect to RabbitMQ
            connection = await aio_pika.connect_robust(
                host=self.config.amqp.host,
                port=self.config.amqp.port,
                login=self.config.amqp.username,
                password=self.config.amqp.password,
                virtualhost=self.config.amqp.vhost,
                tls=self.config.amqp.tls,
                timeout=30
            )

            async with connection:
                channel = await connection.channel()
                await channel.set_qos(prefetch_count=1)

                # Declare queue (ensure it exists)
                queue = await channel.declare_queue(
                    "video.upload.requests",
                    durable=True
                )

                async def message_handler(message: aio_pika.IncomingMessage) -> None:
                    """Handle individual upload request messages."""
                    async with message.process():
                        try:
                            # Parse message body
                            body = message.body.decode('utf-8')
                            upload_request = json.loads(body)

                            LOG.info(
                                "Processing upload request: camera=%s, segment=%s",
                                upload_request.get("camera_uuid"),
                                upload_request.get("segment_start")
                            )

                            # Process the upload request
                            success = await self.worker.process_upload_request(upload_request)

                            if success:
                                LOG.info(
                                    "Upload request processed successfully: %s/%s",
                                    upload_request.get("camera_uuid"),
                                    upload_request.get("segment_start")
                                )
                            else:
                                LOG.warning(
                                    "Upload request processing failed: %s/%s",
                                    upload_request.get("camera_uuid"),
                                    upload_request.get("segment_start")
                                )

                        except json.JSONDecodeError as exc:
                            LOG.error("Failed to decode upload request JSON: %s", exc)
                        except Exception as exc:
                            LOG.exception("Error processing upload request: %s", exc)

                # Start consuming
                await queue.consume(message_handler)
                LOG.info("Upload request consumer started successfully")

                # Keep consumer running
                while not self.producer._stop_event.is_set():
                    await asyncio.sleep(1)

                LOG.info("Upload request consumer stopping")

        except Exception as exc:
            LOG.exception("Failed to start upload request consumer: %s", exc)
            # Don't crash the service, just return
            return

    async def _subscribe_to_inference_events(self) -> None:
        """
        Subscribe to inference events and forward them to the upload producer.

        In a real implementation, this would use aio_pika to consume from the
        inference exchange. For now, we'll simulate this with periodic checks.
        """
        LOG.info("Subscribing to inference events for upload triggering")

        # This is a placeholder for actual AMQP consumption
        # In the full implementation, this would:
        # 1. Connect to RabbitMQ
        # 2. Subscribe to the inference exchange
        # 3. Forward events to the upload producer

        while not self.producer._stop_event.is_set():
            try:
                # Simulate periodic activity check
                await asyncio.sleep(30)

                # In real implementation, this would be replaced by:
                # async with aio_pika.connect(...) as connection:
                #     async with connection.channel() as channel:
                #         queue = await channel.declare_queue(...)
                #         async def message_handler(message):
                #             async with message.process():
                #                 payload = json.loads(message.body)
                #                 await self.producer.handle_inference_event(payload)
                #         await channel.basic_consume(queue, message_handler)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                LOG.error("Error in AMQP subscription: %s", exc)
                await asyncio.sleep(5)  # Brief delay before retry

    def is_healthy(self) -> bool:
        """Check if the upload service is healthy."""
        return (
            not self.producer._stop_event.is_set()
            and self.worker.is_healthy()
            and self.indexer.is_healthy()
        )

    async def stop(self) -> None:
        """Stop the upload service."""
        LOG.info("Stopping upload service")
        self.producer._stop_event.set()
        await self.producer.stop()
        await self.worker.stop()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SOMBA Upload Service")
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path(os.getenv("SOMBA_RECORD_DIR", "/var/lib/somba-edge/recordings")),
        help="Recordings directory",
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
        default=int(os.getenv("SOMBA_UPLOAD_METRICS_PORT", "9111")),
        help="Port for metrics and health endpoints",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=os.getenv("SOMBA_LOG_LEVEL", "INFO"),
        help="Log level (DEBUG, INFO, WARNING, ERROR)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    _configure_logging(args.log_level)

    try:
        config = load_edge_config()
    except Exception as exc:
        LOG.error("Failed to load configuration: %s", exc)
        return 1

    # Ensure required directories exist
    args.record_dir.mkdir(parents=True, exist_ok=True)
    args.db_path.parent.mkdir(parents=True, exist_ok=True)

    LOG.info("Starting SOMBA upload service")
    LOG.info("Recordings directory: %s", args.record_dir)
    LOG.info("Database path: %s", args.db_path)
    LOG.info("Metrics port: %d", args.metrics_port)

    # Create indexer
    indexer = SegmentIndexer(
        record_dir=args.record_dir,
        db_path=args.db_path,
        watch_interval_seconds=10.0,
    )

    # Create and start upload service
    service = UploadService(config, indexer, args.metrics_port)

    try:
        asyncio.run(service.start())
    except KeyboardInterrupt:
        LOG.info("Received shutdown signal")
        return 0
    except Exception:
        LOG.exception("Upload service failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
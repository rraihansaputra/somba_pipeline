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
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from aiohttp import web
import aio_pika

from .upload.producer import UploadProducer
from .upload.worker import UploadWorker
from .upload.detection_scanner import DetectionFrameScanner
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

        # Initialize detection frame scanner
        detections_dir = Path(os.getenv("SOMBA_DETECTIONS_DIR", "/var/lib/somba-edge/detections"))
        self.detection_scanner = DetectionFrameScanner(detections_dir)

        # Detection upload configuration
        self.detection_upload_enabled = os.getenv("SOMBA_UPLOAD_DETECTIONS_ENABLED", "true").lower() == "true"
        self.detection_upload_interval = int(os.getenv("SOMBA_UPLOAD_DETECTIONS_BATCH_INTERVAL_S", "5"))

        # HTTP app for metrics and health
        self.app = web.Application()
        self._setup_routes()

        # AMQP subscription tasks
        self._upload_consumer_task: Optional[asyncio.Task] = None
        self._inference_consumer_task: Optional[asyncio.Task] = None
        self._detection_upload_task: Optional[asyncio.Task] = None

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
                "detection_scanner": {
                    "healthy": self.detection_scanner.is_healthy(),
                    "enabled": self.detection_upload_enabled,
                    "scan_interval": self.detection_upload_interval,
                    "uploaded_count": len(self.detection_scanner._uploaded),
                    "detections_dir": str(self.detection_scanner.detections_dir),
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
            "# HELP somba_upload_detection_frames_uploaded_total Total number of detection frames uploaded",
            "# TYPE somba_upload_detection_frames_uploaded_total gauge",
            f"somba_upload_detection_frames_uploaded_total {len(self.detection_scanner._uploaded)}",
            "",
            "# HELP somba_upload_detection_scanner_enabled Detection scanner enabled status (1=enabled, 0=disabled)",
            "# TYPE somba_upload_detection_scanner_enabled gauge",
            f"somba_upload_detection_scanner_enabled {1 if self.detection_upload_enabled else 0}",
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

        # Start detection upload loop if enabled
        if self.detection_upload_enabled:
            self._detection_upload_task = asyncio.create_task(
                self._detection_upload_loop(),
                name="detection-upload-loop"
            )
            LOG.info("Detection upload loop started (enabled=true, interval=%ds)", self.detection_upload_interval)
        else:
            LOG.info("Detection upload loop disabled (SOMBA_UPLOAD_DETECTIONS_ENABLED=false)")

        # Start HTTP server
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.metrics_port)
        await site.start()

        LOG.info("Upload service started successfully")

        # Keep running until interrupted
        try:
            tasks = [
                self._upload_consumer_task,
                self._inference_consumer_task,
            ]

            if self._detection_upload_task:
                tasks.append(self._detection_upload_task)

            await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            LOG.info("Upload service shutting down")
        finally:
            # Cancel consumer tasks
            all_tasks = [self._upload_consumer_task, self._inference_consumer_task, self._detection_upload_task]
            for task in all_tasks:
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
            connect_kwargs = dict(
                host=self.config.amqp.host,
                port=self.config.amqp.port,
                login=self.config.amqp.username,
                password=self.config.amqp.password,
                virtualhost=self.config.amqp.vhost,
                timeout=30,
            )
            if self.config.amqp.tls:
                connect_kwargs["ssl"] = True

            connection = await aio_pika.connect_robust(**connect_kwargs)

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

    async def _detection_upload_loop(self) -> None:
        """
        Upload detection frames every 5 seconds using the detection scanner.

        This method scans for new detection frames, uploads them using the worker,
        and publishes AMQP events to somba.detections exchange on successful uploads.
        The loop runs continuously until the service is stopped.
        """
        LOG.info("Starting detection upload loop (interval=%ds)", self.detection_upload_interval)

        while not self.producer._stop_event.is_set():
            try:
                # Scan for new detection frames
                new_frames = self.detection_scanner.scan()

                if not new_frames:
                    await asyncio.sleep(self.detection_upload_interval)
                    continue

                LOG.info("Found %d new detection frames to upload", len(new_frames))

                # Upload each frame and publish events
                for frame_path in new_frames:
                    try:
                        # Check if JSON metadata exists
                        json_path = frame_path.with_suffix('.json')
                        if not json_path.exists():
                            LOG.warning("JSON metadata missing for frame: %s", frame_path)
                            continue

                        # Upload frame using worker
                        success = await self.worker._upload_detection_frame(frame_path, json_path)

                        if success:
                            # Mark as uploaded to prevent re-upload
                            self.detection_scanner.mark_uploaded(frame_path)

                            # Publish AMQP event
                            await self._emit_detection_upload_event(frame_path, json_path)

                            LOG.debug("Detection frame uploaded and event published: %s", frame_path.name)
                        else:
                            LOG.warning("Failed to upload detection frame: %s", frame_path.name)

                    except Exception as exc:
                        LOG.exception("Error processing detection frame %s: %s", frame_path, exc)
                        # Continue with next frame even if one fails

                # Wait for next scan
                await asyncio.sleep(self.detection_upload_interval)

            except asyncio.CancelledError:
                LOG.info("Detection upload loop cancelled")
                break
            except Exception as exc:
                LOG.exception("Error in detection upload loop: %s", exc)
                # Brief delay before retrying to avoid tight error loops
                await asyncio.sleep(min(self.detection_upload_interval, 5))

        LOG.info("Detection upload loop stopped")

    async def _emit_detection_upload_event(self, jpg_path: Path, json_path: Path) -> None:
        """
        Publish detection frame upload event to somba.detections exchange.

        Args:
            jpg_path: Path to uploaded JPEG frame file
            json_path: Path to uploaded JSON metadata file
        """
        try:
            # Read metadata JSON to extract information
            with open(json_path) as f:
                metadata = json.load(f)

            # Extract required fields from metadata
            event_id = metadata.get("event_id")
            camera_uuid = metadata.get("camera_uuid")
            detection_ts_utc = metadata.get("ts_utc")
            detections = metadata.get("detections", [])

            if not all([event_id, camera_uuid, detection_ts_utc]):
                LOG.error("Missing required fields in detection metadata: %s", json_path)
                return

            # Extract camera_uuid and generate S3 keys
            try:
                # Split from right, assuming timestamp and random are last 2 parts
                # This handles camera_uuid containing underscores (e.g., "cam_front_left")
                parts = event_id.rsplit('_', 2)
                if len(parts) != 3:
                    raise ValueError(f"Invalid event_id format: {event_id}")

                camera_uuid_from_event = parts[0]
                if camera_uuid_from_event != camera_uuid:
                    LOG.warning("Camera UUID mismatch: event_id=%s, metadata=%s", camera_uuid_from_event, camera_uuid)

                # Generate S3 keys
                jpg_s3_key = self.worker._generate_detection_s3_key(camera_uuid, event_id)
                json_s3_key = jpg_s3_key.replace('.jpg', '.json')

            except ValueError as exc:
                LOG.error("Failed to generate S3 keys for event %s: %s", event_id, exc)
                return

            # Build event payload
            payload = {
                "schema_version": "v1",
                "ts_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "event_type": "detection.frame.uploaded",
                "event_id": event_id,
                "camera_uuid": camera_uuid,
                "edge_id": self.config.edge_id,
                "s3_frame_path": f"{self.worker.upload_dest}/{jpg_s3_key}",
                "s3_metadata_path": f"{self.worker.upload_dest}/{json_s3_key}",
                "frame_size_bytes": jpg_path.stat().st_size,
                "detection_ts_utc": detection_ts_utc,
                "detection_count": len(detections)
            }

            # Generate routing key
            routing_key = f"detection.frame.uploaded.{self.config.edge_id}.{camera_uuid}"

            # Publish to somba.detections exchange
            await self.worker.publisher.publish_detection_event(routing_key, payload, camera_uuid)

            LOG.debug(
                "Published detection upload event: routing_key=%s, event_id=%s, frame_size=%d bytes",
                routing_key,
                event_id,
                payload["frame_size_bytes"]
            )

        except json.JSONDecodeError as exc:
            LOG.error("Failed to parse detection metadata JSON %s: %s", json_path, exc)
        except Exception as exc:
            LOG.exception("Failed to emit detection upload event for %s: %s", jpg_path, exc)

    def is_healthy(self) -> bool:
        """Check if the upload service is healthy."""
        base_healthy = (
            not self.producer._stop_event.is_set()
            and self.worker.is_healthy()
            and self.indexer.is_healthy()
        )

        # Check detection scanner health if detection uploads are enabled
        if self.detection_upload_enabled:
            return base_healthy and self.detection_scanner.is_healthy()

        return base_healthy

    async def stop(self) -> None:
        """Stop the upload service."""
        LOG.info("Stopping upload service")
        self.producer._stop_event.set()

        # Stop detection upload loop if running
        if self._detection_upload_task and not self._detection_upload_task.done():
            LOG.info("Stopping detection upload loop")
            self._detection_upload_task.cancel()
            try:
                await self._detection_upload_task
            except asyncio.CancelledError:
                LOG.debug("Detection upload loop cancelled")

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

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from aiohttp import web
from inference.core.interfaces.camera.entities import StatusUpdate, VideoFrame
from inference.core.interfaces.camera.video_source import (
    SOURCE_ERROR_EVENT,
    SOURCE_STATE_UPDATE_EVENT,
    StreamState,
)
from inference.core.interfaces.stream.entities import AnyPrediction
from inference.core.interfaces.stream.inference_pipeline import (
    INFERENCE_ERROR_EVENT,
    INFERENCE_THREAD_FINISHED_EVENT,
    INFERENCE_THREAD_STARTED_EVENT,
    SOURCE_CONNECTION_ATTEMPT_FAILED_EVENT,
    SOURCE_CONNECTION_LOST_EVENT,
    InferencePipeline,
)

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
from .frame_capture import FrameCapturer
from .health import HealthReporter, health_handler
from .metrics import METRICS, metrics_handler


LOG = logging.getLogger("somba.worker")


def _isoformat(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(slots=True)
class CameraRuntime:
    uuid: str
    source_id: int
    name: str
    fps_in: float = 0.0
    fps_inferred: float = 0.0
    last_frame_ts: Optional[datetime] = None
    last_frame_iso: Optional[str] = None
    last_frame_monotonic: Optional[float] = None
    last_latency_ms: Optional[float] = None


class EdgeWorker:
    """Edge worker orchestrating Roboflow inference and event publishing."""

    def __init__(self, config: EdgeConfig, *, enable_pipeline: bool = True):
        self.config = config
        self.metrics = METRICS
        self.health = HealthReporter(config.edge_id)
        self.health.version = f"somba_pipeline@{config.package_version}"
        self.health.set_amqp(False, "amqp connection not yet established")
        if enable_pipeline:
            self.health.set_roboflow(False, "roboflow pipeline not initialised")
        else:
            self.health.set_roboflow(True, "pipeline disabled (smoke mode)")

        self.metrics.set_build_info(
            version=f"somba_pipeline@{config.package_version}",
            accel=config.roboflow.accel,
        )

        self._enable_pipeline = enable_pipeline
        self._publisher = AmqpPublisher(config)
        self._stop_event = asyncio.Event()
        self._amqp_retry_seconds = max(2.0, min(30.0, config.shovel.reconnect_ms / 1000))
        self._background_tasks: List[asyncio.Task[None]] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._pipeline: Optional[InferencePipeline] = None
        self._start_time = datetime.now(timezone.utc)
        self._status_interval = 10.0

        self._camera_by_source: Dict[int, CameraRuntime] = {}
        self._camera_by_uuid: Dict[str, CameraRuntime] = {}
        for idx, camera in enumerate(config.cameras.cameras):
            runtime = CameraRuntime(
                uuid=camera["camera_uuid"],
                source_id=idx,
                name=camera.get("name") or camera["camera_uuid"],
            )
            self._camera_by_source[idx] = runtime
            self._camera_by_uuid[runtime.uuid] = runtime
            self.health.set_camera_state(
                camera_uuid=runtime.uuid,
                state="connecting" if enable_pipeline else "up",
                reason="pipeline not initialised" if enable_pipeline else "smoke demo",
            )

        # Initialize FrameCapturer for detection frame saving
        detections_dir = Path(os.environ.get("SOMBA_DETECTIONS_DIR", "/var/lib/somba-edge/detections"))
        jpeg_quality = int(os.environ.get("SOMBA_DETECTIONS_JPEG_QUALITY", "85"))
        self._detections_enabled = os.environ.get("SOMBA_DETECTIONS_ENABLED", "true").lower() == "true"

        try:
            self._frame_capturer = FrameCapturer(detections_dir, jpeg_quality)
            LOG.info("FrameCapturer initialized: dir=%s, quality=%d, enabled=%s",
                    detections_dir, jpeg_quality, self._detections_enabled)
        except Exception as exc:
            LOG.warning("Failed to initialize FrameCapturer: %s. Detection frames will not be saved.", exc)
            self._frame_capturer = None
            self._detections_enabled = False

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
        self._loop = asyncio.get_running_loop()
        self.health.set_amqp(False, "amqp connection not yet established")
        await self._start_http()
        if not self._has_task("amqp-monitor"):
            task = asyncio.create_task(self._amqp_monitor_loop(), name="amqp-monitor")
            self._background_tasks.append(task)
        if self._enable_pipeline and self._pipeline is None:
            await self._start_pipeline()
        if self._enable_pipeline and not self._has_task("status-publisher"):
            task = asyncio.create_task(self._status_publisher_loop(), name="status-publisher")
            self._background_tasks.append(task)

    async def stop(self) -> None:
        self.health.set_amqp(False, "worker stopping")
        if self._enable_pipeline:
            self.health.set_roboflow(False, "worker stopping")
        await self._stop_pipeline()
        for task in list(self._background_tasks):
            task.cancel()
        for task in list(self._background_tasks):
            with contextlib.suppress(asyncio.CancelledError):
                await task
            self._background_tasks.remove(task)
        await self._publisher.close()
        await self._shutdown_http()

    def _has_task(self, name: str) -> bool:
        return any(task.get_name() == name and not task.done() for task in self._background_tasks)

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

    async def _start_pipeline(self) -> None:
        if self._pipeline is not None or not self._enable_pipeline:
            return

        # Build go2rtc sub stream URLs for inference
        # Worker should only use go2rtc sub streams, not direct camera RTSP
        video_sources = []
        for camera in self.config.cameras.cameras:
            camera_uuid = camera["camera_uuid"]
            sub_rtsp = camera.get("sub_rtsp")

            # FIXME: MANUALFIX: disable localhost/proxy check
            # if sub_rtsp and not sub_rtsp.startswith("rtsp://127.0.0.1:"):
            #     # Reject direct RTSP access - require go2rtc proxy
            #     LOG.error(
            #         "Camera %s has direct RTSP URL instead of go2rtc stream: %s. "
            #         "Worker requires go2rtc sub streams (e.g., rtsp://127.0.0.1:8554/%s_sub)",
            #         camera_uuid, sub_rtsp, camera_uuid
            #     )
            #     self.health.set_roboflow(False, f"camera {camera_uuid} requires go2rtc proxy")
            #     return

            if sub_rtsp:
                video_sources.append(sub_rtsp)
            else:
                LOG.warning("Camera %s missing sub_rtsp URL, skipping", camera_uuid)
        if not video_sources:
            LOG.warning("No cameras configured; pipeline will remain disabled")
            self.health.set_roboflow(False, "no cameras configured")
            return

        def _init_pipeline() -> InferencePipeline:
            os.environ.setdefault("ROBOFLOW_API_KEY", self.config.roboflow.api_key)
            if self.config.roboflow.api_base:
                os.environ["ROBOFLOW_API_BASE"] = self.config.roboflow.api_base
            os.environ.setdefault("INFERENCE_ACCELERATOR", self.config.roboflow.accel)
            pipeline = InferencePipeline.init_with_workflow(
                video_reference=video_sources,
                workspace_name=self.config.roboflow.workspace,
                workflow_id=self.config.roboflow.workflow_id,
                api_key=self.config.roboflow.api_key,
                on_prediction=self._pipeline_prediction_handler,
                status_update_handlers=[self._pipeline_status_handler],
            )
            pipeline.start(use_main_thread=False)
            return pipeline

        self.health.set_roboflow(False, "initialising roboflow pipeline")
        try:
            self._pipeline = await asyncio.to_thread(_init_pipeline)
        except Exception as exc:  # pragma: no cover - environment-specific failure
            self.health.set_roboflow(False, f"roboflow init failed: {exc}")
            LOG.exception("Failed to start Roboflow pipeline")
            raise
        else:
            self.health.set_roboflow(True, "roboflow pipeline running")
            LOG.info("Roboflow pipeline started with %d camera(s)", len(video_sources))

    async def _stop_pipeline(self) -> None:
        if self._pipeline is None:
            return

        pipeline = self._pipeline
        self._pipeline = None

        def _terminate() -> None:
            try:
                pipeline.terminate()
            finally:
                pipeline.join()

        try:
            await asyncio.to_thread(_terminate)
        except Exception:  # pragma: no cover - defensive
            LOG.exception("Error while stopping pipeline")

    def _pipeline_prediction_handler(self, predictions: Any, frames: Any) -> None:
        """Handle prediction callbacks from inference pipeline, supporting both single and batch modes."""
        if self._loop is None:
            return
        future = asyncio.run_coroutine_threadsafe(
            self._handle_prediction(predictions, frames),
            self._loop,
        )
        future.add_done_callback(self._log_future_exception)

    def _pipeline_status_handler(self, update: StatusUpdate) -> None:
        if self._loop is None:
            return
        future = asyncio.run_coroutine_threadsafe(
            self._handle_status_update(update),
            self._loop,
        )
        future.add_done_callback(self._log_future_exception)

    @staticmethod
    def _log_future_exception(fut: asyncio.Future[Any]) -> None:
        try:
            fut.result()
        except asyncio.CancelledError:
            return
        except Exception:
            LOG.exception("Pipeline callback failed")

    async def _handle_status_update(self, update: StatusUpdate) -> None:
        payload = update.payload or {}
        if update.event_type == INFERENCE_THREAD_STARTED_EVENT:
            self.health.set_roboflow(True, "roboflow pipeline running")
            return
        if update.event_type == INFERENCE_THREAD_FINISHED_EVENT:
            self.health.set_roboflow(False, "roboflow pipeline stopped")
            return
        if update.event_type == INFERENCE_ERROR_EVENT:
            reason = payload.get("error_message") or payload.get("error_type") or "inference error"
            self.health.set_roboflow(False, str(reason))
            return

        source_id = payload.get("source_id")
        if source_id is None:
            return
        runtime = self._camera_by_source.get(int(source_id))
        if runtime is None:
            return

        if update.event_type == SOURCE_STATE_UPDATE_EVENT:
            new_state = str(payload.get("new_state") or "").upper()
            mapped = self._map_stream_state(new_state)
            reason = f"stream state {new_state.lower()}" if new_state else "stream state update"
            self.health.set_camera_state(runtime.uuid, mapped, reason=reason)
            return

        if update.event_type in {SOURCE_CONNECTION_ATTEMPT_FAILED_EVENT, SOURCE_CONNECTION_LOST_EVENT}:
            self.health.set_camera_state(runtime.uuid, "error", reason=update.event_type.lower())
            return

        if update.event_type == SOURCE_ERROR_EVENT:
            reason = payload.get("error_message") or payload.get("error_type") or "source error"
            self.health.set_camera_state(runtime.uuid, "error", reason=str(reason))

    async def _handle_prediction(self, predictions: Any, frames: Any) -> None:
        """Handle prediction results, supporting both single and batch modes."""
        # Detect if we're dealing with batch data
        is_batch_predictions = isinstance(predictions, list)
        is_batch_frames = isinstance(frames, list)

        if is_batch_predictions != is_batch_frames:
            LOG.warning("Mismatched prediction/frame batch format, skipping processing")
            return

        if is_batch_predictions:
            # Handle batch mode - process each prediction/frame pair
            await self._handle_batch_predictions(predictions, frames)
        else:
            # Handle single object mode - legacy behavior
            await self._handle_single_prediction(predictions, frames)

    async def _handle_single_prediction(self, prediction: AnyPrediction, video_frame: VideoFrame) -> None:
        """Handle a single prediction/frame pair (legacy mode for single camera)."""
        source_id = video_frame.source_id
        if source_id is None:
            return
        runtime = self._camera_by_source.get(int(source_id))
        if runtime is None:
            return

        await self._process_prediction_for_camera(prediction, video_frame, runtime)

    async def _handle_batch_predictions(self, predictions: List[Any], frames: List[Any]) -> None:
        """Handle batch predictions from multiple cameras."""
        if len(predictions) != len(frames):
            LOG.warning("Batch predictions and frames length mismatch, skipping processing")
            return

        for prediction, frame in zip(predictions, frames):
            if prediction is None or frame is None:
                # Skip empty slots in batch data (normal behavior)
                continue

            if not hasattr(frame, 'source_id') or frame.source_id is None:
                continue

            runtime = self._camera_by_source.get(int(frame.source_id))
            if runtime is None:
                continue

            await self._process_prediction_for_camera(prediction, frame, runtime)

    async def _save_detection_frame(self, video_frame: Any, detections: List[Dict[str, Any]], runtime: CameraRuntime) -> Optional[Dict[str, str]]:
        """
        Save detection frame using FrameCapturer if enabled.

        Args:
            video_frame: Video frame object with image data
            detections: List of detection dictionaries
            runtime: Camera runtime information

        Returns:
            Dictionary with frame_file, event_id, and local_path, or None if saving failed/disabled
        """
        if not self._detections_enabled or self._frame_capturer is None:
            return None

        if not detections:
            return None  # Only save frames with actual detections

        try:
            # Get frame image from video_frame
            frame_image = getattr(video_frame, 'image', None)
            if frame_image is None:
                LOG.warning("No image data available in video_frame for camera %s", runtime.uuid)
                return None

            # Prepare metadata for frame capture
            metadata = {
                "camera_uuid": runtime.uuid,
                "camera_name": runtime.name,
                "edge_id": self.config.edge_id,
                "timestamp": runtime.last_frame_iso,
                "frame_info": {
                    "width": int(getattr(video_frame, 'width', 0)),
                    "height": int(getattr(video_frame, 'height', 0)),
                    "fps": self._frame_fps_value(video_frame, runtime),
                    "index": int(getattr(video_frame, 'frame_id', 0)),
                },
                "pipeline": {
                    "roboflow": {"workflow_id": self.config.roboflow.workflow_id},
                    "accel": self.config.roboflow.accel,
                }
            }

            # Save frame using FrameCapturer in background thread
            jpg_path, event_id = await asyncio.to_thread(
                self._frame_capturer.save_frame,
                camera_uuid=runtime.uuid,
                frame_bgr=frame_image,
                detections=detections,
                metadata=metadata
            )

            # Return frame information
            relative_path = str(jpg_path.relative_to(self._frame_capturer.base_dir))
            frame_info = {
                "frame_file": jpg_path.name,
                "event_id": event_id,
                "local_path": str(jpg_path)
            }
            LOG.debug("Saved detection frame: %s (event_id: %s)", relative_path, event_id)
            return frame_info

        except (OSError, IOError, ValueError) as exc:
            LOG.warning("Failed to save detection frame for camera %s: %s", runtime.uuid, exc)
            return None
        except Exception as exc:
            LOG.exception("Unexpected error saving detection frame for camera %s: %s", runtime.uuid, exc)
            return None

    async def _process_prediction_for_camera(self, prediction: Any, video_frame: Any, runtime: CameraRuntime) -> None:
        """Process a prediction for a specific camera runtime."""
        prev_monotonic = runtime.last_frame_monotonic
        now_monotonic = time.monotonic()
        runtime.last_frame_monotonic = now_monotonic

        frame_ts = video_frame.frame_timestamp or datetime.now(timezone.utc)
        runtime.last_frame_ts = frame_ts if frame_ts.tzinfo else frame_ts.replace(tzinfo=timezone.utc)
        runtime.last_frame_iso = _isoformat(runtime.last_frame_ts)

        fps_in_fallback = getattr(video_frame, 'measured_fps', None) or getattr(video_frame, 'fps', None)
        runtime.fps_in = self._compute_fps(runtime.fps_in, prev_monotonic, now_monotonic, fps_in_fallback)
        runtime.fps_inferred = self._compute_fps(runtime.fps_inferred, prev_monotonic, now_monotonic)

        latency_ms = max(0.0, (datetime.now(timezone.utc) - runtime.last_frame_ts).total_seconds() * 1000.0)
        runtime.last_latency_ms = latency_ms

        self.metrics.record_rtsp_frame(runtime.uuid)
        self.metrics.record_inference_frame(runtime.uuid, latency_ms)

        self.health.set_camera_state(
            runtime.uuid,
            state="up",
            reason="stream running",
            last_frame_ts=runtime.last_frame_iso,
            fps_in=round(runtime.fps_in, 2) if runtime.fps_in > 0 else None,
            fps_inferred=round(runtime.fps_inferred, 2) if runtime.fps_inferred > 0 else None,
        )

        # Get frame dimensions safely
        try:
            frame_h, frame_w = video_frame.image.shape[:2]
        except AttributeError:
            # Fallback if image shape not available
            frame_h, frame_w = 1080, 1920  # Default dimensions

        detections = self._prepare_detections(prediction, frame_w, frame_h)

        # Save detection frame if there are detections and frame capture is enabled
        frame_info = None
        if detections:
            frame_info = await self._save_detection_frame(video_frame, detections, runtime)

        payload = {
            "schema_version": "v1",
            "ts_utc": _now_iso(),
            "edge_id": self.config.edge_id,
            "camera_uuid": runtime.uuid,
            "frame": {
                "w": frame_w,
                "h": frame_h,
                "fps": self._frame_fps_value(video_frame, runtime),
                "index": int(getattr(video_frame, 'frame_id', 0)),
            },
            "detections": detections,
            "pipeline": {
                "roboflow": {"workflow_id": self.config.roboflow.workflow_id},
                "accel": self.config.roboflow.accel,
            },
        }

        # Add frame reference if frame was saved
        if frame_info:
            payload.update({
                "frame_file": frame_info["frame_file"],
                "event_id": frame_info["event_id"],
                "local_path": frame_info["local_path"]
            })

        routing_key = inference_routing_key(self.config.edge_id, runtime.uuid)
        if detections:  # Only publish if there are detections to report
            await self._publish_inference(routing_key, payload, runtime.uuid)
        else:
            LOG.debug("Skipping inference publish for %s: no detections", runtime.uuid)

    def _prepare_detections(self, prediction: Any, frame_w: int, frame_h: int) -> List[Dict[str, Any]]:
        if frame_w <= 0 or frame_h <= 0:
            return []

  
        candidates: List[Dict[str, Any]] = []
        if isinstance(prediction, dict):
            predictions_obj = prediction.get("predictions")
            if isinstance(predictions_obj, list):
                candidates = predictions_obj  # type: ignore[assignment]
            elif isinstance(predictions_obj, object) and hasattr(predictions_obj, 'xyxy'):
                # Handle supervision.detection.core.Detections object
                try:
                    detections_obj = predictions_obj
                    if hasattr(detections_obj, 'xyxy') and hasattr(detections_obj, 'confidence') and hasattr(detections_obj, 'class_id'):
                        boxes = detections_obj.xyxy
                        confidences = detections_obj.confidence
                        class_ids = detections_obj.class_id

                        if len(boxes) > 0:
                            # Try to get class names from the detections object
                            class_names = None
                            if hasattr(detections_obj, 'data') and isinstance(detections_obj.data, dict):
                                class_names = detections_obj.data.get('class_name')

                            for i in range(len(boxes)):
                                x1, y1, x2, y2 = boxes[i]
                                conf = float(confidences[i]) if i < len(confidences) else 0.0
                                class_id = int(class_ids[i]) if i < len(class_ids) else 0

                                # Get class name from detections object or use placeholder
                                if class_names is not None and i < len(class_names):
                                    class_name = str(class_names[i])
                                else:
                                    class_name = f"class_{class_id}"

                                candidates.append({
                                    "x": float((x1 + x2) / 2),  # center_x
                                    "y": float((y1 + y2) / 2),  # center_y
                                    "width": float(x2 - x1),     # width
                                    "height": float(y2 - y1),    # height
                                    "confidence": conf,
                                    "class_id": class_id,
                                    "class": class_name
                                })
                    else:
                        pass  # Missing required attributes
                except Exception:
                    pass  # Failed to parse supervision.Detections object
            elif isinstance(prediction.get("detections"), list):
                candidates = prediction["detections"]  # type: ignore[assignment]
        elif isinstance(prediction, list):
            candidates = [item for item in prediction if isinstance(item, dict)]

        detections: List[Dict[str, Any]] = []
        for det in candidates:
            try:
                x_c = float(det.get("x") or det.get("center_x"))
                y_c = float(det.get("y") or det.get("center_y"))
                w = float(det.get("width") or det.get("w"))
                h = float(det.get("height") or det.get("h"))
            except (TypeError, ValueError):
                continue
            if w <= 0 or h <= 0:
                continue

            x0 = max(0.0, min(1.0, (x_c - w / 2) / frame_w))
            y0 = max(0.0, min(1.0, (y_c - h / 2) / frame_h))
            w_norm = max(0.0, min(1.0, w / frame_w))
            h_norm = max(0.0, min(1.0, h / frame_h))

            conf_raw = det.get("confidence") or det.get("score") or det.get("conf")
            try:
                conf_val = float(conf_raw) if conf_raw is not None else 0.0
            except (TypeError, ValueError):
                conf_val = 0.0
            conf_val = max(0.0, min(1.0, conf_val))

            # Extract class information
            class_name = det.get("class") or det.get("label") or det.get("name")
            class_id_raw = det.get("class_id")

            # Determine class_id
            if class_id_raw is not None:
                try:
                    class_id = int(class_id_raw)
                except (TypeError, ValueError):
                    class_id = None
            else:
                class_id = None

            # Determine label: prefer class_name, fallback to class_{id} or "object"
            if class_name:
                label = str(class_name)
            elif class_id is not None:
                label = f"class_{class_id}"
            else:
                label = "object"

            detection: Dict[str, Any] = {
                "label": label,
                "conf": conf_val,
                "bbox_xywh_norm": {
                    "x": round(x0, 6),
                    "y": round(y0, 6),
                    "w": round(w_norm, 6),
                    "h": round(h_norm, 6),
                },
            }

            # Add class and class_id if available
            if class_name:
                detection["class"] = str(class_name)
            if class_id is not None:
                detection["class_id"] = class_id

            # Add optional fields
            if det.get("detection_id"):
                detection["detection_id"] = str(det["detection_id"])
            if det.get("zone"):
                detection["zone"] = det["zone"]
            if det.get("track_id"):
                detection["track_id"] = str(det["track_id"])

            detections.append(detection)
        return detections

    def _frame_fps_value(self, frame: VideoFrame, runtime: CameraRuntime) -> float:
        fps = frame.measured_fps or frame.fps
        if fps and fps > 0:
            return float(fps)
        if runtime.fps_inferred > 0:
            return round(runtime.fps_inferred, 2)
        return 0.0

    async def _publish_inference(self, routing_key: str, payload: Dict[str, Any], camera_uuid: str) -> None:
        if not self._publisher.is_connected:
            self.metrics.record_amqp_publish(INFERENCE_EXCHANGE, "fail")
            LOG.debug("Skipping inference publish for %s; AMQP not connected", camera_uuid)
            return
        try:
            await self._publisher.publish_inference(routing_key, payload, camera_uuid=camera_uuid)
        except PublishError as exc:
            self.metrics.record_amqp_publish(INFERENCE_EXCHANGE, "fail")
            self.health.set_amqp(False, f"amqp publish failed: {exc}")
            LOG.warning("Publish inference failed for %s: %s", routing_key, exc)
        else:
            self.metrics.record_amqp_publish(INFERENCE_EXCHANGE, "ok")

    async def _status_publisher_loop(self) -> None:
        LOG.info("Status publisher loop started (interval=%.1fs)", self._status_interval)
        try:
            while not self._stop_event.is_set():
                try:
                    await self._publish_status_snapshot()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    LOG.exception("Failed to publish status snapshot")
                triggered = await self._wait_for_stop(self._status_interval)
                if triggered:
                    break
        except asyncio.CancelledError:
            LOG.debug("Status publisher cancelled")
            raise
        finally:
            LOG.info("Status publisher loop exiting")

    async def _publish_status_snapshot(self) -> None:
        if not self._publisher.is_connected:
            return
        snapshot = self.health.snapshot()
        cameras_component = snapshot.get("components", {}).get("cameras", {})  # type: ignore[assignment]
        camera_entries: List[Dict[str, Any]] = []
        for camera_uuid, info in cameras_component.items():
            if not isinstance(info, dict):
                continue
            entry = {
                "camera_uuid": camera_uuid,
                "state": info.get("state", "unknown"),
                "last_frame_ts": info.get("last_frame_ts"),
                "fps_in": info.get("fps_in"),
                "fps_inferred": info.get("fps_inferred"),
            }
            if info.get("reason"):
                entry["reason"] = info.get("reason")
            camera_entries.append(entry)

        heartbeat = {
            "schema_version": "v1",
            "ts_utc": _now_iso(),
            "edge": {
                "edge_id": self.config.edge_id,
                "hostname": self.config.hostname,
                "version": snapshot.get("version"),
            },
            "pipeline": {
                "roboflow": {
                    "workspace": self.config.roboflow.workspace,
                    "workflow_id": self.config.roboflow.workflow_id,
                },
                "accel": self.config.roboflow.accel,
                "uptime_s": int((datetime.now(timezone.utc) - self._start_time).total_seconds()),
            },
            "amqp": {"state": "up" if self.health.amqp_ok else "down"},
            "cameras": camera_entries[:20],
        }

        await self._publish_status(status_edge_routing_key(self.config.edge_id), heartbeat)
        for camera in camera_entries:
            single_payload = {
                "schema_version": heartbeat["schema_version"],
                "ts_utc": heartbeat["ts_utc"],
                "edge": heartbeat["edge"],
                "pipeline": heartbeat["pipeline"],
                "amqp": heartbeat["amqp"],
                "cameras": [camera],
            }
            routing = status_camera_routing_key(self.config.edge_id, camera["camera_uuid"])
            await self._publish_status(routing, single_payload)

    async def _publish_status(self, routing_key: str, payload: Dict[str, Any]) -> None:
        if not self._publisher.is_connected:
            self.metrics.record_amqp_publish(STATUS_EXCHANGE, "fail")
            return
        try:
            await self._publisher.publish_status(routing_key, payload)
        except PublishError as exc:
            self.metrics.record_amqp_publish(STATUS_EXCHANGE, "fail")
            self.health.set_amqp(False, f"amqp publish failed: {exc}")
            LOG.warning("Publish status failed for %s: %s", routing_key, exc)
        else:
            self.metrics.record_amqp_publish(STATUS_EXCHANGE, "ok")

    @staticmethod
    def _compute_fps(current: float, previous_monotonic: Optional[float], now_monotonic: float, fallback: Optional[float] = None) -> float:
        if fallback and fallback > 0:
            return float(fallback)
        if previous_monotonic is None:
            return current
        delta = now_monotonic - previous_monotonic
        if delta <= 0:
            return current
        instantaneous = 1.0 / delta
        if current <= 0:
            return instantaneous
        return (0.7 * current) + (0.3 * instantaneous)

    @staticmethod
    def _map_stream_state(state_name: str) -> str:
        if not state_name:
            return "connecting"
        try:
            stream_state = StreamState[state_name]
        except KeyError:
            return "connecting"
        if stream_state is StreamState.RUNNING:
            return "up"
        if stream_state in {StreamState.ERROR}:
            return "error"
        if stream_state in {StreamState.ENDED, StreamState.TERMINATING, StreamState.PAUSED, StreamState.MUTED}:
            return "down"
        return "connecting"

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
) -> tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    now = datetime.now(timezone.utc)
    ts = now.isoformat().replace("+00:00", "Z")
    cameras = config.cameras.cameras

    camera_statuses: List[Dict[str, Any]] = [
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
    camera_statuses: List[Dict[str, Any]],
    heartbeat: Dict[str, Any],
    *,
    publisher: Optional[AmqpPublisher] = None,
) -> None:
    cameras = config.cameras.cameras

    async def _send_messages(pub: AmqpPublisher) -> None:
        heartbeat_routing_key = status_edge_routing_key(config.edge_id)
        try:
            await pub.publish_status(heartbeat_routing_key, heartbeat)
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
                await pub.publish_status(routing_key, payload)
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
                await pub.publish_inference(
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

    if publisher is None:
        async with AmqpPublisher(config) as pub:
            await _send_messages(pub)
    else:
        await publisher.connect()
        await _send_messages(publisher)


async def _run_smoke_publish(config: EdgeConfig) -> None:
    ts, camera_statuses, heartbeat = _build_smoke_payloads(config)
    await _publish_smoke_messages(config, ts, camera_statuses, heartbeat)


async def _run_smoke_publish_demo(config: EdgeConfig, hold_seconds: float) -> None:
    hold_seconds = max(0.0, hold_seconds)
    worker = EdgeWorker(config, enable_pipeline=False)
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


async def _run_smoke_service(config: EdgeConfig, publish_interval: float) -> None:
    publish_interval = max(5.0, publish_interval)
    worker = EdgeWorker(config, enable_pipeline=False)
    await worker.start()
    LOG.info(
        "Smoke demo mode active; publishing synthetic envelopes every %.1fs",
        publish_interval,
    )
    try:
        while True:
            if not worker.publisher.is_connected:
                worker.health.set_amqp(False, "waiting for RabbitMQ connection (smoke demo)")
                await asyncio.sleep(1.0)
                continue

            ts, camera_statuses, heartbeat = _build_smoke_payloads(config)
            try:
                await _publish_smoke_messages(
                    config,
                    ts,
                    camera_statuses,
                    heartbeat,
                    publisher=worker.publisher,
                )
            except PublishError:
                worker.health.set_amqp(False, "failed to publish synthetic envelopes; retrying")
                LOG.exception("Synthetic publish failed; retrying in 3s")
                await asyncio.sleep(3.0)
                continue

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
            await asyncio.sleep(publish_interval)
    except asyncio.CancelledError:
        LOG.info("Smoke demo interrupted; shutting down")
        raise
    finally:
        worker.request_stop()
        await worker.stop()


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s - %(name)s - %(message)s",
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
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
    parser.add_argument(
        "--smoke-demo",
        action="store_true",
        help="Run a persistent synthetic worker suitable for demo environments",
    )
    parser.add_argument(
        "--smoke-interval",
        type=float,
        default=None,
        help="Seconds between synthetic publish cycles in smoke demo mode (default: 30 or env SOMBA_SMOKE_PUBLISH_INTERVAL_S)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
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

    smoke_mode_env = os.environ.get("SOMBA_WORKER_MODE", "").strip().lower()
    smoke_interval_env = os.environ.get("SOMBA_SMOKE_PUBLISH_INTERVAL_S")

    if args.smoke_interval is not None:
        smoke_interval = args.smoke_interval
    elif smoke_interval_env:
        try:
            smoke_interval = float(smoke_interval_env)
        except ValueError:
            smoke_interval = 30.0
            LOG.warning(
                "Invalid SOMBA_SMOKE_PUBLISH_INTERVAL_S=%r; falling back to %.1fs",
                smoke_interval_env,
                smoke_interval,
            )
    else:
        smoke_interval = 30.0

    if args.smoke_publish:
        LOG.info("Running smoke publish mode (hold %.1fs for diagnostics)", args.smoke_hold_seconds)
        try:
            asyncio.run(_run_smoke_publish_demo(config, args.smoke_hold_seconds))
        except Exception:
            LOG.exception("Smoke publish failed")
            return 1
        return 0

    if args.smoke_demo or smoke_mode_env == "smoke":
        reason = "--smoke-demo flag" if args.smoke_demo else "SOMBA_WORKER_MODE=smoke"
        LOG.info(
            "Starting smoke demo mode via %s (synthetic publish interval %.1fs)",
            reason,
            smoke_interval,
        )
        try:
            asyncio.run(_run_smoke_service(config, smoke_interval))
        except Exception:
            LOG.exception("Smoke demo mode failed")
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

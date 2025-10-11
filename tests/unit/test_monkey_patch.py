import numpy as np
import pytest
from datetime import datetime

from somba_pipeline.worker import ProductionWorker
from somba_pipeline.schemas import ShardConfig, CameraConfig
from somba_pipeline.zero_copy_motion_detector import MotionData


class _FakeTimeoutDecision:
    def __init__(self, should_infer: bool, reason: str):
        self.should_infer = should_infer
        self.reason = reason


class _FakeTimeoutManager:
    def __init__(self, should_infer: bool, reason: str):
        self._should_infer = should_infer
        self._reason = reason

    def should_trigger_inference(self, has_motion: bool):
        return _FakeTimeoutDecision(self._should_infer, self._reason)


class _FakeMotionDetector:
    def __init__(self, has_motion: bool):
        self._has_motion = has_motion

    def process_frame(self, image):
        # Return minimal MotionData payload
        mask = np.zeros((1, 1), dtype=np.uint8)
        return MotionData(
            has_motion=self._has_motion,
            motion_area=0,
            contour_count=0,
            include_mask_area=0,
            significant_contours=[],
            final_motion_mask=mask,
            debug={},
        )


class _FakePerfMonitor:
    def update_inference_metrics(self, **kwargs):
        pass


def _make_config(two_sources: bool = True) -> ShardConfig:
    sources = [
        {"url": "rtsp://cam0", "camera_uuid": "cam0", "tenant_id": "t", "site_id": "s"},
    ]
    if two_sources:
        sources.append({"url": "rtsp://cam1", "camera_uuid": "cam1", "tenant_id": "t", "site_id": "s"})

    cameras = {s["camera_uuid"]: CameraConfig(camera_uuid=s["camera_uuid"]) for s in sources}

    return ShardConfig(
        runner_id="r",
        shard_id="sh",
        max_fps=6,
        sources=sources,
        amqp={"host": "localhost", "ex_detect": "ex.d", "ex_status": "ex.s"},
        cp={"host": "localhost"},
        telemetry={"prom": True},
        cameras=cameras,
    )


def test_motion_gating_wrapper_skips_and_realigns(monkeypatch):
    # Arrange worker with two cameras
    cfg = _make_config(two_sources=True)
    w = ProductionWorker(cfg)

    # Replace heavy components with fakes
    w.optimized_motion_detectors = {
        "cam0": _FakeMotionDetector(has_motion=False),  # will be skipped
        "cam1": _FakeMotionDetector(has_motion=True),   # will be inferred
    }
    w.timeout_managers = {
        "cam0": _FakeTimeoutManager(False, "no_motion"),
        "cam1": _FakeTimeoutManager(True, "motion_detected"),
    }
    w.performance_monitors = {"cam0": _FakePerfMonitor(), "cam1": _FakePerfMonitor()}

    # Track calls into the original on_video_frame
    calls = {"frames": []}

    def _original(frames):
        calls["frames"].append([f.source_id for f in frames])
        # return per-frame identifiable predictions
        return [f"P{f.source_id}" for f in frames]

    wrapper = w._build_motion_gated_wrapper(_original)

    # Create two minimal frames: source_id 0 and 1
    from inference.core.interfaces.camera.entities import VideoFrame

    img = np.zeros((2, 2, 3), dtype=np.uint8)
    vf0 = VideoFrame(image=img, frame_id=1, frame_timestamp=datetime.utcnow(), source_id=0)
    vf1 = VideoFrame(image=img, frame_id=2, frame_timestamp=datetime.utcnow(), source_id=1)

    # Act: run wrapper on two frames
    out = wrapper([vf0, vf1])

    # Assert: original called only for source_id=1 (cam1)
    assert calls["frames"] == [[1]]
    # Assert: results realigned - first skipped (None), second prediction present
    assert out == [None, "P1"]


def test_inference_pipeline_monkey_patch_installed(monkeypatch):
    # Arrange: fake pipeline with a simple on_video_frame callable
    class _FakePipeline:
        def __init__(self):
            self._on_video_frame = lambda frames: [None] * len(frames)
            self._on_prediction = None

    created = {"pipeline": None, "orig": None}

    def _fake_init_with_workflow(**kwargs):
        p = _FakePipeline()
        created["pipeline"] = p
        created["orig"] = p._on_video_frame
        return p

    monkeypatch.setattr(
        "inference.core.interfaces.stream.inference_pipeline.InferencePipeline.init_with_workflow",
        staticmethod(_fake_init_with_workflow),
        raising=False,
    )

    # Build worker and create pipeline
    cfg = _make_config(two_sources=True)
    w = ProductionWorker(cfg)
    p = w._create_inference_pipeline()

    # Verify monkey patch: underlying pipeline function was replaced
    assert created["pipeline"] is p
    # Compare identity with original captured during fake init
    assert p._on_video_frame is not created["orig"]
    # And the worker flag should be true
    assert w._use_motion_gating_wrapper is True

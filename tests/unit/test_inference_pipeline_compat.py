import inspect
import types

import pytest


def test_inference_pipeline_api_shape_is_compatible():
    # Import lazily to avoid heavy side-effects
    from inference.core.interfaces.stream import inference_pipeline as ip_mod

    # Basic symbols exist
    assert hasattr(ip_mod, "InferencePipeline")
    assert hasattr(ip_mod, "SinkMode")

    InferencePipeline = ip_mod.InferencePipeline
    SinkMode = ip_mod.SinkMode

    # SinkMode contains expected members used by worker
    assert hasattr(SinkMode, "BATCH")
    assert hasattr(SinkMode, "ADAPTIVE")

    # init_with_workflow exists and has key parameters we rely on
    assert hasattr(InferencePipeline, "init_with_workflow")
    sig = inspect.signature(InferencePipeline.init_with_workflow)
    for required in [
        "video_reference",
        "on_prediction",
        "status_update_handlers",
        "max_fps",
        "sink_mode",
        "batch_collection_timeout",
        "predictions_queue_size",
        "decoding_buffer_size",
    ]:
        assert required in sig.parameters, f"Missing param {required} in init_with_workflow()"

    # start has use_main_thread parameter (we pass False)
    assert hasattr(InferencePipeline, "start")
    start_sig = inspect.signature(InferencePipeline.start)
    assert "use_main_thread" in start_sig.parameters

    # terminate/join exist (used in graceful shutdown)
    for meth in ["terminate", "join"]:
        assert hasattr(InferencePipeline, meth)

    # __init__ should accept on_video_frame and store it under _on_video_frame
    # Validate by inspecting source of __init__ for assignment to self._on_video_frame
    assert hasattr(InferencePipeline, "__init__")
    init_src = inspect.getsource(InferencePipeline.__init__)
    assert "_on_video_frame" in init_src, "__init__ does not reference _on_video_frame assignment"

    # Internal dispatch helpers used by worker assumptions
    for internal in [
        "_dispatch_inference_results",
        "_handle_predictions_dispatching",
        "_use_sink",
        "_generate_frames",
    ]:
        assert hasattr(InferencePipeline, internal)


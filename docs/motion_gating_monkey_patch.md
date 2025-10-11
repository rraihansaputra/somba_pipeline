Motion Gating Monkey Patch

Summary
- We install a motion-first gating wrapper over the InferencePipeline’s internal frame-processing function to avoid unnecessary inference when no motion is present or during cooldown windows.
- This yields large compute savings while preserving the InferencePipeline’s threading model (decoding, inference, dispatching) and sink contract.

Where It’s Applied
- File: `somba_pipeline/worker.py`
- Method: `_create_inference_pipeline()` installs the wrapper by replacing `pipeline._on_video_frame` with `self._build_motion_gated_wrapper(original_on_video_frame)`.
- The wrapper is created in `_build_motion_gated_wrapper(...)` and implements per-camera motion detection, timeout-based sampling, and result realignment so downstream sinks still receive aligned predictions for multi-camera batches.

Why Monkey Patch
- The InferencePipeline does not currently expose a first-class hook to pre-filter frames before model/workflow execution when using `init_with_workflow(...)`.
- Pre-inference gating is the most effective place to reduce compute: it skips inference entirely for frames without motion (or during cooldown), rather than discarding results post-inference.

Behavioral Notes
- Multi-camera batches: The wrapper decides per-frame whether to infer. It calls the original function on only the selected subset and realigns returned predictions back to the original batch order, using `None` for skipped positions.
- Metrics and debug: The wrapper updates per-camera metrics (e.g., skip counts) and maintains debug state for overlays.
- Compatibility: The sink still receives aligned payloads consistent with `SinkMode.BATCH` semantics.

Risks and Maintenance
- This approach touches private attributes (`_on_video_frame`) of the InferencePipeline and may break if internals change in future upgrades of the inference package.
- Mitigation: Runtime checks and focused unit tests (`tests/unit/test_monkey_patch.py`) validate installation and behavior; upgrade notes should include this check.

Alternatives
- Preferred: Use `InferencePipeline.init_with_custom_logic(...)` to directly supply a gated `on_video_frame` without touching private attributes. This requires assembling workflow execution plumbing (runner + execution engine) similarly to `init_with_workflow(...)`.
- Deferred: Upstream a public pre-inference hook into the inference package to formalize this extension point.
- Less effective: Post-inference filtering inside sinks (saves less compute because inference already ran).

Tuning Pointers
- `batch_collection_timeout`: Lower for latency-sensitive RTSP (e.g., 0.05–0.15), higher for throughput.
- `predictions_queue_size` and `decoding_buffer_size`: Balance backpressure vs memory.
- `SinkMode`: `BATCH` for multi-camera; `ADAPTIVE` also works.
- Worker-side concurrency: `WORKER_FRAME_CONCURRENCY` and frame-batch queue size to match publish/post-processing throughput.


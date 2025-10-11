## Somba Pipeline Code Review (somba_pipeline/)

Scope: Reviewed only the `somba_pipeline` package (explicitly excluding `optimized_worker.py`, docs/plan/other folders). Focused on clarity, simplicity, readability, modularity, and in‑code documentation. No code changes were made.

### High‑Level Overview
- The package is organized into coherent modules: control plane models/clients, manager/worker orchestration, motion detection (two variants), zone attribution, overlays/debug streaming, scaling utilities, and performance monitoring.
- Consistent use of type hints, dataclasses, and Pydantic models; logging is pervasive and useful for observability.
- The design aims for modular boundaries (e.g., `ControlPlaneClient`, `LeaseManager`, `ManagerProcess`, `ProductionWorker`, `MotionDetector`/`ZeroCopyMotionDetector`, `ZoneAttributor`).

### Strengths
- Clear domain models with Pydantic (`schemas.py`, `control_plane_api.py`); good validation and docstrings.
- Motion detection is split into baseline and optimized variants, enabling experimentation without blocking the baseline.
- Debug/overlay utilities (`overlays.py`, `debug_vis.py`, `mjpeg_http.py`) are self‑contained and make diagnostics easier.
- Control plane client is separated from business logic; methods encapsulate HTTP details.
- Metrics are thoughtfully instrumented (Prometheus), including zone‑level counters.

### Priority Issues (bugs or likely runtime problems)
1) `motion_detection.py` — missing required field in `MotionResult` construction
- `MotionResult` dataclass defines `debug: dict` without a default. In `detect_motion`, the early return when motion gating is disabled creates `MotionResult(...)` without `debug`, which will raise a `TypeError` at runtime.

2) `motion_detection.py` — duplicated “max inference interval” block
- In `detect_motion`, the "Check maximum inference interval" logic appears twice consecutively (including duplicate `self.last_inference_time = current_time` updates). This introduces redundant logic and potential double‑counting of stats.

3) `manager.py` — async method called without `await`
- `_worker_management_loop` calls `camera_assignments = self._calculate_worker_assignments()` but `_calculate_worker_assignments` is declared `async`. This returns a coroutine instead of a dict and will break subsequent logic. Either make `_calculate_worker_assignments` synchronous or await it.

4) `debug_vis.py` — attribute mismatch when closing publishers
- `DebugManager.close_all` references `self._sinks`, but the class uses `_publishers`. This will raise an `AttributeError`; the method likely intended to iterate `_publishers` or was left from an earlier refactor.

5) `worker_process.py` → starts `somba_pipeline.worker` as a module
- `WorkerProcess._build_command` uses `python -m somba_pipeline.worker --config ...` but `somba_pipeline/worker.py` does not expose a CLI entrypoint or main that parses those arguments. This is likely nonfunctional as‑is. Consider adding a CLI in `worker.py` or invoking a separate entry script.

### Design / Clarity / Readability Observations
- Modularity is mostly good, but there are duplicate concepts and inconsistent naming:
  - Two different `ZoneMaskBuilder` implementations: one in `motion_detection.py` and another in `zones.py`. This increases confusion and maintenance overhead; consider unifying.
  - Both `MotionDetector` and `ZeroCopyMotionDetector` contain substantial, somewhat overlapping logic. That’s expected for evolution, but factoring shared pieces (e.g., ROI masking, thresholding helpers, contour utilities) into small testable functions would improve readability and decrease duplication.

- Side effects at import time (`worker.py`):
  - Global `os.environ[...]` modifications are executed on import. Side‑effectful environment mutations make the module hard to reuse/test. Move env configuration behind a `main()` guard or a dedicated initializer.

- Function size and complexity:
  - `worker.py` contains several very large methods (e.g., frame processing wrappers, event publishing, status handling), which are hard to scan and reason about. Consider extracting helpers for: decision accounting, debug publishing, metrics updates, and queuing logic.
  - `zero_copy_motion_detector.py` methods are long and perform extensive inline diagnostics. Splitting into clearly named helpers (masking, differencing, thresholding, morphology, stats aggregation) would boost clarity.

- Logging density:
  - Logging is generally helpful. Some debug logs within tight loops (motion detection) may be too verbose in production. Ensure log levels are appropriate and guard heavy computations in logs.

- Async boundaries and thread usage:
  - Manager/worker orchestration mixes asyncio with threads (debug HTTP server runs its own thread; worker’s event loop + threads). This is fine, but make sure lifecycle and signal handling are consistent and that background tasks are always cancelled/awaited at shutdown.

### In‑Code Documentation
- Good: Most public classes and many methods have concise docstrings (`schemas.py`, `control_plane_api.py`, `control_plane_client.py`, `lease_manager.py`, `manager.py`, `motion_detection.py`, `zero_copy_motion_detector.py`, `zone_attribution.py`, `performance_monitor.py`, `mjpeg_http.py`).
- Gaps and suggestions:
  - `worker.py`: While there are section comments, many complex methods could benefit from short docstrings or high‑level summaries to explain control flow (especially the gated `on_video_frame` wrapper, status handling, and debug publishing path).
  - `debug_vis.py`: Top‑level functions are documented, but the overall behavior and lifecycle of `DebugManager` could be summarized in a class docstring.
  - `zones.py`: Add a brief module docstring; `ZoneMaskBuilder.build` could document return value semantics and mask invariants.
  - `scaling.py`: Already clear, but a short module header summarizing the helpers would help discoverability.

### File‑Specific Notes
- `control_plane_api.py`
  - Comprehensive, structured specification with clear Pydantic models and endpoint descriptions. Readability is high.

- `control_plane_client.py`
  - Simple, readable client. Error handling returns `None`/fallbacks; consider explicit exceptions for critical operations (registering runner, acquiring lease) and optional retry/backoff.
  - Methods mix returning model instances and raw dicts; prefer consistent return types for clarity.

- `config_sync.py`
  - Clear responsibilities and good separation. The polling loop is straightforward. Consider separating hash calculation utilities and adding unit tests for change detection.

- `lease_manager.py`
  - Readable management of heartbeats/renewals. Renewal/heartbeat loops look correct and are guarded with `CancelledError`. Ensure tokens like tenant/site IDs aren’t hardcoded long‑term.

- `manager.py`
  - Good high‑level structure. The async/sync issue noted above should be addressed. Worker orchestration logic is clear but would benefit from unit tests around assignment and lease loss handling.

- `worker.py`
  - Feature‑rich; however, it reads as a monolith. Extracting subcomponents (e.g., metrics, debug channel, motion gating wrapper, event publishers) into smaller modules or classes would improve maintainability and testability.
  - Import‑time environment mutation (see above) reduces reusability.
  - There are two motion paths (optimized and fallback) with divergent debug state construction; comments help, but a shared adapter for producing a standard “motion_debug” payload would reduce duplication.

- `motion_detection.py`
  - Clear intent and zone‑aware gating. Fix the two issues called out (missing `debug` in `MotionResult` and duplicated timeout block). Consider relying on the `zones.ZoneMaskBuilder` to avoid duplication.

- `zero_copy_motion_detector.py`
  - Well‑commented and diagnostic heavy, useful during bring‑up. Consider trimming logs or gating them by a module flag in production.
  - Helpful debug payload structure. Could export a typed dataclass for `debug` content to improve clarity.

- `zone_attribution.py`
  - Clean, readable, and well structured. The IoU implementation creates masks per detection; acceptable for modest throughput, but could be optimized if needed.

- `overlays.py` / `debug_vis.py` / `mjpeg_http.py`
  - Nicely self‑contained. `mjpeg_http` is minimal and clear. `debug_vis` bug noted above. Overlay helpers are concise and well factored.

- `performance_monitor.py`
  - Clear and useful, though it depends on `psutil`. Consider documenting this dependency at the top level. Trend calculation is a nice touch; provide unit tests for regression helpers.

- `schemas.py`
  - Solid modeling and helpful helper methods (e.g., `CameraConfig.get_zones_hash`). Good doc coverage.

### Modularity and Simplification Opportunities
- Unify zone mask builders: use a single `ZoneMaskBuilder` (prefer `zones.py`) and import it where needed.
- Extract motion‑detection shared primitives (ROI masking, threshold calculation, morphology, contour filtering) into a small utility module to reduce duplication across detectors.
- Split `worker.py` into submodules: e.g., `worker_metrics.py`, `worker_debug.py`, `worker_events.py`, `worker_gating.py` (or similar) to keep files focused and easier to navigate.
- Add a small CLI layer around `ProductionWorker` (argparse) so `worker_process.py`’s module execution is valid. Alternately, change `WorkerProcess` to call a dedicated entrypoint script.

### Testing Suggestions
- Add unit tests for:
  - `motion_detection.MotionDetector.detect_motion` edge cases: disabled gating, ROI percent mode, cooldown, and max interval behavior.
  - `zero_copy_motion_detector` thresholding and cooldown logic using synthetic frames.
  - `manager._calculate_worker_assignments` and lease loss handling.
  - `debug_vis.DebugManager` lifecycle methods (including the `_sinks` vs `_publishers` issue) and `mjpeg_http` basic streaming.
  - `zone_attribution` IoU and label filtering precedence.

### Summary
Overall, the codebase is thoughtfully structured and largely readable with strong type usage and documentation. The identified bugs are fixable and mostly localized. The biggest wins for clarity and maintainability would come from:
- Fixing the few correctness issues called out (missing field, double block, async/await, attribute mismatch, entrypoint).
- Reducing duplication between motion detection variants and unifying zone mask builders.
- Breaking down large functions/classes (especially in `worker.py`) into smaller, well‑named helpers.


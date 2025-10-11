## Somba Pipeline — Detailed Fix Proposals for High‑Priority Issues

This document proposes concrete, exhaustive fixes for the high‑priority issues identified in the code review of `somba_pipeline/`. Each section contains: problem summary, root cause, proposed fix (with suggested code edits), tests, acceptance criteria, and risks/rollout notes. No code has been modified; this is a blueprint for targeted PRs.

---

### 1) motion_detection.py — MotionResult construction missing required `debug` field

Problem
- `MotionResult` is defined as a dataclass with required fields, including `debug: dict`.
- In `MotionDetector.detect_motion`, when motion gating is disabled (`if not self.config.enabled:`), the code returns `MotionResult(...)` without providing `debug`, leading to a runtime `TypeError`.

Root Cause
- Constructor call omits the `debug` kwarg in the “gating disabled” early return.

Proposed Fix
1) Always supply a `debug` dict when creating `MotionResult`.
2) Optionally make `debug: dict` default to `{}` in the dataclass to be resilient.

Suggested Code Changes (either approach or both for defense‑in‑depth):
- In `somba_pipeline/motion_detection.py`:
  - Option A (minimal, local): update the early return to include debug.
    - Replace the `return MotionResult(...)` in the disabled block with:
      - `debug={"reason": "gating_disabled", "config": self.config.dict() if hasattr(self.config, 'dict') else {}}`
  - Option B (defensive): in the dataclass definition, provide a default for `debug`.
    - `debug: dict = field(default_factory=dict)`

Example patch sketch (not applied):
```
@dataclass
class MotionResult:
    motion_detected: bool
    pixels_changed: int
    contour_count: int
    include_mask_area: int
    motion_in_include_area: int
    debug: dict = field(default_factory=dict)

# ... inside detect_motion:
if not self.config.enabled:
    return MotionResult(
        motion_detected=True,
        pixels_changed=0,
        contour_count=0,
        include_mask_area=np.sum(self.include_mask > 0),
        motion_in_include_area=0,
        debug={"reason": "gating_disabled"},
    )
```

Tests
- Unit test: when `enabled=False`, `detect_motion` returns a `MotionResult` with `debug` present and `motion_detected=True`.
- Unit test: ensure constructor works with no explicit `debug` when the dataclass default is added.

Acceptance Criteria
- No `TypeError` on early return.
- `debug` present and well‑formed in all `MotionResult` instances.

Risks / Rollout
- Low. Purely local change; no behavioral differences besides adding `debug`.

---

### 2) motion_detection.py — Duplicated “max inference interval” block

Problem
- In `MotionDetector.detect_motion`, the “Check maximum inference interval” logic appears twice back‑to‑back, each potentially flipping `significant_motion` and updating `last_inference_time`.

Root Cause
- Likely an accidental paste/merge duplication during refactor.

Proposed Fix
1) Keep one well‑placed “max inference interval” check.
2) Ensure `self.last_inference_time` is updated exactly once when inference is decided.
3) Ensure stats counters (`frames_skipped_interval`) increment once.

Suggested Code Changes:
- Remove the second duplicated block entirely.
- Keep the interval check near decision finalization, after motion/cooldown evaluation and before updating `self.previous_gray`.

Example patch sketch (retain one block):
```
current_time = datetime.now()
if (
    self.config.max_inference_interval_seconds > 0
    and self.last_inference_time is not None
    and (current_time - self.last_inference_time).total_seconds() >= self.config.max_inference_interval_seconds
):
    significant_motion = True
    self.stats["frames_skipped_interval"] = self.stats.get("frames_skipped_interval", 0) + 1
    logger.debug(...)

if significant_motion:
    self.last_inference_time = current_time
```

Tests
- Unit test: simulate frames with no motion and last inference older than `max_inference_interval_seconds` ➜ triggers exactly once.
- Unit test: verify `frames_skipped_interval` increments once per forced inference.

Acceptance Criteria
- No double increments; `last_inference_time` updated exactly once per inference decision.

Risks / Rollout
- Low. Simple code removal; validate in CI.

---

### 3) manager.py — Async method used without await (`_calculate_worker_assignments`)

Problem
- `_worker_management_loop` assigns `camera_assignments = self._calculate_worker_assignments()` but `_calculate_worker_assignments` is declared `async`, returning a coroutine instead of dict. This will cause failures when the loop tries to use the result.

Root Cause
- Signature mismatch: the method body is fully synchronous but declared `async`.

Proposed Fix
Option A (preferred): make `_calculate_worker_assignments` synchronous by removing `async` and returning the dict directly.
Option B: keep it async and add `await` in the caller; unnecessary overhead here.

Suggested Code Changes:
- In `manager.py`:
  - Change `async def _calculate_worker_assignments(...)` to `def _calculate_worker_assignments(...)`.
  - In `_worker_management_loop`, keep `camera_assignments = self._calculate_worker_assignments()` (no await required).

Secondary Cleanups (optional but recommended):
- Review other helpers declared `async` but never awaited; align signatures with actual behavior.

Tests
- Unit test: with existing leases and camera UUIDs, `_calculate_worker_assignments` returns expected mapping (round‑robin fill) and `_worker_management_loop` can run one iteration without raising.

Acceptance Criteria
- `_worker_management_loop` consistently receives a dict and proceeds to `_adjust_workers` without exceptions.

Risks / Rollout
- Low. Signature change is internal to the class; ensure no external callers rely on `await`.

---

### 4) debug_vis.py — `DebugManager.close_all()` references nonexistent `_sinks`

Problem
- `DebugManager` uses `_publishers` as the internal map, but `close_all` iterates `self._sinks`, which does not exist, causing an `AttributeError`.

Root Cause
- Incomplete refactor from “sinks” to “publishers”.

Proposed Fix
1) Align `close_all()` with current internal naming.
2) Provide a symmetric method to stop all publishers and shut down the HTTP server properly.

Suggested Code Changes:
- In `somba_pipeline/debug_vis.py`:
  - Replace the body of `close_all` with:
```
def close_all(self):
    with self._lock:
        pubs = list(self._publishers.values())
        self._publishers.clear()
    for pub in pubs:
        try:
            if hasattr(pub, "close"):
                pub.close()
        except Exception:
            pass
```
- Consider also calling `DebugManager.shutdown_all()` if the intention is to stop the shared HTTP server (document behavior).

Tests
- Unit test: create manager, start multiple publishers via `start`, call `close_all`, assert no exceptions and no publishers remain; if server shutdown is desired, assert handler no longer serves streams.

Acceptance Criteria
- `close_all()` executes without errors and cleans up publishers.

Risks / Rollout
- Low. Behavior aligns with intended semantics.

---

### 5) worker_process.py — Starts `-m somba_pipeline.worker` but `worker.py` lacks a CLI entrypoint

Problem
- `WorkerProcess._build_command` runs `python -m somba_pipeline.worker --config <path> --worker-id <id> [--cameras ...]`.
- `somba_pipeline/worker.py` defines no `if __name__ == "__main__":` block nor an argparse CLI to accept these arguments. Execution will fail or do nothing.

Root Cause
- Mismatch between process manager expectations and module implementation.

Proposed Fix
Option A (recommended): Add a CLI entrypoint to `worker.py` that:
- Parses `--config`, `--worker-id`, `--cameras` (optional), and starts a `ProductionWorker` accordingly.
- Starts Prometheus metrics and required background tasks.
Option B: Change `WorkerProcess` to call a dedicated module that already has a CLI, or provide a small wrapper script (e.g., `scripts/production_worker.py`).

Suggested Code Changes (Option A outline):
- In `somba_pipeline/worker.py` add at bottom:
```
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Somba Production Worker")
    parser.add_argument("--config", required=True, help="Path to shard/worker config JSON")
    parser.add_argument("--worker-id", required=True, help="Worker ID")
    parser.add_argument("--cameras", help="Comma‑separated camera UUIDs (optional)")
    args = parser.parse_args()

    cfg = ShardConfig.from_json_file(args.config)
    # Optionally filter sources by --cameras
    if args.cameras:
        want = set(x.strip() for x in args.cameras.split(",") if x.strip())
        cfg.sources = [s for s in cfg.sources if s.get("camera_uuid") in want]
        cfg.cameras = {k: v for k, v in cfg.cameras.items() if k in want}

    worker = ProductionWorker(cfg, config_path=args.config)
    # TODO: bootstrap the inference pipeline and event loops as currently done by Manager
    # Provide a minimal run loop or integrate with existing start lifecycle
    # e.g., worker.run() or equivalent method if added

if __name__ == "__main__":
    main()
```

Note: Since `ProductionWorker` currently appears to be orchestrated by the manager and integrates with InferencePipeline, you may need to expose a `run()` coroutine or method to start the full lifecycle. Alternatively, Option B is to introduce a thin wrapper script under `scripts/` that imports `ProductionWorker` and drives it with the same logic.

Tests
- Integration test (lightweight): spawn `WorkerProcess` with a simple config pointing to a mocked stream and verify the subprocess starts and responds to a basic health endpoint (or at least remains alive long enough to report healthy). If full video pipeline is heavy, mock pipeline startup.
- Unit test for CLI parsing: invoke `python -m somba_pipeline.worker --help` and ensure expected options are present (can be done via subprocess in CI if allowed).

Acceptance Criteria
- Running the command from `WorkerProcess` successfully starts a worker process that consumes the provided config and (at minimum) initializes its subsystems.

Risks / Rollout
- Medium: Requires careful bootstrapping of the `ProductionWorker` lifecycle (metrics server, event loop, InferencePipeline init). Consider implementing a minimal `run()` path that can be used both by manager and CLI.

---

## Additional Recommendations (Nice‑to‑have follow‑ups)

Although not raised as “priority” bugs, the following will improve clarity and reliability:

1) Unify zone mask builders
- Eliminate duplication by having `motion_detection` and `zero_copy_motion_detector` use the `zones.ZoneMaskBuilder` (or centralize into a new `zone_masks.py`).

2) Reduce duplication between motion detectors
- Factor common primitives (ROI masking, adaptive threshold, morphology, contour filtering) into `motion_utils.py` with unit tests.

3) Tame side effects in `worker.py`
- Move environment variable setup behind a function or `main()` guard; document envs in README/config.

4) Split `worker.py` into focused modules
- Consider `worker_metrics.py`, `worker_debug.py`, `worker_events.py`, `worker_gating.py` to make future changes safer and add targeted tests.

5) Logging hygiene
- Downgrade frequent debug logs in hot loops or protect them with periodic sampling; add a module‑level toggle for diagnostics.


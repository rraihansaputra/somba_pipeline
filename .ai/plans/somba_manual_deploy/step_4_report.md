## Step 4 — Metrics & Health Endpoints

**Outcome:** ✅ Completed on `dev/somba_manual_deploy`

- Added `somba_pipeline.metrics` Prometheus registry and `/metrics` handler; the worker now runs an embedded `aiohttp` server on `SOMBA_METRICS_PORT`.
- Introduced the `HealthReporter` with per-component status and camera telemetry (`state`, `fps`, `last_frame_ts`), exposed via `/healthz`.
- `EdgeWorker` now manages an AMQP monitor loop so health reflects connection state; cameras start as *connecting* and are promoted to *up* by the smoke/demo helpers.
- `--smoke-publish` gained `--smoke-hold-seconds` (default `5s`). During the hold window the worker keeps `/metrics` & `/healthz` live so the demo can curl both endpoints without the full runtime.
- Updated docs & compose runbook (`deploy/README.md`, root `README.md`) with new commands; the contract verifier uses `--smoke-hold-seconds 0` to keep CI fast.
- Added unit tests (`tests/unit/test_health_metrics.py`) covering the health snapshot, HTTP status codes, and Prometheus handler content-type.

**Demo snippet**

```bash
uv run --env-file deploy/.env.edge.dev python -m somba_pipeline.worker \
  --smoke-publish --smoke-hold-seconds 20
# In a second shell
curl http://localhost:9108/metrics | head
curl http://localhost:9108/healthz | jq
```

`/healthz` reports per-camera state, and `/metrics` exposes the `somba_*` counters/gauges for Prometheus scraping.

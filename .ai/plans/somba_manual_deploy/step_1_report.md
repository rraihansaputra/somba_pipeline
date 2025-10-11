# Step 1 — Roboflow ENV Parameterization (Config Report)

**Outcome:** ✅ Completed on `dev/somba_manual_deploy`

## Highlights
- Introduced `somba_pipeline/core/config.py` to centralise environment parsing, validation, and edge ID generation per the frozen contract.
- Added `--dry-config` entrypoint in `somba_pipeline/worker.py` that logs a structured “Config Report” and fails fast when required Roboflow variables are missing.
- Seeded default health/metrics scaffolding so runtime state reflects configuration readiness.

## Demo Notes
- `uv run --env-file deploy/.env.edge.dev python -m somba_pipeline.worker --dry-config` now prints the config report and exits cleanly once required env vars are satisfied.
- Missing env values (e.g., removing `SOMBA_ROBOFLOW_API_KEY`) surface immediate actionable errors.

## Follow-ups
- Wire the legacy inference loop back in while continuing to use `core.config` as the single source of truth.
- Extend the config report to include AMQP/Shovel runtime state once those services initialise.

```bash
uv run --env-file deploy/.env.edge.dev python -m somba_pipeline.worker --dry-config
```

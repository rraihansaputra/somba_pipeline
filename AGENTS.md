# Repository Guidelines

## Project Structure & Module Organization
- `somba_pipeline/` — core worker modules: `worker.py`, `motion_detection.py`, `zone_attribution.py`, `control_plane_*.py`, `performance_monitor.py`, and related utilities.
- `config/` — example shard and runtime configs (e.g., `config/test_shard.json`).
- `tests/` — pytest suite with `unit/` and `integration/` subpackages.
- `scripts/` — helper scripts for local development (e.g., `scripts/run_tests.py`).
- `docs/`, `plan/`, `inference/` — design notes, plans, and experimentation assets.

## Build, Test, and Development Commands
- Install deps: `uv sync`
- Run worker: `uv run production-worker config/test_shard.json`
- Mock control plane: `uv run mock-control-plane`
- Test (all): `uv run pytest`
- Test (filter): `uv run pytest -k "motion_detection"`
- Coverage HTML: `uv run pytest --cov --cov-report=html` (outputs to `htmlcov/`)
- Lint: `uv run ruff check .`
- Format: `uv run ruff format .`

## Coding Style & Naming Conventions
- Python 3.11; 4‑space indentation; UTF‑8.
- Names: `snake_case` for modules/functions, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants.
- Prefer type hints and small, focused functions. Add docstrings for public APIs.
- Use Ruff defaults for lint + format. Fix warnings or justify with focused `# noqa`.

## Testing Guidelines
- Framework: `pytest` with `pytest-asyncio` (asyncio mode is auto).
- Location/naming: under `tests/`; files `test_*.py`, classes `Test*`, functions `test_*`.
- Write deterministic unit tests and high‑value integration tests (mock I/O when feasible).
- Maintain/improve coverage; investigate lines shown as missing in `--cov-report=term-missing`.

## Commit & Pull Request Guidelines
- Commits: imperative, present tense, concise subjects (e.g., `add motion gating to worker`).
- Group related changes; keep diffs focused. Reference issues (`Fixes #123`).
- PRs include: clear description, rationale, test coverage notes, run instructions, and any relevant logs/screenshots. Update docs/config examples when behavior changes.

## Security & Configuration Tips
- Do not commit secrets or real broker URLs. Keep credentials in env vars or local config files ignored by Git.
- Prefer `uv` for reproducible environments (`uv.lock` is authoritative). Do not edit lockfiles manually.
- Metrics default to Prometheus on port `9108`; ensure ports and broker endpoints are configurable via config or environment.


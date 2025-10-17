# SOMBA Pipeline (Manual Deploy Track)

This repository hosts the edge worker for the “manual config, Roboflow-only” deployment track. It contains the worker runtime, frozen AMQP contract, verification helpers, and the Docker assets required to spin up the local edge stack.

## Repository Layout

| Path | Purpose |
| - | - |
| `somba_pipeline/` | Worker code (configuration loader, worker entrypoint, events publisher, metrics/health helpers, segment indexer). |
| `deploy/` | Docker Compose stack for RabbitMQ, init container, worker, and gateway. |
| `examples/` | Sample manual configuration (`cameras.yaml`). |
| `docs/contracts/amqp.md` | Authoritative copy of the frozen AMQP contract (exchanges, routing keys, envelopes). |
| `scripts/verify_smoke_publish.py` | Contract-aware smoke test that validates published messages against the schema. |
| `.ai/plans/somba_manual_deploy/` | Implementation plan, step reports, and specification addenda for this track. |

## Prerequisites

- Python 3.11 with [uv](https://github.com/astral-sh/uv) for dependency management.
- Docker Desktop (or compatible) for running the local RabbitMQ stack.
- Access to Roboflow credentials (workspace, workflow, API key) when exercising live inference (not required for the synthetic smoke test).

Install dependencies once:

```bash
uv sync
```

## Working Through the Manual Deploy Steps

### 1. Parameterise Roboflow configuration (`--dry-config`)

Copy the sample environment file and update the Roboflow fields as needed:

```bash
cp .env.edge.example .env.edge.dev
# edit .env.edge.dev with your secrets / overrides
```

Validate that the worker picks up the environment variables and fails fast when required values are missing:

```bash
uv run --env-file deploy/.env.edge.dev python -m somba_pipeline.worker --dry-config
```

You should see the “SOMBA Edge Config Report” block with your values; removing a required env should produce a clear error.

### 2. Freeze and verify the AMQP contract (`scripts/verify_smoke_publish.py`)

Bring up the RabbitMQ stack and run the schema-aware smoke test. The helper script binds a temporary queue, executes `--smoke-publish`, and asserts the emitted messages match `docs/contracts/amqp.md`.

```bash
cp deploy/.env.edge.dev deploy/.env.edge
docker compose -f deploy/docker-compose.edge.yml up -d rabbitmq rabbitmq-init

SOMBA_ROBOFLOW_API_KEY=dummy SOMBA_ROBOFLOW_WORKSPACE=acme SOMBA_ROBOFLOW_WORKFLOW_ID=people-vehicle-v7 SOMBA_ROBOFLOW_API_BASE=https://api.roboflow.com SOMBA_ACCEL=auto SOMBA_CAMERAS_FILE=examples/cameras.yaml SOMBA_METRICS_PORT=9108 SOMBA_LOG_LEVEL=INFO SOMBA_AMQP_HOST=localhost SOMBA_AMQP_PORT=5672 SOMBA_AMQP_VHOST=somba_v1 SOMBA_AMQP_USERNAME=somba SOMBA_AMQP_PASSWORD=somba SOMBA_AMQP_TLS=false SOMBA_SHOVEL_ENABLE_STATUS=false SOMBA_SHOVEL_ENABLE_INFERENCE=false SOMBA_SHOVEL_RECONNECT_MS=5000 uv run python scripts/verify_smoke_publish.py

docker compose -f deploy/docker-compose.edge.yml down
rm deploy/.env.edge
```

Successful output ends with `Smoke publish events validated successfully.` The script raises assertions if any payload deviates from the frozen contract.

### 3. Observe metrics & health endpoints (`--smoke-publish --smoke-hold-seconds`)

Step 4 introduces the Prometheus `/metrics` and JSON `/healthz` endpoints. The worker’s smoke mode now keeps these endpoints alive for a short window so you can demo them without wiring the full runtime:

```bash
uv run --env-file deploy/.env.edge.dev python -m somba_pipeline.worker \
  --smoke-publish --smoke-hold-seconds 20

# In another terminal while the worker is holding the port:
curl http://localhost:9108/metrics
curl http://localhost:9108/healthz | jq
```

Use `--smoke-hold-seconds 0` in automation (the verification script does this) to keep smoke runs fast.

### 4. Bring up the diagnostics stack (worker + RabbitMQ + gateway)

The edge compose file launches RabbitMQ (with shovels and management UI), the production worker, and the diagnostics gateway in one command. Review `deploy/README.md` for the full runbook; the quick start is:

```bash
cd deploy
cp .env.edge.example .env.edge    # fill in Roboflow + shovel credentials
docker compose -f docker-compose.edge.yml up --build
```

- Worker metrics/health: `http://localhost:${SOMBA_METRICS_PORT:-9108}`
- Segment indexer metrics/health: `http://localhost:${SOMBA_INDEXER_METRICS_PORT:-9110}`
- Diagnostics UI: `http://localhost:${EDGE_GATEWAY_PORT:-7010}` (shows edge ID, worker version, per-camera state, and quick links)
- RabbitMQ management UI: `http://localhost:${SOMBA_RABBITMQ_MANAGEMENT_PORT:-15672}`

Enable the shovels in `.env.edge` (`SOMBA_SHOVEL_ENABLE_STATUS/INFERENCE=true`) and provide `SOMBA_SHOVEL_CP_URI` to forward events to the bundled control-plane broker.

### 5. Run the production worker (live Roboflow inference)

With real camera RTSP URLs in `SOMBA_CAMERAS_FILE` and Roboflow credentials set, start the worker normally:

```bash
uv run --env-file deploy/.env.edge.dev python -m somba_pipeline.worker
```

The worker will:

- initialise the Roboflow workflow specified by `SOMBA_ROBOFLOW_WORKFLOW_ID`
- pull frames from each configured camera, update Prometheus metrics, and mark camera state in `/healthz`
- emit status heartbeats on `somba.events.status` and inference envelopes on `somba.events.inference`
- surface camera status, FPS, and worker version on the diagnostics gateway homepage

Watch RabbitMQ’s management UI (or a consumer bound to the exchanges) to confirm `inference.edge-<id>.<camera>` routing keys carry real detections with normalised `bbox_xywh_norm` values.

### Further reading

The detailed step-by-step specification and progress reports live under `.ai/plans/somba_manual_deploy/`.

## Segment Indexer

The SOMBA pipeline includes a segment indexer service that provides real-time indexing of video segments for quick lookups and upload deduplication. See `SEGMENT_INDEXER_README.md` for detailed documentation.

### CLI Usage

```bash
# List segments
uv run somba-index ls

# Get specific segment
uv run somba-index get cam-front-door 20251012T1206

# Find covering segments
uv run somba-index covering cam-front-door 2025-10-12T12:05:00Z 2025-10-12T12:08:00Z

# Show statistics
uv run somba-index stats
```

### Service Usage

```bash
# Start indexer service
uv run somba-indexer-service

# Access health and metrics
curl http://localhost:9110/healthz
curl http://localhost:9110/metrics
```

## Additional Notes

- The worker exposes `/metrics` and `/healthz` on `SOMBA_METRICS_PORT` once the full runtime is wired in Step 4.
- The segment indexer exposes `/metrics` and `/healthz` on `SOMBA_INDEXER_METRICS_PORT` (default 9110).
- The new `--smoke-hold-seconds` flag controls how long the smoke demo keeps metrics/health online; CI helpers pass `0` to avoid the extra wait.
- Shovels default to disabled in the local compose stack; enabling them without `SOMBA_SHOVEL_CP_URI` causes the init job to fail fast (by design).
- Refer to `docs/contracts/amqp.md` for any updates to the contract—tests and publishers must always import from `somba_pipeline.events.contracts` to avoid drift.

## Testing

| Type | Command |
| - | - |
| Contract smoke test | `uv run python scripts/verify_smoke_publish.py` |
| Unit tests | `uv run pytest tests/unit` |
| Integration tests | `uv run pytest tests/integration` |
| Full suite | `uv run pytest` |

Legacy Phase 2/4 scripts remain available under `scripts/` for backward compatibility with earlier tracks.

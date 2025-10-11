# Step 2 — AMQP Contract Freeze & Smoke Publish

**Outcome:** ✅ Completed on `dev/somba_manual_deploy`

## Highlights
- Locked the AMQP contract doc (`docs/contracts/amqp.md`) to exactly match the frozen exchanges, routing keys, and envelope definitions from §4.2–4.4.
- Hardened the smoke-publish flow to emit contract-compliant status/inference messages while recording success/failure metrics on publish confirms.
- Ensured `PublishError` failures now update metrics and surface structured logs so outages are visible in `/metrics` and operator logs.

## Demo Notes
- `uv run --env-file deploy/.env.edge.dev python -m somba_pipeline.worker --smoke-publish` publishes a heartbeat, per-camera status, and inference payloads to RabbitMQ (requires broker reachable at `SOMBA_AMQP_HOST`).
- Metrics counters `somba_amqp_publish_total{exchange="status|inference",result="ok|fail"}` increase as the smoke test executes or encounters failures.

## Follow-ups
- Integrate the same publisher and metrics hooks into the real inference pipeline loop (planned for later stages).
- Add an automated integration test using a temporary RabbitMQ container when CI resources are available.

## Verification
- `docker compose -f deploy/docker-compose.edge.yml up -d rabbitmq rabbitmq-init` boots RabbitMQ and declares the exchanges/user.
- `uv run ... --smoke-publish` (with local RabbitMQ credentials) publishes heartbeat, per-camera status, and inference events; logs confirm routing keys and metrics increment.
- Stack was torn down with `docker compose -f deploy/docker-compose.edge.yml down` after the test.

```bash
cp deploy/.env.edge.dev deploy/.env.edge
docker compose -f deploy/docker-compose.edge.yml up -d rabbitmq rabbitmq-init

SOMBA_ROBOFLOW_API_KEY=dummy \
SOMBA_ROBOFLOW_WORKSPACE=acme \
SOMBA_ROBOFLOW_WORKFLOW_ID=people-vehicle-v7 \
SOMBA_ROBOFLOW_API_BASE=https://api.roboflow.com \
SOMBA_ACCEL=auto \
SOMBA_CAMERAS_FILE=examples/cameras.yaml \
SOMBA_METRICS_PORT=9108 \
SOMBA_LOG_LEVEL=INFO \
SOMBA_AMQP_HOST=localhost \
SOMBA_AMQP_PORT=5672 \
SOMBA_AMQP_VHOST=somba_v1 \
SOMBA_AMQP_USERNAME=somba \
SOMBA_AMQP_PASSWORD=somba \
SOMBA_AMQP_TLS=false \
SOMBA_SHOVEL_ENABLE_STATUS=false \
SOMBA_SHOVEL_ENABLE_INFERENCE=false \
SOMBA_SHOVEL_RECONNECT_MS=5000 \
uv run python -m somba_pipeline.worker --smoke-publish

docker compose -f deploy/docker-compose.edge.yml down
rm deploy/.env.edge
```

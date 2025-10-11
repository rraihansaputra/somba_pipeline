# SOMBA Edge Compose Stack

This stack brings up the edge worker, RabbitMQ (with management UI and shovels), and the diagnostics gateway in a single command.

## Prerequisites

1. Copy the default environment file and update credentials:

   ```bash
   cd deploy
   cp .env.edge.example .env.edge
   ```

   Fill in `SOMBA_ROBOFLOW_API_KEY`, optional `SOMBA_SHOVEL_CP_URI`, and adjust any ports as needed.

2. Provide a cameras configuration file. The default mounting expects `../examples/cameras.yaml`, or set `SOMBA_CAMERAS_FILE` in `.env.edge`.

## Running

```bash
docker compose -f docker-compose.edge.yml up --build
```

Services:

- `rabbitmq` — AMQP broker with management UI on `http://localhost:${SOMBA_RABBITMQ_MANAGEMENT_PORT:-15672}`.
- `rabbitmq-init` — bootstraps vhost/user/exchanges and optional shovels (fails fast if shovels enabled without `SOMBA_SHOVEL_CP_URI`).
- `somba_worker` — edge worker; metrics and health at `http://localhost:${SOMBA_METRICS_PORT:-9108}`.
- `edge_gateway` — diagnostics UI on `http://localhost:${EDGE_GATEWAY_PORT:-7010}`.

Shovels are disabled by default. Set `SOMBA_SHOVEL_ENABLE_STATUS=true` or `SOMBA_SHOVEL_ENABLE_INFERENCE=true` **and** provide `SOMBA_SHOVEL_CP_URI` to forward events to the control plane.

## Common Checks

- Worker configuration report: `docker compose -f docker-compose.edge.yml run --rm somba_worker python -m somba_pipeline.worker --dry-config`.
- Smoke publish contract check: `docker compose -f docker-compose.edge.yml run --rm somba_worker python -m somba_pipeline.worker --smoke-publish`.
- Diagnostics dashboard: browse to `http://localhost:${EDGE_GATEWAY_PORT:-7010}` for camera status, health summaries, and quick links to the worker metrics and RabbitMQ UI.

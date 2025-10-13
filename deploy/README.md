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
3. Provide an `rclone` config for uploads:
   - Edit `secrets/rclone.conf` (or point `SOMBA_RCLONE_CONFIG` in `.env.edge` to another file).
   - The bundled example targets a demo MinIO endpoint; replace credentials/endpoint before real deployments.
4. Populate the control-plane storage credentials in `.env.edge` (`CP_S3_*`) so the CP video consumer can presign uploaded segments.

## Running

```bash
docker compose -f docker-compose.edge.yml up --build
```

Services:

- `rabbitmq` — AMQP broker with management UI on `http://localhost:${SOMBA_RABBITMQ_MANAGEMENT_PORT:-15672}`.
- `rabbitmq-init` — bootstraps vhost/user/exchanges and optional shovels (fails fast if shovels enabled without `SOMBA_SHOVEL_CP_URI`).
- `somba_worker` — edge worker; metrics and health at `http://localhost:${SOMBA_METRICS_PORT:-9108}`.
- `edge_gateway` — diagnostics UI on `http://localhost:${EDGE_GATEWAY_PORT:-7010}`.
- `cp_rabbitmq` — local stand-in for the Control Plane broker, management UI on `http://localhost:${CP_RABBITMQ_MANAGEMENT_PORT:-25672}`.
- `cp_rabbitmq-init` — declares the vhost/user/exchanges on the CP broker so shovels can land successfully.
- `somba_retention` — enforces local recording retention policies and exports metrics on `http://localhost:${SOMBA_RETENTION_METRICS_PORT:-9112}`.
- `cp_video_consumer` — subscribes to `video.segment.uploaded` events, persists metadata, and exposes `/presign` on `http://localhost:${CP_VIDEO_CONSUMER_PORT:-8081}`.

Shovels are disabled by default. Set `SOMBA_SHOVEL_ENABLE_STATUS=true` or `SOMBA_SHOVEL_ENABLE_INFERENCE=true` **and** provide `SOMBA_SHOVEL_CP_URI` to forward events to the control plane.

## Common Checks

- Worker configuration report: `docker compose -f docker-compose.edge.yml run --rm somba_worker python -m somba_pipeline.worker --dry-config`.
- Smoke publish contract check: `docker compose -f docker-compose.edge.yml run --rm somba_worker python -m somba_pipeline.worker --smoke-publish --smoke-hold-seconds 0`.
- Smoke publish with metrics/health demo: `docker compose -f docker-compose.edge.yml run --rm somba_worker python -m somba_pipeline.worker --smoke-publish --smoke-hold-seconds 20` (curl the worker container on `${SOMBA_METRICS_PORT}` while it holds the port open).
- Diagnostics dashboard: browse to `http://localhost:${EDGE_GATEWAY_PORT:-7010}` for camera status, health summaries, and quick links to the worker metrics and RabbitMQ UI.
- RabbitMQ bootstrap verification: `docker compose -f docker-compose.edge.yml logs rabbitmq-init` should end with “RabbitMQ initialization complete.” and the management UI lists `somba.events.status`, `somba.events.inference`, and `somba.video` as durable topic exchanges. The queues `video.upload.requests` (with DLX `video.upload.dlq`) should also be present when `VIDEO_DECLARE_UPLOAD_QUEUE=true`.
- Retention health: `curl http://localhost:${SOMBA_RETENTION_METRICS_PORT:-9112}/healthz` returns `healthy: true` when disk usage is below the red threshold and the last run succeeded; `/metrics` exposes retention counters and disk utilisation.
- CP consumer check: `curl http://localhost:${CP_VIDEO_CONSUMER_PORT:-8081}/healthz` should report `amqp_connected: true`; `curl 'http://localhost:${CP_VIDEO_CONSUMER_PORT:-8081}/presign?key=test&ttl=120'` returns a presigned URL when `CP_S3_*` are correctly configured.
- Shovel forwarding check:
  1. Ensure `.env.edge` has `SOMBA_SHOVEL_ENABLE_STATUS=true` and `SOMBA_SHOVEL_ENABLE_INFERENCE=true`. The example file points the shovels at the bundled `cp_rabbitmq`.
  2. Run the smoke publish command above.
  3. Visit the CP management UI (`http://localhost:${CP_RABBITMQ_MANAGEMENT_PORT:-25672}`) and confirm the exchanges show incoming publish rates. The Shovels page on the edge broker should list `somba.status` and `somba.inference` as “running”.

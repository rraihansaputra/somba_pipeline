# CP Video Consumer

Lightweight FastAPI control-plane service that:

- Subscribes to `somba.video` exchange (`video.segment.uploaded.#`) via RabbitMQ.
- Persists uploaded segment metadata into a SQLite database (`SEGMENT_DB_PATH`).
- Exposes `/healthz`, `/metrics`, `/api/video/segments`, and `/presign` endpoints.

## Configuration

All configuration is driven by environment variables (mirrored in `deploy/.env.edge`):

| Variable | Description |
| --- | --- |
| `AMQP_*` | Connection settings for the control-plane RabbitMQ instance. |
| `VIDEO_EXCHANGE` / `VIDEO_ROUTING_KEY` | Exchange and binding for uploaded segment events. |
| `SEGMENT_DB_PATH` | Location of the SQLite file mounted via the compose volume. |
| `S3_*` | S3/MinIO credentials used to generate presigned download URLs. |

## local run

```bash
export AMQP_URL=amqp://user:pass@localhost:5672/somba_v1
export VIDEO_EXCHANGE=somba.video
export S3_BUCKET=somba-raw
export S3_ENDPOINT=http://localhost:9000
export S3_ACCESS_KEY=minio
export S3_SECRET_KEY=minio123
uvicorn app:app --reload --port 8081
```

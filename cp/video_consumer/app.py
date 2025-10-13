"""Entry point for the control plane video consumer service."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse

from .amqp_consumer import AmqpVideoConsumer
from .db import SegmentStore
from .storage import StorageClient

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
LOG = logging.getLogger("cp.video_consumer.app")

app = FastAPI(title="SOMBA CP Video Consumer", version="0.1.0")


def build_amqp_url() -> str:
    """Construct an AMQP URL from environment variables."""
    if url := os.getenv("AMQP_URL"):
        return url

    host = os.getenv("AMQP_HOST", "cp-rabbitmq")
    port = os.getenv("AMQP_PORT", "5672")
    username = os.getenv("AMQP_USERNAME", "cp_somba")
    password = os.getenv("AMQP_PASSWORD", "somba")
    vhost = os.getenv("AMQP_VHOST", "somba_v1")
    tls_enabled = os.getenv("AMQP_TLS", "false").strip().lower() == "true"
    scheme = "amqps" if tls_enabled else "amqp"
    return f"{scheme}://{username}:{password}@{host}:{port}/{vhost}"


async def get_store() -> SegmentStore:
    return app.state.store  # type: ignore[attr-defined]


async def get_consumer() -> AmqpVideoConsumer:
    return app.state.consumer  # type: ignore[attr-defined]


async def get_storage() -> StorageClient:
    return app.state.storage  # type: ignore[attr-defined]


@app.on_event("startup")
async def startup_event() -> None:
    LOG.info("Starting CP video consumer service")

    db_path = Path(os.getenv("SEGMENT_DB_PATH", "/var/lib/cp-video-consumer/video_segments.db"))
    store = SegmentStore(db_path=db_path)
    await store.initialize()

    storage = StorageClient.from_env()
    storage_healthy = storage.check_health()
    app.state.storage_healthy = storage_healthy

    amqp_url = build_amqp_url()
    exchange = os.getenv("VIDEO_EXCHANGE", "somba.video")
    routing_key = os.getenv("VIDEO_ROUTING_KEY", "video.segment.uploaded.#")
    consumer = AmqpVideoConsumer(
        amqp_url=amqp_url,
        exchange_name=exchange,
        routing_key=routing_key,
        store=store,
    )
    await consumer.start()

    app.state.store = store
    app.state.consumer = consumer
    app.state.storage = storage


@app.on_event("shutdown")
async def shutdown_event() -> None:
    LOG.info("Stopping CP video consumer service")
    consumer: AmqpVideoConsumer = app.state.consumer  # type: ignore[attr-defined]
    await consumer.stop()


@app.get("/healthz")
async def healthz(
    consumer: AmqpVideoConsumer = Depends(get_consumer),
    store: SegmentStore = Depends(get_store),
    storage: StorageClient = Depends(get_storage),
) -> JSONResponse:
    stats = await store.stats()
    connected = consumer.is_connected
    last_event_ts = consumer.metrics.last_event_ts
    last_event_received = consumer.metrics.last_event_received_at

    storage_ok = storage.check_health()
    app.state.storage_healthy = storage_ok  # type: ignore[attr-defined]
    healthy = connected and storage_ok
    status_code = 200 if healthy else 503

    payload = {
        "status": "ok" if healthy else "degraded",
        "amqp_connected": connected,
        "storage_healthy": storage_ok,
        "last_event_ts": last_event_ts,
        "last_event_received_at": last_event_received,
        "metrics": consumer.snapshot(),
        "store": stats,
    }
    return JSONResponse(payload, status_code=status_code)


@app.get("/metrics")
async def metrics(
    consumer: AmqpVideoConsumer = Depends(get_consumer),
    store: SegmentStore = Depends(get_store),
) -> PlainTextResponse:
    stats = await store.stats()
    last_received = consumer.metrics.last_event_received_at or ""
    last_event_ts = consumer.metrics.last_event_ts or ""
    body = [
        "# HELP somba_cp_video_events_total Total video.segment.uploaded events processed",
        "# TYPE somba_cp_video_events_total counter",
        f"somba_cp_video_events_total {consumer.metrics.events_processed}",
        "",
        "# HELP somba_cp_video_events_failed_total Total video events that failed processing",
        "# TYPE somba_cp_video_events_failed_total counter",
        f"somba_cp_video_events_failed_total {consumer.metrics.events_failed}",
        "",
        "# HELP somba_cp_video_connected Is the consumer connected to AMQP (1=yes)",
        "# TYPE somba_cp_video_connected gauge",
        f"somba_cp_video_connected {1 if consumer.is_connected else 0}",
        "",
        "# HELP somba_cp_video_last_event_ts Last event timestamp (epoch seconds) or 0",
        "# TYPE somba_cp_video_last_event_ts gauge",
    ]

    last_event_epoch = 0
    if last_event_ts:
        try:
            dt = datetime.fromisoformat(last_event_ts.replace("Z", "+00:00"))
            last_event_epoch = int(dt.timestamp())
        except ValueError:
            pass
    body.append(f"somba_cp_video_last_event_ts {last_event_epoch}")
    body.extend(
        [
            "",
            "# HELP somba_cp_video_store_segments_total Total segments recorded in the CP store",
            "# TYPE somba_cp_video_store_segments_total gauge",
            f"somba_cp_video_store_segments_total {stats['total_segments']}",
            "",
            "# HELP somba_cp_video_store_distinct_cameras Distinct camera IDs observed",
            "# TYPE somba_cp_video_store_distinct_cameras gauge",
            f"somba_cp_video_store_distinct_cameras {stats['distinct_cameras']}",
            "",
            "# HELP somba_cp_video_last_event_received_at Last event reception epoch seconds",
            "# TYPE somba_cp_video_last_event_received_at gauge",
        ]
    )
    last_received_epoch = 0
    if last_received:
        try:
            dt = datetime.fromisoformat(last_received.replace("Z", "+00:00"))
            last_received_epoch = int(dt.timestamp())
        except ValueError:
            pass
    body.append(f"somba_cp_video_last_event_received_at {last_received_epoch}")

    return PlainTextResponse("\n".join(body))


@app.get("/api/video/segments")
async def list_segments(
    limit: int = Query(default=50, ge=1, le=200),
    store: SegmentStore = Depends(get_store),
) -> Dict[str, Any]:
    segments = await store.recent_segments(limit=limit)
    return {"segments": segments, "count": len(segments)}


@app.get("/presign")
async def presign(
    key: str = Query(..., description="Object storage key to presign"),
    ttl: int = Query(300, ge=60, le=86400, description="URL validity in seconds"),
    storage: StorageClient = Depends(get_storage),
) -> Dict[str, Any]:
    try:
        url = storage.presign(key=key, expires_in=ttl)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {"url": url, "object_key": key, "expires_in": ttl}

#!/usr/bin/env python3
"""
Helper to validate the edge/control-plane RabbitMQ topology for SOMBA video uploads.

Features:
  * Passive declare of exchanges/queues to ensure bootstrap succeeded.
  * Optional dead-letter queue check.
  * Optional test publish of a synthetic `video.segment.uploaded` event.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Optional

import aio_pika


def _env_or_default(key: str, default: str) -> str:
    return os.getenv(key, default)


def build_amqp_url(
    host: str,
    port: int,
    username: str,
    password: str,
    vhost: str,
    tls: bool,
) -> str:
    scheme = "amqps" if tls else "amqp"
    return f"{scheme}://{username}:{password}@{host}:{port}/{vhost}"


async def _passive_declare(channel: aio_pika.Channel, name: str, kind: str) -> None:
    if kind == "exchange":
        await channel.declare_exchange(name, passive=True)
    elif kind == "queue":
        await channel.declare_queue(name, passive=True)
    else:
        raise ValueError(f"Unknown passive declare kind: {kind}")


def _synthetic_payload(edge_id: str, camera_id: str) -> dict:
    now = datetime.now(timezone.utc)
    minute_key = now.strftime("%Y/%m/%d/%H/%M")
    object_key = f"sites/{edge_id}/{camera_id}/{minute_key}/{camera_id}_{now.strftime('%Y%m%dT%H%M%S')}.mp4"
    return {
        "event": "video.segment.uploaded",
        "ts_utc": now.isoformat().replace("+00:00", "Z"),
        "edge_id": edge_id,
        "camera_id": camera_id,
        "object_key": object_key,
        "bytes": 1234,
        "sha256": "synthetic-test-payload",
        "content_type": "video/mp4",
        "storage": "s3",
        "meta": {
            "duration_s": 60,
            "generator": "scripts/check_video_exchange.py",
        },
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description="Validate SOMBA video exchange and queues.")
    parser.add_argument("--host", default=_env_or_default("SOMBA_AMQP_HOST", "rabbitmq"))
    parser.add_argument("--port", type=int, default=int(_env_or_default("SOMBA_AMQP_PORT", "5672")))
    parser.add_argument("--username", default=_env_or_default("SOMBA_AMQP_USERNAME", "somba"))
    parser.add_argument("--password", default=_env_or_default("SOMBA_AMQP_PASSWORD", "somba"))
    parser.add_argument("--vhost", default=_env_or_default("SOMBA_AMQP_VHOST", "somba_v1"))
    parser.add_argument("--tls", action="store_true", default=_env_or_default("SOMBA_AMQP_TLS", "false").lower() == "true")
    parser.add_argument("--exchange", default=os.getenv("VIDEO_EXCHANGE", "somba.video"))
    parser.add_argument("--queue", default=os.getenv("VIDEO_UPLOAD_QUEUE", "video.upload.requests"))
    parser.add_argument("--dlq", default=os.getenv("VIDEO_UPLOAD_DLQ", "video.upload.dlq"))
    parser.add_argument(
        "--publish-test",
        action="store_true",
        help="Publish a synthetic video.segment.uploaded event after validation.",
    )
    parser.add_argument("--edge-id", default=os.getenv("SOMBA_EDGE_ID", "edge-test"))
    parser.add_argument("--camera-id", default="camera-test")
    parser.add_argument(
        "--routing-key",
        default=os.getenv("VIDEO_ROUTING_KEY", "video.segment.uploaded.#"),
        help="Routing key to use for the synthetic publish (ignored if --publish-test is false).",
    )

    args = parser.parse_args()

    url = build_amqp_url(
        host=args.host,
        port=args.port,
        username=args.username,
        password=args.password,
        vhost=args.vhost,
        tls=args.tls,
    )

    print(f"[check] Connecting to {url} ...")
    connection: aio_pika.RobustConnection = await aio_pika.connect_robust(url)
    try:
        channel = await connection.channel()
        await channel.set_qos(prefetch_count=10)

        print(f"[check] Passive declare exchange: {args.exchange}")
        await _passive_declare(channel, args.exchange, "exchange")

        print(f"[check] Passive declare queue: {args.queue}")
        await _passive_declare(channel, args.queue, "queue")

        if args.dlq:
            print(f"[check] Passive declare DLQ: {args.dlq}")
            await _passive_declare(channel, args.dlq, "queue")

        if args.publish_test:
            payload = _synthetic_payload(args.edge_id, args.camera_id)
            body = json.dumps(payload).encode("utf-8")
            routing_key = f"video.segment.uploaded.{args.edge_id}.{args.camera_id}"
            print(f"[check] Publishing synthetic payload with routing key '{routing_key}'")
            exchange = await channel.get_exchange(args.exchange, ensure=False)
            message = aio_pika.Message(body=body, content_type="application/json", delivery_mode=aio_pika.DeliveryMode.PERSISTENT)
            await exchange.publish(message, routing_key=routing_key)
            print("[check] Synthetic payload published (check CP consumer logs/db)")

        print("[check] Success.")
    finally:
        await connection.close()

    return 0


if __name__ == "__main__":
    asyncio.run(main())

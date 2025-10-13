"""AMQP consumer that subscribes to video.segment.uploaded events."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional
import aio_pika
from aio_pika import ExchangeType, Message

from .db import SegmentStore, build_segment_record

LOG = logging.getLogger("cp.video_consumer.amqp")


@dataclass
class ConsumerMetrics:
    """Mutable counters exposed through health and metrics endpoints."""

    events_processed: int = 0
    events_failed: int = 0
    restarts: int = 0
    last_event_ts: Optional[str] = None
    last_event_received_at: Optional[str] = None
    last_error: Optional[str] = None
    connected: bool = False
    last_delivery_tag: Optional[int] = None


class AmqpVideoConsumer:
    """Background task that consumes uploaded segment events from RabbitMQ."""

    def __init__(
        self,
        amqp_url: str,
        exchange_name: str,
        routing_key: str,
        store: SegmentStore,
        prefetch_count: int = 50,
    ) -> None:
        self._amqp_url = amqp_url
        self._exchange_name = exchange_name
        self._routing_key = routing_key
        self._store = store
        self._prefetch_count = prefetch_count

        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._metrics = ConsumerMetrics()
        self._connection: Optional[aio_pika.RobustConnection] = None

    @property
    def metrics(self) -> ConsumerMetrics:
        return self._metrics

    @property
    def is_connected(self) -> bool:
        return self._metrics.connected

    async def start(self) -> None:
        """Start the background consumer task."""
        if self._task and not self._task.done():
            return

        self._stop_event.clear()
        self._task = asyncio.create_task(self._run(), name="cp-video-consumer")

    async def stop(self) -> None:
        """Stop the background consumer task gracefully."""
        self._stop_event.set()
        if self._task:
            await self._task
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
        self._metrics.connected = False

    async def _run(self) -> None:
        """Connect to RabbitMQ and consume messages until stopped."""
        backoff_seconds = 5

        while not self._stop_event.is_set():
            try:
                self._metrics.restarts += 1
                LOG.info(
                    "Connecting to RabbitMQ exchange=%s routing_key=%s",
                    self._exchange_name,
                    self._routing_key,
                )
                self._connection = await aio_pika.connect_robust(self._amqp_url)
                channel = await self._connection.channel()
                await channel.set_qos(prefetch_count=self._prefetch_count)

                exchange = await channel.declare_exchange(
                    self._exchange_name,
                    ExchangeType.TOPIC,
                    durable=True,
                )

                queue = await channel.declare_queue(
                    name="",
                    durable=False,
                    auto_delete=True,
                    exclusive=True,
                )
                await queue.bind(exchange, routing_key=self._routing_key)

                self._metrics.connected = True
                backoff_seconds = 5  # reset after successful connection

                async with queue.iterator() as queue_iter:
                    async for message in queue_iter:
                        if self._stop_event.is_set():
                            break
                        await self._handle_message(message)

                self._metrics.connected = False
            except asyncio.CancelledError:
                LOG.info("AMQP consumer cancelled")
                break
            except Exception as exc:  # pylint: disable=broad-except
                self._metrics.connected = False
                self._metrics.events_failed += 1
                self._metrics.last_error = repr(exc)
                LOG.exception("AMQP consumer error: %s", exc)
                await asyncio.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 60)

        LOG.info("AMQP consumer stopped")

    async def _handle_message(self, message: Message) -> None:
        """Parse, persist, and acknowledge an incoming AMQP message."""
        try:
            body = message.body.decode("utf-8")
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            LOG.warning("Discarding malformed JSON message: %s", exc)
            await message.ack()
            return

        try:
            if payload.get("event") != "video.segment.uploaded":
                LOG.debug("Skipping non-uploaded event: %s", payload.get("event"))
                await message.ack()
                return

            segment_record = build_segment_record(payload)
            await self._store.upsert_segment(segment_record)

            self._metrics.events_processed += 1
            self._metrics.last_event_ts = segment_record.event_ts
            self._metrics.last_event_received_at = segment_record.received_at
            self._metrics.last_delivery_tag = message.delivery_tag
            self._metrics.last_error = None

            await message.ack()
        except Exception as exc:  # pylint: disable=broad-except
            self._metrics.events_failed += 1
            self._metrics.last_error = repr(exc)
            LOG.exception("Failed to process message: %s", exc)
            await message.reject(requeue=False)

    def snapshot(self) -> Dict[str, Any]:
        """Return a snapshot of current metrics."""
        return {
            "events_processed": self._metrics.events_processed,
            "events_failed": self._metrics.events_failed,
            "restarts": self._metrics.restarts,
            "connected": self._metrics.connected,
            "last_event_ts": self._metrics.last_event_ts,
            "last_event_received_at": self._metrics.last_event_received_at,
            "last_delivery_tag": self._metrics.last_delivery_tag,
            "last_error": self._metrics.last_error,
        }

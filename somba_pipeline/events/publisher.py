from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

import aio_pika
from aio_pika import ExchangeType, Message
from aio_pika.abc import AbstractChannel, AbstractConnection, AbstractExchange
from aio_pika.exceptions import DeliveryError

from ..core import EdgeConfig
from .contracts import (
    DETECTIONS_EXCHANGE,
    INFERENCE_EXCHANGE,
    SCHEMA_VERSION,
    STATUS_EXCHANGE,
    VIDEO_EXCHANGE,
)

LOG = logging.getLogger("somba.events.publisher")


class PublishError(RuntimeError):
    """Raised when publishing to RabbitMQ fails."""


class AmqpPublisher:
    """
    Lightweight publisher that enforces the frozen exchanges, delivery mode,
    and message headers required by the SOMBA event contract.
    """

    def __init__(self, config: EdgeConfig):
        self._config = config
        self._connection: Optional[AbstractConnection] = None
        self._channel: Optional[AbstractChannel] = None
        self._status_exchange: Optional[AbstractExchange] = None
        self._inference_exchange: Optional[AbstractExchange] = None
        self._video_exchange: Optional[AbstractExchange] = None
        self._detections_exchange: Optional[AbstractExchange] = None

    @property
    def is_connected(self) -> bool:
        return self._connection is not None and not self._connection.is_closed

    async def __aenter__(self) -> "AmqpPublisher":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def connect(self) -> None:
        if self._connection and not self._connection.is_closed:
            return

        LOG.info(
            "Connecting to RabbitMQ %s:%s vhost=%s user=%s tls=%s",
            self._config.amqp.host,
            self._config.amqp.port,
            self._config.amqp.vhost,
            self._config.amqp.username,
            self._config.amqp.tls,
        )

        try:
            connect_kwargs = dict(
                host=self._config.amqp.host,
                port=self._config.amqp.port,
                login=self._config.amqp.username,
                password=self._config.amqp.password,
                virtualhost=self._config.amqp.vhost,
            )
            if self._config.amqp.tls:
                connect_kwargs["ssl"] = True

            self._connection = await aio_pika.connect_robust(**connect_kwargs)
            self._channel = await self._connection.channel()
            await self._channel.set_qos(prefetch_count=100)
            self._status_exchange = await self._channel.declare_exchange(
                STATUS_EXCHANGE,
                ExchangeType.TOPIC,
                durable=True,
            )
            self._inference_exchange = await self._channel.declare_exchange(
                INFERENCE_EXCHANGE,
                ExchangeType.TOPIC,
                durable=True,
            )
            self._video_exchange = await self._channel.declare_exchange(
                VIDEO_EXCHANGE,
                ExchangeType.TOPIC,
                durable=True,
            )
            self._detections_exchange = await self._channel.declare_exchange(
                DETECTIONS_EXCHANGE,
                ExchangeType.TOPIC,
                durable=True,
            )
        except Exception as exc:  # pragma: no cover - connection failures are environment
            raise PublishError(f"Failed to connect to RabbitMQ: {exc}") from exc

    async def close(self) -> None:
        if self._channel and not self._channel.is_closed:
            await self._channel.close()
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
        self._channel = None
        self._connection = None
        self._status_exchange = None
        self._inference_exchange = None
        self._video_exchange = None
        self._detections_exchange = None

    async def publish_status(self, routing_key: str, body: Dict[str, Any]) -> None:
        headers = {
            "schema_version": SCHEMA_VERSION,
            "edge_id": self._config.edge_id,
        }
        await self._publish(self._status_exchange, routing_key, body, headers)

    async def publish_inference(
        self, routing_key: str, body: Dict[str, Any], camera_uuid: str
    ) -> None:
        headers = {
            "schema_version": SCHEMA_VERSION,
            "edge_id": self._config.edge_id,
            "camera_uuid": camera_uuid,
        }
        await self._publish(self._inference_exchange, routing_key, body, headers)

    async def publish_video_event(
        self, routing_key: str, body: Dict[str, Any], camera_uuid: str
    ) -> None:
        headers = {
            "schema_version": SCHEMA_VERSION,
            "edge_id": self._config.edge_id,
            "camera_uuid": camera_uuid,
        }
        await self._publish(self._video_exchange, routing_key, body, headers)

    async def publish_detection_event(
        self, routing_key: str, body: Dict[str, Any], camera_uuid: str
    ) -> None:
        headers = {
            "schema_version": SCHEMA_VERSION,
            "edge_id": self._config.edge_id,
            "camera_uuid": camera_uuid,
            "event_type": "detection.frame.uploaded",
        }
        await self._publish(self._detections_exchange, routing_key, body, headers)

    async def _publish(
        self,
        exchange: Optional[AbstractExchange],
        routing_key: str,
        body: Dict[str, Any],
        headers: Dict[str, Any],
    ) -> None:
        if exchange is None:
            raise PublishError("Publisher is not connected")

        payload = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        message = Message(
            payload,
            content_type="application/json",
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            headers=headers,
        )

        try:
            await exchange.publish(message, routing_key=routing_key, mandatory=True)
        except DeliveryError as exc:
            raise PublishError(
                f"Publish to {exchange.name!r} with routing key {routing_key!r} was nacked"
            ) from exc
        except Exception as exc:
            raise PublishError(
                f"Failed to publish to {exchange.name!r}: {exc}"
            ) from exc

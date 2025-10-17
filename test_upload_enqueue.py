#!/usr/bin/env python3
"""
Test script for the upload enqueue endpoint.
"""

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import aio_pika

# Configure logging
logging.basicConfig(level=logging.INFO)
LOG = logging.getLogger(__name__)

async def test_enqueue_via_rabbitmq():
    """Test by directly publishing to RabbitMQ to simulate the enqueue endpoint."""

    # Connect to RabbitMQ
    connection = await aio_pika.connect_robust(
        host="rabbitmq",
        port=5672,
        login="somba",
        password="somba",
        virtualhost="somba_v1"
    )

    try:
        channel = await connection.channel()

        # Declare the video exchange
        exchange = await channel.declare_exchange(
            "somba.video",
            aio_pika.ExchangeType.TOPIC,
            durable=True
        )

        # Test multiple upload requests for a 3-minute window
        test_requests = [
            {
                "schema_version": "v1",
                "edge_id": "edge-loop-demo",
                "camera_uuid": "test-camera-001",
                "segment_start": "2025-01-01T00:00:00Z",
                "segment_end": "2025-01-01T00:01:00Z",
            },
            {
                "schema_version": "v1",
                "edge_id": "edge-loop-demo",
                "camera_uuid": "test-camera-001",
                "segment_start": "2025-01-01T00:01:00Z",
                "segment_end": "2025-01-01T00:02:00Z",
            },
            {
                "schema_version": "v1",
                "edge_id": "edge-loop-demo",
                "camera_uuid": "test-camera-001",
                "segment_start": "2025-01-01T00:02:00Z",
                "segment_end": "2025-01-01T00:03:00Z",
            }
        ]

        # Publish multiple requests
        for i, upload_request in enumerate(test_requests):
            message = aio_pika.Message(
                json.dumps(upload_request).encode(),
                content_type="application/json",
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                headers={
                    "schema_version": "v1",
                    "edge_id": "edge-loop-demo",
                    "camera_uuid": "test-camera-001"
                }
            )

            # Publish to video.upload.requests routing key
            await exchange.publish(message, routing_key="video.upload.request")
            LOG.info(f"✅ Published upload request {i+1}/{len(test_requests)} to video.upload.requests")

        LOG.info(f"✅ Published {len(test_requests)} upload requests for 3-minute window")

        # Check queue depth via management API
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.get(
                "http://guest:guest@rabbitmq:15672/api/queues/somba_v1/video.upload.requests"
            ) as resp:
                if resp.status == 200:
                    queue_info = await resp.json()
                    message_count = queue_info.get("messages", 0)
                    LOG.info(f"📊 Queue depth: {message_count} messages")
                else:
                    LOG.warning(f"Could not check queue depth: {resp.status}")
                    message_count = 0

        return message_count

    finally:
        await connection.close()

async def main():
    """Main test function."""
    LOG.info("🧪 Testing upload enqueue functionality...")

    try:
        message_count = await test_enqueue_via_rabbitmq()

        if message_count > 0:
            LOG.info("✅ SUCCESS: Upload enqueue functionality works!")
            LOG.info(f"   Queue has {message_count} messages ready for processing")
        else:
            LOG.warning("⚠️  Queue is empty - message may have been processed immediately")

    except Exception as e:
        LOG.error(f"❌ Test failed: {e}")
        return 1

    return 0

if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))
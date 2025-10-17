"""
Utility script to validate the Step 2 smoke publish against the frozen AMQP contract.

The script binds a temporary queue to the status and inference exchanges, runs the
`--smoke-publish` flow, and asserts that each emitted message conforms to the schema
captured in docs/contracts/amqp.md.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import aio_pika

from somba_pipeline.events import (
    INFERENCE_EXCHANGE,
    STATUS_EXCHANGE,
    STATUS_STATES,
    inference_routing_key,
    status_edge_routing_key,
)


STATUS_REQUIRED_FIELDS = ("schema_version", "ts_utc", "edge", "pipeline", "cameras")
INFERENCE_REQUIRED_FIELDS = (
    "schema_version",
    "ts_utc",
    "edge_id",
    "camera_uuid",
    "frame",
    "detections",
    "pipeline",
)


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise RuntimeError(f"Environment variable {name} must be set for verification")
    return value


def load_env_file(env_file: Path) -> None:
    """Load environment variables from a .env file."""
    if not env_file.exists():
        print(f"Warning: Environment file {env_file} not found")
        return

    with open(env_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                # Remove surrounding quotes if present
                if value.startswith('"') and value.endswith('"'):
                    value = value[1:-1]
                elif value.startswith("'") and value.endswith("'"):
                    value = value[1:-1]
                os.environ[key] = value


def validate_status(payload: Dict[str, Any], routing_key: str) -> None:
    for field in STATUS_REQUIRED_FIELDS:
        if field not in payload:
            raise AssertionError(f"Status message missing required field '{field}'")

    if payload["schema_version"] != "v1":
        raise AssertionError("Status message schema_version must be 'v1'")

    edge = payload["edge"]
    if not isinstance(edge, dict) or not edge.get("edge_id"):
        raise AssertionError("Status message must include edge.edge_id")

    if not isinstance(payload["cameras"], list) or not payload["cameras"]:
        raise AssertionError("Status message must include at least one camera entry")

    for camera in payload["cameras"]:
        state = camera.get("state")
        if state not in STATUS_STATES:
            raise AssertionError(f"Camera state '{state}' not in {STATUS_STATES}")

    # Ensure routing key aligns with payload content.
    tokens = routing_key.split(".")
    if tokens[1] == "edge":
        expected = status_edge_routing_key(edge["edge_id"])
        if routing_key != expected:
            raise AssertionError(f"Heartbeat routing key {routing_key} != {expected}")


def validate_inference(payload: Dict[str, Any], routing_key: str) -> None:
    for field in INFERENCE_REQUIRED_FIELDS:
        if field not in payload:
            raise AssertionError(f"Inference message missing required field '{field}'")

    if payload["schema_version"] != "v1":
        raise AssertionError("Inference message schema_version must be 'v1'")

    detections = payload["detections"]
    if not isinstance(detections, list) or not detections:
        raise AssertionError("Inference message must include at least one detection")

    for detection in detections:
        bbox = detection.get("bbox_xywh_norm")
        if not isinstance(bbox, dict):
            raise AssertionError("Detection must include bbox_xywh_norm")
        for key in ("x", "y", "w", "h"):
            if key not in bbox:
                raise AssertionError(f"bbox_xywh_norm missing '{key}'")

    camera_uuid = payload["camera_uuid"]
    expected = inference_routing_key(payload["edge_id"], camera_uuid)
    if routing_key != expected:
        raise AssertionError(f"Inference routing key {routing_key} != {expected}")


async def run_smoke_and_validate() -> None:
    # Load environment variables from .env.edge file if it exists
    script_dir = Path(__file__).parent
    env_file = script_dir.parent / "deploy" / ".env.edge"
    load_env_file(env_file)

    amqp_host = _env("SOMBA_AMQP_HOST", "localhost")
    amqp_port = int(_env("SOMBA_AMQP_PORT", "5672"))
    amqp_username = _env("SOMBA_AMQP_USERNAME", "somba")
    amqp_password = _env("SOMBA_AMQP_PASSWORD", "somba")
    amqp_vhost = _env("SOMBA_AMQP_VHOST", "somba_v1")

    connection = await aio_pika.connect_robust(
        host=amqp_host,
        port=amqp_port,
        login=amqp_username,
        password=amqp_password,
        virtualhost=amqp_vhost,
    )
    async with connection:
        channel = await connection.channel()
        queue = await channel.declare_queue("", exclusive=True)
        await queue.bind(STATUS_EXCHANGE, "status.#")
        await queue.bind(INFERENCE_EXCHANGE, "inference.#")

        env = os.environ.copy()
        cmd = [
            sys.executable,
            "-m",
            "somba_pipeline.worker",
            "--smoke-publish",
            "--smoke-hold-seconds",
            "0",
        ]
        try:
            subprocess.run(cmd, check=True, env=env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Smoke publish failed") from exc

        expected_counts = {"status": 3, "inference": 2}
        seen: Dict[str, List[Dict[str, Any]]] = {"status": [], "inference": []}

        async with queue.iterator(timeout=5) as iterator:
            async for message in iterator:
                async with message.process():
                    payload = json.loads(message.body.decode("utf-8"))
                    if message.routing_key.startswith("status."):
                        validate_status(payload, message.routing_key)
                        seen["status"].append(payload)
                    elif message.routing_key.startswith("inference."):
                        validate_inference(payload, message.routing_key)
                        seen["inference"].append(payload)

                if all(len(seen[key]) >= expected_counts[key] for key in expected_counts):
                    await iterator.close()
                    break

        for key, expected in expected_counts.items():
            actual = len(seen[key])
            if actual < expected:
                raise AssertionError(f"Expected {expected} {key} messages, received {actual}")

    print("Smoke publish events validated successfully.")


def main() -> None:
    asyncio.run(run_smoke_and_validate())


if __name__ == "__main__":
    main()

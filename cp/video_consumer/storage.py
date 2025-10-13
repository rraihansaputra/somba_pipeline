"""S3/MinIO storage helper for presigning uploaded segment keys."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

LOG = logging.getLogger("cp.video_consumer.storage")


def _as_bool(value: str, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class StorageClient:
    """Thin wrapper around boto3 for generating presigned download URLs."""

    bucket: str
    client: Any

    @classmethod
    def from_env(cls) -> "StorageClient":
        bucket = os.getenv("S3_BUCKET")
        if not bucket:
            raise RuntimeError("S3_BUCKET must be set for video consumer presign support.")

        endpoint = os.getenv("S3_ENDPOINT")
        region = os.getenv("S3_REGION", "us-east-1")
        access_key = os.getenv("S3_ACCESS_KEY")
        secret_key = os.getenv("S3_SECRET_KEY")
        use_ssl = _as_bool(os.getenv("S3_USE_SSL", "false"))
        force_path_style = _as_bool(os.getenv("S3_FORCE_PATH_STYLE", "true"), default=True)

        session = boto3.session.Session()
        client = session.client(
            "s3",
            region_name=region,
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            use_ssl=use_ssl,
            config=Config(
                signature_version="s3v4",
                s3={
                    "addressing_style": "path" if force_path_style else "virtual",
                },
            ),
        )
        return cls(bucket=bucket, client=client)

    def check_health(self) -> bool:
        """Attempt a lightweight request to validate credentials."""
        try:
            self.client.head_bucket(Bucket=self.bucket)
            return True
        except (ClientError, BotoCoreError) as exc:
            LOG.warning("Storage health check failed: %s", exc)
            return False

    def presign(self, key: str, expires_in: int) -> str:
        """Generate a presigned GET URL for the object key."""
        try:
            return self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=expires_in,
            )
        except (ClientError, BotoCoreError) as exc:
            raise RuntimeError(f"Failed to presign {key}: {exc}") from exc

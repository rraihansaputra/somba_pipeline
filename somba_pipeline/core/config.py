"""
Configuration loading for the edge worker.

This module centralises environment variable parsing, validation, and
derivation of runtime settings used by the worker, message publishers, and
diagnostics endpoints.  All environment names and defaults are aligned with
the frozen contracts in the edge specification.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

try:
    import ulid
except ImportError:  # pragma: no cover - packaging guard
    ulid = None  # type: ignore

from .. import __version__ as PACKAGE_VERSION

LOG = logging.getLogger(__name__)


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    if value is not None:
        return value.strip() or None
    return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "t", "yes", "y"}


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"Environment variable {name} must be an integer") from exc


def _ensure_edge_id(edge_id_path: Path) -> str:
    """
    Resolve or create the edge identifier.

    If SOMBA_EDGE_ID is unset we persist a generated value so the identifier
    remains stable across restarts.
    """
    edge_id_env = _env("SOMBA_EDGE_ID")
    if edge_id_env:
        return edge_id_env

    try:
        if edge_id_path.exists():
            return edge_id_path.read_text(encoding="utf-8").strip()
    except Exception as exc:  # pragma: no cover - IO guard
        LOG.warning("Failed to read edge id from %s: %s", edge_id_path, exc)

    if ulid is None:  # pragma: no cover - fallback when ulid is unavailable
        import uuid

        new_id = f"edge-{uuid.uuid4().hex[:6]}"
    else:
        new_id = f"edge-{str(ulid.ULID()).lower()}"

    try:
        edge_id_path.parent.mkdir(parents=True, exist_ok=True)
        edge_id_path.write_text(new_id, encoding="utf-8")
    except Exception as exc:  # pragma: no cover - IO guard
        LOG.warning("Failed to persist generated edge id to %s: %s", edge_id_path, exc)

    return new_id


def _load_cameras_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Cameras file not found: {path}")

    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as exc:  # pragma: no cover - IO guard
        raise ConfigError(f"Failed to read cameras file {path}: {exc}") from exc

    try:
        if path.suffix.lower() in {".json"}:
            data = json.loads(raw)
        else:
            data = yaml.safe_load(raw)
    except Exception as exc:
        raise ConfigError(f"Failed to parse cameras file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError("Cameras configuration must be a mapping at top level")

    cameras = data.get("cameras") or []
    if not isinstance(cameras, list) or not cameras:
        raise ConfigError("Cameras configuration must contain a non-empty 'cameras' list")

    for entry in cameras:
        if not isinstance(entry, dict):
            raise ConfigError("Each camera entry must be a mapping")

        # Check for camera_uuid
        if not entry.get("camera_uuid"):
            raise ConfigError("Camera entry missing required field 'camera_uuid'")

        # Check for RTSP URLs - support both legacy and new format
        has_main_sub = entry.get("main_rtsp") and entry.get("sub_rtsp")
        has_legacy = entry.get("rtsp")

        if not (has_main_sub or has_legacy):
            raise ConfigError(
                "Camera entry missing required RTSP URLs - either 'rtsp' (legacy) or both 'main_rtsp' and 'sub_rtsp' (new format)"
            )

        # Normalize to main/sub format for backward compatibility
        if has_legacy and not has_main_sub:
            LOG.warning(
                "Camera %s uses legacy 'rtsp' field - will be used for both main and sub streams. "
                "Consider upgrading to 'main_rtsp' and 'sub_rtsp' for better quality control.",
                entry.get("camera_uuid")
            )
            entry["main_rtsp"] = entry["rtsp"]
            entry["sub_rtsp"] = entry["rtsp"]

        uuid = entry["camera_uuid"]
        if not re.fullmatch(r"[A-Za-z0-9._-]+", uuid):
            raise ConfigError(
                f"Camera UUID '{uuid}' contains invalid characters; expected URL-safe tokens"
            )

    return data


@dataclass(frozen=True)
class RoboflowConfig:
    api_key: str
    workspace: str
    workflow_id: str
    api_base: str = "https://api.roboflow.com"
    accel: str = "auto"


@dataclass(frozen=True)
class AmqpConfig:
    host: str = "rabbitmq"
    port: int = 5672
    vhost: str = "somba_v1"
    username: str = "somba"
    password: str = "somba"
    tls: bool = False

    def url(self) -> str:
        scheme = "amqps" if self.tls else "amqp"
        credentials = f"{self.username}:{self.password}"
        return f"{scheme}://{credentials}@{self.host}:{self.port}/{self.vhost}"


@dataclass(frozen=True)
class ShovelConfig:
    enable_status: bool
    enable_inference: bool
    cp_uri: Optional[str]
    reconnect_ms: int

    def requires_cp(self) -> bool:
        return (self.enable_status or self.enable_inference) and not self.cp_uri


@dataclass(frozen=True)
class CamerasConfig:
    source_path: Path
    raw: Dict[str, Any]

    @property
    def edge_id_override(self) -> Optional[str]:
        edge_id = self.raw.get("edge_id")
        if edge_id and not re.fullmatch(r"[A-Za-z0-9._-]+", edge_id):
            raise ConfigError(
                f"Edge id '{edge_id}' in cameras file is not URL-safe; expected [A-Za-z0-9._-]+"
            )
        return edge_id

    @property
    def cameras(self) -> List[Dict[str, Any]]:
        return list(self.raw.get("cameras", []))


@dataclass(frozen=True)
class EdgeConfig:
    roboflow: RoboflowConfig
    amqp: AmqpConfig
    shovel: ShovelConfig
    cameras: CamerasConfig
    edge_id: str
    metrics_port: int
    log_level: str
    hostname: str
    package_version: str = field(default=PACKAGE_VERSION)

    def to_report(self) -> List[Tuple[str, Union[str, int, bool]]]:
        """Return key/value pairs for human-readable reporting."""
        camera_count = len(self.cameras.cameras)
        return [
            ("edge_id", self.edge_id),
            ("hostname", self.hostname),
            ("version", f"somba_pipeline@{self.package_version}"),
            ("roboflow_workspace", self.roboflow.workspace),
            ("roboflow_workflow", self.roboflow.workflow_id),
            ("roboflow_accel", self.roboflow.accel),
            ("cameras_file", str(self.cameras.source_path)),
            ("cameras", camera_count),
            ("amqp_host", self.amqp.host),
            ("amqp_vhost", self.amqp.vhost),
            ("shovel_status_enabled", self.shovel.enable_status),
            ("shovel_inference_enabled", self.shovel.enable_inference),
            ("metrics_port", self.metrics_port),
            ("log_level", self.log_level),
        ]


def load_edge_config() -> EdgeConfig:
    """
    Load, validate, and return immutable edge configuration.
    """
    missing = [
        name
        for name in (
            "SOMBA_ROBOFLOW_API_KEY",
            "SOMBA_ROBOFLOW_WORKSPACE",
            "SOMBA_ROBOFLOW_WORKFLOW_ID",
        )
        if not _env(name)
    ]
    if missing:
        raise ConfigError(
            "Missing required Roboflow environment variables: " + ", ".join(missing)
        )

    roboflow = RoboflowConfig(
        api_key=_env("SOMBA_ROBOFLOW_API_KEY") or "",
        workspace=_env("SOMBA_ROBOFLOW_WORKSPACE") or "",
        workflow_id=_env("SOMBA_ROBOFLOW_WORKFLOW_ID") or "",
        api_base=_env("SOMBA_ROBOFLOW_API_BASE", "https://api.roboflow.com") or "",
        accel=_env("SOMBA_ACCEL", "auto") or "auto",
    )

    amqp = AmqpConfig(
        host=_env("SOMBA_AMQP_HOST", "rabbitmq") or "rabbitmq",
        port=_env_int("SOMBA_AMQP_PORT", 5672),
        vhost=_env("SOMBA_AMQP_VHOST", "somba_v1") or "somba_v1",
        username=_env("SOMBA_AMQP_USERNAME", "somba") or "somba",
        password=_env("SOMBA_AMQP_PASSWORD", "somba") or "somba",
        tls=_env_bool("SOMBA_AMQP_TLS", False),
    )

    shovel = ShovelConfig(
        enable_status=_env_bool("SOMBA_SHOVEL_ENABLE_STATUS", True),
        enable_inference=_env_bool("SOMBA_SHOVEL_ENABLE_INFERENCE", True),
        cp_uri=_env("SOMBA_SHOVEL_CP_URI"),
        reconnect_ms=_env_int("SOMBA_SHOVEL_RECONNECT_MS", 5000),
    )

    cameras_path = Path(_env("SOMBA_CAMERAS_FILE", "/etc/somba/cameras.yaml") or "")
    cameras = CamerasConfig(
        source_path=cameras_path,
        raw=_load_cameras_file(cameras_path),
    )

    edge_id_path = Path("/var/lib/somba/edge_id")
    if cameras.edge_id_override:
        edge_id = cameras.edge_id_override
    else:
        edge_id = _ensure_edge_id(edge_id_path)

    if not re.fullmatch(r"[A-Za-z0-9._-]+", edge_id):
        raise ConfigError(
            f"Resolved edge id '{edge_id}' contains invalid characters; expected URL-safe token"
        )

    if shovel.requires_cp():
        raise ConfigError(
            "SOMBA_SHOVEL_CP_URI must be set when shovel status or inference forwarding is enabled"
        )

    metrics_port = _env_int("SOMBA_METRICS_PORT", 9108)
    log_level = _env("SOMBA_LOG_LEVEL", "INFO") or "INFO"
    hostname = os.uname().nodename if hasattr(os, "uname") else os.getenv("HOSTNAME", "edge")

    return EdgeConfig(
        roboflow=roboflow,
        amqp=amqp,
        shovel=shovel,
        cameras=cameras,
        edge_id=edge_id,
        metrics_port=metrics_port,
        log_level=log_level.upper(),
        hostname=hostname,
    )


def format_config_report(cfg: EdgeConfig) -> str:
    """
    Render the configuration report as a multi-line string for logging.
    """
    header = "=== SOMBA Edge Config Report ==="
    lines = [
        header,
        *(f"{key}: {value}" for key, value in cfg.to_report()),
        "=" * len(header),
    ]
    return "\n".join(lines)


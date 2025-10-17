#!/usr/bin/env python3
"""
go2rtc configuration renderer for SOMBA edge pipeline.

This script reads the cameras configuration file and generates a go2rtc.yaml
file with proper main/sub stream definitions for each camera.

Usage:
    python render_go2rtc_config.py [--input cameras.yaml] [--output go2rtc.yaml]
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

LOG = logging.getLogger(__name__)


def load_cameras_config(path: Path) -> Dict[str, Any]:
    """Load cameras configuration from YAML or JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Cameras file not found: {path}")

    try:
        content = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".json"}:
            return json.loads(content)
        else:
            return yaml.safe_load(content)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse cameras file {path}: {exc}") from exc


def validate_cameras(cameras: List[Dict[str, Any]]) -> None:
    """Validate camera configuration for go2rtc integration."""
    for camera in cameras:
        if not isinstance(camera, dict):
            raise ValueError("Each camera entry must be a dictionary")

        # Required fields
        camera_uuid = camera.get("camera_uuid")
        if not camera_uuid:
            raise ValueError("Camera missing 'camera_uuid' field")

        # For new loop recording spec, we need main_rtsp and sub_rtsp
        main_rtsp = camera.get("main_rtsp")
        sub_rtsp = camera.get("sub_rtsp")

        # Backward compatibility: if only 'rtsp' field exists, use it for both
        legacy_rtsp = camera.get("rtsp")
        if not main_rtsp and not sub_rtsp and legacy_rtsp:
            LOG.warning(
                "Camera %s uses legacy 'rtsp' field - will be used for both main and sub streams. "
                "Consider upgrading to 'main_rtsp' and 'sub_rtsp' for better quality control.",
                camera_uuid
            )
            camera["main_rtsp"] = legacy_rtsp
            camera["sub_rtsp"] = legacy_rtsp
        elif not main_rtsp or not sub_rtsp:
            raise ValueError(
                f"Camera {camera_uuid} requires both 'main_rtsp' and 'sub_rtsp' fields "
                f"(or legacy 'rtsp' field for backward compatibility)"
            )

        # Validate UUID format
        if not isinstance(camera_uuid, str) or not camera_uuid.replace("-", "").replace("_", "").replace(".", "").isalnum():
            raise ValueError(f"Invalid camera_uuid '{camera_uuid}' - must be URL-safe")


def render_go2rtc_config(cameras_config: Dict[str, Any], template_path: Path) -> str:
    """Render go2rtc configuration using Jinja2 template."""
    try:
        from jinja2 import Environment, FileSystemLoader, Template
    except ImportError:
        # Fallback to simple string substitution if Jinja2 not available
        LOG.warning("Jinja2 not available, using simple template rendering")
        return render_simple_template(cameras_config)

    cameras = cameras_config.get("cameras", [])
    validate_cameras(cameras)

    env = Environment(loader=FileSystemLoader(template_path.parent))
    template = env.from_string(template_path.read_text(encoding="utf-8"))

    # Add environment variable defaults
    template.globals.update({
        'SOMBA_G2RTC_API_PORT': '1984',
        'SOMBA_RECORD_SEGMENT_S': '60',
    })

    return template.render(
        cameras=cameras,
        edge_id=cameras_config.get("edge_id", "edge-default")
    )


def render_simple_template(cameras_config: Dict[str, Any]) -> str:
    """Simple template rendering without Jinja2 dependency."""
    cameras = cameras_config.get("cameras", [])
    validate_cameras(cameras)

    lines = [
        "# go2rtc configuration generated for SOMBA edge",
        "# API server configuration",
        "api:",
        "  listen: \":1984\"",
        "",
        "# Stream definitions",
        "streams:",
    ]

    for camera in cameras:
        camera_uuid = camera["camera_uuid"]
        main_rtsp = camera["main_rtsp"]
        sub_rtsp = camera["sub_rtsp"]

        lines.extend([
            f"  {camera_uuid}_main:",
            f"    - ffmpeg:{main_rtsp}#video=copy#audio=copy",
            f"  {camera_uuid}_sub:",
            f"    - ffmpeg:{sub_rtsp}#video=copy#audio=none",
        ])

    # Add recording configuration
    lines.extend([
        "",
        "# Recording configuration - fixed-length segments from main streams",
        "record:",
    ])

    segment_duration = os.getenv("SOMBA_RECORD_SEGMENT_S", "60")

    for camera in cameras:
        camera_uuid = camera["camera_uuid"]
        lines.extend([
            f"  {camera_uuid}_main:",
            f"    format: mp4",
            f"    segment: {segment_duration}",
            f"    path: /var/lib/somba-edge/recordings/{camera_uuid}/%Y/%m/%d/{camera_uuid}_%Y%m%dT%H%M.mp4",
        ])

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate go2rtc configuration from cameras file")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/etc/somba/cameras.yaml"),
        help="Path to cameras configuration file (default: /etc/somba/cameras.yaml)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("go2rtc.yaml"),
        help="Output go2rtc configuration file (default: go2rtc.yaml)"
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=Path(__file__).parent.parent / "go2rtc.yaml.tpl",
        help="Path to go2rtc template file"
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate cameras configuration without generating output"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s - %(name)s - %(message)s"
    )

    try:
        # Load cameras configuration
        cameras_config = load_cameras_config(args.input)
        cameras = cameras_config.get("cameras", [])

        if not cameras:
            LOG.error("No cameras found in configuration")
            return 1

        LOG.info("Loaded %d camera(s) from %s", len(cameras), args.input)

        # Validate configuration
        validate_cameras(cameras)

        if args.validate_only:
            LOG.info("Cameras configuration is valid")
            return 0

        # Render go2rtc configuration
        if args.template.exists():
            go2rtc_config = render_go2rtc_config(cameras_config, args.template)
        else:
            LOG.warning("Template file not found, using simple rendering")
            go2rtc_config = render_simple_template(cameras_config)

        # Write output
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(go2rtc_config, encoding="utf-8")

        LOG.info("Generated go2rtc configuration: %s", args.output)
        LOG.info("Configuration includes %d camera(s) with main and sub streams", len(cameras))

        return 0

    except Exception as exc:
        LOG.error("Failed to generate go2rtc configuration: %s", exc)
        if args.verbose:
            LOG.exception("Full traceback:")
        return 1


if __name__ == "__main__":
    sys.exit(main())
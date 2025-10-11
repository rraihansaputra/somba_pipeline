from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from aiohttp import web

from .events import STATUS_STATES


@dataclass(slots=True)
class CameraHealth:
    state: str = "connecting"
    reason: str = "initialising"
    last_frame_ts: Optional[str] = None
    fps_in: Optional[float] = None
    fps_inferred: Optional[float] = None


@dataclass(slots=True)
class HealthReporter:
    edge_id: str
    version: str = "unknown"
    roboflow_ok: bool = False
    roboflow_reason: str = "roboflow runtime not initialised"
    amqp_ok: bool = False
    amqp_reason: str = "amqp not connected"
    cameras: Dict[str, CameraHealth] = field(default_factory=dict)

    def set_roboflow(self, ok: bool, reason: Optional[str] = None) -> None:
        self.roboflow_ok = ok
        if reason:
            self.roboflow_reason = reason
        elif ok:
            self.roboflow_reason = "roboflow ready"

    def set_amqp(self, ok: bool, reason: Optional[str] = None) -> None:
        self.amqp_ok = ok
        if reason:
            self.amqp_reason = reason
        elif ok:
            self.amqp_reason = "amqp connected"

    def set_camera_state(
        self,
        camera_uuid: str,
        state: str,
        *,
        reason: Optional[str] = None,
        last_frame_ts: Optional[str] = None,
        fps_in: Optional[float] = None,
        fps_inferred: Optional[float] = None,
    ) -> None:
        if state not in STATUS_STATES:
            raise ValueError(f"Invalid camera state '{state}', expected one of {sorted(STATUS_STATES)}")
        camera_health = self.cameras.get(camera_uuid, CameraHealth())
        camera_health.state = state
        if reason is not None:
            camera_health.reason = reason
        if last_frame_ts is not None:
            camera_health.last_frame_ts = last_frame_ts
        if fps_in is not None:
            camera_health.fps_in = fps_in
        if fps_inferred is not None:
            camera_health.fps_inferred = fps_inferred
        self.cameras[camera_uuid] = camera_health

    def snapshot(self) -> Dict[str, object]:
        reasons: List[str] = []
        if not self.roboflow_ok:
            reasons.append(self.roboflow_reason)
        if not self.amqp_ok:
            reasons.append(self.amqp_reason)
        for camera_uuid, health in self.cameras.items():
            if health.state in {"down", "error"}:
                if health.reason:
                    reasons.append(f"camera:{camera_uuid} state={health.state} reason={health.reason}")
                else:
                    reasons.append(f"camera:{camera_uuid} state={health.state}")
        return {
            "edge_id": self.edge_id,
            "version": self.version,
            "ok": not reasons,
            "reasons": reasons,
            "components": {
                "roboflow": {"ok": self.roboflow_ok, "reason": self.roboflow_reason},
                "amqp": {"ok": self.amqp_ok, "reason": self.amqp_reason},
                "cameras": {
                    camera_uuid: {
                        "state": health.state,
                        "reason": health.reason,
                        "last_frame_ts": health.last_frame_ts,
                        "fps_in": health.fps_in,
                        "fps_inferred": health.fps_inferred,
                    }
                    for camera_uuid, health in self.cameras.items()
                },
            },
        }


async def health_handler(request: web.Request) -> web.Response:
    reporter: HealthReporter = request.app["health_reporter"]
    snapshot = reporter.snapshot()
    status = 200 if snapshot["ok"] else 503
    return web.json_response(snapshot, status=status)

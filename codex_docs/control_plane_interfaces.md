# Somba Pipeline ↔ Control Plane Integration Contracts

## Overview

- Manager ↔ Control Plane (HTTP): Runner registration, heartbeats, camera availability, lease acquire/renew/release, configs.
- Worker → RabbitMQ → Control Plane/Consumers: Detection events and stream status/error events.
- Control Plane → RabbitMQ → Manager: Assignments/updates via RMQ are not implemented in this codebase; see Conflicts & TBDs.
- Worker health HTTP: Optional health/readiness/drain/terminate HTTP endpoints a control plane may call.

This document is code-first. Field names and schemas reference `somba_pipeline/control_plane_api.py` and `somba_pipeline/schemas.py`. Where the code and prior docs diverge, see Conflicts & TBDs.

## HTTP: Manager ↔ Control Plane

- Auth: Bearer token, set via `Authorization: Bearer <token>`.
- Base URL: `ManagerConfig.control_plane_url` (e.g., `http://localhost:8000`).
- Client: `somba_pipeline/control_plane_client.py` implements requests.

## Endpoints (required)

- Runner Registration
  - `POST /api/v1/runners/register/`
  - Request: RunnerRegisterRequest
    - runner_id, tenant_id, site_id, deployment_group, deployment_version, host, port, metrics_port, capacity, capabilities[]
  - Response: RunnerInfo

- Runner Heartbeat
  - `PUT /api/v1/runners/{runner_id}/heartbeat/`
  - Request: RunnerHeartbeatRequest
    - current_load, metrics{}, active_leases[]
  - Response: RunnerInfo

- Leases
  - Acquire Lease: `POST /api/v1/leases/acquire/`
    - Request: LeaseAcquireRequest
      - camera_uuid, runner_id, shard_id, tenant_id, site_id, ttl_seconds, config_version, zone_version
    - Response: LeaseAcquireResponse { success, lease?, error?, retry_after_seconds? }
  - Renew Lease: `PUT /api/v1/leases/{lease_id}/renew/`
    - Request: LeaseRenewRequest { processing_stats{} }
    - Response: Lease
  - Release Lease: `DELETE /api/v1/leases/{lease_id}/release/`
    - Response: { success: bool }
  - Lease Heartbeat: `POST /api/v1/leases/{lease_id}/heartbeat/`
    - Request: LeaseHeartbeatRequest { processing_stats{}, camera_status? }
    - Response: { success: bool, next_heartbeat_due: datetime }
  - Runner Leases: `GET /api/v1/leases/runner/{runner_id}/` → List[Lease]
  - Camera Lease: `GET /api/v1/leases/camera/{camera_uuid}/` → Lease | null

- Camera Configuration
  - Camera by ID: `GET /api/v1/cameras/{camera_uuid}/` → CameraConfig
  - Cameras by site: `GET /api/v1/tenants/{tenant_id}/sites/{site_id}/cameras/` → { cameras: CameraConfig[] }
  - Update camera: `PUT /api/v1/cameras/{camera_uuid}/` (body CameraConfig) → CameraConfig
  - Zone CRUD under site: `GET|POST /api/v1/tenants/{tenant_id}/sites/{site_id}/zones/`; `PUT|DELETE /api/v1/tenants/{tenant_id}/sites/{site_id}/zones/{zone_id}/`
  - Config version: `GET /api/v1/config/version` → ConfigVersionResponse { config_version, zone_version, last_updated }

## Data Models (HTTP)

- LeaseStatus: active | expired | released | revoked | pending
- RunnerStatus: active | inactive | draining | maintenance
- CameraStatus: online | offline | error | maintenance
- Lease
  - lease_id, camera_uuid, runner_id, shard_id, tenant_id, site_id
  - acquired_at, expires_at, renewed_at?, last_heartbeat
  - status: LeaseStatus
  - processing_stats{} (arbitrary counters)
  - config_version, zone_version
- RunnerInfo
  - runner_id, tenant_id, site_id, registered_at, last_heartbeat
  - deployment_group, deployment_version, host, port, metrics_port
  - status: RunnerStatus, capacity, current_load, capabilities[], metrics{}
- CameraConfig (subset shown; see schemas.py for full)
  - camera_uuid, rtsp_url?, tenant_id?, site_id?
  - zones: ZoneConfig[]; motion_gating: MotionGatingConfig
  - allow_labels?, deny_labels?, min_score, zone_test, iou_threshold

## RabbitMQ: Worker → Consumers

- Library: `aio_pika`; durable delivery mode.
- Config source: `ShardConfig.amqp` or `config/test_shard.json`
  - host, `ex_status` (status exchange), `ex_detect` (detection exchange)
- Exchange type: Topic (assumed; predeclare outside this code).

## Detection Events

- Exchange: `ex_detect` (topic)
- Routing key: `detections.{tenant_id}.{site_id}.{camera_uuid}`
- Body schema: DetectionEvent (Pydantic, `somba_pipeline/schemas.py`)
  - schema_version: 2
  - event_id: ULID string
  - ts_ns: int (ns since epoch)
  - tenant_id, site_id, camera_uuid
  - model: { id: str, adapter: str }
  - frame: { w: int, h: int, seq: int, fps: float, skipped_by_motion: bool }
  - zones_config: { zone_version: str, zone_test: str, iou_threshold?: float }
  - objects: DetectedObject[]
    - label: str, score: float [0..1]
    - bbox_xywh: [x, y, w, h]
    - segmentation?: polygon[][]
    - primary_zone_id: int (0 for full-frame)
    - zones_hit: int[] (sorted by priority desc)
    - zone_membership?: { [zone_id]: { center_in: bool, iou: float } }
    - filtered: bool, filter_reason?: str

## Status and Error Events

- Exchange: `ex_status` (topic)
- Routing keys
  - Status: `stream.status.{tenant_id}.{site_id}.{camera_uuid}`
  - Error:  `stream.error.{tenant_id}.{site_id}.{camera_uuid}`
- Body schema: StatusEvent or ErrorEvent (`somba_pipeline/schemas.py`)
  - StatusEvent
    - type: "stream.status"
    - state?: string (e.g., CONNECTING, STREAMING, IDLE, ERROR)
    - camera_uuid, runner_id, shard_id
    - fps?: float
    - last_frame_ts?: RFC3339 string (UTC, Z)
    - last_frame_age_s?: float
    - zones_stats?: {
        frames_skipped_motion: int,
        frames_processed: int,
        objects_published: int,
        objects_dropped_by_filters: int,
        per_zone: { [zone_id]: { objects: int, dropped: int } }
      }
    - ts: RFC3339 string (UTC, Z)
  - ErrorEvent
    - type: "stream.error"
    - camera_uuid, runner_id
    - code: string (e.g., RTSP_CONNECT_FAIL, PREDICTION_ERROR)
    - detail: string
    - retry_in_ms: int
    - ts: RFC3339 string (UTC, Z)

## Worker Health HTTP (optional for CP)

- Base: `http://{WORKER_HTTP_HOST|0.0.0.0}:{WORKER_HTTP_PORT|8080}`
- Endpoints (`somba_pipeline/worker.py`)
  - `GET /healthz` → 200 OK when running and not draining; else 503
  - `GET /ready` → 200 when ≥80% assigned cameras are STREAMING; else 503. Body: { ready: bool, cameras: "X/Y" }
  - `POST /drain` → 202; sets draining and schedules shutdown (~30s)
  - `POST /terminate` → 202; immediate termination flag

## AMQP Topology Requirements

- Exchanges must exist before workers publish.
  - Topic exchange named by `amqp.ex_status` for status/error events.
  - Topic exchange named by `amqp.ex_detect` for detections.
- Example bindings for a CP consumer
  - Status: bind queue `cp.status.siteA` to `ex_status` with `stream.status.*.site-A.*`
  - Error: bind queue `cp.error.all`  to `ex_status` with `stream.error.#`
  - Detections: bind queue `cp.detect.tenant` to `ex_detect` with `detections.tenant-01.#`

## Reference Config Keys

- `ShardConfig.amqp` (from JSON, e.g., `config/test_shard.json`)
  - `host`: RabbitMQ host (amqp://guest:guest@{host}/)
  - `ex_status`: topic exchange for status/error (e.g., `status.topic`)
  - `ex_detect`: topic exchange for detections (e.g., `detections.topic`)
- `ManagerConfig`
  - `control_plane_url`, `api_key`, `control_plane` (base_url, token, ttl/intervals)

## Error Handling (HTTP)

- Standardized errors in `control_plane_api.ErrorResponse` and codes in `ErrorCodes`.
- Client treats non-200 responses as None/False and logs details.

## Decisions & Current State

- Use `/api/v1` paths as the authoritative contract (mock paths under `/v1` are legacy).
- Manager is site-scoped for discovery: uses `GET /api/v1/tenants/{tenant_id}/sites/{site_id}/cameras/` to list candidates.
- Lease model is authoritative: lease_id-based renew/release and `LeaseAcquireResponse` with full `Lease` object.
- Assignments centralized in CP (source of truth). Manager processes only what it can handle; push model later, HTTP for now.
- Worker now declares topic exchanges (`ex_status`, `ex_detect`) as durable topics before publishing.
- Worker config sources forward `rtsp_url`, `tenant_id`, `site_id` (if present in CP camera config).
- WebSocket push is deferred to a later phase.

## Open Items / Near-term TODOs

- Manager should switch from site-wide listing to CP assignments endpoint `GET /api/v1/runners/{runner_id}/assignments` once available.
- Add tenant/site configuration to `ManagerConfig` (currently set via env defaults) and remove hardcoded fallbacks.
- Align ControlPlaneClient response shapes for list endpoints (ensure server responds with the expected schema or adjust client parsing).
- Update the local mock control plane to implement `/api/v1/...` endpoints and the lease_id model for better parity.

Proposed (TBD) CP → RMQ → Manager Contracts (if push model is chosen)

- Exchange: `cp.control` (topic, durable)
- Routing keys
  - Runner assignments: `assignments.{tenant_id}.{site_id}.{runner_id}`
  - Camera config change: `camera.config.{tenant_id}.{site_id}.{camera_uuid}`
  - Lease revoked: `lease.revoked.{tenant_id}.{site_id}.{camera_uuid}`
- Payloads
  - Assignments
    - { runner_id, cameras: [camera_uuid], ts }
  - Camera config change
    - { camera_uuid, config: CameraConfig, ts }
  - Lease revoked
    - { camera_uuid, lease_id, reason, ts }
  - Manager should ack via HTTP or requeue on failure; idempotency key recommended.

## Examples

- Detection example (abbreviated)
  {
    "schema_version": 2,
    "event_id": "01J9R5A...",
    "ts_ns": 1726200000000000000,
    "tenant_id": "tenant-01",
    "site_id": "site-A",
    "camera_uuid": "cam-001",
    "model": { "id": "coco/11", "adapter": "roboflow-inference-pipeline" },
    "frame": { "w": 1280, "h": 720, "seq": 1234, "fps": 10.0, "skipped_by_motion": false },
    "zones_config": { "zone_version": "sha256-...", "zone_test": "center", "iou_threshold": 0.1 },
    "objects": [
      {
        "label": "person",
        "score": 0.83,
        "bbox_xywh": [100, 200, 50, 140],
        "primary_zone_id": 1,
        "zones_hit": [1],
        "filtered": false
      }
    ]
  }

- Status example (abbreviated)
  {
    "type": "stream.status",
    "state": "STREAMING",
    "camera_uuid": "cam-001",
    "runner_id": "runner-test-001",
    "shard_id": "shard-0",
    "fps": 9.7,
    "last_frame_ts": "2025-09-13T09:00:00Z",
    "last_frame_age_s": 0.15,
    "ts": "2025-09-13T09:00:00Z"
  }

- Error example
  {
    "type": "stream.error",
    "camera_uuid": "cam-001",
    "runner_id": "runner-test-001",
    "code": "RTSP_CONNECT_FAIL",
    "detail": "connection refused",
    "retry_in_ms": 8000,
    "ts": "2025-09-13T09:00:05Z"
  }

Compatibility Notes

- The authoritative contracts for HTTP (CP) are in `somba_pipeline/control_plane_api.py` and for events in `somba_pipeline/schemas.py`.
- `somba_pipeline/mock_cp.py` is a convenience server with older paths; do not copy its shapes into the CP.
- Manager currently polls CP; no AMQP consumption is present in this repo.

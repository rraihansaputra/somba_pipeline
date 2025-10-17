# SOMBA Edge AMQP Contract

> **Implementation Status:** This document reflects the actual implementation in `somba_pipeline/schemas.py` (v2) and `somba_pipeline/events/contracts.py` (v1 constants). There is a version mismatch between the constants file and the schemas that needs to be resolved.

## 4.1 Environment Variables (authoritative names)

**Roboflow (required)**

* `SOMBA_ROBOFLOW_API_KEY` (secret)
* `SOMBA_ROBOFLOW_WORKSPACE` (string, e.g., `acme`)
* `SOMBA_ROBOFLOW_WORKFLOW_ID` (string, e.g., `people-vehicle-v7`)
* `SOMBA_ROBOFLOW_API_BASE` (optional, default `https://api.roboflow.com`)
* `SOMBA_ACCEL` (`auto|cpu|igpu|cuda|coral|hailo`, default `auto`)

**Cameras & runtime**

* `SOMBA_CAMERAS_FILE` (path to YAML/JSON, default `/etc/somba/cameras.yaml`)
* `SOMBA_EDGE_ID` (string; if absent, generate + persist to `/var/lib/somba/edge_id`)
* `SOMBA_METRICS_PORT` (int, default `9108`)
* `SOMBA_LOG_LEVEL` (`INFO|DEBUG|WARN|ERROR`, default `INFO`)

**AMQP (edge-local)**

* `SOMBA_AMQP_HOST` (default `rabbitmq`)
* `SOMBA_AMQP_PORT` (default `5672`)
* `SOMBA_AMQP_VHOST` (default `somba_v1`)
* `SOMBA_AMQP_USERNAME` (default `somba`)
* `SOMBA_AMQP_PASSWORD` (secret; default `somba`)
* `SOMBA_AMQP_TLS` (`true|false`, default `false`)

**Shovel to CP (edge → CP)**

* `SOMBA_SHOVEL_ENABLE_STATUS` (`true|false`, default `true`)
* `SOMBA_SHOVEL_ENABLE_INFERENCE` (`true|false`, default `true`)
* `SOMBA_SHOVEL_CP_URI` (amqp(s) URI, e.g., `amqps://user:pass@cp-rabbit:5671/somba_v1`) **required if any shovel is enabled**
* `SOMBA_SHOVEL_RECONNECT_MS` (default `5000`)

**Control Plane RabbitMQ (local demo defaults)**

* `CP_RABBITMQ_HOST` (default `cp-rabbitmq`)
* `CP_RABBITMQ_PORT` (default `5673`)
* `CP_RABBITMQ_MANAGEMENT_PORT` (default `25672`)
* `CP_RABBITMQ_MANAGEMENT_USER` (default `admin`)
* `CP_RABBITMQ_MANAGEMENT_PASSWORD` (secret; default `admin`)
* `CP_SOMBA_AMQP_USERNAME` (default `cp_somba`)
* `CP_SOMBA_AMQP_PASSWORD` (secret; default `somba`)

> The CP variables are needed when running the bundled control-plane broker for demos. Deployments that target a live CP should override them with real credentials or disable the local CP services entirely.

## 4.2 RabbitMQ naming (exchanges, types, durability)

All exchanges are **durable topic exchanges** (from `events/contracts.py`):

* **Status exchange:** `somba.events.status`
* **Inference exchange:** `somba.events.inference`
* **Video exchange:** `somba.video` (for upload events)

No auto-delete. The worker only **publishes**; no bindings are required locally (shovel reads from exchanges directly).

## 4.3 Routing keys (exact strings)

All routing keys are defined in `events/contracts.py`:

* **Edge heartbeat/lifecycle:**
  `status.edge.<edge_id>`
  Examples: `status.edge.edge-6a3d`

* **Per-camera status:**
  `status.camera.<edge_id>.<camera_uuid>`
  Examples: `status.camera.edge-6a3d.cam-front-door`

* **Per-camera inference:**
  `inference.<edge_id>.<camera_uuid>`
  Examples: `inference.edge-6a3d.cam-front-door`

* **Video segment uploaded:**
  `video.segment.uploaded.<edge_id>.<camera_uuid>`
  Examples: `video.segment.uploaded.edge-6a3d.cam-front-door`

* **Upload request (queue routing):**
  `video.upload.request.<edge_id>.<camera_uuid>`
  Examples: `video.upload.request.edge-6a3d.cam-front-door`

> `edge_id` and `camera_uuid` must be URL-safe (`[a-zA-Z0-9._-]`).

## 4.4 Message envelopes (JSON, UTF-8)

> **Version Mismatch Notice:** The `events/contracts.py` file defines `SCHEMA_VERSION: "v1"` but the actual schemas in `schemas.py` use `schema_version: 2`. The v2 schemas below reflect the current implementation.

### Status Events — `somba.events.status` (routing keys per above)

**Legacy v1 Format (for reference):**
```json
{
  "schema_version": "v1",
  "ts_utc": "2025-10-11T04:37:12Z",
  "edge": {
    "edge_id": "edge-6a3d",
    "hostname": "minipcbb",
    "version": "somba_pipeline@0.1.0"
  },
  "pipeline": {
    "roboflow": {
      "workspace": "acme",
      "workflow_id": "people-vehicle-v7"
    },
    "accel": "igpu",
    "uptime_s": 123
  },
  "amqp": { "state": "up" },
  "cameras": [
    {
      "camera_uuid": "cam-front-door",
      "state": "up",
      "last_frame_ts": "2025-10-11T04:37:11Z",
      "fps_in": 12.3,
      "fps_inferred": 5.2
    }
  ]
}
```

**Current v2 Implementation (schemas.py):**
```json
{
  "type": "stream.status",
  "state": "STREAMING",
  "camera_uuid": "cam-front-door",
  "runner_id": "runner-test-001",
  "shard_id": "shard-0",
  "fps": 9.7,
  "last_frame_ts": "2025-10-11T09:00:00Z",
  "last_frame_age_s": 0.15,
  "zones_stats": {
    "frames_skipped_motion": 5,
    "frames_processed": 95,
    "objects_published": 12,
    "objects_dropped_by_filters": 3,
    "per_zone": {
      "1": { "objects": 8, "dropped": 2 },
      "2": { "objects": 4, "dropped": 1 }
    }
  },
  "ts": "2025-10-11T09:00:00Z"
}
```

### Inference/Detection Events — `somba.events.inference` (routing keys per above)

**Legacy v1 Format (for reference):**
```json
{
  "schema_version": "v1",
  "ts_utc": "2025-10-11T04:37:12.345Z",
  "edge_id": "edge-6a3d",
  "camera_uuid": "cam-front-door",
  "frame": { "w": 1920, "h": 1080, "fps": 12.0, "index": 5543 },
  "detections": [
    {
      "label": "person",
      "conf": 0.91,
      "bbox_xywh_norm": { "x": 0.11, "y": 0.22, "w": 0.17, "h": 0.36 },
      "zone": "door",
      "track_id": "t-9876"
    }
  ],
  "pipeline": { "roboflow": { "workflow_id": "people-vehicle-v7" }, "accel": "igpu" }
}
```

**Current v2 Implementation (schemas.py):**
```json
{
  "schema_version": 2,
  "event_id": "01J9R5A...",
  "ts_ns": 1726200000000000000,
  "tenant_id": "tenant-01",
  "site_id": "site-A",
  "camera_uuid": "cam-001",
  "model": {
    "id": "coco/11",
    "adapter": "roboflow-inference-pipeline"
  },
  "frame": {
    "w": 1280,
    "h": 720,
    "seq": 1234,
    "fps": 10.0,
    "skipped_by_motion": false
  },
  "zones_config": {
    "zone_version": "sha256-...",
    "zone_test": "center",
    "iou_threshold": 0.1
  },
  "objects": [
    {
      "label": "person",
      "score": 0.83,
      "bbox_xywh": [100, 200, 50, 140],
      "primary_zone_id": 1,
      "zones_hit": [1],
      "zone_membership": {
        "1": { "center_in": true, "iou": 0.85 }
      },
      "filtered": false
    }
  ]
}
```

### Error Events — `somba.events.status` (routing key: `stream.error.{tenant}.{site}.{camera}`)

```json
{
  "type": "stream.error",
  "camera_uuid": "cam-001",
  "runner_id": "runner-test-001",
  "code": "RTSP_CONNECT_FAIL",
  "detail": "connection refused",
  "retry_in_ms": 8000,
  "ts": "2025-10-11T09:00:05Z"
}
```

**Message properties (AMQP)**

* `content_type: application/json`
* `delivery_mode: 2` (persistent)
* Headers: `schema_version=2`, `tenant_id`, `site_id`, `camera_uuid` (for inference only)

**Key Changes in v2:**
* Timestamps: `ts_ns` (nanoseconds since epoch) instead of `ts_utc` (RFC3339)
* Required fields: `tenant_id`, `site_id` added
* Bounding boxes: `bbox_xywh` (pixel coordinates) instead of `bbox_xywh_norm`
* Zone support: Full zone attribution, filtering, and membership information
* Model information: Explicit model metadata
* Event tracking: `event_id` (ULID) for deduplication

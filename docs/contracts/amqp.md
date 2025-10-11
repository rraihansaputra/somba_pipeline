# SOMBA Edge AMQP Contract (Frozen)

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

All exchanges are **durable topic exchanges**:

* **Status exchange:** `somba.events.status`
* **Inference exchange:** `somba.events.inference`

No auto-delete. The worker only **publishes**; no bindings are required locally (shovel reads from exchanges directly).

## 4.3 Routing keys (exact strings)

* **Edge heartbeat/lifecycle:**  
  `status.edge.<edge_id>`  
  Examples: `status.edge.edge-6a3d`

* **Per-camera status:**  
  `status.camera.<edge_id>.<camera_uuid>`  
  Examples: `status.camera.edge-6a3d.cam-front-door`

* **Per-camera inference:**  
  `inference.<edge_id>.<camera_uuid>`  
  Examples: `inference.edge-6a3d.cam-front-door`

> `edge_id` and `camera_uuid` must be URL-safe (`[a-zA-Z0-9._-]`).

## 4.4 Message envelopes (JSON, UTF-8)

### Status — `somba.events.status` (routing keys per above)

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

* **Required fields:** `schema_version`, `ts_utc`, `edge.edge_id`, `pipeline.roboflow.workflow_id`, at least one `cameras[]` entry.
* `state` values: `up|down|connecting|error`.
* **Edge heartbeat** SHOULD contain a compact `cameras[]` slice (no more than 20 items; if more, send periodic per-camera status messages in addition to the heartbeat).

### Inference — `somba.events.inference` (routing keys per above)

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

* **Required fields:** `schema_version`, `ts_utc`, `edge_id`, `camera_uuid`, `detections[]`.
* **BBox convention:** `bbox_xywh_norm` is **top-left (x,y)** plus width/height, **normalized 0..1** against frame `w`,`h`. (This is frozen.)
* **Batching:** multiple detections per frame in one message. Avoid images/blobs in v1.

**Message properties (AMQP)**

* `content_type: application/json`
* `delivery_mode: 2` (persistent)
* Headers: `schema_version=v1`, `edge_id`, `camera_uuid` (for inference only)

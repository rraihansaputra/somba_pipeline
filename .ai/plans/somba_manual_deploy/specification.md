# somba_pipeline (Edge) — Technical Specification (Manual Config, Roboflow-only)

## 0) Background (why we’re changing things)

* We’re running the edge pipeline from **manual camera config**; the Control Plane (CP) will **only consume** events for now via RabbitMQ **shovel** from edge → CP.
* The pipeline must be **parameterized by ENV** for Roboflow (we will always use Roboflow in this phase).
* The edge must **emit status + inference** events to a **local RabbitMQ**, expose **/metrics**, and optionally present **basic diagnostics via edge_gateway**.
* We do **not** require subpath UIs; all local UIs can sit at **`/`** on distinct ports.

## 1) Current situation (short)

* Worker (`somba_pipeline`) starts from a config file; Roboflow credentials/workflow are partially hard-coded.
* AMQP publishing exists but isn’t contractually frozen.
* There’s no production-grade **compose** shipping RabbitMQ + Shovel pre-wired.
* edge_gateway exists but isn’t focused on single-screen diagnostics at `/`.

## 2) Objectives (this change)

1. **Parameterize Roboflow** usage via ENV (no code constants).
2. **Freeze AMQP contracts** (exchange names, routing keys, message envelopes).
3. Provide **Docker Compose** with **RabbitMQ (management)** and **Shovel** configured from ENV.
4. Worker exposes **/metrics** and **/healthz**; edge_gateway gives a **simple diagnostics home**.
5. Make progress **visible** through staged demos (no all-at-once implementation).

## 3) Out of scope (explicit)

* No CP writeback or settings sync (future).
* No non-Roboflow inference providers in this phase.
* No subpath reverse-proxying; keep UIs bound to `/` on ports.

---

## 4) FROZEN CONTRACTS

### 4.1 Environment Variables (authoritative names)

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

### 4.2 RabbitMQ naming (exchanges, types, durability)

All exchanges are **durable topic exchanges**:

* **Status exchange:** `somba.events.status`
* **Inference exchange:** `somba.events.inference`

No auto-delete. The worker only **publishes**; no bindings are required locally (shovel reads from exchanges directly).

### 4.3 Routing keys (exact strings)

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

### 4.4 Message envelopes (JSON, UTF-8)

#### Status — `somba.events.status` (routing keys per above)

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

#### Inference — `somba.events.inference` (routing keys per above)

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

---

## 5) Architecture (edge-only, high level)

* **somba_pipeline/worker**
  Reads cameras from `SOMBA_CAMERAS_FILE`, loads Roboflow with ENV params, pulls RTSP, performs inference, emits **status** and **inference** to local RabbitMQ, exports **Prometheus metrics** on `SOMBA_METRICS_PORT`, and **/healthz**.

* **edge_gateway**
  Very thin helper to make ops easy: a simple **homepage at `/`** with a status table (cameras, last frame, FPS), prominent links to **worker /metrics**, **/healthz**, and **RabbitMQ UI**. It may expose a **/probe?camera=** endpoint to sanity-check RTSP connectivity. Diagnostics endpoints must remain reachable from the operator workstation; document known loopback quirks (e.g., macOS `curl` hangs) and provide the container IP as a fallback.

* **RabbitMQ (edge)**
  One vhost `somba_v1`, user `somba`. Exchanges declared **durable** as above. **Shovel** transfers messages **edge → CP** per exchange, using `SOMBA_SHOVEL_CP_URI`.

---

## 6) Deployment (Docker Compose, edge)

### 6.1 Services

* `rabbitmq` — image `rabbitmq:3.13-management`, plugins: `rabbitmq_shovel`, `rabbitmq_shovel_management`.
* `rabbitmq-init` — tiny sidecar that **declares vhost, user, exchanges** and **creates shovels** via the **HTTP management API**, using ENV (so we can keep secrets out of static definition files).
* `cp_rabbitmq` — optional control-plane stand-in (same image) exposed on `${CP_RABBITMQ_PORT}` / `${CP_RABBITMQ_MANAGEMENT_PORT}` for local demos and validation.
* `cp_rabbitmq-init` — mirrors the vhost/user/exchange declarations on the CP broker so the shovels have a ready destination (skip/disable when pointing at a real CP that manages its own topology).
* `somba_worker` — the production worker (bind mounts `SOMBA_CAMERAS_FILE`).
* `edge_gateway` — helper UI/API; binds to `/`.

### 6.2 Shovel behavior

* **Status shovel:** from edge `somba.events.status` → CP `somba.events.status`
* **Inference shovel:** from edge `somba.events.inference` → CP `somba.events.inference`
* **ack-mode:** `on-confirm`
* **reconnect-delay:** `SOMBA_SHOVEL_RECONNECT_MS`
* **direction:** strictly **edge → CP** (no return path).
* **bootstrap:** provisioned by `rabbitmq-init` through the RabbitMQ Management API; `SOMBA_SHOVEL_CP_URI` **must** be set whenever either shovel flag is `true`, and the CP endpoint must accept connections before the init job runs.
* **demo defaults:** the example `.env.edge` wires the shovels to the bundled `cp_rabbitmq` so a single `docker compose up` produces a working edge→CP pipeline. In production, override the URI/credentials or disable `cp_rabbitmq` entirely.

---

## 7) Risks & concerns (and how we address them)

* **Env sprawl / missing secrets** → Fail fast with a **startup config report** and hard errors for missing Roboflow ENV or AMQP creds.
* **Shovel loops** → Only configure **edge → CP** shovels. (CP must not shovel back with same exchange/routing key set.)
* **Sensitive RTSP URIs** → Do not publish raw URIs; include `camera_uuid` and optionally a **stable hash** of source URI in logs only (never in AMQP).
* **AMQP backpressure** → Publishing is **non-blocking** with bounded queue; if AMQP is down, **drop oldest** inference messages and increment a metric counter. Status messages retry with jitter.
* **Ambiguous bbox semantics** → We **freeze** `bbox_xywh_norm` top-left normalized; documented above.

---

# Implementation Plan (demo-first, stepwise)

> **Naming note:** File paths below are suggested. If your repos differ, keep the same module responsibilities and public endpoints.

## Step 1 — Roboflow ENV parameterization (visible config report)

**Objective**: Worker starts, reads all Roboflow and runtime ENV, prints a single **config report** block, and **fails fast** if required variables are missing.

**Repos / Modules to touch**

* `somba_pipeline/`

  * `somba_pipeline/core/config.py` (new): central ENV loader + validation.
  * `somba_pipeline/worker.py` (modify): replace hard-coded Roboflow settings with `core.config` values; emit “Config Report” log at INFO.
  * `somba_pipeline/__init__.py` (optional): version string for status messages.

**Files**

* `examples/cameras.yaml` (new sample; see Step 3).
* `.env.edge.example` (new; contains all ENV keys from §4.1).

**Goal / Pass-Fail**

* **Pass**: `uv run --env-file deploy/.env.edge.dev python -m somba_pipeline.worker --dry-config` prints a clear block with Roboflow workspace/workflow, edge_id, metrics port, cameras file path; exits with error if `SOMBA_ROBOFLOW_API_KEY`, `SOMBA_ROBOFLOW_WORKSPACE`, `SOMBA_ROBOFLOW_WORKFLOW_ID` are missing. No AMQP connection attempted yet.
* **Fail**: Worker silently defaults or runs with missing secrets.

**Demo**

* Run without required ENV → hard error and helpful message.
* Run with `.env.edge.example` filled → prints config report and exits cleanly if `--dry-config` flag is provided (add a simple “validate-only” CLI switch).

---

## Step 2 — Freeze AMQP publishing contract (exchanges, keys, envelopes)

**Objective**: Worker publishes **synthetic** status/inference messages that match the **frozen schemas & routing keys** to **local RabbitMQ** (we’ll add compose in Step 3). This proves the contract without needing live RTSP or Roboflow calls.

**Repos / Modules to touch**

* `somba_pipeline/`

  * `somba_pipeline/events/publisher.py` (new): AMQP connection factory + publisher with JSON encode, headers, metrics hooks.
  * `somba_pipeline/events/contracts.py` (new): constants for exchange names, routing patterns, schema_version, required fields.
  * `somba_pipeline/worker.py` (modify): wire a `--smoke-publish` mode that sends 1 heartbeat + 1 per-camera status + 1 inference per camera, using **frozen envelopes** and recording publish success/failure.

**Files**

* `docs/contracts/amqp.md` (new): copy §4.2–4.4 verbatim (acts as the frozen contract reference).

**Goal / Pass-Fail**

* **Pass**: Given AMQP is reachable, `--smoke-publish` publishes messages with:

  * exchanges: `somba.events.status` and `somba.events.inference` (durable topic)
  * routing keys exactly as specified
  * JSON bodies exactly as per §4.4
* **Fail**: Any schema mismatches, alternate exchange names, or routing keys.

**Demo**

* Bring up the local broker (see Step 3) and run `scripts/verify_smoke_publish.py` with the same environment variables – the helper script replays `--smoke-publish` and asserts the emitted payloads match the frozen schema. Optionally inspect the RabbitMQ management UI for routing key confirmation.

---

## Step 3 — Docker Compose: RabbitMQ + management + shovels + worker + edge_gateway

**Objective**: Bring up a single **docker-compose** that runs **RabbitMQ (management)**, initializes vhost/user/exchanges and **shovels** (via a small init container), the **worker**, and the **edge_gateway**. Everything is configured by ENV.

**Repos / Modules to touch**

* `somba_pipeline/`

  * `deploy/docker-compose.edge.yml` (new)
  * `deploy/rabbitmq-init/` (new): tiny container with `curl` + script to POST to management API:

    * declare vhost `somba_v1`
    * declare user `somba` with `configure,write,read` on vhost
    * declare exchanges `somba.events.status` & `somba.events.inference`
    * create shovels per ENV (`SOMBA_SHOVEL_*`)
  * `deploy/.env.edge.example` (new): includes `SOMBA_SHOVEL_CP_URI`, creds, ports. Runtime uses `.env.edge` for both RabbitMQ and init service via `env_file`.

* `edge_gateway/`

  * Ensure container build & port exposure (see Step 5).

**Goal / Pass-Fail**

* **Pass**: `docker compose -f deploy/docker-compose.edge.yml up`:

  * RabbitMQ UI reachable (e.g., `http://localhost:15672`) with `somba/somba`
  * vhost `somba_v1` exists; exchanges created and **durable**
  * if `SOMBA_SHOVEL_CP_URI` is set and shovels enabled, they show **running**; shovels default to disabled for local testing and the init job fails loudly when enabled without a CP URI
  * `somba_worker` can run `--smoke-publish` and messages appear in RabbitMQ (and are forwarded if shovel is on)
* **Fail**: Shovels silently not created; exchanges mismatched; vhost missing.

**Demo**

* Screenshot (or CLI output) of RabbitMQ **exchanges** tab showing `somba.events.status` and `somba.events.inference` (type topic, durable).
* Shovel management page shows 2 running shovels to CP when enabled with `SOMBA_SHOVEL_CP_URI`.

---

## Step 4 — Metrics & Health endpoints (worker)

**Objective**: Export Prometheus metrics and a health endpoint reflecting Roboflow init, AMQP connectivity (when enabled), and per-camera status.

**Repos / Modules to touch**

* `somba_pipeline/`

  * `somba_pipeline/metrics.py` (new): Prometheus collectors (counters, gauges).
  * `somba_pipeline/health.py` (new): `/healthz` simple JSON `{ ok: true/false, reasons: [] }`.
  * `somba_pipeline/worker.py` (modify): register metrics, update gauges (RTSP fps, drops, AMQP publish success/fail, shovel ping optional).

**Metrics (minimum set)**

* `somba_rtsp_frames_total{camera_uuid}`
* `somba_rtsp_reconnects_total{camera_uuid}`
* `somba_inference_frames_total{camera_uuid}`
* `somba_inference_latency_ms_bucket` (histogram)
* `somba_amqp_publish_total{exchange="status|inference", result="ok|fail"}`
* `somba_build_info{version, accel}` (gauge=1)

**Goal / Pass-Fail**

* **Pass**: `curl http://localhost:9108/metrics` returns a Prometheus text page; `curl /healthz` returns non-200 if Roboflow init fails or AMQP is down (with AMQP enabled).
* **Fail**: Metrics missing, `/healthz` always green, or wrong port.

**Demo**

* Show `/metrics` with a few counters incrementing under `--smoke-publish`.

---

## Step 5 — edge_gateway diagnostics homepage at `/`

**Objective**: Provide a **no-auth local** diagnostics page at `/` to make ops easy: camera table (from the worker’s current config/heartbeat), links to `/metrics`, `/healthz`, and RabbitMQ UI.

**Repos / Modules to touch**

* `edge_gateway/`

  * `main.py` or equivalent (modify/new route): `GET /` renders a simple HTML (or static SPA) with:

    * Edge ID, worker version
    * Cameras table: `camera_uuid`, state, last_frame_ts, fps_in/fps_inferred
    * Links: `Worker /metrics`, `Worker /healthz`, `RabbitMQ UI`
    * Surfaced metadata must come directly from the worker’s `/healthz` payload—workers now emit per-camera `state`, `reason`, `last_frame_ts`, and FPS counters. The gateway should treat `ok:false` responses or missing fields as “attention required” and display the `reasons[]` list prominently.
  * `GET /api/cameras` (optional): read `SOMBA_CAMERAS_FILE` and return a structured list (used by the homepage).

**Goal / Pass-Fail**

* **Pass**: Visiting `http://localhost:<gateway_port>/` shows green/yellow/red camera statuses and working links; loads in <200ms locally; no subpaths needed.
* **Fail**: Page requires subpaths or doesn’t render when worker is down (should show “worker down” clearly).

**Demo**

* Browser load of `/` with a visible table and links.

---

## Step 6 — End-to-end with real RTSP + Roboflow

**Objective**: With ENV and cameras set, the worker runs live inference and emits status/inference per the **frozen contract**; shovels forward to CP.

**Repos / Modules to touch**

* `somba_pipeline/`

  * `src/somba/worker.py` (modify): wire inference path to Roboflow using env from Step 1; convert detections to `bbox_xywh_norm`.
  * Ensure per-camera workers, reconnect logic, and AMQP publishing use the **contracts** unchanged. As live frames arrive, update `HealthReporter.set_camera_state(...)` with current `state`, `last_frame_ts`, and FPS snapshots so `/healthz` reflects reality and the gateway UI stays accurate. Increment the Prometheus counters/histograms introduced in Step 4 (RTSP frames, inference latency, AMQP publish totals) from the real pipeline paths.

**Goal / Pass-Fail**

* **Pass**:

  * `/healthz` is green, metrics rising, and RabbitMQ shows non-zero publish counts.
  * Inference messages match the **exact envelope** and are visible on CP if shovel is configured.
* **Fail**: Any deviation in exchange names, routing keys, or envelope fields.

**Demo**

* Terminal tail of a consumer showing `inference.edge-<id>.<cam>` routing keys and `bbox_xywh_norm` fields arriving at CP.

---

# Deliverables / Artifacts

1. **Contracts**

   * `docs/contracts/amqp.md` — Copy §4 (ENV, exchanges, routing keys, envelopes) verbatim.
   * `.env.edge.example` — Covers all ENV keys with comments.
   * `examples/cameras.yaml` — Minimal manual config with 1–3 cameras.

2. **Compose & Init**

   * `deploy/docker-compose.edge.yml`
   * `deploy/rabbitmq-init/entrypoint.sh` (POSTs to admin API to create vhost/user/exchanges/shovels)
   * `deploy/README.md` — One-screen runbook (start, URLs, common failures)

3. **Worker**

   * `src/somba/config.py` — ENV loader + validation (produces config report)
   * `src/somba/events/contracts.py` — constants (single source of truth)
   * `src/somba/events/publisher.py` — AMQP publisher with confirms
   * `src/somba/metrics.py` / `src/somba/health.py`
   * `src/somba/worker.py` — wires everything; adds `--dry-config` and `--smoke-publish`

4. **Gateway**

   * `edge_gateway` homepage at `/` with camera table and links
   * optional `GET /api/cameras` for reading the cameras file

---

# Acceptance Checklist (Edge-only)

* [ ] **ENV contract** exists; worker fails fast on missing RF secrets.
* [ ] **AMQP contract** frozen and documented; smoke publish matches exactly.
* [ ] **Compose** boots RabbitMQ (mgmt), declares vhost/user/exchanges, and **shovels** to CP when URI is set. Demo stack includes optional CP broker + init sidecar.
* [ ] **Metrics** and **health** exposed; `/metrics` returns Prometheus text without charset warnings and `/healthz` reflects Roboflow/AMQP state end-to-end.
* [ ] **edge_gateway** shows a diagnostics page at `/` (no subpaths), with links and camera status.
* [ ] **Live inference** publishes messages that CP can consume without additional mapping.

When this checklist is green, the edge is “manual-first, Roboflow-only” and CP can start integrating consumers confidently.

---

## Appendix — Sample `cameras.yaml` (manual config)

```yaml
edge_id: edge-6a3d
cameras:
  - camera_uuid: cam-front-door
    name: Front Door
    rtsp: rtsp://user:pass@192.168.1.10:554/stream1
    zones: [door]
  - camera_uuid: cam-garage
    name: Garage
    rtsp: rtsp://user:pass@192.168.1.11:554/stream1
    zones: [driveway]
```

---

## Appendix — Step Report Documentation Standards

All step implementation reports must follow the established format and style used in Steps 1-4. Each report should be placed in the appropriate component's `.ai/plans/somba_manual_deploy/` directory.

### Required Structure

1. **Header Format**
   ```
   ## Step X — [Brief Descriptive Title]
   **Outcome:** ✅ Completed on `dev/somba_manual_deploy`
   ```

2. **Highlights Section**
   - Technical implementation details
   - Specific file paths, function names, environment variables
   - Concrete changes made (not verification results)
   - Action-oriented bullet points describing what was built/modified

3. **Demo Snippet Section**
   - Step-by-step commands with exact syntax
   - **WATCH FOR:** What to look for in command output
   - **VERIFY:** What confirms the feature is working correctly
   - Include cleanup commands
   - Test both success and error scenarios where applicable

4. **Follow-ups Section** (optional)
   - Future improvements or known issues
   - Dependencies on other steps

### Content Guidelines

- **Implementation-focused, not verification-focused**: Report what was built, not what was tested
- **Technical specificity**: Include exact file names, function names, environment variables
- **Concise and actionable**: Use bullet points and short paragraphs
- **Demo commands must be runnable**: Provide complete command sequences that work independently
- **Consistent formatting**: Follow the exact style and tone of previous step reports

### File Placement

- Step reports should be placed in the component repository that owns the implementation
- Example: Step 5 (edge_gateway) report goes in `edge_gateway/.ai/plans/somba_manual_deploy/`
- Steps 1-4, 6 (somba_pipeline) reports go in `somba_pipeline/.ai/plans/somba_manual_deploy/`

### Common Pitfalls to Avoid

- ❌ Don't write verification reports when documenting implementation
- ❌ Don't use tables, markdown formatting that differs from established style
- ❌ Don't list requirements instead of implementation details
- ❌ Don't include generic descriptions without technical specifics
- ❌ Don't place reports in the wrong component repository

### Reference Examples

See the following for correct format and style:
- `somba_pipeline/.ai/plans/somba_manual_deploy/step_1_report.md`
- `somba_pipeline/.ai/plans/somba_manual_deploy/step_2_report.md`
- `somba_pipeline/.ai/plans/somba_manual_deploy/step_3_report.md`
- `somba_pipeline/.ai/plans/somba_manual_deploy/step_4_report.md`
- `edge_gateway/.ai/plans/somba_manual_deploy/step_5_report.md`

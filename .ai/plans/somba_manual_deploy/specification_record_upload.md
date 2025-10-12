# 0) Background & Intent

**Background (Step-6 state).**

* Edge runs `somba_pipeline` worker (Roboflow-only) that reads cameras from a local config, publishes **status** and **inference** to RabbitMQ, and exposes **/metrics** + **/healthz**.
* `edge_gateway` provides a local ops page.
* RabbitMQ (with optional shovel) relays to CP.

**New Objective.**
Add **edge-side loop recording** of each camera’s **main stream** (via go2rtc) into fixed-duration segments (default 60s), plus a **queued uploader** that drains these segments to S3/MinIO with throttling and retries. Integrate with Step-6 so detections quickly publish via AMQP while uploads can lag without harming inference.

**Constraints & Rules.**

* **go2rtc is the camera proxy** and recorder input; **worker never dials RTSP** on cameras.
* Camera config should **declare main/sub** URLs once; system generates go2rtc definitions and then the worker pulls **sub** from go2rtc for inference; recorder pulls **main** from go2rtc for segments.
* Everything is **env-driven**, observable (metrics/health), and demoable at each step.

---

# 1) Frozen Contracts (new items)

## 1.1 Environment Variables (new & relevant)

**go2rtc & recording**

* `SOMBA_G2RTC_API_PORT` (default `1984`)
* `SOMBA_RECORD_DIR` (default `/var/lib/somba-edge/recordings`)
* `SOMBA_RECORD_SEGMENT_S` (default `60`)  # can be `30` / `15` later
* `SOMBA_RECORD_FORMAT` (default `mp4`)    # container; copy-muxed
* `SOMBA_RECORD_TIMEZONE` (default `UTC`)  # filenames use edge UTC; DO NOT change for now

**Uploader (S3/MinIO via rclone)**

* `SOMBA_UPLOAD_ENABLED` (`true|false`, default `true`)
* `SOMBA_UPLOAD_CONCURRENCY` (default `1`)
* `SOMBA_UPLOAD_BWLIMIT` (e.g., `4M`, default empty = unlimited)
* `SOMBA_UPLOAD_DEST` (e.g., `s3:somba-raw`)  # rclone remote:bucket
* `SOMBA_UPLOAD_PREFIX` (e.g., `edge/${SOMBA_EDGE_ID}`)
* `SOMBA_UPLOAD_VERIFY` (`etag|sha256`, default `etag`)
* `SOMBA_UPLOAD_RETRY_MAX` (default `0` = rclone default)
* `SOMBA_UPLOAD_RETRY_BACKOFF_S` (default `5`)

**Indexer**

* `SOMBA_INDEX_DB` (default `/var/lib/somba-edge/segment_index.db`)

*(All Step-6 ENV remain as-is for worker, AMQP, Roboflow, etc.)*

## 1.2 RabbitMQ (new exchange + queue)

**Exchange (topic, durable):** `somba.video`
**Queue (durable):** `video.upload.requests` (edge-local)

**New routing keys.**

* Edge → CP (after successful upload):
  `video.segment.uploaded.<edge_id>.<camera_uuid>`
* Edge-internal (producer→uploader queue payload): not routed; it’s a **queue message** with body below.

**Queue message (upload request, v1).**

```json
{
  "schema_version": "v1",
  "edge_id": "edge-6a3d",
  "camera_uuid": "cam-front-door",
  "segment_start": "2025-10-12T12:06:00Z",
  "segment_end": "2025-10-12T12:07:00Z"
}
```

**Uploaded event (AMQP, to `somba.video`).**

```json
{
  "schema_version": "v1",
  "ts_utc": "2025-10-12T12:07:03Z",
  "edge_id": "edge-6a3d",
  "camera_uuid": "cam-front-door",
  "segment_start": "2025-10-12T12:06:00Z",
  "segment_end": "2025-10-12T12:07:00Z",
  "object_key": "edge/edge-6a3d/cam-front-door/2025/10/12/main/cam-front-door_20251012T1206.mp4",
  "sha256": "…",
  "size_bytes": 12345678
}
```

* **AMQP properties:** `content_type=application/json`, `delivery_mode=2`.
* **Headers:** `schema_version=v1`, `edge_id`, `camera_uuid`.

## 1.3 S3 key layout (frozen)

```
<somba prefix>/<edge_id>/<camera_uuid>/<YYYY>/<MM>/<DD>/main/<camera_uuid>_<YYYYMMDD>T<HHMM>.mp4
```

* Timestamps are **edge UTC**.
* Segment filename encodes **start minute**.

---

# 2) Architecture Additions (edge)

* **go2rtc supervisor**: builds go2rtc stream map from camera config; ensures the right `*_main` and `*_sub` entries exist and are healthy.
* **Recorder**: writes fixed-length segments **from go2rtc main** streams, **copy-mux** (`-c copy`).
* **Segment indexer**: tracks minute files in SQLite/LevelDB; answers “which file covers `[t0..t1]`?”.
* **Upload producer**: listens to **detection events** (from Step-6 worker) and rounds windows to minute(s), then enqueues upload requests to `video.upload.requests`.
* **Uploader**: drains upload queue, runs **rclone** to S3/MinIO with throttling/retries, then emits `video.segment.uploaded`.
* **edge_gateway additions**: diagnostics on recorder/indexer/uploader health; last N uploaded keys; manual enqueue tool for QC.

---

# 3) Step-by-Step Implementation (demo-oriented)

## Step A — go2rtc as the single camera proxy

**Objective.** Ensure **all camera access** runs through go2rtc. Worker reads **go2rtc URIs** only.

**Touch points.**

* `edge_gateway/`

  * `go2rtc.yaml.tpl` (new): template with streams section and API listen.
  * `scripts/render_go2rtc_config.py` (new): reads `SOMBA_CAMERAS_FILE` → emits concrete `go2rtc.yaml`.
* `deploy/docker-compose.edge.yml`

  * Add `go2rtc` service, mount generated config, expose `SOMBA_G2RTC_API_PORT`.
* `somba_pipeline/worker`

  * Update camera loader to **require** `go2rtc` URLs (e.g., `rtsp://127.0.0.1:8554/camX_sub`) for inference; **reject** raw camera RTSP.

**Interfaces.**

* **Camera config (YAML)** per camera:

  ```yaml
  camera_uuid: cam-front-door
  main_rtsp: rtsp://user:pass@CAM1/Streaming/Channels/101
  sub_rtsp:  rtsp://user:pass@CAM1/Streaming/Channels/102
  ```
* **go2rtc streams** (rendered):

  ```
  cam-front-door_main: <main_rtsp>
  cam-front-door_sub:  <sub_rtsp>
  ```

**Pass/Fail.**

* **Pass**:

  * `docker compose up go2rtc` → `/api/streams` shows `*_main` and `*_sub` online.
  * Worker starts only when `*_sub` is reachable at go2rtc; fails if only raw RTSP is present.
* **Fail**: Worker still accepts raw RTSP to cameras directly, or go2rtc doesn’t expose both streams.

**Demo.**

* Curl go2rtc `/api/streams` and show `cam-front-door_main/sub` live.
* Worker `/metrics` shows inference frames rising while cameras are unplugged from the worker’s perspective (only go2rtc in the path).

---

## Step B — Edge recorder: fixed-length segment files from go2rtc main

**Objective.** Write **minute segments** from each `*_main` via go2rtc into `SOMBA_RECORD_DIR`.

**Touch points.**

* `edge_gateway/go2rtc.yaml.tpl`

  * Add `record:` block for each `*_main` stream OR
* `deploy/docker-compose.edge.yml`

  * Alternative: run sidecar **ffmpeg segmenter** per `*_main` (if you want explicit control).

**File format & naming (frozen).**

```
/var/lib/somba-edge/recordings/<camera_uuid>/<YYYY>/<MM>/<DD>/<camera_uuid>_<YYYYMMDD>T<HHMM>.mp4
```

* **Segment duration** = `SOMBA_RECORD_SEGMENT_S` (default `60`).
* **Mux** = `-c copy` (no re-encode).
* Timestamps = **edge UTC**.

**Pass/Fail.**

* **Pass**: after 3 minutes, three minute files exist for each camera in the correct paths; mediainfo shows original codec; CPU load stays low.
* **Fail**: re-encode sneaks in (high CPU), paths don’t match, or timestamps drift from edge UTC.

**Demo.**

* `ls -R /var/lib/somba-edge/recordings` shows rolling minutes per camera.
* Kill network uplink; recorder continues writing locally.

---

## Step C — Segment indexer (local catalog)

**Objective.** Maintain a robust map of **minute → file path** for quick lookups and upload dedup.

**Touch points.**

* `somba_pipeline/segment_indexer/` (new package)

  * Watches `SOMBA_RECORD_DIR` (inotify or 10s poll).
  * Writes **SQLite** DB at `SOMBA_INDEX_DB`.
  * API (internal module):

    * `get_segment(camera_uuid, start_minute_utc) -> { path, sha256, duration_s, size_bytes } | None`
    * `covering(camera_uuid, t0, t1) -> [start_minute_utc...]`
  * CLI: `somba-index ls cam-front-door 2025-10-12T12:06:00Z`

**Metrics.**

* `somba_segments_indexed_total{camera_uuid}`
* `somba_segment_index_age_seconds` (time since last new file)

**Pass/Fail.**

* **Pass**: Index lists new files within ≤10s of file close; `covering(t0..t1)` returns correct minutes; SHA-256 computed once and cached.
* **Fail**: Duplicate rows for same minute; stale index after rotations.

**Demo.**

* Create 3 minutes; run `covering` for a window crossing minute boundaries; verify results.

---

## Step D — Upload queue (producer) + uploader (consumer) with rclone

**Objective.** Enqueue **upload requests** per minute and drain with controlled concurrency/bandwidth.

**Touch points.**

* **Producer** (edge):

  * `somba_pipeline/upload/producer.py` (new)
  * Subscribes to **Step-6 inference events** (already on RabbitMQ).
  * For each detection window `[ts_start..ts_end]` → compute covering minutes → **enqueue** unique minute starts to `video.upload.requests` queue (dedupe per `(camera, minute)`).
* **Uploader** (edge):

  * `somba_pipeline/upload/worker.py` (new service)
  * Consumes `video.upload.requests`.
  * Resolves local file via indexer; runs `rclone copy`/`move` to `SOMBA_UPLOAD_DEST` with `--bwlimit ${SOMBA_UPLOAD_BWLIMIT}` and `--transfers ${SOMBA_UPLOAD_CONCURRENCY}` (but we still keep process-level concurrency at 1–2 for edge politeness).
  * On success: emit `video.segment.uploaded.<edge_id>.<camera_uuid>` to `somba.video` with payload (sha256, size, key).
  * On failure: exponential backoff; NACK/requeue or dead-letter after configurable attempts.

**S3 key** uses **prefix** + the frozen layout from §1.3.
**Idempotency**: before upload, check remote exists with same size/hash; if so, **skip** and still emit “uploaded” event.

**Metrics.**

* `somba_upload_queue_depth` (gauge)
* `somba_upload_ok_total{camera_uuid}`
* `somba_upload_retry_total{reason}`
* `somba_upload_bytes_total`
* `somba_upload_last_success_ts`

**Pass/Fail.**

* **Pass**:

  * A detection spanning minute N..M enqueues N..M once only (even with multiple detections).
  * Uploader drains queue respecting `BWLIMIT` and concurrency.
  * Offline uplink → retries; restore uplink → backlog drains; events emitted.
* **Fail**: Producer spams duplicate messages; uploader blocks recorder; or emits before verifying upload succeeded.

**Demo.**

* Disable WAN, create a detection; show queue depth rising and no errors. Re-enable WAN; see uploads succeed and `video.segment.uploaded` messages appear with correct keys.

---

## Step E — edge_gateway diagnostics & manual QC helpers

**Objective.** Make this **operable** in the field.

**Touch points.**

* `edge_gateway` homepage `/` adds panels:

  * **Recorder**: disk used %, segments/min, last segment time per cam.
  * **Uploader**: queue depth, last success ts, avg throughput (rolling).
  * **Index**: last N segments per cam (links to local files, if permitted).
  * **QC shortcuts**: list **last N `video.segment.uploaded`** keys; copyable S3/MinIO URLs (signed or presigned link generator optional).
  * **Manual enqueue**: form to enqueue a time window `[t0..t1]` for `camera_uuid` (posts to an internal HTTP endpoint that publishes into `video.upload.requests`).

**Pass/Fail.**

* **Pass**: Page loads in <200 ms, shows green/yellow/red for each component; buttons work; no subpaths needed.
* **Fail**: Missing metrics/slow page; actions bypass the queue (must use queue to keep model simple).

**Demo.**

* Manually enqueue a time range from the UI and observe queue + upload.

---

## Step F — Segment duration tuning & resource guardrails

**Objective.** Make segment length configurable and resource usage predictable.

**Touch points.**

* Recorder config supports `SOMBA_RECORD_SEGMENT_S ∈ {60,30,15}` without code changes.
* GC policy (record dir): keep **age** and/or **size** ring buffer (e.g., 72 h or 20 GB per camera).
* Uploader obeys **hard caps**: `SOMBA_UPLOAD_CONCURRENCY` (≤2 recommended), `SOMBA_UPLOAD_BWLIMIT`.

**Pass/Fail.**

* **Pass**: Changing `SOMBA_RECORD_SEGMENT_S` only affects file cadence; all downstream (indexer, uploader) continues to work.
* **Fail**: Changing duration breaks naming or lookup.

**Demo.**

* Flip from 60s → 30s; verify the entire pipeline keeps functioning; QC uploads continue.

---

# 4) Security, Time & Integrity

* **Canonical time = edge UTC** (NTP enforced). All filenames, keys, and event timestamps use UTC aligned to edge clock.
* Never store RTSP credentials in events.
* **rclone** stores credentials in a mounted secret file; uploader reads from env or file.
* Upload payload includes `sha256` and `size_bytes`; uploader checks remote (etag or hash) and emits only on verified success.

---

# 5) Deliverables (PR checklist)

1. **Compose & go2rtc**

   * `deploy/docker-compose.edge.yml` updated with `go2rtc`, recorder (go2rtc record block or ffmpeg sidecars), indexer, uploader.
   * `edge_gateway/go2rtc.yaml.tpl` + `scripts/render_go2rtc_config.py`.
   * `deploy/.env.edge.example` updated with **new ENV**.

2. **somba_pipeline modules**

   * `segment_indexer/` package with SQLite DB & API; metrics exporter.
   * `upload/producer.py` (AMQP consumer on inference → AMQP producer to queue).
   * `upload/worker.py` (queue consumer → rclone → AMQP “uploaded”).
   * Metrics & health endpoints for indexer/uploader (e.g., `/metrics` shares registries).

3. **AMQP contracts**

   * `docs/contracts/video.md` documenting:

     * `somba.video` exchange (topic, durable)
     * `video.upload.requests` queue
     * `video.segment.uploaded.<edge_id>.<camera_uuid>` routing & payload
     * Queue message schema for upload requests

4. **edge_gateway**

   * `/` page widgets for recorder/indexer/uploader.
   * `/api/enqueue-upload` endpoint for manual QC enqueues.

5. **Runbooks / demos**

   * `docs/demos/loop-recording.md` with the exact demo commands & expected outputs for Steps A–F.

---

# 6) Acceptance (green lights)

* [ ] Worker uses **only go2rtc** URIs; raw camera RTSP is rejected.
* [ ] Recorder produces zero-CPU **copy-mux** segments at the frozen path scheme.
* [ ] Indexer reflects new segments within ≤10s and resolves minute → file.
* [ ] Detection → **upload requests** Enqueued once per minute; queue health visible.
* [ ] Uploader drains with configured bandwidth/parallelism; emits **uploaded** events with verified key/hash/size.
* [ ] edge_gateway shows recorder/uploader/index states and supports manual QC enqueues.
* [ ] Segment duration can be flipped (60s↔30s↔15s) without changing code.

---

## Notes on “off-the-shelf” bits

* **go2rtc**: already in your stack; we only formalize its role and config generation.
* **rclone**: best-in-class for S3/MinIO/GCS; gives you solid retries, `--bwlimit`, checksums, and easy remotes.
* **MinIO**: optional target if you don’t want to hit cloud directly; CP can run MinIO as the S3 endpoint (edge uploads there; CP jobs use native S3 API).

---

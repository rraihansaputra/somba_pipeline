## SOMBA Loop Recording Verification Plan

Audience: third-party verifier confirming the end-to-end demo across **edge**, **control plane**, and **object storage** after the latest corrections.

This plan assumes macOS/Linux with Docker, `python3`, and `rclone` available. All commands are relative to the repository root (`/Users/rs/Projects/cctv/somba_pipeline` unless noted).

---

### Phase 0 — Pre-flight preparation

**Objective**: ensure configuration, secrets, and build prerequisites are in place before bringing up the stack.

1. **Environment sanity**
   - `cp deploy/.env.edge .env.edge.local && vi .env.edge.local`  
     - Fill in: `SOMBA_ROBOFLOW_API_KEY`, `SOMBA_EDGE_ID`, `CP_S3_*` (access key/secret/bucket), and tailor `SOMBA_CAMERAS_FILE`.
   - `diff -u deploy/.env.edge deploy/.env.edge.local` to capture overrides for artifacts.
2. **Secrets**
   - Edit `deploy/secrets/rclone.conf` with real credentials (`access_key_id`, `secret_access_key`, `endpoint`).  
     - Verify: `docker run --rm -v $(pwd)/deploy/secrets/rclone.conf:/etc/rclone/rclone.conf:ro --entrypoint rclone python:3.11-slim version`.
3. **Source integrity**
   - `git status -sb` must show clean tree (besides intentional local overrides). Capture hash: `git rev-parse HEAD`.
4. **Toolchain check**
   - `python3 --version` (≥3.11), `docker --version` (≥24), `rclone version`.
   - Install Python dependencies once: `uv sync` (preferred) or `python3 -m pip install --user -r requirements.txt`.

Deliverable: annotated checklist noting completion timestamps; attach anonymised `diff` of `.env.edge.local`.

---

### Phase 1 — Stack bring-up & health

**Objective**: boot the full stack and confirm baseline health across edge, CP, and broker.

1. `docker compose -f deploy/docker-compose.edge.yml build`
2. `docker compose -f deploy/docker-compose.edge.yml up -d`
3. Capture service table: `docker compose -f deploy/docker-compose.edge.yml ps`
4. Health probes:
   - `curl -fsSL http://localhost:${SOMBA_METRICS_PORT:-9108}/healthz`
   - `curl -fsSL http://localhost:${SOMBA_RECORDER_METRICS_PORT:-9109}/healthz`
   - `curl -fsSL http://localhost:${SOMBA_UPLOAD_METRICS_PORT:-9111}/healthz`
   - `curl -fsSL http://localhost:${SOMBA_RETENTION_METRICS_PORT:-9112}/healthz`
   - `curl -fsSL http://localhost:${CP_VIDEO_CONSUMER_PORT:-8081}/healthz`
5. RabbitMQ topology:
   - `python3 scripts/check_video_exchange.py --publish-test --edge-id "${SOMBA_EDGE_ID}" --camera-id test-cam`
   - Expected: console logs showing successful passive declares and synthetic publish; `cp_video_consumer` logs a received event.

Artifacts: screenshot of RabbitMQ management UI (edge broker) showing `somba.video` exchange and `video.upload.requests` queue; JSON output from each `/healthz`.

---

### Phase 2 — Recording & retention validation (Edge ↔ Object Storage foundation)

**Objective**: confirm go2rtc recording pipeline produces minute segments and the retention sidecar exports accurate metrics.

1. Ensure at least one camera stream is active through go2rtc (check UI `http://localhost:${SOMBA_G2RTC_API_PORT:-1984}/api/streams`).
2. After 5 minutes, inspect recording directory:
   - `docker compose -f deploy/docker-compose.edge.yml exec somba_recorder find /var/lib/somba-edge/recordings -maxdepth 5 -type f -name "*.mp4" | head`
   - `docker compose ... exec somba_recorder du -sh /var/lib/somba-edge/recordings`
3. Retention metrics:
   - `curl -fsSL http://localhost:${SOMBA_RETENTION_METRICS_PORT:-9112}/metrics | rg somba_retention_disk_used_percent`
   - Expect percent below `SOMBA_RETENTION_RED_THRESHOLD_PERCENT`.
4. Trigger retention run (optional):
   - `curl -X POST http://localhost:${SOMBA_RETENTION_METRICS_PORT:-9112}/api/retention/run`
   - Confirm `last_run_timestamp` changes in `/healthz`.

Artifacts: sample file listing showing UTC structure; retention metrics snippet before/after manual run.

---

### Phase 3 — Upload request path (Edge → RabbitMQ)

**Objective**: verify inference events or manual enqueue generate upload requests on `video.upload.requests`.

1. Generate manual upload request via edge API:
   ```bash
   curl -sS -X POST \
     "http://localhost:${SOMBA_UPLOAD_METRICS_PORT:-9111}/api/upload/enqueue" \
     -H 'Content-Type: application/json' \
     -d '{
       "camera_uuid": "<CAMERA_UUID>",
       "start_time": "<ISO_START>",
       "end_time": "<ISO_END>"
     }'
   ```
   (Ensure times cover an existing minute segment; ISO format with `Z`.)
2. Monitor queue depth: `docker compose ... exec rabbitmq rabbitmqctl list_queues name messages_consumer_count | rg video.upload.requests`
3. Optional real inference trigger: run or replay Step-6 smoke (`python3 scripts/verify_smoke_publish.py`) with camera-specific adjustments and observe new queue entries.
4. Confirm upload worker picks up message: `docker compose ... logs -f somba_upload` (expect rclone copy start/completion).

Artifacts: API response, queue depth snapshot before/after, upload worker log excerpt showing successful transfer.

---

### Phase 4 — Object storage copy & verification (Edge ↔ Object Storage)

**Objective**: confirm rclone actually writes the target object and metadata matches.

1. `docker compose ... logs somba_upload | rg "Uploading"` to capture object key.
2. Verify remote object:
   - `docker compose ... exec somba_upload rclone ls "${SOMBA_UPLOAD_DEST}/${SOMBA_UPLOAD_PREFIX}/" | head`
   - `docker compose ... exec somba_upload rclone md5sum "${SOMBA_UPLOAD_DEST}/${FULL_OBJECT_KEY}"`
3. (Optional) Direct download for QC:
   - `docker compose ... exec somba_upload rclone copyto "${SOMBA_UPLOAD_DEST}/${FULL_OBJECT_KEY}" /tmp/test_clip.mp4`
   - `docker compose ... exec somba_upload ffprobe -hide_banner /tmp/test_clip.mp4`

Artifacts: rclone listing with UTC path, checksum output, ffprobe metadata screenshot.

---

### Phase 5 — Control plane consumer verification (RabbitMQ → CP → Object Storage)

**Objective**: ensure the CP consumer persists metadata and can presign object URLs.

1. Health & metrics:
   - `curl -fsSL http://localhost:${CP_VIDEO_CONSUMER_PORT:-8081}/metrics | rg somba_cp_video`
2. Dump recent records (new helper script):
   - `python3 scripts/dump_cp_segments.py --db-path ./cp-video-consumer.db.copy`
     - For remote DB inside container: `docker compose ... cp cp_video_consumer:/var/lib/cp-video-consumer/video_segments.db ./cp-video-consumer.db.copy` first.
     - Expected: entries for camera, edge, ts, object key.
3. Presign check:
   - `curl -fsSL 'http://localhost:${CP_VIDEO_CONSUMER_PORT:-8081}/presign?key=<OBJECT_KEY>&ttl=120'`
   - `curl -I "<returned_url>"` should respond `200 OK`.
4. Confirm synthetic event from Phase 1 is either filtered out or present with test payload (depending on config).

Artifacts: metrics snippet, SQLite dump output, presigned URL response and HEAD result.

---

### Phase 6 — End-to-end replay & monitoring (Edge ↔ CP ↔ Object Storage)

**Objective**: demonstrate full flow using helper scripts and manual checks.

1. [Edge] Trigger manual upload across two adjacent minutes (repeat Phase 3 step 1 with extended window).
2. [RabbitMQ] Run helper script to double-check topology and optional synthetic message:
   - `python3 scripts/check_video_exchange.py --publish-test --edge-id "${SOMBA_EDGE_ID}" --camera-id "<CAMERA_UUID>"`
3. [Control-plane] After ~10s run `python3 scripts/dump_cp_segments.py --edge "${SOMBA_EDGE_ID}" --camera "<CAMERA_UUID>" --limit 5`
4. [Object storage] Use rclone to confirm both minutes exist (`rclone ls ... | rg <CAMERA_UUID>`).
5. [Retention] Re-check `/healthz` to ensure disk percent stayed below threshold; note `deleted_files_total` if retention kicked in.

Artifacts: combined chronological log (timestamps + key outputs) demonstrating message arrival, upload complete, presign success.

---

### Phase 7 — Failure injection & recovery

**Objective**: prove robustness to temporary outages.

1. **Simulated object store outage**
   - `docker compose stop minio` (or block network). Observe `somba_upload` retries and DLQ entries via `rabbitmqctl list_queues`.
   - Restart storage, ensure worker drains queue.
2. **rclone binary check** (ensures packaging):
   - `docker compose exec somba_upload rclone version`
   - Expected exit `0`; failure indicates image regression.
3. **CP broker interruption**
   - `docker compose stop cp_rabbitmq`
   - Run helper script (should fail to connect; capture error).
   - Start broker; ensure `/healthz` returns to OK and consumer resumes (`restarts` counter increments).

Artifacts: logs showing retries, DLQ counts during outage, recovery metrics (e.g., `events_processed` post-recovery).

---

### Phase 8 — Data retention verification

**Objective**: validate policies actually delete stale data.

1. Reduce limits temporarily:
   - `docker compose exec somba_retention env SOMBA_RETENTION_MAX_AGE_H=1 python -m somba_pipeline.retention_service` (or adjust env & restart container) to enforce aggressive deletion.
2. Create >N minutes of dummy footage (maintain stream for >10 minutes).
3. Trigger retention run and confirm:
   - `/metrics` `somba_retention_deleted_files_total` increases.
   - `find /var/lib/somba-edge/recordings -mmin +60` returns none.
4. Revert env to normal values and restart retention container.

Artifacts: before/after directory listing, retention metrics deltas, command transcript for env override.

---

### Helper scripts summary

| Script | Location | Purpose | Usage (uv recommended) |
| --- | --- | --- | --- |
| `scripts/check_video_exchange.py` | `somba_pipeline/scripts` | Validates RabbitMQ exchange/queue presence; optional synthetic upload event publish. | `uv run python scripts/check_video_exchange.py --publish-test --edge-id EDGE --camera-id CAM` |
| `scripts/dump_cp_segments.py` | `somba_pipeline/scripts` | Dumps recent records from CP video consumer SQLite DB. | `uv run python scripts/dump_cp_segments.py --db-path PATH --edge EDGE --camera CAM` |

> Run `python3 <script> --help` for additional options. Both scripts default to values from `.env.edge`.

---

### Automation notes (what Codex executed)

- Verified helper scripts compile: `python3 -m compileall retention_service.py cp/video_consumer scripts`.
- Dry-ran helper script CLI parsing locally:
  ```bash
  python3 scripts/check_video_exchange.py --help
  python3 scripts/dump_cp_segments.py --help
  ```
  (Output captured in execution logs; no connection attempted without broker.)

---

### Final deliverables checklist for verifier

1. Completed checklists for Phases 0–8 with timestamps and operator initials.
2. Archive of key command outputs/log snippets (health JSON, metrics, queue lists, rclone results).
3. Copy of `cp-video-consumer.db.copy` (sanitised if necessary) and proof of presigned URL validity.
4. Summary paragraph confirming:
   - Edge generates segments via go2rtc loop recording.
   - Uploads land in object storage with verified checksums.
   - CP consumer ingests `video.segment.uploaded` events and serves presigned URLs.
   - Retention service keeps disk usage within policy and signals when near thresholds.

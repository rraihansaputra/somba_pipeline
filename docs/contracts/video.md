# SOMBA Video Events Contract

> **Implementation Status:** This document reflects the actual implementation in `somba_pipeline/upload/producer.py`, `somba_pipeline/upload/worker.py`, `somba_pipeline/events/contracts.py`, and `somba_pipeline/events/publisher.py`.

This document defines the AMQP contracts for video segment upload events and detection frame upload events in the SOMBA edge pipeline.

## Exchanges

### Video Exchange
**Exchange**: `somba.video` (topic, durable)
- **Purpose**: Video segment upload events
- **Type**: Topic exchange
- **Durability**: Durable (survives broker restarts)
- **Auto-delete**: Disabled

### Detections Exchange
**Exchange**: `somba.detections` (topic, durable)
- **Purpose**: Detection frame upload events
- **Type**: Topic exchange
- **Durability**: Durable (survives broker restarts)
- **Auto-delete**: Disabled

## Queues

### Upload Request Queue
**Queue**: `video.upload.requests` (edge-local, durable)
- **Purpose**: Internal upload requests (producer → upload worker)
- **Type**: Direct queue
- **Durability**: Durable (survives broker restarts)
- **Binding**: Bound to `somba.video` exchange with routing key `video.upload.request`

## Routing Keys

### Upload Request Events
- **Pattern**: `video.upload.request` (to queue)
- **Usage**: Internal upload requests (producer → uploader queue)
- **Implementation**: Published to `somba.video` exchange, routed to `video.upload.requests` queue
- **Source**: `somba_pipeline/upload/producer.py` line 157

### Upload Success Events
- **Pattern**: `video.segment.uploaded.{edge_id}.{camera_uuid}`
- **Usage**: Edge → CP (after successful upload)
- **Implementation**: Published to `somba.video` exchange with edge/camera-specific routing key
- **Source**: `somba_pipeline/upload/worker.py` line 641

### Detection Frame Upload Events
- **Pattern**: `detection.frame.uploaded.{edge_id}.{camera_uuid}`
- **Usage**: Edge → CP (after successful detection frame upload)
- **Implementation**: Published to `somba.detections` exchange with edge/camera-specific routing key
- **Source**: `somba_pipeline/upload_service.py` line 533

## Message Schemas

### Upload Request Message (Queue Message)

**Published to**: `video.upload.requests` queue (direct routing)
**Routing Key**: `video.upload.request`
**Source**: `somba_pipeline/upload/producer.py` lines 146-152

```json
{
  "schema_version": "v1",
  "edge_id": "edge-6a3d",
  "camera_uuid": "cam-front-door",
  "segment_start": "2025-10-12T12:06:00Z",
  "segment_end": "2025-10-12T12:07:00Z"
}
```

**AMQP Properties**:
- `content_type`: `application/json`
- `delivery_mode`: `2` (persistent)

**Headers**:
- `schema_version`: `v1`
- `edge_id`: `{edge_id}`
- `camera_uuid`: `{camera_uuid}`

### Upload Success Event (AMQP Message)

**Published to**: `somba.video` exchange with routing key `video.segment.uploaded.{edge_id}.{camera_uuid}`
**Source**: `somba_pipeline/upload/worker.py` lines 628-638

```json
{
  "schema_version": "v1",
  "ts_utc": "2025-10-12T12:07:03Z",
  "edge_id": "edge-6a3d",
  "camera_uuid": "cam-front-door",
  "segment_start": "2025-10-12T12:06:00Z",
  "segment_end": "2025-10-12T12:07:00Z",
  "object_key": "edge/edge-6a3d/cam-front-door/2025/10/12/main/cam-front-door_20251012T1206.mp4",
  "sha256": "a1b2c3d4e5f6...",
  "size_bytes": 12345678
}
```

**AMQP Properties**:
- `content_type`: `application/json`
- `delivery_mode`: `2` (persistent)

**Headers**:
- `schema_version`: `v1`
- `edge_id`: `{edge_id}`
- `camera_uuid`: `{camera_uuid}`

### Detection Frame Upload Event (AMQP Message)

**Published to**: `somba.detections` exchange with routing key `detection.frame.uploaded.{edge_id}.{camera_uuid}`
**Source**: `somba_pipeline/upload_service.py` lines 518-530

```json
{
  "schema_version": "v1",
  "ts_utc": "2025-10-12T12:07:03Z",
  "event_type": "detection.frame.uploaded",
  "event_id": "cam-front-door_20251012T120654123_a4f9",
  "camera_uuid": "cam-front-door",
  "edge_id": "edge-6a3d",
  "s3_frame_path": "s3:somba-raw/edge/edge-6a3d/cam-front-door/detections/2025/10/12/cam-front-door_20251012T120654123_a4f9.jpg",
  "s3_metadata_path": "s3:somba-raw/edge/edge-6a3d/cam-front-door/detections/2025/10/12/cam-front-door_20251012T120654123_a4f9.json",
  "frame_size_bytes": 45678,
  "detection_ts_utc": "2025-10-12T12:06:54.123Z",
  "detection_count": 2
}
```

**AMQP Properties**:
- `content_type`: `application/json`
- `delivery_mode`: `2` (persistent)

**Headers**:
- `schema_version`: `v1`
- `edge_id`: `{edge_id}`
- `camera_uuid`: `{camera_uuid}`
- `event_type`: `detection.frame.uploaded`

## S3 Key Layout

### Video Segment Keys
**Format**: `<prefix>/<edge_id>/<camera_uuid>/<YYYY>/<MM>/<DD>/main/<camera_uuid>_<YYYYMMDD>T<HHMM>.mp4`
**Example**: `edge/edge-6a3d/cam-front-door/2025/10/12/main/cam-front-door_20251012T1206.mp4`
**Source**: `somba_pipeline/upload/worker.py` lines 183-204

### Detection Frame Keys
**Format**: `<prefix>/<edge_id>/<camera_uuid>/detections/<YYYY>/<MM>/<DD>/<event_id>.jpg`
**JSON Format**: `<prefix>/<edge_id>/<camera_uuid>/detections/<YYYY>/<MM>/<DD>/<event_id>.json`

**Examples**:
- JPEG: `edge/edge-6a3d/cam-front-door/detections/2025/10/12/cam-front-door_20251012T120654123_a4f9.jpg`
- JSON: `edge/edge-6a3d/cam-front-door/detections/2025/10/12/cam-front-door_20251012T120654123_a4f9.json`

**Source**: `somba_pipeline/upload/worker.py` lines 206-258

**Event ID Format**: `{camera_uuid}_{timestamp}_{random}`
- **timestamp**: `YYYYMMDDThhmmssfff` (microseconds)
- **random**: 4-character hex identifier
- **Example**: `cam-front-door_20251012T120654123_a4f9`

## Live Topology Configuration

### Exchange Declarations
```python
# From somba_pipeline/events/publisher.py lines 88-97
self._video_exchange = await self._channel.declare_exchange(
    VIDEO_EXCHANGE,        # "somba.video"
    ExchangeType.TOPIC,
    durable=True,
)

self._detections_exchange = await self._channel.declare_exchange(
    DETECTIONS_EXCHANGE,   # "somba.detections"
    ExchangeType.TOPIC,
    durable=True,
)
```

### Queue Declaration
```python
# From somba_pipeline/upload_service.py lines 321-325
queue = await channel.declare_queue(
    "video.upload.requests",
    durable=True
)
```

### Queue Binding
The `video.upload.requests` queue is bound to the `somba.video` exchange with routing key `video.upload.request`.

## Integration Flow

### Video Segment Upload Flow
1. **Inference Event** → Upload Producer processes detection (from `somba_pipeline/upload/producer.py`)
2. **Upload Producer** → Calculates covering minutes (±1 minute window) → Enqueues to `video.upload.requests` queue
3. **Upload Worker** → Consumes from queue → Uploads with rclone → Emits success event (from `somba_pipeline/upload/worker.py`)
4. **Upload Success** → Published to `somba.video` exchange → Forwarded to CP via shovel

### Detection Frame Upload Flow
1. **Detection Event** → Detection frame saved locally (JPEG + JSON metadata)
2. **Detection Scanner** → Scans for new frames every 5 seconds (configurable via `SOMBA_UPLOAD_DETECTIONS_BATCH_INTERVAL_S`)
3. **Upload Worker** → Uploads both JPEG and JSON atomically using existing rclone infrastructure
4. **Detection Upload Success** → Published to `somba.detections` exchange → Forwarded to CP via shovel

## Implementation Details

### Upload Producer Logic
- Processes inference events with 2-minute windows (±1 minute from detection)
- Normalizes to minute boundaries for segment alignment
- Deduplicates by camera+minute to prevent duplicate uploads
- Uses `schema_version: "v1"` for upload requests
- Supports manual upload enqueueing for QC operations
- Source: `somba_pipeline/upload/producer.py`

### Upload Worker Logic
- Integrates with SegmentIndexer to resolve file paths
- Checks remote existence before upload (idempotency)
- Uses rclone with configurable bandwidth limits and retry logic
- Emits success events with SHA256 verification when possible
- Generates S3 keys following frozen contract format
- Supports both video segment and detection frame uploads
- Atomic detection frame uploads (JPEG + JSON must both succeed)
- Source: `somba_pipeline/upload/worker.py`

### Detection Frame Scanner Logic
- Scans detection directory for new frame+metadata pairs
- Runs on configurable interval (default: 5 seconds)
- Tracks uploaded frames to prevent duplicates
- Uses worker's rclone infrastructure for uploads
- Source: `somba_pipeline/upload_service.py` lines 413-472

### AMQP Publisher Logic
- Enforces frozen exchange configurations and message properties
- Sets standard headers for all message types
- Uses persistent delivery mode for all messages
- Supports multiple exchanges (video, detections, status, inference)
- Source: `somba_pipeline/events/publisher.py`

### Error Handling
- **Missing segments**: Logged and skipped
- **Upload failures**: Exponential backoff retry (configurable)
- **Network issues**: Automatic reconnection
- **rclone failures**: Detailed error logging and retry
- **Detection frame failures**: Atomic upload failure (both files must succeed)
- **Queue processing**: Message acknowledgment on successful processing

## Environment Variables

### Video Upload Configuration
- `SOMBA_UPLOAD_ENABLED`: Enable/disable upload system (default: true)
- `SOMBA_UPLOAD_CONCURRENCY`: Maximum concurrent uploads (default: 1)
- `SOMBA_UPLOAD_BWLIMIT`: Bandwidth limit (e.g., `4M`)
- `SOMBA_UPLOAD_DEST`: rclone destination (e.g., `s3:somba-raw`)
- `SOMBA_UPLOAD_PREFIX`: Upload prefix (e.g., `edge/${SOMBA_EDGE_ID}`)
- `SOMBA_UPLOAD_VERIFY`: Verification method (`etag` or `sha256`)
- `SOMBA_UPLOAD_RETRY_MAX`: Maximum retry attempts (default: 0)
- `SOMBA_UPLOAD_RETRY_BACKOFF_S`: Retry backoff in seconds (default: 5)

### Detection Frame Upload Configuration
- `SOMBA_UPLOAD_DETECTIONS_ENABLED`: Enable detection frame uploads (default: true)
- `SOMBA_UPLOAD_DETECTIONS_BATCH_INTERVAL_S`: Scan interval in seconds (default: 5)
- `SOMBA_DETECTIONS_DIR`: Detections directory path (default: `/var/lib/somba-edge/detections`)

### Metrics Configuration
- `SOMBA_UPLOAD_METRICS_PORT`: Port for metrics/health endpoints (default: 9111)

## HTTP Endpoints

The upload service provides HTTP endpoints for monitoring and management:

### Health Check
- **URL**: `GET /healthz`
- **Purpose**: Overall service health status
- **Response**: JSON with component health details
- **Source**: `somba_pipeline/upload_service.py` lines 90-125

### Metrics
- **URL**: `GET /metrics`
- **Purpose**: Prometheus-format metrics
- **Response**: Plain text metrics
- **Source**: `somba_pipeline/upload_service.py` lines 127-173

### Upload Status
- **URL**: `GET /api/upload/status`
- **Purpose**: Current upload system status
- **Response**: JSON with producer/worker/indexer stats
- **Source**: `somba_pipeline/upload_service.py` lines 175-191

### Manual Upload Enqueue
- **URL**: `POST /api/upload/enqueue`
- **Purpose**: Manually enqueue upload requests for QC
- **Body**: JSON with `camera_uuid`, `start_time`, `end_time`
- **Response**: JSON with enqueued count
- **Source**: `somba_pipeline/upload_service.py` lines 198-236

## Monitoring

### Prometheus Metrics
Metrics are available for:
- `somba_upload_enabled`: Upload system enabled status (1=enabled, 0=disabled)
- `somba_upload_active_uploads`: Number of currently active uploads
- `somba_upload_semaphore_available`: Available upload semaphore slots
- `somba_upload_producer_enqueued_total`: Total number of upload requests enqueued (per camera)
- `somba_upload_indexed_segments_total`: Total number of indexed segments
- `somba_upload_detection_frames_uploaded_total`: Total number of detection frames uploaded
- `somba_upload_detection_scanner_enabled`: Detection scanner enabled status
- `somba_upload_healthy`: Upload system health status

### Health Monitoring
Health checks include:
- Producer health (stop event status)
- Worker health (upload enabled and healthy)
- Indexer health (file tracking and database status)
- Detection scanner health (if enabled)
- Overall service health

## Security

- **No credentials** in event payloads
- **RTSP credentials** remain local to go2rtc configuration
- **rclone credentials** stored in mounted files or environment
- **Upload verification** via checksum/size comparison
- **AMQP credentials** managed through EdgeConfig
- **Event isolation**: Separate exchanges for different event types

## Contract Versioning

### Current Schema Version: v1
All video and detection upload events use `schema_version: "v1"`.

### Version Compatibility
- Events are backward compatible within major version
- Schema changes require version increment
- Header schema_version matches payload schema_version
- Consumers should validate schema_version before processing

## Message Verification

### Upload Verification Methods
- **etag**: Default verification method using S3 ETag
- **sha256**: Full SHA256 hash verification (more secure, slower)
- **size**: Basic size comparison (fallback)

### Idempotency
- Upload requests are deduplicated by camera+minute
- Remote existence checked before upload attempts
- Detection frames tracked to prevent re-upload
- Queue processing ensures at-least-once delivery

## Contract Compliance

This contract reflects the actual implementation in:
- `somba_pipeline/events/contracts.py`: Exchange and routing key constants
- `somba_pipeline/events/publisher.py`: AMQP publishing logic and message formatting
- `somba_pipeline/upload/producer.py`: Upload request generation
- `somba_pipeline/upload/worker.py`: Upload processing and success event emission
- `somba_pipeline/upload_service.py`: Detection frame upload flow and HTTP endpoints

All routing keys, message schemas, and exchange configurations are frozen and match the live implementation.
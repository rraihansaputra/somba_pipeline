# SOMBA Video Events Contract

This document defines the AMQP contracts for video segment upload events in the SOMBA edge pipeline.

## Exchange

**Exchange**: `somba.video` (topic, durable)

## Queues

**Queue**: `video.upload.requests` (edge-local, durable)

## Routing Keys

### Upload Request Events
- **Pattern**: `video.upload.request.{edge_id}.{camera_uuid}`
- **Usage**: Internal upload requests (producer → uploader queue)

### Upload Success Events
- **Pattern**: `video.segment.uploaded.{edge_id}.{camera_uuid}`
- **Usage**: Edge → CP (after successful upload)

## Message Schemas

### Upload Request Message (Queue Message)

**Published to**: `video.upload.requests` queue (direct routing)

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

## S3 Key Layout

**Format**: `<prefix>/<edge_id>/<camera_uuid>/<YYYY>/<MM>/<DD>/main/<camera_uuid>_<YYYYMMDD>T<HHMM>.mp4`

**Example**: `edge/edge-6a3d/cam-front-door/2025/10/12/main/cam-front-door_20251012T1206.mp4`

## Integration Flow

1. **Inference Event** → Upload Producer processes detection
2. **Upload Producer** → Calculates covering minutes → Enqueues to `video.upload.requests`
3. **Upload Worker** → Consumes from queue → Uploads with rclone → Emits success event
4. **Upload Success** → Published to `somba.video` exchange → Forwarded to CP

## Environment Variables

- `SOMBA_UPLOAD_ENABLED`: Enable/disable upload system
- `SOMBA_UPLOAD_CONCURRENCY`: Maximum concurrent uploads (default: 1)
- `SOMBA_UPLOAD_BWLIMIT`: Bandwidth limit (e.g., `4M`)
- `SOMBA_UPLOAD_DEST`: rclone destination (e.g., `s3:somba-raw`)
- `SOMBA_UPLOAD_PREFIX`: Upload prefix (e.g., `edge/${SOMBA_EDGE_ID}`)
- `SOMBA_UPLOAD_VERIFY`: Verification method (`etag` or `sha256`)
- `SOMBA_UPLOAD_RETRY_MAX`: Maximum retry attempts
- `SOMBA_UPLOAD_RETRY_BACKOFF_S`: Retry backoff in seconds

## Error Handling

- **Upload failures**: Exponential backoff retry
- **Missing segments**: Logged and skipped
- **Network issues**: Automatic reconnection
- **rclone failures**: Detailed error logging and retry

## Monitoring

Metrics are available for:
- Upload queue depth
- Upload success/failure rates
- Active upload count
- Bandwidth usage
- Retry attempts

## Security

- **No credentials** in event payloads
- **RTSP credentials** remain local to go2rtc configuration
- **rclone credentials** stored in mounted files or environment
- **Upload verification** via checksum/size comparison
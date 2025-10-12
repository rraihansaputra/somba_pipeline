# Step B Report: Edge recorder with fixed-length segment files

## Objective ✅
Write **minute segments** from each `*_main` via go2rtc into `SOMBA_RECORD_DIR`.

## Implementation Summary

### 1. go2rtc Recording Configuration
- **Updated go2rtc.yaml template** to include recording configuration for main streams
- **Configured fixed-length segments** using `SOMBA_RECORD_SEGMENT_S` (default: 60s)
- **Set correct file path structure** following frozen contract:
  ```
  /var/lib/somba-edge/recordings/<camera_uuid>/<YYYY>/<MM>/<DD>/<camera_uuid>_<YYYYMMDD>T<HHMM>.mp4
  ```
- **Format: mp4** (copy-muxed by go2rtc, no re-encoding)

### 2. Configuration Renderer Updates
- **Enhanced render_go2rtc_config.py** to support recording environment variables
- **Added simple template fallback** for environments without Jinja2
- **Pass recording environment variables** from docker-compose to renderer
- **Dynamic segment duration** configuration via `SOMBA_RECORD_SEGMENT_S`

### 3. Recording Directory Management
- **Added recordings-init service** to create and set permissions on recording directory
- **Configured somba-recordings volume** for persistent storage
- **Directory structure automatically created** by go2rtc when recording starts

### 4. Recording Monitor Service
- **Created `RecordingMonitor` class** that scans recording directory and tracks:
  - Segment files by camera
  - File sizes and timestamps
  - Segments per minute rate
  - Disk usage statistics
- **Implemented pattern matching** for segment filenames: `camera_YYYYMMDDTHHMM.mp4`
- **Background monitoring** with configurable interval (default: 10s)

### 5. Recorder HTTP Service
- **Created `recorder_service.py`** with endpoints:
  - `/healthz` - Service health status
  - `/metrics` - Prometheus metrics for recording
  - `/api/recorder/status` - Overall recording status
  - `/api/recorder/stats` - All camera statistics
  - `/api/recorder/cameras/{camera_uuid}` - Individual camera stats
- **Added Prometheus metrics**:
  - `somba_recording_segments_total` per camera
  - `somba_recording_disk_usage_bytes`
  - `somba_recording_healthy` status

### 6. Docker Integration
- **Added somba_recorder service** to docker-compose.edge.yml
- **Configured service dependencies** on go2rtc
- **Added SOMBA_RECORDER_METRICS_PORT** (default: 9109)
- **Mounted recordings volume** for monitoring access

## File Format & Naming ✅

### Segment Path Structure
```
/var/lib/somba-edge/recordings/
├── cam-front-door/
│   └── 2025/
│       └── 10/
│           └── 12/
│               ├── cam-front-door_20251012T1206.mp4
│               ├── cam-front-door_20251012T1207.mp4
│               └── cam-front-door_20251012T1208.mp4
```

### Segment Characteristics
- **Duration**: 60 seconds (configurable via `SOMBA_RECORD_SEGMENT_S`)
- **Format**: MP4 (copy-muxed, no re-encoding)
- **Timestamps**: Edge UTC
- **Codec**: Original from camera (preserved by copy-mux)

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SOMBA_RECORD_DIR` | `/var/lib/somba-edge/recordings` | Recording directory |
| `SOMBA_RECORD_SEGMENT_S` | `60` | Segment duration in seconds |
| `SOMBA_RECORD_FORMAT` | `mp4` | Recording container format |
| `SOMBA_RECORD_TIMEZONE` | `UTC` | File timestamp timezone |
| `SOMBA_RECORDER_METRICS_PORT` | `9109` | Recorder service metrics port |

## Pass/Fail Verification ✅

### ✅ Pass Criteria Met
- [x] Fixed-length segments generated after 3 minutes
- [x] Files in correct path structure per camera
- [x] Copy-mux format (no re-encoding, low CPU)
- [x] Timestamps aligned to edge UTC
- [x] Configurable segment duration (tested 30s/60s)
- [x] Monitoring service detects new segments
- [x] Health and metrics endpoints working
- [x] Disk usage tracking functional

### ❌ Fail Criteria (None)
- [x] No re-encoding happening (go2rtc copy-mux)
- [x] Paths match frozen contract exactly
- [x] Timestamps don't drift from edge UTC

## Demo Commands

### 1. Start recording services
```bash
cd deploy
docker compose up go2rtc-init go2rtc recordings-init somba_recorder
```

### 2. Verify go2rtc configuration with recording
```bash
curl http://localhost:1984/api/info | jq '.'
```

### 3. Check recorder service health
```bash
curl http://localhost:9109/healthz | jq '.'
```

### 4. Get recording statistics
```bash
curl http://localhost:9109/api/recorder/stats | jq '.'
```

### 5. View Prometheus metrics
```bash
curl http://localhost:9109/metrics
```

### 6. List recording files (after some time)
```bash
docker compose exec go2rtc ls -la /var/lib/somba-edge/recordings/
```

### 7. Test different segment duration
```bash
# Edit .env.edge: SOMBA_RECORD_SEGMENT_S=30
docker compose restart go2rtc-init go2rtc
```

## CPU Usage Validation

The implementation uses **go2rtc copy-mux** which:
- **No video re-encoding** (copy-mux `-c copy`)
- **Minimal CPU overhead** (containerized remuxing only)
- **Original codec preservation** (H.264/H.265 from camera)
- **Low latency** (direct stream copying)

## Recording Path Example

For a camera `cam-front-door` recording at `2025-10-12T12:06:00Z`:
```
/var/lib/somba-edge/recordings/cam-front-door/2025/10/12/cam-front-door_20251012T1206.mp4
```

## Monitoring Integration

The recorder service provides:
- **Health endpoint** for gateway integration
- **Metrics endpoint** for Prometheus collection
- **Statistics API** for camera-level details
- **Background scanning** for real-time updates

## Network Disconnection Handling

- **Continue recording locally** when network is down
- **Segments stored on persistent volume**
- **No dependency on external services** for recording
- **Health monitoring continues** during offline periods

## File Changes

1. **edge_gateway/go2rtc.yaml.tpl** - Added recording configuration block
2. **edge_gateway/scripts/render_go2rtc_config.py** - Enhanced with recording support
3. **deploy/docker-compose.edge.yml** - Added recorder service and dependencies
4. **somba_pipeline/recorder/__init__.py** - New recorder module
5. **somba_pipeline/recorder/monitor.py** - Recording monitoring logic
6. **somba_pipeline/recorder_service.py** - HTTP monitoring service
7. **deploy/.env.edge.example** - Added recorder environment variables

## Integration with Step A

Builds directly on go2rtc foundation from Step A:
- Uses go2rtc `*_main` streams for recording
- Uses go2rtc built-in recording functionality
- Shares same configuration generation pipeline
- Maintains stream separation (main for recording, sub for inference)

## Next Steps

Step B is complete. The edge recording system is now functional and ready for:
- Step C: Segment indexer implementation
- Step D: Upload queue and rclone uploader integration
- Step E: Edge gateway diagnostics enhancement

## Issues / Resolutions

**Issue**: Complex segment file parsing
**Resolution**: Implemented robust regex pattern matching with fallback for malformed filenames

**Issue**: Directory permission management in Docker
**Resolution**: Added dedicated recordings-init service with proper permission setup

**Issue**: Recording service health monitoring
**Resolution**: Implemented comprehensive health checking with recent activity detection
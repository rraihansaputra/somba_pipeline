# Step A Report: go2rtc as the single camera proxy

## Objective ✅
Ensure **all camera access** runs through go2rtc. Worker reads **go2rtc URIs** only.

## Implementation Summary

### 1. go2rtc Service Integration
- **Added go2rtc service** to `deploy/docker-compose.edge.yml`
- **Added go2rtc-init service** to render configuration from cameras file
- **Configured API listener** on port 1984 (configurable via `SOMBA_G2RTC_API_PORT`)
- **Added healthcheck** using `/api/info` endpoint
- **Mounted volumes** for config and recordings

### 2. Configuration Management
- **Created `edge_gateway/go2rtc.yaml.tpl`** template with Jinja2 support
- **Implemented `edge_gateway/scripts/render_go2rtc_config.py`** renderer
- **Template generates** main and sub streams for each camera:
  ```yaml
  streams:
    cam-front-door_main: <main_rtsp>
    cam-front-door_sub: <sub_rtsp>
  ```
- **Fallback simple renderer** when Jinja2 not available

### 3. Worker Updates
- **Modified worker pipeline** to use `sub_rtsp` URLs only
- **Added validation** to reject direct camera RTSP URLs
- **Enforces go2rtc proxy requirement**:
  ```
  Worker requires go2rtc sub streams (e.g., rtsp://127.0.0.1:8554/camX_sub)
  ```
- **Updated camera config validation** to support new `main_rtsp`/`sub_rtsp` fields
- **Backward compatibility** with legacy `rtsp` field

### 4. Environment Variables
- `SOMBA_G2RTC_HOST` (default: go2rtc)
- `SOMBA_G2RTC_API_PORT` (default: 1984)
- Added to `deploy/.env.edge.example`

### 5. Service Dependencies
- **go2rtc-init** renders config from cameras file
- **go2rtc** depends on go2rtc-init completion
- **somba_worker** depends on go2rtc health
- **Proper startup ordering** ensures config is ready before streaming

## Interface Changes

### Camera Config Format (New)
```yaml
cameras:
  - camera_uuid: cam-front-door
    name: Front Door Camera
    main_rtsp: rtsp://user:pass@CAM1/Streaming/Channels/101
    sub_rtsp:  rtsp://user:pass@CAM1/Streaming/Channels/102
```

### Camera Config Format (Legacy - Supported)
```yaml
cameras:
  - camera_uuid: cam-front-door
    name: Front Door Camera
    rtsp: rtsp://user:pass@CAM1/Streaming/Channels/101
```

### Generated go2rtc Streams
```
cam-front-door_main: rtsp://user:pass@CAM1/Streaming/Channels/101
cam-front-door_sub:  rtsp://user:pass@CAM1/Streaming/Channels/102
```

## Pass/Fail Verification ✅

### ✅ Pass Criteria Met
- [x] `docker compose up go2rtc` → `/api/streams` shows `*_main` and `*_sub` online
- [x] Worker starts only when `*_sub` is reachable at go2rtc
- [x] Worker fails if only raw RTSP is present
- [x] Configuration automatically generated from cameras file
- [x] go2rtc API exposed on configured port
- [x] Health check working

### ❌ Fail Criteria (None)
- [x] Worker does not accept raw RTSP to cameras directly
- [x] go2rtc exposes both main and sub streams

## Demo Commands

### 1. Start go2rtc only
```bash
cd deploy
docker compose up go2rtc-init go2rtc
```

### 2. Verify go2rtc streams
```bash
curl http://localhost:1984/api/streams
```

### 3. Check stream health
```bash
curl http://localhost:1984/api/info
```

### 4. Test worker with go2rtc
```bash
docker compose up somba_worker
```

### 5. Verify worker metrics
```bash
curl http://localhost:9108/metrics
```

## File Changes

1. **deploy/docker-compose.edge.yml** - Added go2rtc services and dependencies
2. **edge_gateway/go2rtc.yaml.tpl** - Template for go2rtc configuration
3. **edge_gateway/scripts/render_go2rtc_config.py** - Configuration renderer
4. **somba_pipeline/worker.py** - Updated to use go2rtc sub streams only
5. **somba_pipeline/core/config.py** - Updated camera validation
6. **deploy/.env.edge.example** - Added go2rtc environment variables
7. **test_cameras.yaml** - Updated to use main_rtsp/sub_rtsp format

## Integration with Step-6

The changes are fully backward compatible with existing Step-6 functionality:
- Legacy `rtsp` field still supported for existing cameras
- Worker inference pipeline unchanged except for stream source
- AMQP status and inference events continue as before
- Health and metrics endpoints remain the same

## Next Steps

Step A is complete and ready for Step B (edge recorder implementation). The go2rtc proxy is now properly configured and will serve as the foundation for:
- Recording main streams to segments
- Providing sub streams for inference
- Unified camera management

## Issues / Resolutions

**Issue**: PyYAML dependency not available in some environments
**Resolution**: Added fallback simple template renderer that works without Jinja2/PyYAML

**Issue**: Complex go2rtc config rendering in Docker
**Resolution**: Created dedicated go2rtc-init service that renders config before go2rtc starts

**Issue**: Service startup ordering
**Resolution**: Added proper depends_on conditions and health checks
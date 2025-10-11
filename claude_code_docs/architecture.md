# System Architecture

## Overview

The Somba Pipeline implements a sophisticated multi-camera video analysis system with zone-based filtering, motion detection, and real-time AI inference. The architecture is designed for high performance, scalability, and maintainability.

## High-Level Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   RTSP Cameras  │    │   RTSP Cameras  │    │   RTSP Cameras  │
│   (cam-001)     │    │   (cam-002)     │    │   (cam-003)     │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 │
                    ┌─────────────▼─────────────┐
                    │  Roboflow Inference      │
                    │  Pipeline                │
                    │  - Multi-source support  │
                    │  - AI Object Detection   │
                    │  - Status monitoring     │
                    └─────────────┬─────────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │  Production Worker       │
                    │  - Motion Detection      │
                    │  - Zone Attribution      │
                    │  - Event Publishing      │
                    │  - Debug Streaming       │
                    └─────────────┬─────────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         │                      │                      │
    ┌────▼─────┐          ┌────▼─────┐          ┌────▼─────┐
    │ RabbitMQ │          │ Prometheus│          │ HTTP     │
    │ Events   │          │ Metrics   │          │ Debug    │
    └──────────┘          └──────────┘          └──────────┘
```

## Core Components

### 1. Production Worker (`worker.py`)

The Production Worker is the main orchestrator that coordinates all system components.

**Key Responsibilities:**
- Manages multiple camera feeds simultaneously
- Coordinates with Roboflow Inference Pipeline
- Implements motion detection and zone filtering
- Handles event publishing to RabbitMQ
- Provides HTTP API for health checks and debug streaming
- Manages configuration hot-reloading

**Architecture Pattern:**
- Uses asyncio for concurrent processing
- Separate threads for blocking operations
- Event-driven architecture with message queues
- Graceful shutdown handling

```python
class ProductionWorker:
    def __init__(self, config: ShardConfig, config_path: Optional[str] = None):
        self.pipeline: Optional[InferencePipeline] = None
        self.zone_attributor: MultiCameraZoneAttributor
        self.motion_detectors: Dict[str, MotionDetector]
        self.debug_mgr: DebugManager
        # Event queues for async processing
        self.detection_queue = asyncio.Queue(maxsize=1000)
        self.status_queue = asyncio.Queue(maxsize=100)
```

### 2. Roboflow Inference Pipeline Integration

The system integrates Roboflow's Inference Pipeline for AI-powered object detection.

**Integration Points:**
- Multi-source video stream processing
- Workflow-based inference with custom models
- Status monitoring and error handling
- Frame-level prediction callbacks

**Configuration:**
```python
pipeline = InferencePipeline.init_with_workflow(
    api_key="M64AKKSKeEZdY6LizsYO",
    workspace_name="xstar",
    workflow_id="detect-count-and-visualize",
    video_reference=video_urls,
    on_prediction=sync_prediction_wrapper,
    status_update_handlers=[self._on_status_update],
    max_fps=self.config.max_fps,
)
```

### 3. Zone Attribution System (`zone_attribution.py`)

Implements intelligent geographic filtering for detections.

**Key Features:**
- Polygon-based zone definitions
- Priority-based assignment for overlapping zones
- Per-zone label filtering (allow/deny lists)
- Configurable confidence thresholds
- Zone membership auditing with IoU calculations

**Processing Flow:**
```python
# For each detection:
1. Calculate center point of bounding box
2. Test center-in-polygon for each zone
3. Calculate IoU between bbox and zone polygons
4. Determine qualifying zones based on test method
5. Assign highest priority zone as primary
6. Apply zone-specific or global filters
7. Generate zone assignment metadata
```

### 4. Motion Detection System (`motion_detection.py`)

ROI-native motion detection that optimizes inference usage.

**Key Innovations:**
- **ROI-Native Processing**: Motion analysis only within include zones
- **Adaptive Thresholding**: Dynamic thresholds based on local statistics
- **Background Subtraction**: MOG2-based background modeling
- **Morphological Operations**: Noise reduction and contour cleanup
- **Cooldown Logic**: Reduces false negatives with temporal filtering

**Detection Flow:**
```python
def detect_motion(self, frame: np.ndarray) -> MotionResult:
    # 1. Downscale frame for performance
    # 2. Convert to grayscale
    # 3. Apply ROI mask
    # 4. Frame differencing with background subtraction
    # 5. Adaptive thresholding
    # 6. Morphological operations
    # 7. Contour detection and filtering
    # 8. Apply cooldown logic
    # 9. Return motion decision with debug info
```

### 5. Debug Streaming System (`debug_vis.py`, `mjpeg_http.py`)

Real-time video streaming with visual overlays for debugging and monitoring.

**Architecture:**
- **HTTP MJPEG Server**: Multi-stream HTTP server using stdlib
- **Frame Hubs**: Thread-safe frame storage with condition variables
- **Overlay Rendering**: Real-time annotation with zones, detections, motion
- **Rate Limiting**: FPS-based throttling to manage resource usage

**Streaming Flow:**
```python
# Debug Manager handles:
1. Stream registration and management
2. Frame rate limiting (configurable FPS)
3. JPEG encoding with quality control
4. HTTP multipart streaming
5. TTL-based stream cleanup
```

### 6. Event Publishing System

Structured event publishing to RabbitMQ with comprehensive metadata.

**Event Types:**
- **Detection Events**: Object detection results with zone attribution
- **Status Events**: Camera health and connectivity status
- **Error Events**: Error conditions with retry recommendations

**Event Structure:**
```python
class DetectionEvent:
    schema_version: int = 2
    event_id: str  # ULID
    tenant_id: str
    site_id: str
    camera_uuid: str
    model: ModelInfo
    frame: FrameInfo
    zones_config: ZonesConfigInfo
    objects: List[DetectedObject]
```

## Data Flow

### 1. Video Processing Pipeline

```
Camera Feed → Inference Pipeline → Motion Detection → Zone Filtering → Event Publishing
```

**Detailed Flow:**
1. RTSP camera feeds connect to Inference Pipeline
2. Pipeline captures frames and calls prediction callback
3. Worker applies motion detection within ROI zones
4. If motion detected, AI inference processes the frame
5. Raw detections processed through zone attribution
6. Filtered detections published as events
7. Debug frames annotated and streamed if enabled

### 2. Motion Detection Flow

```
Frame → ROI Mask → Frame Differencing → Background Subtraction → 
Thresholding → Morphological Operations → Contour Detection → 
Size Filtering → Cooldown Check → Motion Decision
```

### 3. Zone Processing Flow

```
Raw Detection → Center Point Calculation → Zone Testing → 
IoU Calculation → Priority Assignment → Filter Application → 
Zone Attribution → Output Generation
```

## Configuration Management

### Hot Reload Support

The system supports configuration hot-reloading without service interruption:

```python
async def _watch_config_changes(self):
    while self.running:
        current_hash = self._calculate_config_hash()
        if current_hash != self.config_hash:
            await self._reload_configuration()
            self.config_hash = current_hash
        await asyncio.sleep(2)
```

### Configuration Structure

```json
{
  "runner_id": "runner-test-001",
  "shard_id": "shard-0", 
  "max_fps": 15,
  "sources": [...],
  "amqp": {...},
  "cp": {...},
  "telemetry": {...},
  "cameras": {
    "cam-001": {
      "zones": [...],
      "motion_gating": {...},
      "allow_labels": [...],
      "deny_labels": [...],
      "min_score": 0.30,
      "zone_test": "center",
      "iou_threshold": 0.10
    }
  }
}
```

## Performance Optimizations

### 1. Motion Detection Optimizations

- **ROI-Native Processing**: Only analyze motion in relevant areas
- **Frame Downscaling**: Process smaller frames for motion detection
- **Adaptive Thresholds**: Reduce false positives with dynamic thresholds
- **Cooldown Logic**: Minimize unnecessary inference calls

### 2. Zone Processing Optimizations

- **Polygon Masking**: Pre-computed zone masks for fast testing
- **Priority Sorting**: Zones sorted by priority for efficient assignment
- **Early Rejection**: Quick filtering based on score thresholds
- **Memory Efficiency**: Reuse masks and intermediate data structures

### 3. Streaming Optimizations

- **Frame Rate Limiting**: Configurable FPS to manage bandwidth
- **JPEG Quality Control**: Balance quality and performance
- **Connection Management**: Efficient HTTP connection handling
- **Memory Management**: Automatic cleanup of inactive streams

## Error Handling and Resilience

### 1. Graceful Degradation

- Motion detection failures trigger inference fallback
- Zone configuration errors use whole-frame processing
- Camera disconnections trigger automatic reconnection
- Message queue failures implement retry logic

### 2. Health Monitoring

- Regular health checks via HTTP endpoints
- Camera connectivity status tracking
- Pipeline performance monitoring
- Memory and CPU usage tracking

### 3. Shutdown Handling

- Signal handling for graceful shutdown
- Resource cleanup on termination
- In-flight operation completion
- Connection draining and closure

## Scalability Considerations

### 1. Horizontal Scaling

- Shard-based camera distribution
- Independent worker processes
- Shared message queue for coordination
- Centralized metrics collection

### 2. Resource Management

- Configurable FPS limits per camera
- Memory usage monitoring and limits
- Concurrent connection limits
- Automatic cleanup of resources

### 3. Performance Monitoring

- Prometheus metrics for all components
- Frame processing latency tracking
- Motion detection effectiveness metrics
- Zone filtering statistics

This architecture provides a robust, scalable foundation for real-time video analysis with intelligent filtering and monitoring capabilities.
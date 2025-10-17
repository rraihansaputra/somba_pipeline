# Zone Configuration System Documentation

> **Implementation Status:** This document reflects the actual implementation in `somba_pipeline/schemas.py` (ZoneConfig, MotionGatingConfig, CameraConfig Pydantic models) and usage in `somba_pipeline/schemas.py` (DetectionEvent schema).

## Overview

The zone configuration system enables precise spatial filtering and object detection control within camera frames. It supports multiple types of zones (include, exclude, masked), motion-based gating, and per-zone configuration management.

## Data Models

### ZoneConfig

```python
class ZoneConfig(BaseModel):
    zone_id: int                    # Unique identifier within camera
    type: ZoneType                  # "include" | "exclude" | "mask"
    polygon: List[Tuple[float, float]]  # Normalized coordinates [[x, y], ...]
    name: Optional[str]             # Human-readable name
    priority: int = 1              # Lower number = higher priority (1=highest)
    motion_threshold: Optional[float] = 0.1  # Motion sensitivity 0.0-1.0
    min_object_area: Optional[int] = None    # Minimum object area in pixels
    max_object_area: Optional[int] = None    # Maximum object area in pixels
    enabled: bool = True           # Whether zone is active
```

### MotionGatingConfig

```python
class MotionGatingConfig(BaseModel):
    enabled: bool = False                          # Global motion gating enable
    threshold: float = 0.1                         # Motion sensitivity 0.0-1.0
    lookback_seconds: int = 3                      # Seconds to look back for motion
    min_area_pixels: int = 100                     # Minimum motion area in pixels
    exclude_zones: List[int] = []                  # Zone IDs to exclude from motion gating
```

### CameraConfig (Zone-related fields)

```python
class CameraConfig(BaseModel):
    camera_uuid: str
    rtsp_url: Optional[str] = None
    tenant_id: Optional[str] = None
    site_id: Optional[str] = None
    zones: List[ZoneConfig] = []                   # Zone configurations
    motion_gating: MotionGatingConfig = MotionGatingConfig()
    allow_labels: List[str] = []                  # Allowed object labels (whitelist)
    deny_labels: List[str] = []                   # Blocked object labels (blacklist)
    min_score: float = 0.1                        # Minimum detection confidence
    zone_test: str = "center"                     # "center" | "iou" | "any"
    iou_threshold: float = 0.1                    # IoU threshold for zone testing
    # ... other camera configuration fields
```

## Zone Types

### Include Zones
- **Purpose**: Define areas where object detections are considered valid
- **Behavior**: Objects must intersect at least one include zone to be processed
- **Use Cases**: Entry points, specific monitoring areas, restricted zones

### Exclude Zones
- **Purpose**: Define areas where object detections should be ignored
- **Behavior**: Objects intersecting exclude zones are filtered out
- **Use Cases**: Public areas, background regions, areas with false positives

### Mask Zones
- **Purpose**: Define areas that are completely masked from processing
- **Behavior**: Similar to exclude zones but used for permanent obstructions
- **Use Cases**: Walls, permanent fixtures, privacy areas

## Zone Testing Methods

### Center Test (Default)
- **Configuration**: `zone_test: "center"`
- **Logic**: Object center point must be within zone polygon
- **Performance**: Fastest computation, suitable for most use cases

### IoU Test (Intersection over Union)
- **Configuration**: `zone_test: "iou"` with `iou_threshold`
- **Logic**: Object bounding box must have minimum overlap with zone
- **Use Cases**: Large objects, precise boundary control
- **Threshold**: Default 0.1 (10% overlap minimum)

### Any Test
- **Configuration**: `zone_test: "any"`
- **Logic**: Any part of object bounding box intersecting zone counts
- **Use Cases**: Edge detection, partial object tracking

## Motion Gating System

### Purpose
Reduce false positives and computational load by only processing frames that contain sufficient motion in relevant areas.

### Configuration
```yaml
motion_gating:
  enabled: true
  threshold: 0.1              # 10% of frame pixels must change
  lookback_seconds: 3         # Compare against frames 3 seconds ago
  min_area_pixels: 100        # Minimum motion area to trigger
  exclude_zones: [1, 2]       # Zones exempt from motion gating
```

### Behavior
1. **Motion Detection**: Frame differencing with configurable threshold
2. **Temporal Window**: Compares current frame against historical frames
3. **Zone Filtering**: Can exclude specific zones from motion gating
4. **Performance**: Reduces inference calls on static scenes

## Event Integration

### Detection Event Zone Fields
```json
{
  "objects": [
    {
      "label": "person",
      "score": 0.83,
      "bbox_xywh": [100, 200, 50, 140],
      "primary_zone_id": 1,
      "zones_hit": [1, 3],
      "zone_membership": {
        "1": { "center_in": true, "iou": 0.85 },
        "3": { "center_in": false, "iou": 0.15 }
      },
      "filtered": false
    }
  ]
}
```

### Zone Attribution Logic
- **primary_zone_id**: Highest priority zone object belongs to (0 = full frame)
- **zones_hit**: All zones object intersects, sorted by priority (descending)
- **zone_membership**: Detailed intersection data per zone
  - `center_in`: Object center point within zone
  - `iou`: Intersection over Union ratio (0.0-1.0)

### Filtering Logic
1. **Label Filtering**: Applied first (allow_labels/deny_labels)
2. **Score Filtering**: Applied second (min_score)
3. **Zone Filtering**: Applied third based on zone configuration
4. **Result**: `filtered: true/false` with `filter_reason` if filtered

## Configuration Examples

### Basic Entry Point Monitoring
```yaml
camera_uuid: "cam-front-door"
zones:
  - zone_id: 1
    type: "include"
    name: "Entry Area"
    polygon: [[0.1, 0.1], [0.9, 0.1], [0.9, 0.7], [0.1, 0.7]]
    priority: 1
    enabled: true
zone_test: "center"
min_score: 0.5
allow_labels: ["person", "package"]
```

### Advanced Perimeter Security
```yaml
camera_uuid: "cam-perimeter"
zones:
  # Primary detection zone
  - zone_id: 1
    type: "include"
    name: "Perimeter"
    polygon: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    priority: 1
    min_object_area: 500
    max_object_area: 50000

  # Exclude public walkway
  - zone_id: 2
    type: "exclude"
    name: "Public Walkway"
    polygon: [[0.3, 0.8], [0.7, 0.8], [0.7, 1.0], [0.3, 1.0]]
    priority: 2

  # Mask permanent obstruction
  - zone_id: 3
    type: "mask"
    name: "Wall"
    polygon: [[0.0, 0.0], [0.1, 0.0], [0.1, 1.0], [0.0, 1.0]]
    priority: 3

motion_gating:
  enabled: true
  threshold: 0.05
  lookback_seconds: 5
  exclude_zones: [1]  # Don't gate primary detection zone

zone_test: "iou"
iou_threshold: 0.1
min_score: 0.3
deny_labels: ["cat", "dog", "bird"]
```

## Performance Considerations

### Zone Complexity
- **Polygon Complexity**: More vertices = more computation
- **Recommended**: Keep polygons simple (3-10 vertices typical)
- **Performance**: Center test is fastest, IoU test is more intensive

### Motion Gating Impact
- **CPU Reduction**: 60-90% reduction in inference calls on static scenes
- **Latency**: Small latency increase for motion analysis
- **Memory**: Requires frame buffer for lookback period

### Filtering Order
1. Disable unused zones (`enabled: false`)
2. Use appropriate zone types (include vs exclude)
3. Optimize zone testing method based on use case
4. Adjust motion gating threshold for scene characteristics

## Best Practices

### Zone Design
- **Normalization**: Use normalized coordinates (0.0-1.0) for resolution independence
- **Overlap**: Minimize zone overlap to avoid ambiguous assignments
- **Priority**: Use logical priority system (1=highest importance)
- **Naming**: Use descriptive names for debugging and monitoring

### Performance Tuning
- **Motion Gating**: Enable for static scenes with intermittent activity
- **Zone Testing**: Use "center" for simple cases, "iou" for precision
- **Thresholds**: Adjust based on environment conditions
- **Area Limits**: Use min/max object areas to filter noise

### Monitoring and Debugging
- **Zone Statistics**: Monitor `zones_stats` in status events
- **Filtering**: Track `filtered: true` events and `filter_reason`
- **Motion**: Monitor motion gating effectiveness
- **Performance**: Track frames processed vs skipped

## Integration Points

### Control Plane API
- **Camera Configuration**: `GET /api/v1/cameras/{camera_uuid}/`
- **Zone CRUD**: `/api/v1/tenants/{tenant_id}/sites/{site_id}/zones/`
- **Version Control**: `zone_version` in config for change tracking

### Event Processing
- **Detection Events**: Full zone attribution in each detection
- **Status Events**: Zone-level statistics in stream status
- **Metrics**: Zone-specific object counts and filtering rates

### Configuration Management
- **Atomic Updates**: Zone configuration changes applied atomically
- **Version Tracking**: Zone versions for change detection
- **Validation**: Polygon validation and intersection checking

## Error Handling

### Validation Errors
- **Invalid Polygons**: Non-simple polygons, insufficient vertices
- **Overlapping Zones**: Warnings for conflicting zone configurations
- **Invalid Coordinates**: Out-of-bounds coordinates, malformed data

### Runtime Errors
- **Zone Processing Failures**: Fallback to full-frame processing
- **Motion Gating Errors**: Disable motion gating on failures
- **Memory Limits**: Frame buffer management for lookback periods

## Version History

- **v1**: Basic zone support with include/exclude types
- **v2**: Full zone configuration system with motion gating, priority system, and comprehensive event attribution
- **Current**: Implementation in `somba_pipeline/schemas.py` with v2 schemas
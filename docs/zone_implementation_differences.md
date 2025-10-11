# Zone Implementation Differences: Include vs Exclude

## Overview

The Somba Pipeline implements a sophisticated zone system using two types of zones: **include zones** and **exclude zones**. This document explains the implementation differences, use cases, and behavior of each zone type.

## Zone Types

### 1. Include Zones

**Purpose**: Define areas where motion detection and object tracking should be performed.

**Behavior**:
- Motion detection is ONLY performed within include zones
- Objects detected outside include zones are ignored
- If no include zones are defined, the entire frame is treated as an include zone

**Implementation**:
```python
# From motion_detection.py - ZoneMaskBuilder.build_include_mask()
def build_include_mask(self, zones: List[ZoneConfig]) -> np.ndarray:
    # Start with all zeros
    include_mask = np.zeros((self.frame_height, self.frame_width), dtype=np.uint8)
    exclude_mask = np.zeros((self.frame_height, self.frame_width), dtype=np.uint8)

    # Process include zones
    for zone in zones:
        if zone.kind == "include":
            polygon_array = np.array(zone.polygon, dtype=np.int32)
            cv2.fillPoly(include_mask, [polygon_array], 255)

    # Process exclude zones
    for zone in zones:
        if zone.kind == "exclude":
            polygon_array = np.array(zone.polygon, dtype=np.int32)
            cv2.fillPoly(exclude_mask, [polygon_array], 255)

    # If no include zones defined, include whole frame
    if not any(zone.kind == "include" for zone in zones):
        include_mask.fill(255)

    # Subtract exclude zones from include zones
    final_mask = cv2.subtract(include_mask, exclude_mask)

    return final_mask
```

**Use Cases**:
- Monitor specific areas like driveways, doorways, or parking spots
- Focus computational resources on areas of interest
- Reduce false positives from irrelevant areas
- Create multiple monitoring areas with different sensitivity settings

### 2. Exclude Zones

**Purpose**: Define areas where motion detection and object tracking should NOT be performed, even if they overlap with include zones.

**Behavior**:
- Acts as a "hole" or "cutout" in include zones
- Has higher priority than include zones in overlapping areas
- Useful for ignoring public areas, neighbor property, or areas with frequent false positives

**Implementation**:
```python
# The exclude mask is subtracted from the include mask
final_mask = cv2.subtract(include_mask, exclude_mask)
```

**Use Cases**:
- Ignore public sidewalks or streets
- Exclude neighbor's property
- Filter out areas with moving vegetation (trees, flags)
- Ignore areas with reflective surfaces that cause false positives

## Zone Processing Pipeline

### 1. Mask Creation Process

```
1. Start with blank canvas (all zeros)
2. Draw all include zones (fill with white)
3. Draw all exclude zones (fill with white on separate mask)
4. Subtract exclude mask from include mask
5. Result: Final ROI mask for motion detection
```

### 2. Motion Detection Flow

```python
# In ROI-native mode (recommended):
gray_masked = cv2.bitwise_and(gray, gray, mask=roi_mask)
# Motion detection only performed on masked pixels
```

### 3. Zone Assignment for Detections

```python
# From zone_attribution.py - ZoneAttributor._assign_single_detection()
def _assign_single_detection(self, detection: DetectionInput) -> ZoneAssignment:
    # Calculate center point of detection
    center_x = x + w / 2
    center_y = y + h / 2
    center_point = (center_x, center_y)

    # Test center-in-polygon for each zone
    for zone in self.zones_by_priority:
        center_in = point_in_polygon(center_point, zone.polygon)
        
        # Calculate IoU if using center+iou test
        if center_in or self.camera_config.zone_test == "center+iou":
            iou = calculate_bbox_polygon_iou(detection.bbox_xywh, zone.polygon, ...)
        
        # Determine if detection qualifies for zone
        qualifies = center_in
        if self.camera_config.zone_test == "center+iou":
            qualifies = center_in and iou >= self.camera_config.iou_threshold
```

## Zone Priority and Overlap Handling

### Priority System
- Zones are processed in priority order (highest first)
- Higher priority zones "win" in overlapping areas
- Include and exclude zones can have different priorities

### Overlap Resolution
```
Example with overlapping zones:
- Zone 1 (include, priority 100): Driveway
- Zone 2 (exclude, priority 200): Public sidewalk overlapping driveway

Result: Sidewalk area is excluded from monitoring, even though it's in the driveway zone
```

## Zone Filtering Rules

### Filter Precedence
1. **Zone-specific filters** (if defined for the assigned zone)
2. **Global camera filters** (fallback if no zone-specific filters)

### Filter Types
- **Allow lists**: Only objects with these labels are processed
- **Deny lists**: Objects with these labels are ignored
- **Minimum score**: Objects below confidence threshold are filtered out

```python
# From zone_attribution.py - ZoneAttributor._apply_label_filters()
def _apply_label_filters(self, detection: DetectionInput, primary_zone: Optional[ZoneConfig]):
    # Use zone-specific filters if available
    if primary_zone and (primary_zone.allow_labels is not None or ...):
        allow_labels = primary_zone.allow_labels
        deny_labels = primary_zone.deny_labels or []
        min_score = primary_zone.min_score or 0.0
        filter_source = f"zone_{primary_zone.zone_id}"
    else:
        # Fall back to global camera filters
        allow_labels = self.camera_config.allow_labels
        deny_labels = self.camera_config.deny_labels or []
        min_score = self.camera_config.min_score
        filter_source = "global"
```

## Configuration Examples

### Example 1: Basic Driveway Monitoring
```json
{
  "camera_uuid": "cam-001",
  "zones": [
    {
      "zone_id": 1,
      "name": "driveway",
      "kind": "include",
      "priority": 100,
      "polygon": [[100, 100], [700, 100], [700, 500], [200, 500]],
      "allow_labels": ["person", "car", "truck"],
      "min_score": 0.25
    }
  ]
}
```

### Example 2: Include Zone with Exclude Area
```json
{
  "camera_uuid": "cam-002",
  "zones": [
    {
      "zone_id": 1,
      "name": "property_boundary",
      "kind": "include",
      "priority": 100,
      "polygon": [[0, 0], [1920, 0], [1920, 1080], [0, 1080]],
      "allow_labels": ["person", "car"]
    },
    {
      "zone_id": 2,
      "name": "public_sidewalk",
      "kind": "exclude",
      "priority": 200,
      "polygon": [[0, 800], [1920, 800], [1920, 1080], [0, 1080]],
      "deny_labels": ["person", "car"]
    }
  ]
}
```

### Example 3: Multiple Include Zones with Different Rules
```json
{
  "camera_uuid": "cam-003",
  "zones": [
    {
      "zone_id": 1,
      "name": "front_entrance",
      "kind": "include",
      "priority": 100,
      "polygon": [[400, 200], [600, 200], [600, 400], [400, 400]],
      "allow_labels": ["person"],
      "min_score": 0.5
    },
    {
      "zone_id": 2,
      "name": "parking_area",
      "kind": "include",
      "priority": 150,
      "polygon": [[100, 500], [800, 500], [800, 800], [100, 800]],
      "allow_labels": ["car", "truck"],
      "min_score": 0.3
    }
  ]
}
```

## Performance Considerations

### Motion Detection Optimization
- **ROI-native processing**: Motion detection only performed in include zones
- **Computational efficiency**: Smaller areas = faster processing
- **Memory usage**: Masks are pre-computed and reused

### Zone Assignment Optimization
- **Priority sorting**: Zones sorted once at initialization
- **Early rejection**: Quick filtering based on score thresholds
- **Efficient polygon testing**: Ray-casting algorithm for point-in-polygon

## Best Practices

### Zone Design
1. **Keep zones simple**: Avoid complex polygons with many vertices
2. **Minimize overlaps**: Reduce ambiguous areas where zones overlap
3. **Use appropriate priorities**: Higher priority for more important zones
4. **Test zone boundaries**: Verify that polygons correctly cover intended areas

### Filter Configuration
1. **Start with global filters**: Set basic camera-wide rules
2. **Add zone-specific overrides**: Customize per-zone behavior
3. **Use appropriate confidence thresholds**: Balance false positives vs false negatives
4. **Monitor filter effectiveness**: Track which zones are dropping detections

### Performance Tuning
1. **Monitor motion detection rates**: Adjust sensitivity based on environment
2. **Use ROI-native mode**: More efficient than post-hoc masking
3. **Consider frame resolution**: Higher resolution may require zone coordinate adjustment
4. **Test with real scenarios**: Validate zone configuration with actual camera footage

## Troubleshooting

### Common Issues

**Motion not detected in include zones:**
- Verify polygon coordinates match frame resolution
- Check that zone kind is set to "include"
- Ensure motion detection is enabled for the camera

**Objects detected in exclude zones:**
- Verify exclude zone priority is higher than include zones
- Check that exclude zone polygon correctly covers the area
- Ensure zone processing order is correct

**Poor zone assignment accuracy:**
- Consider using "center+iou" test for better accuracy
- Adjust IoU threshold based on object sizes
- Verify polygon vertices are in correct order

### Debug Commands

```bash
# Check zone mask areas
grep "Include mask area" logs/worker.log

# Monitor zone assignment statistics
curl http://localhost:8080/cameras/cam-001 | jq '.statistics'

# View zone configuration hash
curl http://localhost:8080/config | jq '.metadata.config_hash'
```

This comprehensive zone system provides flexible and efficient area-based monitoring for the Somba Pipeline, enabling precise control over motion detection and object tracking while optimizing computational resources.
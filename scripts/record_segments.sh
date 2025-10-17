#!/bin/bash
# Simple minute segment recording script
# Records from go2rtc stream using ffmpeg with fixed 60-second segments

set -euo pipefail

# Configuration
CAMERA_UUID="${1:-cam-demo-1}"
RECORD_DIR="${2:-/var/lib/somba-edge/recordings}"
SEGMENT_DURATION="${3:-60}"
GO2RTC_URL="http://localhost:1984/api/stream.mp4?src=${CAMERA_UUID}_main"
LOG_LEVEL="${4:-info}"

# Ensure record directory exists
mkdir -p "${RECORD_DIR}"

# Function to log with timestamp
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

# Function to record a single segment
record_segment() {
    local segment_start="$1"
    local year month day timestamp

    # Extract UTC components
    year=$(date -u -d "$segment_start" +%Y)
    month=$(date -u -d "$segment_start" +%m)
    day=$(date -u -d "$segment_start" +%d)
    timestamp=$(date -u -d "$segment_start" +%Y%m%dT%H%M)

    # Create output path
    local output_dir="${RECORD_DIR}/${CAMERA_UUID}/${year}/${month}/${day}"
    local output_file="${output_dir}/${CAMERA_UUID}_${timestamp}.mp4"

    mkdir -p "$output_dir"

    log "Recording segment: ${CAMERA_UUID}_${timestamp}.mp4 (${SEGMENT_DURATION}s)"

    # Record using ffmpeg with stream copy (no re-encoding)
    ffmpeg \
        -y \
        -i "$GO2RTC_URL" \
        -t "$SEGMENT_DURATION" \
        -c copy \
        -f mp4 \
        -movflags +faststart \
        "$output_file" \
        2>/dev/null

    if [ $? -eq 0 ]; then
        local size=$(stat -f%z "$output_file" 2>/dev/null || echo "0")
        log "Segment completed: ${CAMERA_UUID}_${timestamp}.mp4 ($(echo "scale=1; $size/1024/1024" | bc) MB)"
        return 0
    else
        log "ERROR: Failed to record segment ${CAMERA_UUID}_${timestamp}.mp4"
        return 1
    fi
}

# Main recording loop
log "Starting minute segment recording for camera: $CAMERA_UUID"
log "Source: $GO2RTC_URL"
log "Output directory: $RECORD_DIR"
log "Segment duration: ${SEGMENT_DURATION}s"

# Trap to handle graceful shutdown
trap 'log "Recording stopped"; exit 0' TERM INT

while true; do
    # Wait for next minute boundary
    current_minute=$(date -u +%Y-%m-%dT%H:%M:00Z)
    next_minute=$(date -u -d "$current_minute + 1 minute" +%s)
    current_time=$(date -u +%s)
    wait_time=$((next_minute - current_time))

    if [ $wait_time -gt 0 ]; then
        sleep $wait_time
    fi

    # Record the segment
    segment_start=$(date -u +%Y-%m-%dT%H:%M:00Z)
    record_segment "$segment_start"
done
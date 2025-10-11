# Somba Pipeline - Complete Documentation

## Overview

The Somba Pipeline is a sophisticated computer vision system designed for real-time video analysis with AI-powered object detection, zone-based filtering, motion detection, and streaming capabilities. Built on Python using modern async patterns, it integrates multiple technologies to provide a complete solution for monitoring and analyzing video streams.

## Quick Start

### Running the System

1. **Start the production worker:**
   ```bash
   uv run production-worker config/test_shard.json
   ```

2. **Trigger debug streaming for a camera:**
   ```bash
   curl -X POST "http://localhost:8080/debug/cam-003/start"
   ```

3. **View debug stream:**
   ```bash
   ffplay -fflags nobuffer -flags low_delay -i http://127.0.0.1:8089/cam-003.mjpg
   ```

### Key Components

- **Production Worker**: Main orchestrator handling camera feeds, inference, and event publishing
- **Zone Attribution**: Intelligent filtering based on geographic zones and rules
- **Motion Detection**: ROI-native motion detection to optimize inference usage
- **Debug Streaming**: Real-time MJPEG streaming with overlays for debugging
- **Event Publishing**: RabbitMQ integration for detection and status events
- **Metrics**: Prometheus metrics for monitoring system health

## Architecture

### Core Flow

1. **Video Ingestion**: Multiple RTSP camera feeds processed simultaneously
2. **Motion Detection**: ROI-native motion analysis reduces unnecessary inference
3. **AI Inference**: Roboflow Inference Pipeline processes frames with motion
4. **Zone Filtering**: Detections filtered based on geographic zones and rules
5. **Event Publishing**: Results published to RabbitMQ with detailed metadata
6. **Debug Streaming**: Optional real-time streams with visual overlays

### Technology Stack

- **Async Python**: Built on asyncio for high-performance concurrent processing
- **Roboflow Inference**: AI/ML object detection using pre-trained models
- **OpenCV**: Computer vision operations and motion detection
- **RabbitMQ**: Message broker for event distribution
- **Prometheus**: Metrics collection and monitoring
- **MJPEG Streaming**: Real-time debug video streams

## Documentation Structure

- [System Architecture](./architecture.md) - Detailed architectural overview
- [Configuration Guide](./configuration.md) - Complete configuration reference
- [API Reference](./api_reference.md) - HTTP API and debug endpoints
- [Deployment Guide](./deployment.md) - Production deployment instructions
- [Monitoring & Debugging](./monitoring.md) - Monitoring and debugging guide
- [Development Guide](./development.md) - Development setup and practices

## Key Features

### Zone-Based Filtering

- Define include/exclude zones with polygon boundaries
- Per-zone label filtering (allow/deny lists)
- Configurable confidence thresholds per zone
- Priority-based zone assignment for overlapping areas

### Motion Detection

- ROI-native motion detection within include zones only
- Adaptive thresholding based on local statistics
- Configurable cooldown periods to reduce false negatives
- Performance optimizations through frame downscaling

### Debug Streaming

- Real-time MJPEG streams with visual overlays
- Zone boundaries, detections, and motion visualization
- Per-camera stream management with TTL-based cleanup
- Multiple client support via HTTP streaming

### Event System

- Detection events with full zone attribution metadata
- Status events for camera health monitoring
- Error events with retry recommendations
- Structured logging with correlation IDs

### Hot Reload

- Configuration changes detected automatically
- Zone updates applied without service interruption
- Motion detector reconfiguration on-the-fly
- Zero-downtime configuration updates

## Getting Help

For issues, questions, or contributions, please refer to the development guide or contact the development team.
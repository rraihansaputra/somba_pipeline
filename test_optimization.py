"""
Test script for motion detection optimization implementation.
"""

import asyncio
import json
import logging
import time
import numpy as np
import cv2
from datetime import datetime, timedelta
from pathlib import Path

# Import the optimized components
from somba_pipeline.zero_copy_motion_detector import ZeroCopyMotionDetector, MotionData
from somba_pipeline.inference_timeout_manager import InferenceTimeoutManager, InferenceDecision
from somba_pipeline.performance_monitor import PerformanceMonitor
from somba_pipeline.schemas import MotionGatingConfig, ZoneConfig, CameraConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_test_config():
    """Create test configuration for motion detection."""
    # Create motion gating config
    motion_config = MotionGatingConfig(
        enabled=True,
        downscale=0.5,
        dilation_px=6,
        min_area_px=150,
        cooldown_frames=2,
        noise_floor=12,
        max_inference_interval_seconds=10.0
    )
    
    # Create test zones
    zones = [
        ZoneConfig(
            zone_id=1,
            name="test_zone",
            kind="include",
            priority=100,
            polygon=[[100, 100], [300, 100], [300, 300], [100, 300]],
            allow_labels=["person", "car"],
            min_score=0.25
        )
    ]
    
    return motion_config, zones


def create_test_frame(width=640, height=480, with_motion=True):
    """Create a test frame with or without motion."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Fill with background
    frame.fill(50)
    
    if with_motion:
        # Add some moving objects
        # Person-like rectangle
        cv2.rectangle(frame, (150, 150), (200, 250), (255, 255, 255), -1)
        
        # Car-like rectangle
        cv2.rectangle(frame, (250, 300), (350, 320), (200, 200, 200), -1)
    
    return frame


def test_zero_copy_motion_detector():
    """Test the zero-copy motion detector."""
    logger.info("Testing ZeroCopyMotionDetector...")
    
    # Create test configuration
    motion_config, zones = create_test_config()
    
    # Initialize motion detector
    detector = ZeroCopyMotionDetector(
        camera_uuid="test-camera",
        motion_config=motion_config,
        zones=zones,
        frame_width=640,
        frame_height=480
    )
    
    # Test with motion frame
    motion_frame = create_test_frame(with_motion=True)
    
    # Process multiple frames to build background model
    for i in range(5):
        motion_data = detector.process_frame(motion_frame)
        logger.info(f"Frame {i+1}: Motion detected = {motion_data.has_motion}")
        time.sleep(0.1)  # Small delay between frames
    
    # Test without motion
    no_motion_frame = create_test_frame(with_motion=False)
    no_motion_data = detector.process_frame(no_motion_frame)
    logger.info(f"No motion frame: Motion detected = {no_motion_data.has_motion}")
    
    # Get statistics
    stats = detector.get_stats()
    logger.info(f"Motion detector stats: {stats}")
    
    return detector


def test_timeout_manager():
    """Test the inference timeout manager."""
    logger.info("Testing InferenceTimeoutManager...")
    
    timeout_manager = InferenceTimeoutManager(
        camera_uuid="test-camera",
        timeout_seconds=5.0,
        min_interval_seconds=1.0,
        adaptive_timeout=True
    )
    
    # Test motion-triggered inference
    decision = timeout_manager.should_trigger_inference(motion_detected=True)
    logger.info(f"Motion decision: {decision}")
    assert decision.should_infer == True
    assert decision.reason == "motion_detected"
    
    # Test no motion (should not trigger immediately)
    decision = timeout_manager.should_trigger_inference(motion_detected=False)
    logger.info(f"No motion decision: {decision}")
    assert decision.should_infer == False
    
    # Test timeout-based inference
    # Simulate time passing by setting last_inference_time to past
    timeout_manager.last_inference_time = datetime.now() - timedelta(seconds=10)  # 10 seconds ago
    decision = timeout_manager.should_trigger_inference(motion_detected=False)
    logger.info(f"Timeout decision: {decision}")
    assert decision.should_infer == True
    
    # Get statistics
    stats = timeout_manager.get_stats()
    logger.info(f"Timeout manager stats: {stats}")
    
    return timeout_manager


def test_performance_monitor():
    """Test the performance monitor."""
    logger.info("Testing PerformanceMonitor...")
    
    monitor = PerformanceMonitor(
        camera_uuid="test-camera",
        window_size=10,
        sample_interval=0.1
    )
    
    # Start monitoring
    monitor.start_monitoring()
    
    # Update some metrics
    monitor.update_inference_metrics(
        inference_rate=0.3,  # 30% inference rate
        frame_rate=1.0,
        motion_rate=0.2,   # 20% motion rate
    )
    
    monitor.update_latency(50.0)  # 50ms latency
    monitor.update_queue_depth(5)
    
    # Wait for some monitoring cycles
    time.sleep(2)
    
    # Get statistics
    stats = monitor.get_stats()
    logger.info(f"Performance monitor stats: {stats}")
    
    # Get load level
    load_level = monitor.get_load_level()
    logger.info(f"Load level: {load_level}")
    
    # Get recommendations
    recommendations = monitor.get_adaptive_recommendation()
    logger.info(f"Recommendations: {recommendations}")
    
    # Stop monitoring
    monitor.stop_monitoring()
    
    return monitor


def test_integration():
    """Test the integrated optimization components."""
    logger.info("Testing integrated optimization...")
    
    # Create test configuration
    motion_config, zones = create_test_config()
    
    # Initialize all components
    detector = ZeroCopyMotionDetector(
        camera_uuid="test-camera",
        motion_config=motion_config,
        zones=zones,
        frame_width=640,
        frame_height=480
    )
    
    timeout_manager = InferenceTimeoutManager(
        camera_uuid="test-camera",
        timeout_seconds=5.0,
        min_interval_seconds=1.0,
        adaptive_timeout=True
    )
    
    monitor = PerformanceMonitor(
        camera_uuid="test-camera",
        window_size=10,
        sample_interval=0.1
    )
    
    monitor.start_monitoring()
    
    # Simulate processing sequence
    frames_processed = 0
    inference_count = 0
    
    for i in range(20):
        # Create test frame (mostly no motion to demonstrate optimization)
        with_motion = (i % 10) == 0  # Motion in only 10% of frames
        frame = create_test_frame(with_motion=with_motion)
        
        # Process motion detection
        motion_data = detector.process_frame(frame)
        
        # Make inference decision
        decision = timeout_manager.should_trigger_inference(motion_data.has_motion)
        
        # Update performance metrics
        monitor.update_inference_metrics(
            inference_rate=1.0 if decision.should_infer else 0.0,
            frame_rate=1.0,
            motion_rate=1.0 if motion_data.has_motion else 0.0,
        )
        
        frames_processed += 1
        if decision.should_infer:
            inference_count += 1
        
        logger.debug(f"Frame {i+1}: Motion={motion_data.has_motion}, "
                    f"Infer={decision.should_infer}, Reason={decision.reason}")
        
        time.sleep(0.1)
    
    # Get final statistics
    detector_stats = detector.get_stats()
    timeout_stats = timeout_manager.get_stats()
    monitor_stats = monitor.get_stats()
    
    logger.info(f"=== Integration Test Results ===")
    logger.info(f"Frames processed: {frames_processed}")
    logger.info(f"Inferences triggered: {inference_count}")
    logger.info(f"Inference reduction rate: {(frames_processed - inference_count) / frames_processed * 100:.1f}%")
    logger.info(f"Detector stats: {detector_stats}")
    logger.info(f"Timeout stats: {timeout_stats}")
    logger.info(f"Monitor stats: {monitor_stats}")
    
    monitor.stop_monitoring()
    
    # Verify optimization effectiveness
    inference_rate = inference_count / frames_processed
    logger.info(f"Expected low inference rate due to mostly no-motion frames")
    logger.info(f"Actual inference rate: {inference_rate*100:.1f}%")
    
    # With mostly no motion and 5s timeout, we should have some optimization
    # but timeout will still trigger some inferences
    assert inference_rate <= 0.5, f"Expected inference rate <= 50%, got {inference_rate*100:.1f}%"
    
    logger.info("✓ Integration test passed - optimization working correctly")


def main():
    """Run all tests."""
    logger.info("Starting motion detection optimization tests...")
    
    try:
        # Test individual components
        test_zero_copy_motion_detector()
        test_timeout_manager()
        test_performance_monitor()
        
        # Test integration
        test_integration()
        
        logger.info("✓ All tests passed successfully!")
        
    except Exception as e:
        logger.error(f"✗ Test failed: {e}")
        raise


if __name__ == "__main__":
    main()
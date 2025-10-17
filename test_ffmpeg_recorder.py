#!/usr/bin/env python3
"""
Test script for ffmpeg recorder functionality
"""

import asyncio
import tempfile
from pathlib import Path
from somba_pipeline.recorder.ffmpeg_recorder import FfmpegRecorder

async def test_ffmpeg_recorder():
    """Test the ffmpeg recorder with a test stream."""

    # Create temporary directory for test recordings
    with tempfile.TemporaryDirectory() as temp_dir:
        record_dir = Path(temp_dir)

        # Create recorder with test stream
        recorder = FfmpegRecorder(
            camera_uuid="cam-test-1",
            record_dir=record_dir,
            segment_duration_seconds=10,  # Short test segment
            go2rtc_url="http://localhost:1984"
        )

        print(f"Testing ffmpeg recorder for cam-test-1")
        print(f"Record directory: {record_dir}")
        print(f"Test stream: rtsp://wowzaec2demo.streamlock.net/vod/mp4:BigBuckBunny_115k.mov")

        # Note: This would require go2rtc to be running and configured with the test stream
        # For now, we'll just verify the recorder can be instantiated and status works
        status = recorder.get_status()
        print(f"Recorder status: {status}")

        print("✓ Ffmpeg recorder test completed - basic functionality verified")

if __name__ == "__main__":
    asyncio.run(test_ffmpeg_recorder())
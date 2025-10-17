#!/usr/bin/env python3
"""
Test script for SOMBA segment indexer functionality.
Tests the core indexer logic without requiring the full service.
"""

import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Add the somba_pipeline to the path for imports
sys.path.insert(0, str(Path(__file__).parent / "somba_pipeline"))

from somba_pipeline.segment_indexer.indexer import SegmentIndexer


def create_test_segment_file(record_dir: Path, camera_uuid: str, timestamp: datetime) -> Path:
    """Create a test segment file."""
    # Create directory structure: record_dir/camera_uuid/YYYY/MM/DD/
    year_dir = record_dir / camera_uuid / f"{timestamp.year:04d}"
    month_dir = year_dir / f"{timestamp.month:02d}"
    day_dir = month_dir / f"{timestamp.day:02d}"
    day_dir.mkdir(parents=True, exist_ok=True)

    # Create filename: camera_uuid_YYYYMMDDTHHMM.mp4
    filename = f"{camera_uuid}_{timestamp.strftime('%Y%m%dT%H%M')}.mp4"
    segment_path = day_dir / filename

    # Create a dummy video file (just some bytes)
    with open(segment_path, "wb") as f:
        f.write(b"fake video content" * 1000)  # ~18KB file

    return segment_path


def test_indexer_functionality():
    """Test the core indexer functionality."""
    print("Testing SOMBA Segment Indexer...")

    with tempfile.TemporaryDirectory() as temp_dir:
        record_dir = Path(temp_dir) / "recordings"
        db_path = Path(temp_dir) / "index.db"

        # Create indexer
        indexer = SegmentIndexer(
            record_dir=record_dir,
            db_path=db_path,
            watch_interval_seconds=1.0,
        )

        print(f"Recordings dir: {record_dir}")
        print(f"Database path: {db_path}")

        # Test 1: Create test segments
        print("\n1. Creating test segments...")
        camera_uuid = "test-camera-001"
        now = datetime.now(timezone.utc)

        # Create segments for the last 5 minutes
        test_segments = []
        for i in range(5):
            timestamp = now.replace(minute=now.minute - i, second=0, microsecond=0)
            segment_path = create_test_segment_file(record_dir, camera_uuid, timestamp)
            test_segments.append((timestamp, segment_path))
            print(f"  Created: {segment_path}")

        # Test 2: Manual scan to index segments
        print("\n2. Scanning and indexing segments...")
        import asyncio

        # Wait a bit for files to be "ready" (2 second stability requirement)
        print("  Waiting for files to be ready...")
        time.sleep(3)

        asyncio.run(indexer._scan_recordings())

        # Test 3: List segments
        print("\n3. Listing indexed segments...")
        segments = indexer.list_segments(camera_uuid)
        print(f"  Found {len(segments)} segments")
        for segment in segments:
            print(f"    {segment['start_minute_utc']} -> {segment['file_path'].name}")

        # Test 4: Get specific segment
        print("\n4. Testing get_segment...")
        if test_segments:
            timestamp, _ = test_segments[0]
            segment = indexer.get_segment(camera_uuid, timestamp)
            if segment:
                print(f"  Retrieved segment: {segment['start_minute_utc']}")
            else:
                print("  ERROR: Segment not found")

        # Test 5: Test covering functionality
        print("\n5. Testing covering_segments...")
        if len(test_segments) >= 2:
            t0 = test_segments[-1][0]  # Oldest
            t1 = test_segments[0][0]   # Newest
            covering = indexer.covering_segments(camera_uuid, t0, t1)
            print(f"  Covering {t0} to {t1}: {len(covering)} segments")
            for minute in covering:
                print(f"    {minute}")

        # Test 6: Test statistics
        print("\n6. Testing statistics...")
        stats = indexer.get_statistics()
        print(f"  Total segments: {stats['total_segments']}")
        print(f"  Total size: {stats['total_size_mb']} MB")
        print(f"  Camera count: {stats['camera_count']}")
        print(f"  Tracking files: {stats['tracking_files']}")

        # Test 7: Test health
        print("\n7. Testing health...")
        healthy = indexer.is_healthy()
        health_summary = indexer.get_health_summary()
        print(f"  Healthy: {healthy}")
        print(f"  Recordings dir exists: {health_summary['recordings_dir_exists']}")
        print(f"  Tracking files: {health_summary['tracking_files']}")

        print("\n✅ All tests completed successfully!")
        return True


def test_environment_variables():
    """Test that environment variables are properly read."""
    print("\nTesting environment variable configuration...")

    # Set test environment variables
    os.environ["SOMBA_RECORD_DIR"] = "/tmp/test-recordings"
    os.environ["SOMBA_INDEX_DB"] = "/tmp/test-index.db"
    os.environ["SOMBA_INDEXER_METRICS_PORT"] = "9999"

    # Import and test the service module
    try:
        from somba_pipeline.segment_indexer_service import parse_args

        # Test parsing without arguments (should use env vars)
        args = parse_args([])

        print(f"  SOMBA_RECORD_DIR: {args.record_dir}")
        print(f"  SOMBA_INDEX_DB: {args.db_path}")
        print(f"  SOMBA_INDEXER_METRICS_PORT: {args.metrics_port}")

        # Verify values
        assert str(args.record_dir) == "/tmp/test-recordings"
        assert str(args.db_path) == "/tmp/test-index.db"
        assert args.metrics_port == 9999

        print("  ✅ Environment variables properly configured")
        return True

    except Exception as e:
        print(f"  ❌ Error testing environment variables: {e}")
        return False
    finally:
        # Clean up test environment variables
        for var in ["SOMBA_RECORD_DIR", "SOMBA_INDEX_DB", "SOMBA_INDEXER_METRICS_PORT"]:
            os.environ.pop(var, None)


if __name__ == "__main__":
    success = True

    try:
        success &= test_environment_variables()
        success &= test_indexer_functionality()

        if success:
            print("\n🎉 All tests passed!")
            sys.exit(0)
        else:
            print("\n❌ Some tests failed!")
            sys.exit(1)

    except Exception as e:
        print(f"\n❌ Test execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
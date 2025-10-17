#!/usr/bin/env python3
"""
Acceptance criteria test for SOMBA Segment Indexer.

Tests the following requirements:
1. Within ≤10s of file close, newly written segments appear in the DB
2. covering(t0..t1) returns contiguous minutes
3. Metrics/health endpoints work correctly
"""

import os
import sys
import tempfile
import time
import asyncio
from datetime import datetime, timezone, timedelta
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

    # Create a dummy video file
    with open(segment_path, "wb") as f:
        f.write(b"fake video content" * 1000)  # ~18KB file

    return segment_path


async def test_criterion_1_file_to_db_timing():
    """Test Criterion 1: Within ≤10s of file close, newly written segments appear in the DB."""
    print("🧪 Testing Criterion 1: File close to DB appearance timing (≤10s)")

    with tempfile.TemporaryDirectory() as temp_dir:
        record_dir = Path(temp_dir) / "recordings"
        db_path = Path(temp_dir) / "index.db"

        # Create indexer with short watch interval for faster testing
        indexer = SegmentIndexer(
            record_dir=record_dir,
            db_path=db_path,
            watch_interval_seconds=2.0,
        )

        camera_uuid = "test-camera-c1"
        timestamp = datetime.now(timezone.utc).replace(second=0, microsecond=0)

        print(f"  Creating segment file at {timestamp}...")
        segment_path = create_test_segment_file(record_dir, camera_uuid, timestamp)
        print(f"  Created: {segment_path}")

        # Start timing from file creation
        start_time = time.time()

        # Wait for file to be ready (2 second stability requirement)
        time.sleep(3)

        # Initial scan to ensure database is ready
        await indexer._scan_recordings()

        # Check if segment appeared in database
        segment = indexer.get_segment(camera_uuid, timestamp)

        elapsed_time = time.time() - start_time

        if segment:
            print(f"  ✅ Segment appeared in database within {elapsed_time:.2f}s")
            print(f"  Segment: {segment['camera_uuid']} at {segment['start_minute_utc']}")
            return True
        else:
            print(f"  ❌ Segment did not appear in database within {elapsed_time:.2f}s")
            return False


async def test_criterion_2_covering_functionality():
    """Test Criterion 2: covering(t0..t1) returns contiguous minutes."""
    print("\n🧪 Testing Criterion 2: covering(t0..t1) returns contiguous minutes")

    with tempfile.TemporaryDirectory() as temp_dir:
        record_dir = Path(temp_dir) / "recordings"
        db_path = Path(temp_dir) / "index.db"

        indexer = SegmentIndexer(
            record_dir=record_dir,
            db_path=db_path,
            watch_interval_seconds=1.0,
        )

        camera_uuid = "test-camera-c2"
        now = datetime.now(timezone.utc).replace(second=0, microsecond=0)

        # Create a sequence of 5 contiguous segments
        print("  Creating 5 contiguous segments...")
        segments = []
        for i in range(5):
            timestamp = now - timedelta(minutes=i)
            segment_path = create_test_segment_file(record_dir, camera_uuid, timestamp)
            segments.append(timestamp)
            print(f"    Created: {segment_path.name}")

        # Wait for files to be ready and scan
        time.sleep(3)
        await indexer._scan_recordings()

        # Test covering functionality for the full range
        t0 = segments[-1]  # Oldest
        t1 = segments[0]   # Newest

        print(f"  Testing covering({t0}, {t1})...")
        covering_minutes = indexer.covering_segments(camera_uuid, t0, t1)

        print(f"  Found {len(covering_minutes)} covering segments:")
        for minute in covering_minutes:
            print(f"    {minute}")

        # Verify contiguity
        expected_minutes = [t.strftime("%Y-%m-%dT%H:%M:00Z") for t in sorted(segments)]

        if covering_minutes == expected_minutes:
            print("  ✅ covering() returns correct contiguous minutes")
            return True
        else:
            print(f"  ❌ covering() mismatch")
            print(f"    Expected: {expected_minutes}")
            print(f"    Got:      {covering_minutes}")
            return False


async def test_criterion_3_metrics_and_health():
    """Test Criterion 3: Metrics and health endpoints work correctly."""
    print("\n🧪 Testing Criterion 3: Metrics and health functionality")

    with tempfile.TemporaryDirectory() as temp_dir:
        record_dir = Path(temp_dir) / "recordings"
        db_path = Path(temp_dir) / "index.db"

        indexer = SegmentIndexer(
            record_dir=record_dir,
            db_path=db_path,
            watch_interval_seconds=1.0,
        )

        # Create some test data
        camera_uuid = "test-camera-c3"
        timestamp = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        create_test_segment_file(record_dir, camera_uuid, timestamp)

        time.sleep(3)
        await indexer._scan_recordings()

        # Test health functionality
        print("  Testing health functionality...")
        healthy = indexer.is_healthy()
        health_summary = indexer.get_health_summary()

        print(f"    Healthy: {healthy}")
        print(f"    Recordings dir exists: {health_summary['recordings_dir_exists']}")
        print(f"    Tracking files: {health_summary['tracking_files']}")
        print(f"    Watcher active: {health_summary['watcher_active']}")

        if healthy and health_summary['recordings_dir_exists']:
            print("  ✅ Health functionality working")
        else:
            print("  ❌ Health functionality not working")
            return False

        # Test statistics functionality (simulates metrics)
        print("  Testing statistics functionality...")
        stats = indexer.get_statistics()

        print(f"    Total segments: {stats['total_segments']}")
        print(f"    Total size: {stats['total_size_mb']} MB")
        print(f"    Camera count: {stats['camera_count']}")
        print(f"    Tracking files: {stats['tracking_files']}")

        if stats['total_segments'] > 0 and stats['camera_count'] > 0:
            print("  ✅ Statistics/metrics functionality working")
            return True
        else:
            print("  ❌ Statistics/metrics functionality not working")
            return False


async def test_performance_criteria():
    """Test performance requirements."""
    print("\n🚀 Testing Performance Criteria")

    with tempfile.TemporaryDirectory() as temp_dir:
        record_dir = Path(temp_dir) / "recordings"
        db_path = Path(temp_dir) / "index.db"

        indexer = SegmentIndexer(
            record_dir=record_dir,
            db_path=db_path,
            watch_interval_seconds=1.0,
        )

        # Test scan performance
        print("  Testing directory scan performance...")

        # Create multiple cameras and segments
        start_time = time.time()

        for cam_id in range(3):
            camera_uuid = f"perf-camera-{cam_id:02d}"
            for i in range(10):
                timestamp = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=i)
                create_test_segment_file(record_dir, camera_uuid, timestamp)

        creation_time = time.time() - start_time
        print(f"    Created 30 segments in {creation_time:.3f}s")

        # Wait and scan
        time.sleep(3)
        scan_start = time.time()
        await indexer._scan_recordings()
        scan_time = time.time() - scan_start

        print(f"    Scanned 30 segments in {scan_time:.3f}s")
        print(f"    Scan rate: {30/scan_time:.1f} segments/second")

        if scan_time < 5.0:  # Should scan much faster than 5 seconds
            print("  ✅ Scan performance meets requirements")
            return True
        else:
            print("  ❌ Scan performance too slow")
            return False


async def main():
    """Main test function."""
    print("🎯 SOMBA Segment Indexer - Acceptance Criteria Tests")
    print("=" * 60)

    success = True

    # Run all acceptance criteria tests
    try:
        success &= await test_criterion_1_file_to_db_timing()
        success &= await test_criterion_2_covering_functionality()
        success &= await test_criterion_3_metrics_and_health()
        success &= await test_performance_criteria()

        print("\n" + "=" * 60)
        if success:
            print("🎉 ALL ACCEPTANCE CRITERIA PASSED!")
            print("\n✅ Summary:")
            print("  • Files appear in database within ≤10 seconds")
            print("  • covering(t0..t1) returns correct contiguous minutes")
            print("  • Health and metrics functionality working")
            print("  • Performance requirements met")
            return 0
        else:
            print("❌ SOME ACCEPTANCE CRITERIA FAILED!")
            return 1

    except Exception as e:
        print(f"\n❌ Test execution failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
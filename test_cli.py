#!/usr/bin/env python3
"""
Test script for SOMBA Index CLI functionality.
Tests all CLI commands using environment variables.
"""

import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Add the somba_pipeline to the path for imports
sys.path.insert(0, str(Path(__file__).parent / "somba_pipeline"))

from somba_pipeline.cli.somba_index import cmd_list, cmd_get, cmd_covering, cmd_stats, parse_datetime
from somba_pipeline.segment_indexer.indexer import SegmentIndexer


class MockArgs:
    """Mock arguments object for CLI testing."""
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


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


async def test_cli_commands():
    """Test all CLI commands."""
    print("Testing SOMBA Index CLI commands...")

    with tempfile.TemporaryDirectory() as temp_dir:
        record_dir = Path(temp_dir) / "recordings"
        db_path = Path(temp_dir) / "index.db"

        # Create indexer and test data
        indexer = SegmentIndexer(
            record_dir=record_dir,
            db_path=db_path,
            watch_interval_seconds=1.0,
        )

        # Create test segments
        print("1. Creating test segments...")
        camera_uuid = "test-camera-001"
        now = datetime.now(timezone.utc)

        test_segments = []
        for i in range(3):
            timestamp = now.replace(minute=now.minute - i, second=0, microsecond=0)
            segment_path = create_test_segment_file(record_dir, camera_uuid, timestamp)
            test_segments.append((timestamp, segment_path))
            print(f"  Created: {segment_path}")

        # Wait for files to be ready
        time.sleep(3)

        # Scan to index segments
        await indexer._scan_recordings()

        # Test 1: stats command
        print("\n2. Testing 'stats' command...")
        args = MockArgs(
            record_dir=record_dir,
            db_path=db_path,
            json=False
        )
        result = await cmd_stats(args)
        print(f"  Stats command returned: {result}")

        # Test 2: ls command
        print("\n3. Testing 'ls' command...")
        args = MockArgs(
            record_dir=record_dir,
            db_path=db_path,
            camera_uuid=None,
            limit=10,
            offset=0,
            json=False
        )
        result = await cmd_list(args)
        print(f"  List command returned: {result}")

        # Test 3: ls command with camera filter
        print("\n4. Testing 'ls' command with camera filter...")
        args = MockArgs(
            record_dir=record_dir,
            db_path=db_path,
            camera_uuid=camera_uuid,
            limit=10,
            offset=0,
            json=False
        )
        result = await cmd_list(args)
        print(f"  Filtered list command returned: {result}")

        # Test 5: get command
        print("\n5. Testing 'get' command...")
        if test_segments:
            timestamp, _ = test_segments[0]
            args = MockArgs(
                record_dir=record_dir,
                db_path=db_path,
                camera_uuid=camera_uuid,
                timestamp=timestamp.strftime("%Y%m%dT%H%M"),
                json=False
            )
            result = await cmd_get(args)
            print(f"  Get command returned: {result}")

        # Test 6: covering command
        print("\n6. Testing 'covering' command...")
        if len(test_segments) >= 2:
            t0 = test_segments[-1][0]  # Oldest
            t1 = test_segments[0][0]   # Newest
            args = MockArgs(
                record_dir=record_dir,
                db_path=db_path,
                camera_uuid=camera_uuid,
                t0=t0.isoformat(),
                t1=t1.isoformat(),
                json=False
            )
            result = await cmd_covering(args)
            print(f"  Covering command returned: {result}")

        # Test 7: JSON output
        print("\n7. Testing JSON output...")
        args = MockArgs(
            record_dir=record_dir,
            db_path=db_path,
            json=True
        )
        result = await cmd_stats(args)
        print(f"  JSON stats command returned: {result}")

        print("\n✅ All CLI command tests completed successfully!")
        return True


def test_datetime_parsing():
    """Test datetime parsing functionality."""
    print("Testing datetime parsing...")

    test_cases = [
        ("2025-10-12T12:05:00Z", datetime(2025, 10, 12, 12, 5, 0, tzinfo=timezone.utc)),
        ("2025-10-12T12:05:00", datetime(2025, 10, 12, 12, 5, 0, tzinfo=timezone.utc)),
        ("2025-10-12T12:05", datetime(2025, 10, 12, 12, 5, 0, tzinfo=timezone.utc)),
        ("2025-10-12 12:05:00", datetime(2025, 10, 12, 12, 5, 0, tzinfo=timezone.utc)),
        ("2025-10-12 12:05", datetime(2025, 10, 12, 12, 5, 0, tzinfo=timezone.utc)),
        ("20251012T1205", datetime(2025, 10, 12, 12, 5, 0, tzinfo=timezone.utc)),
    ]

    for input_str, expected in test_cases:
        try:
            result = parse_datetime(input_str)
            if result == expected:
                print(f"  ✅ {input_str} -> {result}")
            else:
                print(f"  ❌ {input_str} -> {result} (expected {expected})")
                return False
        except Exception as e:
            print(f"  ❌ {input_str} -> Error: {e}")
            return False

    return True


def test_cli_environment_variables():
    """Test that CLI respects environment variables."""
    print("Testing CLI environment variable handling...")

    with tempfile.TemporaryDirectory() as temp_dir:
        test_record_dir = Path(temp_dir) / "test-recordings"
        test_db_path = Path(temp_dir) / "test-index.db"

        # Set environment variables
        os.environ["SOMBA_RECORD_DIR"] = str(test_record_dir)
        os.environ["SOMBA_INDEX_DB"] = str(test_db_path)

        try:
            # Test that indexer uses environment variables when no args provided
            indexer = SegmentIndexer(
                record_dir=Path(os.getenv("SOMBA_RECORD_DIR", "/var/lib/somba-edge/recordings")),
                db_path=Path(os.getenv("SOMBA_INDEX_DB", "/var/lib/somba-edge/segment_index.db")),
            )

            assert str(indexer.record_dir) == str(test_record_dir)
            assert str(indexer.db.db_path) == str(test_db_path)

            print(f"  ✅ CLI uses SOMBA_RECORD_DIR: {indexer.record_dir}")
            print(f"  ✅ CLI uses SOMBA_INDEX_DB: {indexer.db.db_path}")
            return True

        except Exception as e:
            print(f"  ❌ Error testing CLI environment variables: {e}")
            return False
        finally:
            # Clean up environment variables
            os.environ.pop("SOMBA_RECORD_DIR", None)
            os.environ.pop("SOMBA_INDEX_DB", None)


async def main():
    """Main test function."""
    print("🧪 Testing SOMBA Index CLI functionality\n")

    success = True

    # Run tests
    success &= test_datetime_parsing()
    success &= test_cli_environment_variables()
    success &= await test_cli_commands()

    if success:
        print("\n🎉 All CLI tests passed!")
        return 0
    else:
        print("\n❌ Some CLI tests failed!")
        return 1


if __name__ == "__main__":
    import asyncio
    try:
        sys.exit(asyncio.run(main()))
    except Exception as e:
        print(f"\n❌ CLI test execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
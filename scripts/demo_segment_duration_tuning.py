#!/usr/bin/env python3
"""
Demo script for Step F: Segment Duration Tuning

This script demonstrates changing segment durations without breaking the pipeline.
It validates that all components work with 15s, 30s, and 60s segment durations.
"""

import asyncio
import logging
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from somba_pipeline.recorder.monitor import RecordingMonitor
from somba_pipeline.segment_indexer.indexer import SegmentIndexer
from somba_pipeline.upload.worker import UploadWorker
from somba_pipeline.core import EdgeConfig

LOG = logging.getLogger(__name__)


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s - %(name)s - %(message)s",
    )


class SegmentDurationValidator:
    """Validates segment duration changes across all components."""

    def __init__(self, test_dir: Path):
        self.test_dir = test_dir
        self.test_dir.mkdir(parents=True, exist_ok=True)

    def create_mock_segments(self, duration_seconds: int, count: int = 5) -> None:
        """Create mock segment files for testing."""
        LOG.info("Creating %d mock segments with %ds duration", count, duration_seconds)

        camera_uuid = "test-camera"
        base_time = datetime(2025, 10, 12, 12, 0, 0, tzinfo=timezone.utc)

        for i in range(count):
            # Calculate start time based on segment duration
            start_time = base_time + timedelta(seconds=i * duration_seconds)

            # Create directory structure: camera_uuid/YYYY/MM/DD/
            camera_dir = self.test_dir / camera_uuid
            year_dir = camera_dir / start_time.strftime("%Y")
            month_dir = year_dir / start_time.strftime("%m")
            day_dir = month_dir / start_time.strftime("%d")
            day_dir.mkdir(parents=True, exist_ok=True)

            # Create segment file: camera_uuid_YYYYMMDDTHHMM.mp4
            # Note: Always use minute-aligned timestamp regardless of segment duration
            timestamp = start_time.strftime("%Y%m%dT%H%M")
            segment_file = day_dir / f"{camera_uuid}_{timestamp}.mp4"

            # Create empty file (in real scenario this would be video data)
            segment_file.write_text(f"mock segment {i} - {duration_seconds}s duration")

            LOG.debug("Created mock segment: %s", segment_file)

    async def test_recorder_monitor(self, duration_seconds: int) -> bool:
        """Test the recording monitor with different segment durations."""
        LOG.info("Testing recorder monitor with %ds segments", duration_seconds)

        monitor = RecordingMonitor(
            record_dir=self.test_dir,
            segment_duration_seconds=duration_seconds,
            watch_interval_seconds=1.0,
            gc_retention_hours=24,  # 1 day for testing
            gc_retention_size_gb=1,
            gc_interval_seconds=5,
        )

        try:
            # Start monitoring
            monitor_task = asyncio.create_task(monitor.start_monitoring())

            # Wait for initial scan
            await asyncio.sleep(2)

            # Check if segments were detected
            stats = monitor.get_all_camera_stats()
            test_camera_stats = stats.get("test-camera")

            if not test_camera_stats:
                LOG.error("No stats found for test-camera")
                return False

            LOG.info(
                "Recorder monitor detected %d segments, %.1f MB",
                test_camera_stats.segments_count,
                test_camera_stats.total_size_mb
            )

            # Test GC status
            gc_status = monitor.get_gc_status()
            LOG.info(
                "GC status - enabled: %s, retention: %dh, size_limit: %dGB",
                gc_status["enabled"],
                gc_status["retention_hours"],
                gc_status["size_limit_gb"]
            )

            return True

        except Exception as exc:
            LOG.error("Recorder monitor test failed: %s", exc)
            return False
        finally:
            monitor.stop_monitoring()
            monitor_task.cancel()
            try:
                await monitor_task
            except asyncio.CancelledError:
                pass

    async def test_segment_indexer(self, duration_seconds: int) -> bool:
        """Test the segment indexer with different segment durations."""
        LOG.info("Testing segment indexer with %ds segments", duration_seconds)

        db_path = self.test_dir / f"test_index_{duration_seconds}s.db"
        indexer = SegmentIndexer(
            record_dir=self.test_dir,
            db_path=db_path,
            watch_interval_seconds=1.0,
        )

        try:
            # Initialize database
            await indexer.db.initialize()

            # Start watching
            watch_task = asyncio.create_task(indexer.start_watching())

            # Wait for indexing
            await asyncio.sleep(2)

            # Test segment lookup
            base_time = datetime(2025, 10, 12, 12, 0, 0, tzinfo=timezone.utc)
            test_minute = base_time

            segment = indexer.get_segment("test-camera", test_minute)

            if not segment:
                LOG.error("Segment lookup failed for test-camera at %s", test_minute)
                return False

            LOG.info(
                "Indexer found segment: %s (%d bytes, sha256: %s)",
                segment["file_path"].name,
                segment["file_size_bytes"],
                segment["sha256_hash"][:16] + "..."
            )

            # Test query by time range
            end_time = base_time + timedelta(minutes=5)
            segments = indexer.query_segments("test-camera", test_minute, end_time)

            LOG.info("Indexer query returned %d segments", len(segments))

            return True

        except Exception as exc:
            LOG.error("Segment indexer test failed: %s", exc)
            return False
        finally:
            indexer.stop_watching()
            watch_task.cancel()
            try:
                await watch_task
            except asyncio.CancelledError:
                pass
            # Cleanup database
            if db_path.exists():
                db_path.unlink()

    async def test_upload_worker(self, duration_seconds: int) -> bool:
        """Test upload worker timestamp handling with different segment durations."""
        LOG.info("Testing upload worker with %ds segments", duration_seconds)

        try:
            # Create mock config
            config = EdgeConfig(edge_id="test-edge", cameras=[], inference={})

            # Create mock indexer
            db_path = self.test_dir / f"upload_test_{duration_seconds}s.db"
            indexer = SegmentIndexer(
                record_dir=self.test_dir,
                db_path=db_path,
                watch_interval_seconds=1.0,
            )
            await indexer.db.initialize()

            # Create upload worker (disabled for testing)
            worker = UploadWorker(
                config=config,
                indexer=indexer,
                max_concurrent_uploads=1,
                bandwidth_limit=None,
            )

            # Test upload request processing (without actual upload)
            test_minute = datetime(2025, 10, 12, 12, 0, 0, tzinfo=timezone.utc)
            upload_request = {
                "schema_version": "v1",
                "edge_id": "test-edge",
                "camera_uuid": "test-camera",
                "segment_start": test_minute.isoformat().replace("+00:00", "Z"),
                "segment_end": (test_minute + timedelta(seconds=duration_seconds)).isoformat().replace("+00:00", "Z"),
            }

            # This should work regardless of segment duration
            result = await worker.process_upload_request(upload_request)

            # Since upload is disabled, it should return True (considered successful)
            LOG.info("Upload worker processed request for %ds segment: %s", duration_seconds, result)

            # Test S3 key generation (this is the critical part)
            upload_key = worker._generate_s3_key("test-camera", test_minute)
            expected_key = f"edge/test-edge/test-camera/2025/10/12/main/test-camera_20251012T1200.mp4"

            if upload_key != expected_key:
                LOG.error("S3 key generation failed: expected %s, got %s", expected_key, upload_key)
                return False

            LOG.info("S3 key generation correct: %s", upload_key)

            return True

        except Exception as exc:
            LOG.error("Upload worker test failed: %s", exc)
            return False
        finally:
            # Cleanup database
            if db_path.exists():
                db_path.unlink()

    async def run_duration_test(self, duration_seconds: int) -> bool:
        """Run full test suite for a specific segment duration."""
        LOG.info("=" * 60)
        LOG.info("Testing %d second segment duration", duration_seconds)
        LOG.info("=" * 60)

        # Clean up any existing files
        for item in self.test_dir.iterdir():
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                import shutil
                shutil.rmtree(item)

        # Create test segments
        self.create_mock_segments(duration_seconds, count=3)

        # Test all components
        tests = [
            ("Recording Monitor", self.test_recorder_monitor(duration_seconds)),
            ("Segment Indexer", self.test_segment_indexer(duration_seconds)),
            ("Upload Worker", self.test_upload_worker(duration_seconds)),
        ]

        results = []
        for test_name, test_coro in tests:
            LOG.info("Running %s test...", test_name)
            try:
                result = await test_coro
                results.append((test_name, result))
                LOG.info("%s test: %s", test_name, "PASS" if result else "FAIL")
            except Exception as exc:
                LOG.error("%s test failed with exception: %s", test_name, exc)
                results.append((test_name, False))

        # Summary
        passed = sum(1 for _, result in results if result)
        total = len(results)

        LOG.info("=" * 60)
        LOG.info("%d second duration test: %d/%d tests passed", duration_seconds, passed, total)
        LOG.info("=" * 60)

        return passed == total

    async def run_all_tests(self) -> bool:
        """Run tests for all supported segment durations."""
        LOG.info("Starting segment duration tuning validation")
        LOG.info("Supported durations: 15s, 30s, 60s")

        durations = [15, 30, 60]
        results = []

        for duration in durations:
            result = await self.run_duration_test(duration)
            results.append((duration, result))

        # Final summary
        passed = sum(1 for _, result in results if result)
        total = len(results)

        LOG.info("=" * 60)
        LOG.info("SEGMENT DURATION TUNING VALIDATION SUMMARY")
        LOG.info("=" * 60)

        for duration, result in results:
            status = "PASS" if result else "FAIL"
            LOG.info("%ds segments: %s", duration, status)

        LOG.info("=" * 60)
        LOG.info("Overall: %d/%d duration configurations passed", passed, total)
        LOG.info("=" * 60)

        return passed == total


async def main():
    """Main demo function."""
    configure_logging()

    LOG.info("Step F Demo: Segment Duration Tuning")
    LOG.info("This demo validates that changing SOMBA_RECORD_SEGMENT_S doesn't break the pipeline")

    test_dir = Path(__file__).parent / "test_segment_duration"
    validator = SegmentDurationValidator(test_dir)

    try:
        success = await validator.run_all_tests()

        if success:
            LOG.info("✅ ALL TESTS PASSED - Segment duration tuning works correctly!")
            LOG.info("You can safely change SOMBA_RECORD_SEGMENT_S between 15, 30, and 60 seconds")
            return 0
        else:
            LOG.error("❌ SOME TESTS FAILED - Segment duration tuning has issues")
            return 1

    except Exception as exc:
        LOG.error("Demo failed with exception: %s", exc)
        return 1
    finally:
        # Cleanup test directory
        import shutil
        if test_dir.exists():
            shutil.rmtree(test_dir)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
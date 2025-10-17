#!/usr/bin/env python3
"""
SOMBA Index CLI Tool

Command-line interface for querying the segment index database.
Provides commands for listing segments, covering queries, and statistics.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add the somba_pipeline to the path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from segment_indexer.indexer import SegmentIndexer


def parse_datetime(dt_str: str) -> datetime:
    """Parse datetime string in various formats."""
    formats = [
        "%Y-%m-%dT%H:%M:%SZ",      # ISO 8601 with Z
        "%Y-%m-%dT%H:%M:%S",       # ISO 8601 without Z
        "%Y-%m-%dT%H:%M",          # ISO 8601 minute precision
        "%Y-%m-%d %H:%M:%S",       # Space separated
        "%Y-%m-%d %H:%M",          # Space separated minute precision
        "%Y%m%dT%H%M",             # Compact format from filenames
    ]

    for fmt in formats:
        try:
            dt = datetime.strptime(dt_str, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue

    raise ValueError(f"Unable to parse datetime: {dt_str}")


async def cmd_list(args) -> int:
    """List segments command."""
    indexer = SegmentIndexer(
        record_dir=Path(args.record_dir),
        db_path=Path(args.db_path),
    )

    segments = indexer.list_segments(
        camera_uuid=args.camera_uuid,
        limit=args.limit,
        offset=args.offset,
    )

    if args.json:
        print(json.dumps(segments, indent=2, default=str))
        return 0

    if not segments:
        print("No segments found")
        return 0

    print(f"{'Camera UUID':<20} {'Start Minute':<20} {'Size (MB)':<10} {'File Path'}")
    print("-" * 80)
    for segment in segments:
        size_mb = segment["file_size_bytes"] / (1024 * 1024)
        file_path = str(segment["file_path"])
        # Truncate long paths for display
        if len(file_path) > 30:
            file_path = "..." + file_path[-27:]

        print(f"{segment['camera_uuid']:<20} {segment['start_minute_utc']:<20} {size_mb:<10.2f} {file_path}")

    print(f"\nTotal: {len(segments)} segments")
    return 0


async def cmd_get(args) -> int:
    """Get specific segment command."""
    indexer = SegmentIndexer(
        record_dir=Path(args.record_dir),
        db_path=Path(args.db_path),
    )

    try:
        start_minute = parse_datetime(args.timestamp)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    segment = indexer.get_segment(args.camera_uuid, start_minute)

    if not segment:
        print(f"Segment not found: {args.camera_uuid} at {args.timestamp}")
        return 1

    if args.json:
        segment_data = dict(segment)
        segment_data["file_path"] = str(segment["file_path"])
        print(json.dumps(segment_data, indent=2, default=str))
    else:
        print(f"Camera UUID: {segment['camera_uuid']}")
        print(f"Start Minute: {segment['start_minute_utc']}")
        print(f"File Path: {segment['file_path']}")
        print(f"File Size: {segment['file_size_bytes']} bytes")
        print(f"Duration: {segment['duration_seconds']} seconds")
        if segment['sha256_hash']:
            print(f"SHA256: {segment['sha256_hash']}")
        print(f"Created: {segment['created_at']}")
        print(f"Updated: {segment['updated_at']}")

    return 0


async def cmd_covering(args) -> int:
    """Get covering segments command."""
    indexer = SegmentIndexer(
        record_dir=Path(args.record_dir),
        db_path=Path(args.db_path),
    )

    try:
        t0 = parse_datetime(args.t0)
        t1 = parse_datetime(args.t1)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    covering_minutes = indexer.covering_segments(args.camera_uuid, t0, t1)

    if args.json:
        print(json.dumps({
            "camera_uuid": args.camera_uuid,
            "t0": t0.isoformat(),
            "t1": t1.isoformat(),
            "covering_minutes": covering_minutes,
            "count": len(covering_minutes),
        }, indent=2))
        return 0

    if not covering_minutes:
        print(f"No covering segments found for {args.camera_uuid} between {t0} and {t1}")
        return 0

    print(f"Covering segments for {args.camera_uuid}:")
    print(f"Time window: {t0} to {t1}")
    print(f"Segments ({len(covering_minutes)}):")
    for minute in covering_minutes:
        print(f"  {minute}")

    return 0


async def cmd_stats(args) -> int:
    """Statistics command."""
    indexer = SegmentIndexer(
        record_dir=Path(args.record_dir),
        db_path=Path(args.db_path),
    )

    stats = indexer.get_statistics()

    if args.json:
        print(json.dumps(stats, indent=2, default=str))
        return 0

    print("Segment Indexer Statistics")
    print("=" * 30)
    print(f"Total Segments: {stats['total_segments']}")
    print(f"Total Size: {stats['total_size_mb']} MB")
    print(f"Camera Count: {stats['camera_count']}")
    print(f"Recordings Dir: {stats['recordings_dir']}")
    print(f"Tracking Files: {stats['tracking_files']}")
    print(f"Watcher Active: {stats['watcher_active']}")
    print(f"Processing: {stats['processing']}")

    if stats['newest_segment']:
        print(f"\nNewest Segment:")
        print(f"  Camera: {stats['newest_segment']['camera_uuid']}")
        print(f"  Time: {stats['newest_segment']['start_minute_utc']}")

    if stats['oldest_segment']:
        print(f"\nOldest Segment:")
        print(f"  Camera: {stats['oldest_segment']['camera_uuid']}")
        print(f"  Time: {stats['oldest_segment']['start_minute_utc']}")

    return 0


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="SOMBA Segment Index CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List all segments
  somba-index ls

  # List segments for a specific camera
  somba-index ls --camera-uuid cam-front-door

  # Get a specific segment
  somba-index get cam-front-door 20251012T1206

  # Find covering segments for a time window
  somba-index covering cam-front-door 2025-10-12T12:05:00Z 2025-10-12T12:08:00Z

  # Get statistics
  somba-index stats

  # Output in JSON format
  somba-index ls --json
        """
    )

    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path(os.getenv("SOMBA_RECORD_DIR", "/var/lib/somba-edge/recordings")),
        help="Recordings directory",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(os.getenv("SOMBA_INDEX_DB", "/var/lib/somba-edge/segment_index.db")),
        help="SQLite database path",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output in JSON format",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # List command
    ls_parser = subparsers.add_parser("ls", help="List segments")
    ls_parser.add_argument(
        "--camera-uuid",
        help="Filter by camera UUID",
    )
    ls_parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of segments to list",
    )
    ls_parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Offset for pagination",
    )

    # Get command
    get_parser = subparsers.add_parser("get", help="Get specific segment")
    get_parser.add_argument("camera_uuid", help="Camera UUID")
    get_parser.add_argument("timestamp", help="Start minute (YYYYMMDDTHHMM or ISO 8601)")

    # Covering command
    covering_parser = subparsers.add_parser("covering", help="Find covering segments")
    covering_parser.add_argument("camera_uuid", help="Camera UUID")
    covering_parser.add_argument("t0", help="Start time (ISO 8601)")
    covering_parser.add_argument("t1", help="End time (ISO 8601)")

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show statistics")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    try:
        if args.command == "ls":
            return await cmd_list(args)
        elif args.command == "get":
            return await cmd_get(args)
        elif args.command == "covering":
            return await cmd_covering(args)
        elif args.command == "stats":
            return await cmd_stats(args)
        else:
            print(f"Unknown command: {args.command}", file=sys.stderr)
            return 1

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if "--json" not in sys.argv:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
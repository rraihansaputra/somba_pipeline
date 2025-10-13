#!/usr/bin/env python3
"""
Utility to inspect the CP video consumer SQLite database.

This helps third-party verifiers confirm that uploaded segment events
were recorded and exposes simple filtering options.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path
from typing import Iterable, Optional, Sequence


def _open_db(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def query_segments(
    conn: sqlite3.Connection,
    camera_id: Optional[str],
    edge_id: Optional[str],
    limit: int,
) -> Iterable[sqlite3.Row]:
    sql = """
        SELECT object_key, edge_id, camera_id, event_ts, received_at, size_bytes, sha256
        FROM uploaded_segments
        WHERE 1=1
    """
    params: list[str] = []
    if camera_id:
        sql += " AND camera_id = ?"
        params.append(camera_id)
    if edge_id:
        sql += " AND edge_id = ?"
        params.append(edge_id)
    sql += " ORDER BY received_at DESC LIMIT ?"
    params.append(str(limit))
    return conn.execute(sql, params)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump records from the CP video consumer SQLite database.")
    parser.add_argument(
        "--db-path",
        default=os.getenv("CP_VIDEO_SEGMENT_DB_PATH", "/var/lib/cp-video-consumer/video_segments.db"),
        help="Path to the SQLite file (default matches compose volume).",
    )
    parser.add_argument("--camera", help="Filter by camera ID.")
    parser.add_argument("--edge", help="Filter by edge ID.")
    parser.add_argument("--limit", type=int, default=20, help="Maximum rows to display (default: 20).")
    args = parser.parse_args()

    db_path = Path(args.db_path)
    conn = _open_db(db_path)
    try:
        print(f"[dump] Reading from {db_path}")
        rows: Sequence[sqlite3.Row] = list(query_segments(conn, camera_id=args.camera, edge_id=args.edge, limit=args.limit))
        if not rows:
            print("[dump] No rows found.")
            return 0

        for row in rows:
            print(
                f"- camera={row['camera_id']} edge={row['edge_id']} "
                f"event_ts={row['event_ts']} key={row['object_key']} size={row['size_bytes']} sha256={row['sha256']}"
            )
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())

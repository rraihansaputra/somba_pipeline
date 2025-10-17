"""
SQLite database for segment indexing.

This module defines the database schema and provides low-level database operations
for storing and querying segment metadata.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

LOG = logging.getLogger(__name__)


class SegmentDatabase:
    """SQLite database for segment metadata storage and querying."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_database()

    def _init_database(self) -> None:
        """Initialize the database schema."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS segments (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        camera_uuid TEXT NOT NULL,
                        start_minute_utc TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL,
                        sha256_hash TEXT,
                        duration_seconds INTEGER NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE(camera_uuid, start_minute_utc)
                    )
                """)

                # Create indexes for common queries
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_segments_camera_minute
                    ON segments(camera_uuid, start_minute_utc)
                """)

                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_segments_camera_time
                    ON segments(camera_uuid, start_minute_utc DESC)
                """)

                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_segments_created_at
                    ON segments(created_at DESC)
                """)

                conn.commit()
                LOG.debug("Database schema initialized at %s", self.db_path)

            finally:
                conn.close()

    def add_or_update_segment(
        self,
        camera_uuid: str,
        start_minute_utc: datetime,
        file_path: Path,
        file_size_bytes: int,
        sha256_hash: Optional[str] = None,
        duration_seconds: int = 60,
    ) -> bool:
        """Add a new segment or update existing one."""
        start_minute_str = start_minute_utc.strftime("%Y-%m-%dT%H:%M:00Z")
        file_path_str = str(file_path)

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                # Check if segment already exists
                cursor = conn.execute("""
                    SELECT id, file_path, file_size_bytes
                    FROM segments
                    WHERE camera_uuid = ? AND start_minute_utc = ?
                """, (camera_uuid, start_minute_str))

                existing = cursor.fetchone()

                if existing:
                    segment_id, existing_path, existing_size = existing

                    # Update if file is different or larger
                    if file_path_str != existing_path or file_size_bytes != existing_size:
                        conn.execute("""
                            UPDATE segments
                            SET file_path = ?, file_size_bytes = ?, sha256_hash = ?,
                                duration_seconds = ?, updated_at = CURRENT_TIMESTAMP
                            WHERE id = ?
                        """, (file_path_str, file_size_bytes, sha256_hash, duration_seconds, segment_id))
                        conn.commit()
                        LOG.debug("Updated segment %s/%s", camera_uuid, start_minute_str)
                        return True
                    else:
                        LOG.debug("Segment %s/%s already exists and is unchanged", camera_uuid, start_minute_str)
                        return False
                else:
                    # Insert new segment
                    conn.execute("""
                        INSERT INTO segments
                        (camera_uuid, start_minute_utc, file_path, file_size_bytes, sha256_hash, duration_seconds)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (camera_uuid, start_minute_str, file_path_str, file_size_bytes, sha256_hash, duration_seconds))
                    conn.commit()
                    LOG.debug("Added new segment %s/%s", camera_uuid, start_minute_str)
                    return True

            finally:
                conn.close()

    def get_segment(self, camera_uuid: str, start_minute_utc) -> Optional[Dict]:
        """Get a specific segment by camera and start minute."""
        # Handle both datetime and string inputs
        if isinstance(start_minute_utc, str):
            start_minute_str = start_minute_utc
        else:
            start_minute_str = start_minute_utc.strftime("%Y-%m-%dT%H:%M:00Z")

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                cursor = conn.execute("""
                    SELECT camera_uuid, start_minute_utc, file_path, file_size_bytes,
                           sha256_hash, duration_seconds, created_at, updated_at
                    FROM segments
                    WHERE camera_uuid = ? AND start_minute_utc = ?
                """, (camera_uuid, start_minute_str))

                row = cursor.fetchone()
                if row:
                    return {
                        "camera_uuid": row[0],
                        "start_minute_utc": datetime.fromisoformat(row[1].replace("Z", "+00:00")),
                        "file_path": row[2],  # Keep as string for JSON compatibility
                        "file_size_bytes": row[3],
                        "sha256_hash": row[4],
                        "duration_seconds": row[5],
                        "created_at": row[6],
                        "updated_at": row[7],
                    }
                return None

            finally:
                conn.close()

    def covering_segments(self, camera_uuid: str, t0: datetime, t1: datetime) -> List[str]:
        """Get list of start minutes that cover the time window [t0..t1]."""
        # Normalize times to minute boundaries
        start_minute = t0.replace(second=0, microsecond=0)
        end_minute = t1.replace(second=0, microsecond=0)

        # Ensure t1 is inclusive by adding one minute if it's exactly on a minute boundary
        if t1.second == 0 and t1.microsecond == 0:
            end_minute = end_minute

        start_str = start_minute.strftime("%Y-%m-%dT%H:%M:00Z")
        end_str = end_minute.strftime("%Y-%m-%dT%H:%M:00Z")

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                cursor = conn.execute("""
                    SELECT start_minute_utc
                    FROM segments
                    WHERE camera_uuid = ? AND start_minute_utc >= ? AND start_minute_utc <= ?
                    ORDER BY start_minute_utc
                """, (camera_uuid, start_str, end_str))

                return [row[0] for row in cursor.fetchall()]

            finally:
                conn.close()

    def list_segments(
        self,
        camera_uuid: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict]:
        """List segments with optional camera filter and pagination."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                if camera_uuid:
                    cursor = conn.execute("""
                        SELECT camera_uuid, start_minute_utc, file_path, file_size_bytes,
                               sha256_hash, duration_seconds, created_at, updated_at
                        FROM segments
                        WHERE camera_uuid = ?
                        ORDER BY start_minute_utc DESC
                        LIMIT ? OFFSET ?
                    """, (camera_uuid, limit, offset))
                else:
                    cursor = conn.execute("""
                        SELECT camera_uuid, start_minute_utc, file_path, file_size_bytes,
                               sha256_hash, duration_seconds, created_at, updated_at
                        FROM segments
                        ORDER BY start_minute_utc DESC
                        LIMIT ? OFFSET ?
                    """, (limit, offset))

                results = []
                for row in cursor.fetchall():
                    results.append({
                        "camera_uuid": row[0],
                        "start_minute_utc": row[1],
                        "file_path": row[2],  # Keep as string for JSON compatibility
                        "file_size_bytes": row[3],
                        "sha256_hash": row[4],
                        "duration_seconds": row[5],
                        "created_at": row[6],
                        "updated_at": row[7],
                    })

                return results

            finally:
                conn.close()

    def get_statistics(self) -> Dict:
        """Get database statistics."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                # Total segments
                cursor = conn.execute("SELECT COUNT(*) FROM segments")
                total_segments = cursor.fetchone()[0]

                # Total size
                cursor = conn.execute("SELECT SUM(file_size_bytes) FROM segments")
                total_size = cursor.fetchone()[0] or 0

                # Camera count
                cursor = conn.execute("SELECT COUNT(DISTINCT camera_uuid) FROM segments")
                camera_count = cursor.fetchone()[0]

                # Newest segment
                cursor = conn.execute("""
                    SELECT camera_uuid, start_minute_utc
                    FROM segments
                    ORDER BY start_minute_utc DESC
                    LIMIT 1
                """)
                newest = cursor.fetchone()

                # Oldest segment
                cursor = conn.execute("""
                    SELECT camera_uuid, start_minute_utc
                    FROM segments
                    ORDER BY start_minute_utc ASC
                    LIMIT 1
                """)
                oldest = cursor.fetchone()

                return {
                    "total_segments": total_segments,
                    "total_size_bytes": total_size,
                    "total_size_mb": round(total_size / (1024 * 1024), 2),
                    "camera_count": camera_count,
                    "newest_segment": {
                        "camera_uuid": newest[0],
                        "start_minute_utc": newest[1],
                    } if newest else None,
                    "oldest_segment": {
                        "camera_uuid": oldest[0],
                        "start_minute_utc": oldest[1],
                    } if oldest else None,
                }

            finally:
                conn.close()

    def cleanup_old_segments(self, older_than_days: int = 30) -> int:
        """Remove segments older than specified number of days."""
        cutoff_date = (datetime.now(timezone.utc) - timedelta(days=older_than_days)).strftime("%Y-%m-%dT%H:%M:00Z")

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                cursor = conn.execute("""
                    DELETE FROM segments
                    WHERE start_minute_utc < ?
                """, (cutoff_date,))

                deleted_count = cursor.rowcount
                conn.commit()

                LOG.info("Cleaned up %d segments older than %d days", deleted_count, older_than_days)
                return deleted_count

            finally:
                conn.close()

    def vacuum(self) -> None:
        """Vacuum the database to reclaim space."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute("VACUUM")
                LOG.debug("Database vacuumed")
            finally:
                conn.close()


# Import missing timedelta
from datetime import timedelta
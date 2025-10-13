"""SQLite-backed store for uploaded segment metadata."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class SegmentRecord:
    """Structured representation of an uploaded segment event."""

    object_key: str
    edge_id: str
    camera_id: str
    event_ts: str
    size_bytes: int
    sha256: str
    content_type: str
    storage: str
    received_at: str
    payload: Dict[str, Any]


class SegmentStore:
    """Async wrapper around a SQLite database for uploaded segment metadata."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)

    async def initialize(self) -> None:
        """Ensure the database exists and schema is ready."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self._initialise_schema)

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialise_schema(self) -> None:
        conn = self._get_connection()
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploaded_segments (
                    object_key TEXT PRIMARY KEY,
                    edge_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    event_ts TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    content_type TEXT,
                    storage TEXT,
                    received_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_uploaded_segments_event_ts
                ON uploaded_segments(event_ts);
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_uploaded_segments_camera
                ON uploaded_segments(camera_id);
                """
            )
            conn.commit()
        finally:
            conn.close()

    async def upsert_segment(self, record: SegmentRecord) -> None:
        """Insert or update a segment record."""
        payload_json = json.dumps(record.payload, separators=(",", ":"), sort_keys=True)

        await asyncio.to_thread(
            self._execute_write,
            """
            INSERT INTO uploaded_segments (
                object_key,
                edge_id,
                camera_id,
                event_ts,
                size_bytes,
                sha256,
                content_type,
                storage,
                received_at,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(object_key) DO UPDATE SET
                edge_id=excluded.edge_id,
                camera_id=excluded.camera_id,
                event_ts=excluded.event_ts,
                size_bytes=excluded.size_bytes,
                sha256=excluded.sha256,
                content_type=excluded.content_type,
                storage=excluded.storage,
                received_at=excluded.received_at,
                payload_json=excluded.payload_json;
            """,
            (
                record.object_key,
                record.edge_id,
                record.camera_id,
                record.event_ts,
                record.size_bytes,
                record.sha256,
                record.content_type,
                record.storage,
                record.received_at,
                payload_json,
            ),
        )

    def _execute_write(self, statement: str, params: tuple[Any, ...]) -> None:
        conn = self._get_connection()
        try:
            conn.execute(statement, params)
            conn.commit()
        finally:
            conn.close()

    async def recent_segments(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recently received segments (descending)."""
        return await asyncio.to_thread(self._fetch_recent_segments, limit)

    def _fetch_recent_segments(self, limit: int) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT object_key, edge_id, camera_id, event_ts, size_bytes,
                       sha256, content_type, storage, received_at, payload_json
                FROM uploaded_segments
                ORDER BY received_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()
            results: List[Dict[str, Any]] = []
            for row in rows:
                payload = json.loads(row["payload_json"])
                results.append(
                    {
                        "object_key": row["object_key"],
                        "edge_id": row["edge_id"],
                        "camera_id": row["camera_id"],
                        "event_ts": row["event_ts"],
                        "size_bytes": row["size_bytes"],
                        "sha256": row["sha256"],
                        "content_type": row["content_type"],
                        "storage": row["storage"],
                        "received_at": row["received_at"],
                        "payload": payload,
                    }
                )
            return results
        finally:
            conn.close()

    async def stats(self) -> Dict[str, Any]:
        """Return aggregate statistics for health/metrics endpoints."""
        return await asyncio.to_thread(self._compute_stats)

    def _compute_stats(self) -> Dict[str, Any]:
        conn = self._get_connection()
        try:
            total_segments = conn.execute(
                "SELECT COUNT(*) FROM uploaded_segments"
            ).fetchone()[0]
            distinct_cameras = conn.execute(
                "SELECT COUNT(DISTINCT camera_id) FROM uploaded_segments"
            ).fetchone()[0]
            last_event_row = conn.execute(
                "SELECT event_ts FROM uploaded_segments ORDER BY event_ts DESC LIMIT 1"
            ).fetchone()
            last_event_ts = last_event_row[0] if last_event_row else None
            return {
                "total_segments": total_segments,
                "distinct_cameras": distinct_cameras,
                "last_event_ts": last_event_ts,
            }
        finally:
            conn.close()

    async def last_received_at(self) -> Optional[str]:
        """Return ISO timestamp of the last received segment, if any."""
        return await asyncio.to_thread(self._fetch_last_received_at)

    def _fetch_last_received_at(self) -> Optional[str]:
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT received_at FROM uploaded_segments ORDER BY received_at DESC LIMIT 1"
            ).fetchone()
            return row[0] if row else None
        finally:
            conn.close()


def build_segment_record(payload: Dict[str, Any]) -> SegmentRecord:
    """Create a SegmentRecord from a validated payload."""
    received_at = datetime.now(timezone.utc).isoformat()
    return SegmentRecord(
        object_key=payload["object_key"],
        edge_id=payload.get("edge_id", ""),
        camera_id=payload.get("camera_id", ""),
        event_ts=payload.get("ts_utc", received_at),
        size_bytes=int(payload.get("bytes", 0)),
        sha256=payload.get("sha256", ""),
        content_type=payload.get("content_type", "video/mp4"),
        storage=payload.get("storage", ""),
        received_at=received_at,
        payload=payload,
    )

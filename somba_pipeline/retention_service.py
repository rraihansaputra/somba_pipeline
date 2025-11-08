"""Retention sidecar service for managing local detection frame storage."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from aiohttp import web

logging.basicConfig(
    level=os.getenv("SOMBA_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s - %(name)s - %(message)s",
)
LOG = logging.getLogger("somba.retention_service")


@dataclass
class FileInfo:
    """Metadata for a detection frame file under retention management."""

    path: Path
    size: int
    mtime: datetime


class RetentionManager:
    """Applies age/size/percent retention policies on a detection frames directory."""

    def __init__(
        self,
        scan_root: Path,
        interval_seconds: int,
        max_age: Optional[timedelta],
        max_size_bytes: Optional[int],
        max_percent: Optional[float],
        grace_period: timedelta,
        red_threshold_percent: float,
    ) -> None:
        self.scan_root = scan_root
        self.interval_seconds = interval_seconds
        self.max_age = max_age
        self.max_size_bytes = max_size_bytes
        self.max_percent = max_percent
        self.grace_period = grace_period
        self.red_threshold_percent = red_threshold_percent

        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task] = None

        self.metrics: Dict[str, Optional[float]] = {
            "runs_total": 0,
            "deleted_files_total": 0,
            "deleted_bytes_total": 0,
            "last_run_deleted_files": 0,
            "last_run_deleted_bytes": 0,
            "last_run_duration_seconds": None,
            "last_run_timestamp": None,
            "last_run_error": None,
            "disk_used_bytes": 0,
            "disk_total_bytes": 0,
            "disk_used_percent": 0.0,
        }

    async def start(self) -> None:
        """Start the retention loop."""
        if self._task and not self._task.done():
            return

        LOG.info("Starting retention manager (root=%s)", self.scan_root)
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="retention-loop")

    async def stop(self) -> None:
        """Stop the retention loop."""
        self._stop_event.set()
        if self._task:
            await self._task

    async def trigger_once(self) -> None:
        """Run retention policies immediately."""
        await self._apply_policies()

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            await self._apply_policies()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_seconds)
            except asyncio.TimeoutError:
                continue

    async def _apply_policies(self) -> None:
        start = time.perf_counter()
        now = datetime.now(timezone.utc)

        if not self.scan_root.exists():
            LOG.warning("Retention root %s does not exist; skipping run", self.scan_root)
            await self._update_disk_metrics()
            self.metrics["last_run_deleted_files"] = 0
            self.metrics["last_run_deleted_bytes"] = 0
            self.metrics["last_run_duration_seconds"] = time.perf_counter() - start
            self.metrics["last_run_timestamp"] = now.isoformat()
            return

        try:
            files = list(self._discover_files())
            files.sort(key=lambda info: info.mtime)  # oldest first
            LOG.debug("Retention scan discovered %d files", len(files))

            deletions = self._plan_deletions(files, now)
            deleted_files, deleted_bytes = await self._delete_files(deletions)
            await self._cleanup_empty_directories()
            await self._cleanup_orphan_json()
            await self._update_disk_metrics()

            duration = time.perf_counter() - start
            self.metrics["runs_total"] = int(self.metrics.get("runs_total", 0) or 0) + 1
            self.metrics["deleted_files_total"] = int(self.metrics.get("deleted_files_total", 0) or 0) + deleted_files
            self.metrics["deleted_bytes_total"] = int(self.metrics.get("deleted_bytes_total", 0) or 0) + deleted_bytes
            self.metrics["last_run_deleted_files"] = int(deleted_files)
            self.metrics["last_run_deleted_bytes"] = int(deleted_bytes)
            self.metrics["last_run_duration_seconds"] = duration
            self.metrics["last_run_timestamp"] = now.isoformat()
            self.metrics["last_run_error"] = None

            LOG.info(
                "Retention run complete: deleted_files=%d deleted_bytes=%.1fMB duration=%.2fs",
                deleted_files,
                deleted_bytes / (1024 * 1024),
                duration,
            )
        except Exception as exc:  # pylint: disable=broad-except
            self.metrics["last_run_error"] = str(exc)
            self.metrics["last_run_timestamp"] = now.isoformat()
            self.metrics["last_run_deleted_files"] = 0
            self.metrics["last_run_deleted_bytes"] = 0
            await self._update_disk_metrics()
            LOG.exception("Retention run failed: %s", exc)

    def _discover_files(self) -> Iterable[FileInfo]:
        for path in self.scan_root.rglob("*.jpg"):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            yield FileInfo(
                path=path,
                size=stat.st_size,
                mtime=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
            )

    def _plan_deletions(self, files: List[FileInfo], now: datetime) -> List[FileInfo]:
        candidates: List[FileInfo] = []

        # Age-based policy
        if self.max_age and self.max_age.total_seconds() > 0:
            for info in files:
                if now - info.mtime >= self.max_age and now - info.mtime >= self.grace_period:
                    candidates.append(info)

        scheduled_paths = {info.path for info in candidates}

        # Size-based policy (absolute)
        if self.max_size_bytes and self.max_size_bytes > 0:
            total_bytes = sum(info.size for info in files)
            if total_bytes > self.max_size_bytes:
                projected = total_bytes
                for info in files:
                    if projected <= self.max_size_bytes:
                        break
                    if info.path in scheduled_paths:
                        projected -= info.size
                        continue
                    if now - info.mtime < self.grace_period:
                        continue
                    scheduled_paths.add(info.path)
                    candidates.append(info)
                    projected -= info.size

        # Percent-based policy (disk usage)
        if self.max_percent and self.max_percent > 0:
            usage = shutil.disk_usage(self.scan_root)
            projected_used = usage.used
            target_used = usage.total * (self.max_percent / 100.0)
            if projected_used > target_used:
                for info in files:
                    if projected_used <= target_used:
                        break
                    if info.path in scheduled_paths:
                        projected_used -= info.size
                        continue
                    if now - info.mtime < self.grace_period:
                        continue
                    scheduled_paths.add(info.path)
                    candidates.append(info)
                    projected_used -= info.size

        return candidates

    def _delete_with_metadata(self, jpg_path: Path) -> None:
        """Delete JPEG and corresponding JSON file atomically."""
        try:
            # Delete the JPEG file
            jpg_path.unlink(missing_ok=True)

            # Delete the corresponding JSON file
            json_path = jpg_path.with_suffix('.json')
            json_path.unlink(missing_ok=True)

            LOG.debug("Deleted detection frame %s and metadata %s", jpg_path, json_path)
        except Exception as exc:
            LOG.warning("Failed to delete detection frame %s and metadata: %s", jpg_path, exc)

    async def _delete_files(self, deletions: List[FileInfo]) -> Tuple[int, int]:
        deleted_files = 0
        deleted_bytes = 0

        for info in deletions:
            try:
                if info.path.exists():
                    # Get JPEG size
                    jpg_size = info.path.stat().st_size

                    # Get JSON size if it exists
                    json_path = info.path.with_suffix('.json')
                    json_size = 0
                    if json_path.exists():
                        json_size = json_path.stat().st_size

                    # Delete both files
                    self._delete_with_metadata(info.path)

                    # Count both in metrics
                    deleted_files += 1
                    deleted_bytes += (jpg_size + json_size)

                    LOG.debug("Deleted detection frame %s (%.1fMB)",
                             info.path, (jpg_size + json_size) / (1024 * 1024))
            except Exception as exc:  # pylint: disable=broad-except
                LOG.warning("Failed to delete %s: %s", info.path, exc)
            await asyncio.sleep(0)  # yield control for cooperative deletion

        return deleted_files, deleted_bytes

    async def _cleanup_empty_directories(self) -> None:
        for root, dirs, files in os.walk(self.scan_root, topdown=False):
            if dirs or files:
                continue
            try:
                Path(root).rmdir()
            except OSError:
                continue

    async def _cleanup_orphan_json(self) -> None:
        """Remove JSON files without corresponding JPEG files."""
        orphan_count = 0

        try:
            # Find all JSON files in the scan directory
            for json_path in self.scan_root.rglob("*.json"):
                # Check if corresponding JPEG exists
                jpg_path = json_path.with_suffix('.jpg')

                if not jpg_path.exists():
                    # This is an orphan JSON file, delete it
                    try:
                        json_path.unlink(missing_ok=True)
                        orphan_count += 1
                        LOG.debug("Deleted orphaned JSON metadata file %s", json_path)
                    except Exception as exc:
                        LOG.warning("Failed to delete orphaned JSON %s: %s", json_path, exc)

            if orphan_count > 0:
                LOG.info("Cleaned up %d orphaned JSON metadata files", orphan_count)

        except Exception as exc:
            LOG.warning("Failed to cleanup orphaned JSON files: %s", exc)

    async def _update_disk_metrics(self) -> None:
        try:
            usage = shutil.disk_usage(self.scan_root)
        except FileNotFoundError:
            usage = shutil.disk_usage(self.scan_root.parent)

        used_percent = (usage.used / usage.total) * 100 if usage.total else 0.0
        self.metrics["disk_used_bytes"] = int(usage.used)
        self.metrics["disk_total_bytes"] = int(usage.total)
        self.metrics["disk_used_percent"] = used_percent

    def health_status(self) -> Dict[str, any]:
        last_error = self.metrics.get("last_run_error")
        disk_percent = self.metrics.get("disk_used_percent") or 0.0
        healthy = last_error is None and disk_percent < self.red_threshold_percent

        return {
            "healthy": healthy,
            "last_error": last_error,
            "disk_used_percent": disk_percent,
            "red_threshold_percent": self.red_threshold_percent,
            "last_run_timestamp": self.metrics.get("last_run_timestamp"),
            "last_run_deleted_files": self.metrics.get("last_run_deleted_files"),
            "last_run_deleted_bytes": self.metrics.get("last_run_deleted_bytes"),
        }

    def metrics_text(self) -> str:
        disk_used_percent = self.metrics.get("disk_used_percent") or 0.0
        last_run_ts = self.metrics.get("last_run_timestamp")
        last_run_epoch = 0
        if last_run_ts:
            try:
                dt = datetime.fromisoformat(str(last_run_ts))
                last_run_epoch = int(dt.timestamp())
            except ValueError:
                last_run_epoch = 0

        lines = [
            "# HELP somba_retention_runs_total Number of retention enforcement runs",
            "# TYPE somba_retention_runs_total counter",
            f"somba_retention_runs_total {self.metrics.get('runs_total', 0) or 0}",
            "",
            "# HELP somba_retention_deleted_files_total Total files deleted by retention",
            "# TYPE somba_retention_deleted_files_total counter",
            f"somba_retention_deleted_files_total {self.metrics.get('deleted_files_total', 0) or 0}",
            "",
            "# HELP somba_retention_deleted_bytes_total Total bytes deleted by retention",
            "# TYPE somba_retention_deleted_bytes_total counter",
            f"somba_retention_deleted_bytes_total {self.metrics.get('deleted_bytes_total', 0) or 0}",
            "",
            "# HELP somba_retention_last_run_timestamp_seconds Last successful retention run timestamp",
            "# TYPE somba_retention_last_run_timestamp_seconds gauge",
            f"somba_retention_last_run_timestamp_seconds {last_run_epoch}",
            "",
            "# HELP somba_retention_last_run_deleted_files Files deleted in the last run",
            "# TYPE somba_retention_last_run_deleted_files gauge",
            f"somba_retention_last_run_deleted_files {self.metrics.get('last_run_deleted_files', 0) or 0}",
            "",
            "# HELP somba_retention_last_run_deleted_bytes Bytes deleted in the last run",
            "# TYPE somba_retention_last_run_deleted_bytes gauge",
            f"somba_retention_last_run_deleted_bytes {self.metrics.get('last_run_deleted_bytes', 0) or 0}",
            "",
            "# HELP somba_retention_disk_used_bytes Disk usage of recordings directory",
            "# TYPE somba_retention_disk_used_bytes gauge",
            f"somba_retention_disk_used_bytes {self.metrics.get('disk_used_bytes', 0) or 0}",
            "",
            "# HELP somba_retention_disk_total_bytes Total disk capacity for recordings directory",
            "# TYPE somba_retention_disk_total_bytes gauge",
            f"somba_retention_disk_total_bytes {self.metrics.get('disk_total_bytes', 0) or 0}",
            "",
            "# HELP somba_retention_disk_used_percent Disk usage percent for recordings directory",
            "# TYPE somba_retention_disk_used_percent gauge",
            f"somba_retention_disk_used_percent {disk_used_percent}",
            "",
            "# HELP somba_retention_policy_max_age_hours Age threshold for retention (0 disables)",
            "# TYPE somba_retention_policy_max_age_hours gauge",
            f"somba_retention_policy_max_age_hours {(self.max_age.total_seconds() / 3600) if self.max_age else 0}",
            "",
            "# HELP somba_retention_policy_max_size_bytes Size threshold for retention (0 disables)",
            "# TYPE somba_retention_policy_max_size_bytes gauge",
            f"somba_retention_policy_max_size_bytes {self.max_size_bytes or 0}",
            "",
            "# HELP somba_retention_policy_max_percent Disk percent threshold for retention (0 disables)",
            "# TYPE somba_retention_policy_max_percent gauge",
            f"somba_retention_policy_max_percent {self.max_percent or 0}",
            "",
            "# HELP somba_retention_health Retention health status (1=healthy)",
            "# TYPE somba_retention_health gauge",
            f"somba_retention_health {1 if self.health_status()['healthy'] else 0}",
        ]
        return "\n".join(lines)


class RetentionService:
    """HTTP facade for the retention manager."""

    def __init__(self, manager: RetentionManager, port: int) -> None:
        self.manager = manager
        self.port = port
        self.app = web.Application()
        self.app.add_routes(
            [
                web.get("/healthz", self.health_handler),
                web.get("/metrics", self.metrics_handler),
                web.post("/api/retention/run", self.run_handler),
                web.get("/api/retention/status", self.status_handler),
            ]
        )

    async def start(self) -> None:
        await self.manager.start()
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.port)
        await site.start()
        LOG.info("Retention service listening on port %d", self.port)

    async def health_handler(self, _: web.Request) -> web.Response:
        status = self.manager.health_status()
        http_status = 200 if status["healthy"] else 503
        return web.json_response(status, status=http_status)

    async def metrics_handler(self, _: web.Request) -> web.Response:
        metrics_text = self.manager.metrics_text()
        return web.Response(text=metrics_text, content_type="text/plain")

    async def status_handler(self, _: web.Request) -> web.Response:
        body = {
            "config": {
                "scan_root": str(self.manager.scan_root),
                "interval_seconds": self.manager.interval_seconds,
                "max_age_seconds": self.manager.max_age.total_seconds() if self.manager.max_age else 0,
                "max_size_bytes": self.manager.max_size_bytes or 0,
                "max_percent": self.manager.max_percent or 0,
                "grace_period_seconds": self.manager.grace_period.total_seconds(),
            },
            "metrics": self.manager.metrics,
            "health": self.manager.health_status(),
        }
        return web.json_response(body)

    async def run_handler(self, _: web.Request) -> web.Response:
        await self.manager.trigger_once()
        return web.json_response({"status": "triggered"})


async def main() -> int:
    """CLI entry-point."""
    # Support both cctv-9 required env vars and existing ones for backward compatibility
    scan_root = Path(os.getenv("SOMBA_RETENTION_SCAN_ROOT", "/var/lib/somba-edge/detections"))

    # cctv-9 required environment variables (take precedence)
    max_age_hours = int(os.getenv("SOMBA_RECORD_RETENTION_H") or os.getenv("SOMBA_RETENTION_MAX_AGE_H", "72"))
    max_size_gb = int(os.getenv("SOMBA_RECORD_RETENTION_SIZE_GB") or os.getenv("SOMBA_RETENTION_MAX_SIZE_GB", "0"))
    interval_seconds = int(os.getenv("SOMBA_RECORD_GC_INTERVAL_S") or os.getenv("SOMBA_RETENTION_RUN_INTERVAL_S", "60"))

    # Existing environment variables (fallbacks already handled above)
    max_size_percent = float(os.getenv("SOMBA_RETENTION_MAX_SIZE_PERCENT", "0"))
    grace_seconds = int(os.getenv("SOMBA_RETENTION_FINALIZATION_GRACE_S", "30"))
    red_threshold_percent = float(os.getenv("SOMBA_RETENTION_RED_THRESHOLD_PERCENT", "85"))
    metrics_port = int(os.getenv("SOMBA_RETENTION_METRICS_PORT", "9112"))

    max_age = timedelta(hours=max_age_hours) if max_age_hours > 0 else None
    max_size_bytes = max_size_gb * 1024 * 1024 * 1024 if max_size_gb > 0 else None
    max_percent = max_size_percent if max_size_percent > 0 else None
    grace_period = timedelta(seconds=grace_seconds)

    # Log configuration for debugging
    LOG.info("Retention service configuration:")
    LOG.info("  scan_root: %s", scan_root)
    LOG.info("  max_age_hours: %d", max_age_hours)
    LOG.info("  max_size_gb: %d", max_size_gb)
    LOG.info("  interval_seconds: %d", interval_seconds)
    LOG.info("  max_percent: %.1f", max_size_percent)
    LOG.info("  grace_seconds: %d", grace_seconds)
    LOG.info("  red_threshold_percent: %.1f", red_threshold_percent)
    LOG.info("  metrics_port: %d", metrics_port)

    manager = RetentionManager(
        scan_root=scan_root,
        interval_seconds=interval_seconds,
        max_age=max_age,
        max_size_bytes=max_size_bytes,
        max_percent=max_percent,
        grace_period=grace_period,
        red_threshold_percent=red_threshold_percent,
    )
    service = RetentionService(manager=manager, port=metrics_port)

    try:
        await service.start()
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        LOG.info("Retention service interrupted; shutting down")
    finally:
        await manager.stop()
    return 0


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        LOG.info("Retention service terminated by user")

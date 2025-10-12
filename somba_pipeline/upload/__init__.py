"""
SOMBA Upload Module

This module provides upload functionality for recorded video segments.
It includes producers that enqueue upload requests based on inference events,
and workers that process uploads using rclone with throttling and retries.
"""

from .producer import UploadProducer
from .worker import UploadWorker

__all__ = ["UploadProducer", "UploadWorker"]
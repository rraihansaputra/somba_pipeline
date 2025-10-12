"""
SOMBA Edge Recorder Module

This module provides monitoring and management for go2rtc recording functionality.
It tracks segment creation, disk usage, and provides metrics for the edge gateway.
"""

from .monitor import RecordingMonitor

__all__ = ["RecordingMonitor"]
"""
SOMBA Segment Indexer Module

This module provides SQLite-based indexing of recorded video segments.
It maintains a map of minute → file path for quick lookups and upload deduplication.
"""

from .indexer import SegmentIndexer
from .database import SegmentDatabase

__all__ = ["SegmentIndexer", "SegmentDatabase"]
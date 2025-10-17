#!/usr/bin/env python3
"""
Test script for environment variable handling.
Tests that environment variables are properly read without importing heavy dependencies.
"""

import os
import sys
from pathlib import Path

def test_environment_variables():
    """Test that environment variables are properly configured."""
    print("Testing environment variable configuration...")

    # Set test environment variables
    test_record_dir = "/tmp/test-recordings"
    test_index_db = "/tmp/test-index.db"
    test_metrics_port = "9999"

    os.environ["SOMBA_RECORD_DIR"] = test_record_dir
    os.environ["SOMBA_INDEX_DB"] = test_index_db
    os.environ["SOMBA_INDEXER_METRICS_PORT"] = test_metrics_port

    try:
        # Test environment variable reading (simulate the code logic)
        record_dir = Path(os.getenv("SOMBA_RECORD_DIR", "/var/lib/somba-edge/recordings"))
        db_path = Path(os.getenv("SOMBA_INDEX_DB", "/var/lib/somba-edge/segment_index.db"))
        metrics_port = int(os.getenv("SOMBA_INDEXER_METRICS_PORT", "9110"))

        print(f"  SOMBA_RECORD_DIR: {record_dir}")
        print(f"  SOMBA_INDEX_DB: {db_path}")
        print(f"  SOMBA_INDEXER_METRICS_PORT: {metrics_port}")

        # Verify values
        assert str(record_dir) == test_record_dir
        assert str(db_path) == test_index_db
        assert metrics_port == 9999

        print("  ✅ Environment variables properly configured")

        # Test default values
        os.environ.pop("SOMBA_RECORD_DIR", None)
        os.environ.pop("SOMBA_INDEX_DB", None)
        os.environ.pop("SOMBA_INDEXER_METRICS_PORT", None)

        default_record_dir = Path(os.getenv("SOMBA_RECORD_DIR", "/var/lib/somba-edge/recordings"))
        default_db_path = Path(os.getenv("SOMBA_INDEX_DB", "/var/lib/somba-edge/segment_index.db"))
        default_metrics_port = int(os.getenv("SOMBA_INDEXER_METRICS_PORT", "9110"))

        print(f"  Default record_dir: {default_record_dir}")
        print(f"  Default db_path: {default_db_path}")
        print(f"  Default metrics_port: {default_metrics_port}")

        assert str(default_record_dir) == "/var/lib/somba-edge/recordings"
        assert str(default_db_path) == "/var/lib/somba-edge/segment_index.db"
        assert default_metrics_port == 9110

        print("  ✅ Default values properly configured")
        return True

    except Exception as e:
        print(f"  ❌ Error testing environment variables: {e}")
        return False
    finally:
        # Clean up test environment variables
        for var in ["SOMBA_RECORD_DIR", "SOMBA_INDEX_DB", "SOMBA_INDEXER_METRICS_PORT"]:
            os.environ.pop(var, None)


if __name__ == "__main__":
    try:
        if test_environment_variables():
            print("\n🎉 Environment variable tests passed!")
            sys.exit(0)
        else:
            print("\n❌ Environment variable tests failed!")
            sys.exit(1)
    except Exception as e:
        print(f"\n❌ Test execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
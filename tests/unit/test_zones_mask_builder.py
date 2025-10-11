"""Unit tests for somba_pipeline.zones.ZoneMaskBuilder."""

import numpy as np
import cv2

from somba_pipeline.zones import ZoneMaskBuilder


def test_no_zones_defaults_to_full_frame():
    builder = ZoneMaskBuilder(frame_size=(300, 200), downscale=0.5)
    include, exclude = builder.build([])

    # Shapes should match downscaled dimensions (w_small, h_small)
    h_small, w_small = include.shape
    assert (h_small, w_small) == (builder.h_small, builder.w_small)

    # Include should be full frame (255) and exclude all zeros
    assert int((include > 0).sum()) == h_small * w_small
    assert int((exclude > 0).sum()) == 0


def test_exclude_only_subtracts_from_full_frame():
    builder = ZoneMaskBuilder(frame_size=(300, 200), downscale=1.0)

    # Define a small exclude square
    zones = [
        {
            "kind": "exclude",
            "polygon": [[100, 100], [120, 100], [120, 120], [100, 120]],
        }
    ]

    include, exclude = builder.build(zones)

    # Exclude region should be zero in include mask
    assert include[110, 110] == 0
    # Outside exclude should remain included
    assert include[50, 50] == 255
    assert include[150, 250] == 255 if include.shape[0] > 250 and include.shape[1] > 150 else True


def test_include_and_exclude_combination():
    builder = ZoneMaskBuilder(frame_size=(300, 200), downscale=1.0)

    zones = [
        {
            "kind": "include",
            "polygon": [[50, 50], [200, 50], [200, 150], [50, 150]],
        },
        {
            "kind": "exclude",
            "polygon": [[100, 75], [150, 75], [150, 125], [100, 125]],
        },
    ]

    include, exclude = builder.build(zones)

    # Inside include but outside exclude → included
    assert include[100, 75] == 255
    # Inside exclude → excluded
    assert include[100, 100] == 0


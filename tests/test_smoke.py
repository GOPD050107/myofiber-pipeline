"""Smoke tests for pieces that don't require a GPU or real data:
- CED pipeline on a synthetic "packed circles" image (stands in for myofibers).
- Tiling + stitching round-trip on a synthetic label image.
- Shape/texture feature extraction and the evaluation metrics.

Not exhaustive unit tests — these exist to catch import/wiring errors and
obviously-wrong output shapes before the user runs the pipeline on real data.
"""
from __future__ import annotations

import numpy as np
import pytest
from skimage.draw import disk

from myofiber_seg.config import load_config
from myofiber_seg import ced_pipeline
from myofiber_seg.io_utils import stitch_label_tiles, tile_image
from myofiber_seg.shape_features import compute_shape_features
from myofiber_seg.texture_features import compute_texture_features
from myofiber_seg.evaluation import summarize_method


def _synthetic_fiber_image(size=400, n_fibers_per_side=6, radius=25, seed=0):
    """A grid of packed circles on a pale background, with a thin darker ring
    between circles (endomysium) and a background/interspace triangle where
    the circles don't quite meet — reasonably CED-pipeline-shaped input."""
    rng = np.random.default_rng(seed)
    background = np.full((size, size, 3), 235, dtype=np.uint8)  # pale H&E background
    label_image = np.zeros((size, size), dtype=np.int32)

    spacing = size // (n_fibers_per_side + 1)
    label = 1
    for i in range(1, n_fibers_per_side + 1):
        for j in range(1, n_fibers_per_side + 1):
            cy = i * spacing + rng.integers(-3, 4)
            cx = j * spacing + rng.integers(-3, 4)
            r = radius + rng.integers(-4, 5)
            rr, cc = disk((cy, cx), r, shape=(size, size))
            background[rr, cc] = [200, 100, 150]  # eosinophilic pink fiber interior
            label_image[rr, cc] = label
            label += 1
    return background, label_image


def test_ced_segments_synthetic_fibers():
    config = load_config()
    image_rgb, _gt_labels = _synthetic_fiber_image()

    labels = ced_pipeline.segment(image_rgb, config, clear_image_border=False)

    assert labels.shape == image_rgb.shape[:2]
    assert labels.dtype == np.int32
    # Should find *some* distinct fiber-like regions, not zero and not one
    # giant blob covering everything.
    n_objects = len(np.unique(labels)) - 1
    assert 1 <= n_objects <= 60


def test_tiling_round_trip_no_seam_duplication():
    size = 300
    tile_size, overlap = 128, 32
    image = np.zeros((size, size, 3), dtype=np.uint8)
    gt_label_image = np.zeros((size, size), dtype=np.int32)

    rr, cc = disk((150, 150), 40, shape=(size, size))
    gt_label_image[rr, cc] = 1  # one object straddling multiple tile boundaries

    tiles = tile_image(image, tile_size=tile_size, overlap=overlap)
    assert len(tiles) > 1

    tile_labels = []
    for tile in tiles:
        local = gt_label_image[tile.y0 : tile.y0 + tile.array.shape[0], tile.x0 : tile.x0 + tile.array.shape[1]]
        tile_labels.append((tile, local.copy()))

    stitched = stitch_label_tiles(tile_labels, full_shape=(size, size), overlap=overlap)

    stitched_area = (stitched > 0).sum()
    gt_area = (gt_label_image > 0).sum()
    # No seam duplication/loss: reconstructed area should closely match ground truth.
    assert abs(stitched_area - gt_area) / gt_area < 0.05
    # The object should not have been split into many spurious fragments.
    assert len(np.unique(stitched)) - 1 <= 3


def test_shape_and_texture_features_and_evaluation():
    config = load_config()
    image_rgb, gt_labels = _synthetic_fiber_image(n_fibers_per_side=3)
    gray = image_rgb.mean(axis=-1) / 255.0

    shape_df = compute_shape_features(gt_labels, config)
    texture_df = compute_texture_features(gray, gt_labels)

    assert len(shape_df) == gt_labels.max()
    assert len(texture_df) == gt_labels.max()
    assert {"area_um2", "feret_min_um", "feret_max_um", "aspect_ratio"}.issubset(shape_df.columns)
    assert {"interior_mean_intensity", "interior_vs_background_ratio"}.issubset(texture_df.columns)

    # A perfect self-comparison should score as a perfect segmentation.
    metrics = summarize_method(
        gt_labels, gt_labels, iou_threshold=0.5, diameter_fn=lambda r: r.axis_minor_length
    )
    assert metrics["f1_score"] == pytest.approx(1.0)
    assert metrics["diameter_rmse"] == pytest.approx(0.0)
    assert metrics["fragmentation"] == pytest.approx(0.0)
    assert metrics["congealment"] == pytest.approx(0.0)


def test_balanced_subsample_equalizes_mouse_contribution():
    import pandas as pd
    from myofiber_seg.morphometrics import balanced_subsample

    df = pd.DataFrame(
        {
            "mouse_id": ["A"] * 50 + ["B"] * 10 + ["C"] * 30,
            "value": np.arange(90),
        }
    )
    balanced = balanced_subsample(df, group_col="mouse_id", seed=1)
    counts = balanced.groupby("mouse_id").size()
    assert counts.nunique() == 1
    assert counts.iloc[0] == 10  # smallest group (B) sets the target

    with pytest.raises(ValueError):
        balanced_subsample(df, group_col="mouse_id", n=20, seed=1)

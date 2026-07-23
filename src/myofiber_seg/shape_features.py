"""Per-mask shape descriptors used both for morphometrics and for the
cross-sectional / longitudinal / non-fiber classifier.

Cross-sectional myofibers are roughly polygonal/round; longitudinal (grazing
or obliquely-cut) fibers are long thin streaks. The aspect ratio, circularity,
and min/max Feret diameter below are exactly the features that separate the
two, following the "minor axis is least affected by oblique sectioning"
observation in Strange et al. (Methods -> Morphometric measures).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from skimage import measure

from myofiber_seg.config import PipelineConfig


def _min_feret_diameter_px(coords: np.ndarray) -> float:
    """Minimum Feret diameter (width of the minimum-area bounding rectangle),
    computed via rotating calipers (cv2.minAreaRect) — the same definition
    QuPath uses for "min diameter" in Reinbigler et al.
    """
    # coords: (row, col) pixel coordinates of the region; cv2 expects (x, y).
    points = coords[:, ::-1].astype(np.float32)
    if len(points) < 3:
        return 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(points)
    return float(min(w, h))


def _max_feret_diameter_px(coords: np.ndarray) -> float:
    points = coords[:, ::-1].astype(np.float32)
    if len(points) < 3:
        return 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(points)
    hull = cv2.convexHull(points)
    if len(hull) < 2:
        return float(max(w, h))
    hull = hull.reshape(-1, 2)
    dists = np.sqrt(((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1))
    return float(dists.max())


def compute_shape_features(label_image: np.ndarray, config: PipelineConfig) -> pd.DataFrame:
    """Compute per-object shape features for every labeled region.

    Returns a DataFrame indexed by `label` with both pixel- and
    micron-calibrated columns.
    """
    records = []
    for region in measure.regionprops(label_image):
        area_px = region.area
        perimeter_px = region.perimeter if region.perimeter > 0 else 1.0
        circularity = float(4 * np.pi * area_px / (perimeter_px**2))
        major_px = region.axis_major_length
        minor_px = region.axis_minor_length
        aspect_ratio = float(minor_px / major_px) if major_px > 0 else 0.0

        feret_min_px = _min_feret_diameter_px(region.coords)
        feret_max_px = _max_feret_diameter_px(region.coords)

        records.append(
            {
                "label": region.label,
                "centroid_row": region.centroid[0],
                "centroid_col": region.centroid[1],
                "area_px": area_px,
                "area_um2": config.um_sq(area_px),
                "perimeter_px": perimeter_px,
                "eccentricity": region.eccentricity,
                "solidity": region.solidity,
                "extent": region.extent,
                "circularity": circularity,
                "major_axis_um": config.um(major_px),
                "minor_axis_um": config.um(minor_px),
                "aspect_ratio": aspect_ratio,
                "feret_min_um": config.um(feret_min_px),
                "feret_max_um": config.um(feret_max_px),
                "bbox": region.bbox,
            }
        )
    return pd.DataFrame.from_records(records).set_index("label") if records else pd.DataFrame()

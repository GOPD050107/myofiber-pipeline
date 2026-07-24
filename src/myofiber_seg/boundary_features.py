"""Per-object boundary-support: the check that catches fabricated fibers in
low/no-contrast image regions.

Watershed has to assign a label to every pixel of `fiber_mask`, even in a
patch with no real endomysium signal (a vessel/nerve region, a
longitudinally-cut area, or just weak staining) — it will confidently carve
out geometrically- and color-plausible "fibers" there anyway, seeded from
whatever shallow noise happens to survive h-maxima suppression. Neither the
shape filter nor the color filter catches this, because a fabricated split
inside real tissue still looks like tissue.

What it does NOT have is a real boundary underneath its edges. This module
measures that directly: for each object, dilate its mask by a couple of
pixels and check what fraction of that immediate surrounding ring is actual
detected boundary-mask pixels (`classical_pipeline.compute_boundary_mask`).
Measured on real data (see the conversation that added this module): fibers
in validated-good images scored 0.79-0.94 median boundary support; fibers
from two flagged-bad images scored 0.23-0.47 — a clean, non-overlapping gap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import regionprops
from skimage.morphology import dilation, disk


def compute_boundary_support(
    label_image: np.ndarray, boundary_mask: np.ndarray, ring_radius: int = 2
) -> pd.DataFrame:
    """Per-label fraction of the immediate surrounding ring that is
    boundary-mask-positive. 1.0 = edge fully supported by detected
    boundary; 0.0 = edge has no boundary signal underneath it at all."""
    records = []
    for region in regionprops(label_image):
        min_row, min_col, max_row, max_col = region.bbox
        pad = ring_radius + 1
        r0, r1 = max(0, min_row - pad), min(label_image.shape[0], max_row + pad)
        c0, c1 = max(0, min_col - pad), min(label_image.shape[1], max_col + pad)

        local_mask = label_image[r0:r1, c0:c1] == region.label
        local_boundary = boundary_mask[r0:r1, c0:c1]

        ring = dilation(local_mask, disk(ring_radius)) & ~local_mask
        support = float(local_boundary[ring].mean()) if ring.sum() else 0.0

        records.append({"label": region.label, "boundary_support_fraction": support})
    return pd.DataFrame.from_records(records).set_index("label") if records else pd.DataFrame()

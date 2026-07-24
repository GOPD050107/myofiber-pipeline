"""Per-image segmentability quality score for the classical thresholding
pipeline (`classical_pipeline.py`).

Individual myofiber-to-myofiber boundary contrast (endomysium) varies a lot
across real H&E scans — some images have crisp, closed polygonal outlines
around every fiber; others have boundaries so faint that a threshold-based
boundary mask fails to fully enclose individual fibers. When that happens,
the "interior" mask collapses into one giant connected blob spanning most of
the tissue, and a distance-transform/watershed step run on that blob
produces plausible-*looking* but fabricated polygons that don't correspond
to real cell walls — exactly the kind of result that must not be trusted or
silently pooled into real measurements.

`connectivity_score` is a cheap, transparent, purely classical proxy for
this failure mode: after thresholding candidate boundary pixels, how much of
the tissue's "interior" area is one single connected component? Close to 0
means the boundary network closes around individually-sized regions (good);
close to 1 means it does not (the watershed step downstream would be
fabricating shapes from noise, not from real boundaries).

This score is a heuristic for triage, not a certified quality gate — it is
meant to be reviewed visually (see `notebooks/qc_contact_sheet.ipynb` /
`scripts/build_qc_contact_sheet.py`), not applied as a silent automatic
cutoff.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.filters import threshold_otsu, gaussian
from skimage.measure import label, regionprops
from skimage.morphology import closing, disk


@dataclass
class QualityScore:
    largest_component_fraction: float  # 0 (good) .. 1 (bad): boundary network closing individual regions?
    plausible_fiber_coverage: float  # 0 (bad) .. ~1 (good): fraction of image covered by plausibly-sized, closed regions
    boundary_fraction: float
    threshold: float


def connectivity_score(
    image_rgb: np.ndarray,
    config,
    denoise_sigma: float = 1.2,
    closing_radius: int = 2,
    plausible_min_area_um2: float = 300.0,
    plausible_max_area_um2: float = 8000.0,
) -> QualityScore:
    """Score how trustworthy a threshold-based classical segmentation of
    this image is likely to be, from two complementary angles:

    - `largest_component_fraction`: after thresholding, how much of the
      candidate fiber interior is one single connected blob? Close to 1
      means the boundary network failed to close around individual fibers
      (they're still merged) — a distance-transform watershed on this would
      fabricate shapes from noise rather than following real cell walls.
    - `plausible_fiber_coverage`: fraction of the image covered by connected
      components whose area falls within a plausible physical size range for
      a mouse myofiber cross-section (~300-8000 um^2 by default). This is
      the metric that actually catches the case `largest_component_fraction`
      misses: a blank/low-texture image with no real fiber structure can
      *also* end up with a low largest-component fraction (fragmented by
      threshold noise rather than by real boundaries) while covering almost
      none of the image with plausibly-sized regions.

    Both are cheap classical proxies for triage, not a certified quality
    gate — review the contact sheet visually
    (`scripts/build_qc_contact_sheet.py`) rather than trusting either number
    blindly.
    """
    gray = image_rgb.mean(axis=-1) / 255.0
    denoised = gaussian(gray, sigma=denoise_sigma)
    threshold = float(threshold_otsu(denoised))
    boundary_mask = closing(denoised > threshold, disk(closing_radius))
    fiber_mask = ~boundary_mask

    labeled = label(fiber_mask)
    regions = regionprops(labeled)
    areas = [r.area for r in regions]
    total = fiber_mask.sum()
    largest = max(areas) if areas else 0

    min_area_px = config.area_px(plausible_min_area_um2)
    max_area_px = config.area_px(plausible_max_area_um2)
    plausible_area = sum(r.area for r in regions if min_area_px <= r.area <= max_area_px)

    return QualityScore(
        largest_component_fraction=float(largest / total) if total else 1.0,
        plausible_fiber_coverage=float(plausible_area / fiber_mask.size),
        boundary_fraction=float(boundary_mask.mean()),
        threshold=threshold,
    )

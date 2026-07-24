"""Classical threshold + distance-transform-peak-seeded watershed segmentation.

This is the method actually validated against this project's real images
(see `data/results/qc/*.png` and the conversation that produced them) — it
supersedes `ced_pipeline.py` (Strange et al. 2014) as the default classical
method for this dataset. Two things were empirically wrong with the CED
approach here, both confirmed by direct inspection of intermediate outputs
rather than assumption:

1. Stain deconvolution (`preprocess.separate_stains`, `rgb2hed`) suppresses
   the boundary signal on this staining rather than enhancing it — the
   endomysium here reads as pale/unstained, which stain unmixing treats as
   "neither stain" rather than "boundary." Plain grayscale preserves this
   signal much better. So this pipeline does NOT use `preprocess.py`'s stain
   separation.
2. CED's anisotropic diffusion, run for enough iterations to match the
   published parameters, over-smooths this dataset's real (already fairly
   subtle) boundary contrast into near-uniform noise — confirmed by
   measuring boundary-mask pixel fraction before/after (dropped from a
   plausible network down to <0.1% of pixels). Skipping CED and using a
   single mild Gaussian denoise instead preserves boundaries that Otsu can
   actually threshold.

A second, independent problem was in the *marker* strategy, not the
filtering: eroding the thresholded fiber mask to get watershed markers (as
in `ced_pipeline.py`, following Strange et al.) assumes the boundary network
is topologically closed around each fiber. On this dataset it usually is
not — small gaps let many fibers merge into one giant connected blob, which
erosion alone does not reliably split, and which `clear_border` then
silently discards (since the giant blob almost always touches the image
edge somewhere), leaving only the accidentally-isolated fragments.

Plain `peak_local_max` on the distance transform (an earlier version of
this function) fixed *that* but introduced two new, opposite failures
visible in the QC overlays: (a) myofibril striation texture inside a single
large fiber creates multiple close, shallow local maxima, so one real fiber
gets carved into several jagged pieces with non-biological internal seams;
(b) genuinely merged clusters got one blob so large it tripped the
`shape_filter` area ceiling and was discarded whole, silently deleting real
tissue coverage rather than just under-splitting it. `skimage.morphology.
h_maxima` fixes both by suppressing local maxima whose prominence (height
above the surrounding distance-transform saddle) is below `h` — shallow
texture-driven peaks disappear, while genuine peaks (one per fiber-sized
bulge, however merged the mask is) survive and each gets its own watershed
seed. This was confirmed by direct before/after visual comparison on
multiple real images, not assumed.

Boundary contrast still varies a lot image-to-image on this dataset (see
`quality.py` and the QC contact sheets) — critically, it also varies
*within* an image (a real vessel/nerve region or a longitudinally-cut patch
can sit right next to well-contrasted cross-sectional tissue). Watershed
still needs *some* seed for every pixel of `fiber_mask`, so in a low- or
no-contrast patch it will confidently carve out shapes that look like
fibers geometrically and color-wise but don't correspond to any real
boundary — confirmed by inspecting QC overlays from exactly this failure
mode (`data/results/csa_full/qc_overlays/{897-1,999-1}_overlay.png`, both
scattering plausible-looking polygons across visibly featureless/
longitudinally-striated tissue). Per-image quality gating can't fix this
(it's a per-region problem, not a per-image one) — `boundary_features.py`'s
`boundary_support_fraction` is the per-object check that catches it: a real
fiber's edge should mostly coincide with pixels this pipeline actually
flagged as boundary; a fabricated split usually does not.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import label
from skimage.morphology import closing, disk, h_maxima, remove_small_objects
from skimage.segmentation import clear_border, watershed

from myofiber_seg.config import PipelineConfig


def compute_boundary_mask(image_rgb: np.ndarray, config: PipelineConfig) -> np.ndarray:
    """The thresholded boundary mask this pipeline segments against —
    exposed separately so `boundary_features.py` can check individual
    object edges against it without recomputing/duplicating this logic."""
    params = config.classical_params_px()
    gray = image_rgb.mean(axis=-1) / 255.0
    denoised = gaussian(gray, sigma=params["denoise_sigma_px"])
    threshold = threshold_otsu(denoised)
    return closing(denoised > threshold, disk(params["closing_radius_px"]))


def segment(
    image_rgb: np.ndarray, config: PipelineConfig, clear_image_border: bool = True
) -> np.ndarray:
    """Segment candidate myofiber cross-sections. Returns an int32 label
    image (0 = background); does not itself decide which labels are "real"
    cross-sectional fibers — see `shape_filter.classify_and_filter` for the
    geometric+color+boundary-support acceptance step that runs after this.
    """
    params = config.classical_params_px()
    boundary_mask = compute_boundary_mask(image_rgb, config)
    fiber_mask = ~boundary_mask

    distance = ndi.distance_transform_edt(fiber_mask)
    peak_mask = h_maxima(distance, h=params["h_maxima_prominence_px"]) & fiber_mask
    markers = label(peak_mask)

    labels = watershed(-distance, markers, mask=fiber_mask)
    labels = remove_small_objects(labels, min_size=params["min_area_px"])
    if clear_image_border:
        labels = clear_border(labels)
    return labels.astype(np.int32)

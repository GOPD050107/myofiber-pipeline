"""H&E stain separation and contrast enhancement.

Strange et al. 2014 use non-negative matrix factorisation for stain
un-mixing. We use `skimage.color.rgb2hed` (the standard Ruifrok & Johnston
H&E deconvolution matrix) as a practical, dependency-light stand-in that
achieves the same goal — isolating the eosinophilic (fiber) signal from the
haematoxylin (nuclear) signal — without requiring a custom NMF solver.
"""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2hed
from skimage.exposure import equalize_adapthist, rescale_intensity


def separate_stains(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split an RGB H&E image into (hematoxylin, eosin) grayscale planes.

    Both returned arrays are float in [0, 1], rescaled per-image so the
    eosin plane's contrast is comparable across images regardless of
    absolute staining intensity.
    """
    hed = rgb2hed(image_rgb)
    hematoxylin = rescale_intensity(hed[..., 0], out_range=(0.0, 1.0))
    eosin = rescale_intensity(hed[..., 1], out_range=(0.0, 1.0))
    return hematoxylin, eosin


def enhance_contrast(gray: np.ndarray, clip_limit: float = 0.01) -> np.ndarray:
    """Adaptive histogram equalisation (CLAHE) to enhance myofibre boundaries,
    matching the pre-processing step used before CED filtering in Strange et al.
    """
    return equalize_adapthist(gray, clip_limit=clip_limit)


def to_uint8(gray: np.ndarray) -> np.ndarray:
    gray = rescale_intensity(gray, out_range=(0.0, 1.0))
    return (gray * 255).astype(np.uint8)


def preprocess_for_ced(image_rgb: np.ndarray) -> np.ndarray:
    """Full pre-processing chain from Strange et al.: stain separation ->
    eosin channel -> CLAHE. Returns a float [0, 1] grayscale image with
    enhanced fibre boundaries."""
    _, eosin = separate_stains(image_rgb)
    return enhance_contrast(eosin)

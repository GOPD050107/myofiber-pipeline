"""Per-mask texture and intensity descriptors.

Beyond standard GLCM texture (used generically to help tell fibrillar
longitudinal streaks from uniform cross-sections), this module adds features
specifically aimed at the interspace/perimysium-gap confuser flagged by the
user: the space between packed fibers can get segmented as its own blob and
looks superficially round, but its *interior* is pale background/connective
tissue rather than eosin-stained sarcoplasm. `interior_vs_background_ratio`,
`interior_intensity_std` ("hollowness"), and `low_intensity_fraction` are the
features meant to carry that distinction — shape alone does not reliably
separate a small true fiber from a gap blob bounded by real tissue edges.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops
from skimage.morphology import dilation, disk


GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")


def _glcm_features(gray_crop: np.ndarray, mask_crop: np.ndarray) -> dict:
    if gray_crop.size == 0 or mask_crop.sum() < 4:
        return {f"glcm_{p}": 0.0 for p in GLCM_PROPS}
    img = (gray_crop * 255).astype(np.uint8)
    img = np.where(mask_crop, img, 0)
    levels = 32
    quantized = (img.astype(np.float32) / 256 * levels).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)
    glcm = graycomatrix(
        quantized, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=levels, symmetric=True, normed=True,
    )
    return {f"glcm_{p}": float(np.mean(graycoprops(glcm, p))) for p in GLCM_PROPS}


def compute_texture_features(
    gray_image: np.ndarray, label_image: np.ndarray, background_ring_px: int = 6
) -> pd.DataFrame:
    """Compute per-object texture/intensity features.

    `gray_image` should be a float [0, 1] grayscale image (e.g. the eosin
    channel from `preprocess.separate_stains`) aligned with `label_image`.
    """
    records = []
    for region in regionprops(label_image, intensity_image=gray_image):
        min_row, min_col, max_row, max_col = region.bbox
        gray_crop = gray_image[min_row:max_row, min_col:max_col]
        mask_crop = region.image

        interior_intensity = gray_crop[mask_crop]
        interior_mean = float(interior_intensity.mean()) if interior_intensity.size else 0.0
        interior_std = float(interior_intensity.std()) if interior_intensity.size else 0.0

        ring = dilation(np.pad(mask_crop, background_ring_px), disk(background_ring_px))
        padded_gray = np.pad(gray_crop, background_ring_px, mode="edge")
        ring_only = ring & ~np.pad(mask_crop, background_ring_px)
        background_intensity = padded_gray[ring_only]
        background_mean = (
            float(background_intensity.mean()) if background_intensity.size else interior_mean
        )

        ratio = interior_mean / background_mean if background_mean > 1e-6 else 1.0
        low_intensity_fraction = (
            float((interior_intensity < 0.15).mean()) if interior_intensity.size else 0.0
        )

        glcm = _glcm_features(gray_crop, mask_crop)

        records.append(
            {
                "label": region.label,
                "interior_mean_intensity": interior_mean,
                "interior_intensity_std": interior_std,
                "background_mean_intensity": background_mean,
                "interior_vs_background_ratio": ratio,
                "low_intensity_fraction": low_intensity_fraction,
                **glcm,
            }
        )
    return pd.DataFrame.from_records(records).set_index("label") if records else pd.DataFrame()

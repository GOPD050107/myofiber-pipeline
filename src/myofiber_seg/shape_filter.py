"""Classical (non-ML) geometric + color acceptance filter for candidate
segmented objects.

`orientation_classifier.py` is the intended long-run solution for
cross_sectional / longitudinal / non_fiber discrimination, but it needs
QuPath-annotated ground truth to train on, which doesn't exist yet for this
dataset. Rather than run an untrained/unfit model, this module applies
plain, inspectable rules from `config.classical_filter` — shape (aspect
ratio, solidity, circularity, physical area bounds) plus one color rule
(`color_features.compute_color_features`) that rejects blood-vessel/nerve/
connective-tissue fragments the shape rules alone let through (see that
module's docstring for how the color threshold was derived from real data).
Every threshold is a named, documented number in `pipeline_config.yaml`, not
a black box, and every rejection is logged with which rule it failed so
results can be audited against the source images.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from myofiber_seg.config import PipelineConfig


def classify_shape_df(
    shape_df: pd.DataFrame,
    config: PipelineConfig,
    color_df: pd.DataFrame | None = None,
    boundary_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add an `accepted` bool and `reject_reason` column to a shape-feature
    table (as returned by `shape_features.compute_shape_features`), applying
    the classical geometric filter and, if supplied, the color filter
    (`color_features.compute_color_features`) and the boundary-support
    filter (`boundary_features.compute_boundary_support` — rejects
    fabricated splits in low/no-contrast regions; see that module's
    docstring). Does not touch the label image."""
    if shape_df.empty:
        # No candidate objects at all (e.g. a blank/no-signal image) --
        # nothing to classify, not an error.
        empty = shape_df.copy()
        empty["reject_reason"] = pd.Series(dtype=object)
        empty["accepted"] = pd.Series(dtype=bool)
        return empty

    f = config.classical_filter
    df = shape_df.copy()
    if color_df is not None:
        df = df.join(color_df, how="left")
    if boundary_df is not None:
        df = df.join(boundary_df, how="left")

    reasons = pd.Series([""] * len(df), index=df.index, dtype=object)
    reasons = np.where(df["area_um2"] < f["min_area_um2"], "area_too_small", reasons)
    reasons = np.where(df["area_um2"] > f["max_area_um2"], "area_too_large", reasons)
    reasons = np.where(
        (reasons == "") & (df["aspect_ratio"] < f["min_aspect_ratio"]), "too_elongated", reasons
    )
    reasons = np.where((reasons == "") & (df["solidity"] < f["min_solidity"]), "too_irregular", reasons)
    reasons = np.where(
        (reasons == "") & (df["circularity"] < f["min_circularity"]), "not_polygonal_enough", reasons
    )
    if "red_minus_blue" in df.columns:
        reasons = np.where(
            (reasons == "") & (df["red_minus_blue"] < f["min_red_minus_blue"]),
            "not_fiber_colored",
            reasons,
        )
    if "boundary_support_fraction" in df.columns:
        reasons = np.where(
            (reasons == "") & (df["boundary_support_fraction"] < f["min_boundary_support"]),
            "fabricated_no_real_boundary",
            reasons,
        )

    df["reject_reason"] = reasons
    df["accepted"] = df["reject_reason"] == ""
    return df


def filter_label_image(label_image: np.ndarray, classified_df: pd.DataFrame) -> np.ndarray:
    """Zero out every label not marked `accepted` in `classified_df`."""
    accepted_labels = classified_df.index[classified_df["accepted"]]
    filtered = np.where(np.isin(label_image, accepted_labels), label_image, 0)
    return filtered.astype(label_image.dtype)

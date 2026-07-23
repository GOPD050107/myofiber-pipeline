"""Orchestration: tie together segmentation, classification, and
morphometrics for a single image or a full cohort.

Cellpose requires GPU/`cellpose` (Colab-only); everything else here runs
locally on CPU.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from myofiber_seg import ced_pipeline, cellpose_pipeline
from myofiber_seg.config import PipelineConfig
from myofiber_seg.io_utils import load_tif
from myofiber_seg.orientation_classifier import (
    build_feature_matrix,
    filter_cross_sectional,
    predict,
)
from myofiber_seg.preprocess import separate_stains
from myofiber_seg.shape_features import compute_shape_features
from myofiber_seg.texture_features import compute_texture_features

Method = Literal["ced", "cellpose"]


def segment_image(
    image_rgb: np.ndarray, config: PipelineConfig, method: Method, pretrained_path: Optional[str] = None
) -> np.ndarray:
    if method == "ced":
        return ced_pipeline.segment(image_rgb, config)
    if method == "cellpose":
        return cellpose_pipeline.segment(image_rgb, config, pretrained_path=pretrained_path)
    raise ValueError(f"Unknown method {method!r}; expected 'ced' or 'cellpose'")


def extract_features(image_rgb: np.ndarray, label_image: np.ndarray, config: PipelineConfig) -> pd.DataFrame:
    """Shape + texture features for every labeled object, joined into one
    feature table ready for the orientation classifier."""
    _hematoxylin, eosin = separate_stains(image_rgb)
    shape_df = compute_shape_features(label_image, config)
    texture_df = compute_texture_features(eosin, label_image)
    return build_feature_matrix(shape_df, texture_df), shape_df


def classify_and_filter(
    image_rgb: np.ndarray, label_image: np.ndarray, config: PipelineConfig, classifier_model
) -> tuple[np.ndarray, pd.DataFrame]:
    """Run the orientation/non-fiber classifier and return (filtered label
    image containing only cross-sectional fibers, per-object class table)."""
    if label_image.max() == 0:
        return label_image, pd.DataFrame(columns=["predicted_class"])
    features, shape_df = extract_features(image_rgb, label_image, config)
    predicted_class = predict(classifier_model, features)
    filtered = filter_cross_sectional(label_image, predicted_class)
    result_table = shape_df.join(predicted_class)
    return filtered, result_table


def compute_morphometrics_for_image(
    image_path: str | Path,
    config: PipelineConfig,
    method: Method,
    classifier_model,
    mouse_metadata: Optional[dict] = None,
    pretrained_path: Optional[str] = None,
) -> pd.DataFrame:
    """End-to-end: load -> segment -> classify/filter -> per-fiber morphometrics
    table for one image, tagged with the supplied mouse metadata (genotype,
    diet, mouse_id, ...)."""
    image_rgb = load_tif(image_path)
    labels = segment_image(image_rgb, config, method=method, pretrained_path=pretrained_path)
    _filtered_labels, result_table = classify_and_filter(image_rgb, labels, config, classifier_model)

    fibers = result_table[result_table["predicted_class"] == "cross_sectional"].copy()
    fibers["image_path"] = str(image_path)
    if mouse_metadata:
        for key, value in mouse_metadata.items():
            fibers[key] = value
    return fibers.reset_index()


def run_cohort(
    sample_sheet: pd.DataFrame,
    config: PipelineConfig,
    method: Method,
    classifier_model,
    pretrained_path: Optional[str] = None,
) -> pd.DataFrame:
    """Run `compute_morphometrics_for_image` over every row of the sample
    sheet and concatenate into one fiber-level table, before any balanced
    subsampling (apply `morphometrics.balanced_subsample` on the result)."""
    all_fibers = []
    for _, row in sample_sheet.iterrows():
        image_path = config.raw_dir / row["filename"]
        fibers = compute_morphometrics_for_image(
            image_path,
            config,
            method=method,
            classifier_model=classifier_model,
            mouse_metadata=row.to_dict(),
            pretrained_path=pretrained_path,
        )
        all_fibers.append(fibers)
    return pd.concat(all_fibers, ignore_index=True) if all_fibers else pd.DataFrame()

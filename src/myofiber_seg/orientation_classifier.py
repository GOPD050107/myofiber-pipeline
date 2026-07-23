"""Trained classifier: cross_sectional / longitudinal / non_fiber.

Neither reference paper solves the cross-sectional-vs-longitudinal problem
directly (Reinbigler et al. flag long/oblique fiber shapes as an unsolved
failure mode in their Discussion). This classifier is trained on shape +
texture features (see `shape_features.py`, `texture_features.py`) extracted
from QuPath-annotated ground truth (see `notebooks/02_ground_truth_annotation.md`).

`non_fiber` deliberately covers both classic artifacts (vessels, tears, dust)
and interspace/perimysium gap blobs — the latter is the confuser the user
specifically flagged: the space between packed fibers can get segmented as
its own blob and superficially look like a small round fiber. Shape alone
does not reliably separate the two (both can be roughly round and bounded by
real tissue edges), which is why `interior_vs_background_ratio`,
`interior_intensity_std`, and `low_intensity_fraction` from
`texture_features.py` are included in the feature set — a gap blob's
"interior" is pale background/connective tissue, not eosin-stained
sarcoplasm.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report

from myofiber_seg.config import PipelineConfig

FEATURE_COLUMNS = [
    "area_um2",
    "eccentricity",
    "solidity",
    "extent",
    "circularity",
    "major_axis_um",
    "minor_axis_um",
    "aspect_ratio",
    "feret_min_um",
    "feret_max_um",
    "interior_mean_intensity",
    "interior_intensity_std",
    "interior_vs_background_ratio",
    "low_intensity_fraction",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
]


def build_feature_matrix(shape_df: pd.DataFrame, texture_df: pd.DataFrame) -> pd.DataFrame:
    """Join shape and texture feature tables on `label` and select the
    columns the classifier expects, in a stable order."""
    merged = shape_df.join(texture_df, how="inner")
    missing = [c for c in FEATURE_COLUMNS if c not in merged.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")
    return merged[FEATURE_COLUMNS]


def train(
    features: pd.DataFrame, labels: pd.Series, config: PipelineConfig
) -> tuple[RandomForestClassifier, str]:
    """Train the RandomForest classifier with stratified cross-validation,
    returning the fitted model (refit on all data) and a text report."""
    clf_cfg = config.classifier
    model = RandomForestClassifier(
        n_estimators=clf_cfg["n_estimators"],
        max_depth=clf_cfg["max_depth"],
        random_state=clf_cfg["random_state"],
        class_weight="balanced",
    )

    cv = StratifiedKFold(
        n_splits=clf_cfg["cv_folds"], shuffle=True, random_state=clf_cfg["random_state"]
    )
    cv_preds = cross_val_predict(model, features, labels, cv=cv)
    report = classification_report(labels, cv_preds, labels=clf_cfg["classes"])

    model.fit(features, labels)
    return model, report


def predict(model: RandomForestClassifier, features: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(features), index=features.index, name="predicted_class")


def save(model: RandomForestClassifier, path: str | Path) -> None:
    joblib.dump(model, path)


def load(path: str | Path) -> RandomForestClassifier:
    return joblib.load(path)


def filter_cross_sectional(label_image: np.ndarray, predicted_class: pd.Series) -> np.ndarray:
    """Zero out every labeled region not classified as `cross_sectional`,
    leaving only the fibers eligible for morphometric analysis."""
    keep_labels = predicted_class[predicted_class == "cross_sectional"].index
    filtered = np.where(np.isin(label_image, keep_labels), label_image, 0)
    return filtered.astype(label_image.dtype)

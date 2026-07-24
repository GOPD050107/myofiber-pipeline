"""For every image below a review threshold on `plausible_fiber_coverage`
(see `myofiber_seg.quality`), compute a few more classical diagnostics to
categorize *why* it's hard to segment, so the user can decide what to
re-photograph and how.

Deliberately blind to metadata/sample_sheet.csv — categorization is based
only on measured pixel statistics from the image itself.

Usage:
  .venv/Scripts/python.exe scripts/build_retake_list.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from myofiber_seg.config import load_config
from myofiber_seg.io_utils import load_tif

REVIEW_THRESHOLD = 0.02  # generous: review anything below the "moderate" cutoff


def extract_animal_id(filename: str) -> str:
    match = re.match(r"([A-Za-z0-9]+)-\d+\.tif$", filename)
    return match.group(1) if match else filename


def diagnose(image_rgb: np.ndarray) -> dict:
    gray = rgb2gray(image_rgb)
    tissue_th = threshold_otsu(gray)
    tissue_mask = gray < tissue_th
    tissue_mask = remove_small_objects(tissue_mask, min_size=2000)
    tissue_fraction = float(tissue_mask.mean())

    if tissue_mask.any():
        contrast_std = float(gray[tissue_mask].std())
        mean_brightness = float(gray[tissue_mask].mean())
    else:
        contrast_std = 0.0
        mean_brightness = float(gray.mean())

    if tissue_fraction < 0.5:
        issue = "insufficient tissue in frame (mostly background/slide)"
    elif contrast_std < 0.05:
        issue = "very low contrast within tissue (endomysium boundaries not visibly resolved)"
    else:
        issue = "tissue + some contrast present, but boundaries don't close into individual fibers (check focus / section angle / overlapping fold)"

    return {
        "tissue_fraction": tissue_fraction,
        "contrast_std": contrast_std,
        "mean_brightness": mean_brightness,
        "likely_issue": issue,
    }


def main():
    config = load_config()
    qc_dir = config.results_dir / "qc"
    scores = pd.read_csv(qc_dir / "image_quality_scores.csv")

    to_review = scores[scores["plausible_fiber_coverage"] < REVIEW_THRESHOLD].copy()
    print(f"{len(to_review)}/{len(scores)} images below review threshold {REVIEW_THRESHOLD}")

    diagnostics = []
    for _, row in to_review.iterrows():
        image_rgb = load_tif(config.raw_dir / row["filename"])
        diagnostics.append(diagnose(image_rgb))

    diag_df = pd.DataFrame(diagnostics, index=to_review.index)
    result = pd.concat([to_review, diag_df], axis=1).sort_values(
        ["animal_id", "plausible_fiber_coverage"]
    )
    out_path = qc_dir / "retake_list.csv"
    result.to_csv(out_path, index=False)
    print(f"wrote {out_path}")

    print("\nIssue breakdown:")
    print(result["likely_issue"].value_counts())

    print("\nAnimals fully below the loosest usable cutoff (0.005) -- highest retake priority:")
    all_animals = set(scores["animal_id"])
    ok_animals = set(scores[scores["plausible_fiber_coverage"] >= 0.005]["animal_id"])
    print(sorted(all_animals - ok_animals))


if __name__ == "__main__":
    main()

"""Blind preliminary CSA batch run: classical segmentation + geometric shape
filter, over every image whose quality score clears the review threshold
(see data/results/qc/image_quality_scores.csv).

Deliberately does not read metadata/sample_sheet.csv or any genotype/diet/sex
information. Fibers are tagged only with filename + animal_id (parsed from
the filename) so results can be joined to group metadata later without
having influenced segmentation, filtering, or measurement in any way.

Usage:
  .venv/Scripts/python.exe scripts/run_csa_batch.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from skimage.color import label2rgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from myofiber_seg.config import load_config
from myofiber_seg.io_utils import load_tif
from myofiber_seg import classical_pipeline, shape_filter
from myofiber_seg.shape_features import compute_shape_features
from myofiber_seg.color_features import compute_color_features

QUALITY_CUTOFF = 0.02
N_QC_OVERLAYS = 6  # save overlay images for a spot-check sample, not all of them


def extract_animal_id(filename: str) -> str:
    match = re.match(r"([A-Za-z0-9]+)-\d+\.tif$", filename)
    return match.group(1) if match else filename


def main():
    config = load_config()
    qc_dir = config.results_dir / "qc"
    scores = pd.read_csv(qc_dir / "image_quality_scores.csv")
    qualifying = scores[scores["plausible_fiber_coverage"] >= QUALITY_CUTOFF].copy()
    print(f"{len(qualifying)}/{len(scores)} images qualify at cutoff >= {QUALITY_CUTOFF}")
    print(f"spanning {qualifying['animal_id'].nunique()} animals")

    overlay_dir = config.results_dir / "csa_preliminary" / "qc_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    all_fiber_rows = []
    per_image_summary = []
    t_start = time.time()

    for i, (_, row) in enumerate(qualifying.iterrows()):
        filename = row["filename"]
        image_rgb = load_tif(config.raw_dir / filename)

        labels = classical_pipeline.segment(image_rgb, config)
        shape_df = compute_shape_features(labels, config)
        color_df = compute_color_features(image_rgb, labels)
        classified = shape_filter.classify_shape_df(shape_df, config, color_df=color_df)

        accepted = classified[classified["accepted"]].copy()
        accepted["filename"] = filename
        accepted["animal_id"] = row["animal_id"]
        all_fiber_rows.append(accepted)

        per_image_summary.append(
            {
                "filename": filename,
                "animal_id": row["animal_id"],
                "n_raw_objects": len(classified),
                "n_accepted_fibers": len(accepted),
                "quality_score": row["plausible_fiber_coverage"],
            }
        )

        if i < N_QC_OVERLAYS:
            filtered_labels = shape_filter.filter_label_image(labels, classified)
            overlay = label2rgb(filtered_labels, image=image_rgb, bg_label=0, alpha=0.4)
            fig, ax = plt.subplots(figsize=(10, 7.5))
            ax.imshow(overlay)
            ax.set_title(f"{filename}: {len(accepted)} accepted fibers")
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(overlay_dir / f"{Path(filename).stem}_overlay.png", dpi=120)
            plt.close(fig)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_start
            print(f"  {i + 1}/{len(qualifying)} processed ({elapsed:.0f}s elapsed)")

    fiber_df = pd.concat(all_fiber_rows, ignore_index=True)
    summary_df = pd.DataFrame(per_image_summary)

    out_dir = config.results_dir / "csa_preliminary"
    fiber_df.to_csv(out_dir / "fiber_csa_measurements.csv", index=False)
    summary_df.to_csv(out_dir / "per_image_summary.csv", index=False)
    print(f"\nwrote {out_dir / 'fiber_csa_measurements.csv'} ({len(fiber_df)} fibers)")
    print(f"wrote {out_dir / 'per_image_summary.csv'}")

    print("\nPer-animal fiber counts:")
    print(fiber_df.groupby("animal_id").size().sort_values(ascending=False))

    print("\nCSA (um^2) summary, mixed population, no group breakdown:")
    print(fiber_df["area_um2"].describe())

    # Population-level CSA histogram -- the core deliverable requested: bin
    # each fiber's CSA, no group information involved.
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(fiber_df["area_um2"], bins=40, color="#4C72B0", edgecolor="white")
    ax.set_xlabel("Cross-sectional area (µm²)")
    ax.set_ylabel("Fiber count")
    ax.set_title(
        f"Preliminary CSA distribution -- mixed population\n"
        f"n={len(fiber_df)} fibers, {fiber_df['animal_id'].nunique()} animals, "
        f"{len(qualifying)} images (quality-gated subset)"
    )
    plt.tight_layout()
    plt.savefig(out_dir / "csa_histogram_preliminary.png", dpi=140)
    print(f"wrote {out_dir / 'csa_histogram_preliminary.png'}")


if __name__ == "__main__":
    main()

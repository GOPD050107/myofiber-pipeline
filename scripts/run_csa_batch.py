"""Blind CSA batch run over EVERY image in data/raw/: classical segmentation
+ geometric/color shape filter.

No image-level quality gate. The earlier version of this script pre-screened
images with a whole-image "plausible fiber coverage" score and only
processed the ~38 that cleared a bar meant for reliably segmenting *most* of
the tissue -- but the analysis doesn't need most of the tissue, just a
fixed, balanced number of good cross-sectional fibers per animal (see
`morphometrics.balanced_subsample`). Gating at the image level threw out
140/178 images even though many of them likely contain at least some
well-formed, correctly-classified cross-sectional fibers in otherwise weak
regions. Gating at the *fiber* level instead (the shape_filter rules already
in place) lets every image contribute whatever real fibers it has --a weak
image just contributes fewer, a blank one contributes none-- without an
extra all-or-nothing cutoff in between.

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
from myofiber_seg.boundary_features import compute_boundary_support

MIN_FIBERS_FOR_OK_ANIMAL = 20  # below this an animal is flagged for follow-up, not excluded


def extract_animal_id(filename: str) -> str:
    match = re.match(r"([A-Za-z0-9]+)-\d+\.tif$", filename)
    return match.group(1) if match else filename


def main():
    config = load_config()
    qc_dir = config.results_dir / "qc"
    quality_scores = pd.read_csv(qc_dir / "image_quality_scores.csv").set_index("filename")

    image_paths = sorted(config.raw_dir.glob("*.tif"))
    print(f"processing all {len(image_paths)} images (no image-level quality gate)")

    overlay_dir = config.results_dir / "csa_full" / "qc_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    all_fiber_rows = []
    per_image_summary = []
    t_start = time.time()

    for i, path in enumerate(image_paths):
        filename = path.name
        animal_id = extract_animal_id(filename)
        image_rgb = load_tif(path)

        boundary_mask = classical_pipeline.compute_boundary_mask(image_rgb, config)
        labels = classical_pipeline.segment(image_rgb, config)
        shape_df = compute_shape_features(labels, config)
        color_df = compute_color_features(image_rgb, labels)
        boundary_df = compute_boundary_support(labels, boundary_mask)
        classified = shape_filter.classify_shape_df(
            shape_df, config, color_df=color_df, boundary_df=boundary_df
        )

        accepted = classified[classified["accepted"]].copy()
        accepted["filename"] = filename
        accepted["animal_id"] = animal_id
        all_fiber_rows.append(accepted)

        per_image_summary.append(
            {
                "filename": filename,
                "animal_id": animal_id,
                "n_raw_objects": len(classified),
                "n_accepted_fibers": len(accepted),
                "quality_score": quality_scores.loc[filename, "plausible_fiber_coverage"]
                if filename in quality_scores.index
                else float("nan"),
            }
        )

        # Save an overlay for every image -- cheap, and lets the user
        # visually audit any image's result themselves rather than trusting
        # a sample.
        filtered_labels = shape_filter.filter_label_image(labels, classified)
        overlay = label2rgb(filtered_labels, image=image_rgb, bg_label=0, alpha=0.4)
        fig, ax = plt.subplots(figsize=(10, 7.5))
        ax.imshow(overlay)
        ax.set_title(f"{filename}: {len(accepted)} accepted fibers")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(overlay_dir / f"{path.stem}_overlay.png", dpi=110)
        plt.close(fig)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_start
            print(f"  {i + 1}/{len(image_paths)} processed ({elapsed:.0f}s elapsed)")

    fiber_df = pd.concat(all_fiber_rows, ignore_index=True)
    summary_df = pd.DataFrame(per_image_summary)

    out_dir = config.results_dir / "csa_full"
    fiber_df.to_csv(out_dir / "fiber_csa_measurements.csv", index=False)
    summary_df.to_csv(out_dir / "per_image_summary.csv", index=False)
    print(f"\nwrote {out_dir / 'fiber_csa_measurements.csv'} ({len(fiber_df)} fibers)")
    print(f"wrote {out_dir / 'per_image_summary.csv'}")

    per_animal = fiber_df.groupby("animal_id").size().sort_values(ascending=False)
    print("\nPer-animal fiber counts (all 20 animals should appear; 0 means still needs a retake):")
    all_animal_ids = sorted(set(extract_animal_id(p.name) for p in image_paths))
    per_animal_full = per_animal.reindex(all_animal_ids, fill_value=0).sort_values(ascending=False)
    print(per_animal_full)

    short_animals = per_animal_full[per_animal_full < MIN_FIBERS_FOR_OK_ANIMAL]
    print(f"\nAnimals below {MIN_FIBERS_FOR_OK_ANIMAL} fibers (candidates for retake or manual help):")
    print(short_animals)

    print(f"\nMinimum fiber count across animals with >0: sets the natural balanced-N ceiling: "
          f"{per_animal_full[per_animal_full > 0].min() if (per_animal_full > 0).any() else 0}")

    print("\nCSA (um^2) summary, mixed population, unbalanced, no group breakdown:")
    print(fiber_df["area_um2"].describe())

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(fiber_df["area_um2"], bins=40, color="#4C72B0", edgecolor="white")
    ax.set_xlabel("Cross-sectional area (µm²)")
    ax.set_ylabel("Fiber count")
    ax.set_title(
        f"CSA distribution -- mixed population, all images, unbalanced\n"
        f"n={len(fiber_df)} fibers, {fiber_df['animal_id'].nunique()} animals, {len(image_paths)} images"
    )
    plt.tight_layout()
    plt.savefig(out_dir / "csa_histogram_full.png", dpi=140)
    print(f"wrote {out_dir / 'csa_histogram_full.png'}")


if __name__ == "__main__":
    main()

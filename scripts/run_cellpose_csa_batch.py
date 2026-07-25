"""Blind CSA batch over the full-dataset Cellpose results (downloaded from
Colab into Results_allfigures/): apply the fiber-scale area filter, measure
CSA, compare against the classical pipeline's csa_full result.

Deliberately does not read metadata/sample_sheet.csv or any genotype/diet/sex
information. Fibers are tagged only with filename + animal_id.

Usage:
  .venv/Scripts/python.exe scripts/run_cellpose_csa_batch.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from myofiber_seg.config import load_config
from myofiber_seg import cellpose_pipeline
from myofiber_seg.shape_features import compute_shape_features

RESULTS_DIR = Path(__file__).resolve().parents[1] / "Results_allfigures"


def extract_animal_id(filename: str) -> str:
    match = re.match(r"([A-Za-z0-9]+)-\d+", filename)
    return match.group(1) if match else filename


def main():
    config = load_config()
    npy_paths = sorted(
        p for p in RESULTS_DIR.glob("*_labels.npy") if not p.name.startswith("Copy of")
    )
    print(f"processing {len(npy_paths)} Cellpose result files")

    all_fiber_rows = []
    per_image_summary = []

    for i, path in enumerate(npy_paths):
        stem = path.stem.replace("_labels", "")
        animal_id = extract_animal_id(stem)
        labels_raw = np.load(path)

        labels_filtered = cellpose_pipeline.filter_fiber_scale(labels_raw, config)
        shape_df = compute_shape_features(labels_filtered, config)

        shape_df = shape_df.copy()
        shape_df["filename"] = f"{stem}.tif"
        shape_df["animal_id"] = animal_id
        all_fiber_rows.append(shape_df)

        per_image_summary.append(
            {
                "filename": f"{stem}.tif",
                "animal_id": animal_id,
                "n_raw_detections": int(labels_raw.max()),
                "n_fiber_scale": len(shape_df),
            }
        )

        if (i + 1) % 30 == 0:
            print(f"  {i + 1}/{len(npy_paths)} processed")

    fiber_df = pd.concat(all_fiber_rows, ignore_index=True)
    summary_df = pd.DataFrame(per_image_summary)

    out_dir = config.results_dir / "csa_cellpose"
    out_dir.mkdir(parents=True, exist_ok=True)
    fiber_df.to_csv(out_dir / "fiber_csa_measurements.csv", index=False)
    summary_df.to_csv(out_dir / "per_image_summary.csv", index=False)
    print(f"\nwrote {out_dir / 'fiber_csa_measurements.csv'} ({len(fiber_df)} fibers)")

    per_animal = summary_df.groupby("animal_id")["n_fiber_scale"].sum().sort_values(ascending=False)
    print("\nPer-animal fiber counts (Cellpose + area filter):")
    print(per_animal)
    print(f"\nMinimum across animals: {per_animal.min()}")

    print("\nCSA (um^2) summary, mixed population, unbalanced:")
    print(fiber_df["area_um2"].describe())

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(fiber_df["area_um2"], bins=40, color="#55A868", edgecolor="white")
    ax.set_xlabel("Cross-sectional area (µm²)")
    ax.set_ylabel("Fiber count")
    ax.set_title(
        f"CSA distribution -- Cellpose + area filter, all images\n"
        f"n={len(fiber_df)} fibers, {fiber_df['animal_id'].nunique()} animals, {len(npy_paths)} images"
    )
    plt.tight_layout()
    plt.savefig(out_dir / "csa_histogram_cellpose.png", dpi=140)
    print(f"wrote {out_dir / 'csa_histogram_cellpose.png'}")

    # Side-by-side comparison against the classical pipeline's result, if present.
    classical_path = config.results_dir / "csa_full" / "fiber_csa_measurements.csv"
    if classical_path.exists():
        classical_df = pd.read_csv(classical_path)
        classical_df["animal_id"] = classical_df["animal_id"].astype(str)
        fiber_df["animal_id"] = fiber_df["animal_id"].astype(str)
        print(f"\n=== Classical vs Cellpose comparison ===")
        print(f"Classical: {len(classical_df)} fibers, {classical_df['animal_id'].nunique()} animals")
        print(f"Cellpose:  {len(fiber_df)} fibers, {fiber_df['animal_id'].nunique()} animals")

        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
        axes[0].hist(classical_df["area_um2"], bins=40, color="#4C72B0", edgecolor="white")
        axes[0].set_title(f"Classical (n={len(classical_df)})")
        axes[0].set_xlabel("CSA (µm²)")
        axes[0].set_ylabel("Fiber count")
        axes[1].hist(fiber_df["area_um2"], bins=40, color="#55A868", edgecolor="white")
        axes[1].set_title(f"Cellpose + filter (n={len(fiber_df)})")
        axes[1].set_xlabel("CSA (µm²)")
        plt.tight_layout()
        plt.savefig(out_dir / "csa_comparison_classical_vs_cellpose.png", dpi=140)
        print(f"wrote {out_dir / 'csa_comparison_classical_vs_cellpose.png'}")

        classical_animals = set(classical_df["animal_id"].astype(str))
        cellpose_animals = set(fiber_df["animal_id"].astype(str))
        print(f"\nAnimals in classical only: {classical_animals - cellpose_animals}")
        print(f"Animals in cellpose only: {cellpose_animals - classical_animals}")
        per_animal_classical = classical_df.groupby("animal_id").size()
        per_animal_cellpose = fiber_df.groupby("animal_id").size()
        compare = pd.DataFrame(
            {"classical": per_animal_classical, "cellpose": per_animal_cellpose}
        ).fillna(0).astype(int)
        compare["diff"] = compare["cellpose"] - compare["classical"]
        print("\nPer-animal count comparison:")
        print(compare.sort_values("diff"))


if __name__ == "__main__":
    main()

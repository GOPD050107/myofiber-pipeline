"""Minimum Feret diameter frequency histogram from the balanced fiber export
-- the standard muscle-histology figure for spotting atrophy (left shift) or
hypertrophy (right shift) in a fiber population.

Bin width defaults to 5 um, matching the convention both reference papers
(Strange et al. 2014, Reinbigler et al. 2022) use for fiber diameter classes.

Usage:
  .venv/Scripts/python.exe scripts/plot_diameter_histogram.py
  .venv/Scripts/python.exe scripts/plot_diameter_histogram.py --bin-width 10
  .venv/Scripts/python.exe scripts/plot_diameter_histogram.py --column area_um2 --bin-width 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from myofiber_seg.config import load_config
from myofiber_seg.morphometrics import variability_coefficient

COLUMN_LABELS = {
    "feret_min_um": "Minimum Feret diameter (µm)",
    "feret_max_um": "Maximum Feret diameter (µm)",
    "area_um2": "Cross-sectional area (µm²)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default=None,
        help="Path to the fiber CSV (default: data/results/csa_cellpose/balanced_fiber_measurements.csv)",
    )
    parser.add_argument("--column", default="feret_min_um", choices=list(COLUMN_LABELS))
    parser.add_argument("--bin-width", type=float, default=5.0, help="Bin width in the column's own units")
    parser.add_argument("--output", default=None, help="Output PNG path")
    args = parser.parse_args()

    config = load_config()
    input_path = Path(args.input) if args.input else config.results_dir / "csa_cellpose" / "balanced_fiber_measurements.csv"
    df = pd.read_csv(input_path)
    values = df[args.column].dropna()

    bin_edges = np.arange(0, np.ceil(values.max() / args.bin_width) * args.bin_width + args.bin_width, args.bin_width)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(values, bins=bin_edges, color="#453868", edgecolor="white", linewidth=0.6)
    ax.set_xlabel(COLUMN_LABELS[args.column])
    ax.set_ylabel("Fiber count")

    mean, median, std = values.mean(), values.median(), values.std()
    vc = variability_coefficient(values)
    ax.set_title(
        f"{COLUMN_LABELS[args.column]} distribution -- n={len(values)}, "
        f"{df['animal_id'].nunique()} animals, {args.bin_width:g}-unit bins"
    )
    stats_text = (
        f"mean {mean:.1f}\nmedian {median:.1f}\nstd {std:.1f}\nVC {vc:.0f}"
    )
    ax.text(
        0.98, 0.97, stats_text, transform=ax.transAxes, ha="right", va="top",
        fontsize=9, family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#DED8E4"),
    )
    plt.tight_layout()

    out_dir = config.results_dir / "csa_cellpose"
    out_path = Path(args.output) if args.output else out_dir / f"{args.column}_histogram.png"
    plt.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")
    print(f"n={len(values)}  mean={mean:.2f}  median={median:.2f}  std={std:.2f}  VC={vc:.1f}")


if __name__ == "__main__":
    main()

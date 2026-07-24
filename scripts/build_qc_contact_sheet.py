"""Build a visual QC contact sheet for every image in data/raw/, scored by
`myofiber_seg.quality.connectivity_score` (see that module's docstring for
why this score matters before trusting classical segmentation on an image).

Deliberately does not read metadata/sample_sheet.csv or any genotype/diet/sex
information — this is a pure image-quality triage step, kept blind to group
identity, per the "analysis should be performed blindly" requirement.

Outputs:
  data/results/qc/image_quality_scores.csv   filename, animal_id, scores, sorted best-first
  data/results/qc/contact_sheet_page{N}.png  thumbnail grids, sorted best-first,
                                              color-coded (visual aid only, not a cutoff)

Usage:
  .venv/Scripts/python.exe scripts/build_qc_contact_sheet.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.transform import resize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from myofiber_seg.config import load_config
from myofiber_seg.io_utils import load_tif
from myofiber_seg.quality import connectivity_score

THUMB_SIZE = (220, 165)  # (h, w) — downsized for the contact sheet only; scoring uses full image
IMAGES_PER_PAGE = 45
GRID_SHAPE = (5, 9)  # rows, cols -> 45 per page


def extract_animal_id(filename: str) -> str:
    match = re.match(r"([A-Za-z0-9]+)-\d+\.tif$", filename)
    return match.group(1) if match else filename


def score_color(score: float) -> str:
    # plausible_fiber_coverage: higher is better (more of the image is
    # covered by plausibly-sized, well-closed candidate fibers).
    if score >= 0.08:
        return "tab:green"
    if score >= 0.03:
        return "goldenrod"
    return "tab:red"


def main():
    config = load_config()
    qc_dir = config.results_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(config.raw_dir.glob("*.tif"))
    print(f"found {len(image_paths)} images in {config.raw_dir}")

    records = []
    thumbnails = {}
    t_start = time.time()
    for i, path in enumerate(image_paths):
        image_rgb = load_tif(path)
        score = connectivity_score(image_rgb, config)
        thumbnails[path.name] = resize(
            image_rgb, THUMB_SIZE, anti_aliasing=True, preserve_range=True
        ).astype(np.uint8)
        records.append(
            {
                "filename": path.name,
                "animal_id": extract_animal_id(path.name),
                "plausible_fiber_coverage": score.plausible_fiber_coverage,
                "largest_component_fraction": score.largest_component_fraction,
                "boundary_fraction": score.boundary_fraction,
                "otsu_threshold": score.threshold,
            }
        )
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t_start
            print(f"  {i + 1}/{len(image_paths)} scored ({elapsed:.0f}s elapsed)")

    df = (
        pd.DataFrame.from_records(records)
        .sort_values("plausible_fiber_coverage", ascending=False)
        .reset_index(drop=True)
    )
    df.to_csv(qc_dir / "image_quality_scores.csv", index=False)
    print(f"wrote {qc_dir / 'image_quality_scores.csv'}")
    print(df["plausible_fiber_coverage"].describe())

    n_pages = int(np.ceil(len(df) / IMAGES_PER_PAGE))
    rows, cols = GRID_SHAPE
    for page in range(n_pages):
        page_df = df.iloc[page * IMAGES_PER_PAGE : (page + 1) * IMAGES_PER_PAGE]
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.3))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (_, row) in zip(axes.ravel(), page_df.iterrows()):
            ax.imshow(thumbnails[row["filename"]])
            ax.axis("off")
            color = score_color(row["plausible_fiber_coverage"])
            ax.add_patch(
                plt.Rectangle(
                    (0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor=color, linewidth=4
                )
            )
            ax.set_title(
                f"{row['filename']}\ncov={row['plausible_fiber_coverage']:.3f} "
                f"merge={row['largest_component_fraction']:.2f}",
                fontsize=7,
            )
        plt.tight_layout()
        out_path = qc_dir / f"contact_sheet_page{page + 1}.png"
        plt.savefig(out_path, dpi=130)
        plt.close(fig)
        print(f"wrote {out_path} ({len(page_df)} images)")

    print(
        "\nDone. Green border = score<=0.3 (likely good), yellow = 0.3-0.6 (mixed), "
        "red = >0.6 (likely unreliable) -- visual aid only, review before trusting."
    )


if __name__ == "__main__":
    main()

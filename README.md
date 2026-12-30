# Myofiber Segmentation & CSA/Diameter Measurement

Segments individual skeletal-myofiber cross-sections in H&E-stained mouse muscle
histology and measures per-fiber morphometrics (cross-sectional area, minimum/maximum
Feret diameter) for downstream analysis (e.g. diameter frequency distributions) — with
balanced per-animal sampling so unevenly-imaged animals don't dominate.

**Primary method: Cellpose (default `cpsam_v2` model) + a fiber-scale area filter.**
Compared with a classical threshold + watershed pipeline on the full 178-image
dataset (`scripts/run_cellpose_csa_batch.py`): both land on the same CSA distribution
shape, but Cellpose recovers ~1.7x more fibers and a much higher minimum per-animal
count. See that script's output and the commit history for how this was determined —
it wasn't assumed going in.

- `src/myofiber_seg/cellpose_pipeline.py` — Cellpose inference (GPU/Colab only — see
  its docstring for measured CPU timing showing why) + `filter_fiber_scale()`, which
  drops myonucleus-scale false detections using a real, measured area gap in the data.
- `src/myofiber_seg/ced_pipeline.py` / `classical_pipeline.py` — classical
  (non-deep-learning) alternative, kept for reference/comparison. `classical_pipeline.py`
  is the one actually tuned to work on this dataset; `ced_pipeline.py` (Strange et al.
  2014's method) is archived — it over-smoothed this dataset's boundary signal into
  noise and was superseded.
- `src/myofiber_seg/shape_filter.py`, `boundary_features.py`, `color_features.py` —
  classical (non-ML) geometric/color/boundary-support rules that separate real
  cross-sectional fibers from longitudinal cuts, vessels, and fabricated splits, used by
  the classical pipeline. `orientation_classifier.py` (a trainable alternative) exists
  but is **not currently trained or used** — it needs QuPath-annotated ground truth that
  hasn't been created for this dataset.

## Results and limitations

| Item | Value |
|---|---|
| Images | 178, at 2160 x 1620 px and 0.7543 µm/px |
| Fibers recovered, Cellpose relative to classical | about 1.7x |
| Usable fibers per animal | 24 to 1,108 |

There is no manually annotated ground truth yet. The two methods are compared with each other, not with a reference, so segmentation accuracy has not been measured.

Run the smoke tests with `pip install -e ".[dev]"` and then `pytest`.

## Project layout

```
config/pipeline_config.yaml   all tunable parameters (physical units, µm-based)
data/                         local-only, gitignored — raw/, tiles/, ground_truth/, models/, results/
metadata/sample_sheet.csv     animal_id (+ genotype/diet/sex columns, currently unused —
                               not part of this study's segmentation/measurement task)
src/myofiber_seg/             installable package, shared between local and Colab
notebooks/                    workflow notebooks, numbered in execution order
scripts/                      batch-processing scripts (QC scoring, full-dataset runs)
```

## Hybrid VS Code (local) + Google Colab (GPU) workflow

Raw images stay on your device. The bridge between environments is: **GitHub for
code**, **Google Drive for the (small) data that actually needs GPU processing**.

### 1. One-time setup

**Local (VS Code):**
```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -r requirements-local.txt
```
Put your `.tif` files in `data/raw/`.

**GitHub:** push this repo (private is fine) so Colab can pull the code — already set up
for this project at `github.com/GOPD050107/myofiber-pipeline`.

**Google Drive:** install the Drive desktop app and create a project folder there
(e.g. `Google Drive/myofiber-pipeline-data/tiles/`). This is where the images you want
segmented on Colab go, and where results (`results/cellpose_masks/`) come back —
**not** `data/raw/`, which can stay local-only.

### 2. Everyday loop

1. **Local**: explore data (`01_explore_data.ipynb`), spot-check segmentation quality
   (`data/results/qc/`).
2. **GPU** (Cellpose inference): sync the images you want processed into the
   Drive-synced `tiles/` folder, open `notebooks/colab_04_cellpose_segmentation.ipynb`
   in Colab with a GPU runtime, run it top to bottom (mounts Drive, `git clone`s this
   repo, installs it, runs Cellpose + the area filter, writes masks back to Drive).
3. **Local**: once Drive syncs the masks down (or you download them manually — see
   `scripts/run_cellpose_csa_batch.py` for the full-dataset batch measurement step),
   run `07_balanced_fiber_export.ipynb` to get a clean, balanced-per-animal CSV of
   CSA + Feret diameters ready for your own downstream analysis.
4. Edit code locally → `git push` → in Colab, `git pull` (or re-clone) to pick up
   changes.

## Ground truth annotation (optional, not currently used)

See `notebooks/02_ground_truth_annotation.md` for the QuPath workflow, if you later want
to train `orientation_classifier.py` or evaluate segmentation quality quantitatively
(`06_method_comparison.ipynb`). Not required for the current pipeline — the classical
and Cellpose filters both use hand-derived rules, not a trained classifier.

## Balanced per-animal sampling

`config/pipeline_config.yaml` → `sampling.target_fibers_per_mouse` controls how many
fibers per animal `07_balanced_fiber_export.ipynb` exports (default: `null`, meaning
"use the minimum count found across the cohort" — fully data-driven, currently 24).
This exists because per-animal fiber counts are naturally very uneven (24 to 1,108 in
this dataset, driven by image quality and number of sections per animal) — pooling
everything unbalanced would let heavily-imaged animals dominate any downstream
frequency/diameter analysis.

## Image calibration

Sample images are 2160×1620 px, 0.7543 µm/pixel, brightfield H&E. This is the default
in `pipeline_config.yaml`; every pixel-based parameter from the reference papers is
rescaled from their published µm values to this calibration rather than reused as raw
pixel counts. If your scanner/magnification changes, update `microns_per_pixel` there.

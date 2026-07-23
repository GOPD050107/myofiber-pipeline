# Myofiber Segmentation & Hypertrophy Morphometrics

Segments individual skeletal-myofiber cross-sections in H&E-stained mouse muscle
histology, discards longitudinal/oblique-cut fibers and non-fiber artifacts (including
interstitial-space blobs), and quantifies per-fiber morphometrics (cross-sectional
area, minimum Feret diameter, variability coefficient) to detect hypertrophy across
genotype × diet groups — with balanced per-mouse sampling so unevenly-sampled animals
don't dominate the group statistics.

Two segmentation methods are implemented and compared on your own data:

- **CED** — Strange et al. 2014, coherence-enhancing diffusion filtering + watershed.
  Classical image processing, CPU-only, no training data required.
- **Cellpose** — Reinbigler et al. 2022 ("MyoSOTHES"), deep-learning segmentation,
  fine-tunable, GPU-accelerated.

A trained classifier (`orientation_classifier.py`) then labels every candidate mask as
`cross_sectional`, `longitudinal`, or `non_fiber` (artifacts + interspace/perimysium
gap blobs) before any morphometrics are computed.

## Project layout

```
config/pipeline_config.yaml   all tunable parameters (physical units, µm-based)
data/                         local-only, gitignored — raw/, tiles/, ground_truth/, models/, results/
metadata/sample_sheet.csv     mouse_id, filename, genotype, diet, sex, group
src/myofiber_seg/             installable package, shared between local and Colab
notebooks/                    workflow notebooks, numbered in execution order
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
Put your `.tif` files in `data/raw/`. Fill in `metadata/sample_sheet.csv` with your
mouse IDs, genotype, diet, and filenames.

**GitHub:** push this repo (private is fine) so Colab can pull the code:
```bash
git init
git add .
git commit -m "Initial scaffold"
gh repo create <name> --private --source=. --push
```

**Google Drive:** install the Drive desktop app and create a project folder there
(e.g. `Google Drive/myofiber-pipeline-data/`). This is where `data/tiles/` (small,
per-run crops needed for Cellpose) and `data/results/` (masks + CSVs coming back from
Colab) get synced — **not** `data/raw/`, which can stay local-only unless you choose to
sync it too.

### 2. Everyday loop

1. **Local**: explore data, annotate ground truth in QuPath, train/tune the CPU-only
   parts of the pipeline (`notebooks/01`, `02`, `03`, `05`, `06`, `07`).
2. When you need GPU (Cellpose inference/fine-tuning): copy/sync the relevant tiles or
   full images into the Drive-synced `data/tiles/` folder, open
   `notebooks/colab_04_cellpose_segmentation.ipynb` in Colab, run it (it mounts Drive,
   `git clone`s this repo, `pip install`s it, runs Cellpose, writes masks back to
   Drive).
3. Once Drive syncs the results down, continue locally: `06_method_comparison.ipynb`
   and `07_group_analysis.ipynb` read from `data/results/`.
4. Edit code locally → `git push` → in Colab, `git pull` (or re-clone) to pick up
   changes.

## Ground truth annotation

See `notebooks/02_ground_truth_annotation.md` for the QuPath workflow. Annotate a
representative subset of fibers as `cross_sectional`, `longitudinal`, or `non_fiber` —
**including interstitial/perimysium gap blobs as `non_fiber` examples**, not just
obvious artifacts (vessels, tears, dust). This is the hardest confuser for the
classifier and needs deliberate negative examples.

## Balanced sampling

`config/pipeline_config.yaml` → `sampling.target_fibers_per_mouse` controls how many
cross-sectional fibers per mouse are used in the group analysis (default: the minimum
count found across the cohort, so every mouse contributes equally). This runs *before*
group statistics, which additionally use a mixed-effects model
(`statsmodels.MixedLM`, animal as random effect) to guard against pseudoreplication
from measuring many fibers per animal.

## Image calibration

Sample images are 2160×1620 px, 0.7543 µm/pixel, brightfield H&E. This is the default
in `pipeline_config.yaml`; every pixel-based parameter from the reference papers is
rescaled from their published µm values to this calibration rather than reused as raw
pixel counts. If your scanner/magnification changes, update `microns_per_pixel` there.

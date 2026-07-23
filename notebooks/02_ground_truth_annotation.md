# 02 — Ground truth annotation (QuPath)

Ground truth is needed for two things: (1) evaluating/comparing the CED and Cellpose
segmentation methods (`06_method_comparison.ipynb`), and (2) training the
cross_sectional / longitudinal / non_fiber classifier (`03_train_orientation_classifier.ipynb`).
Both draw from the same annotated images, so one annotation pass covers both.

QuPath is free: https://qupath.readthedocs.io/en/stable/ — it's the tool Reinbigler et
al. use for the same kind of muscle-fiber annotation.

## What to annotate

Pick 3-5 representative images (or crops) covering the range of appearance in your
dataset — healthy areas, any inflamed/damaged areas, dense vs. sparse regions. For
every myofiber-shaped object in the annotated region, draw its boundary and assign one
of three classes:

| Class | What it is |
|---|---|
| `cross_sectional` | A fiber cut perpendicular to its long axis — the normal, roughly polygonal/round cross-section you want measured. |
| `longitudinal` | A fiber cut obliquely or lengthwise — appears as a long thin streak rather than a round profile. Exclude from morphometrics. |
| `non_fiber` | Anything else that could plausibly get segmented as an object: blood vessels, connective tissue, tears/folds, dust/bubbles, **and — important — the interstitial space (endomysium/perimysium gaps) between packed fibers**, which can itself get segmented as a blob and superficially look like a small round fiber. |

**Deliberately include several `non_fiber` examples of interstitial gaps**, not just
obvious artifacts like vessels or tears. This is the confuser the user's own images
show (thick white/pale bands between fibers getting mistaken for a fiber outline), and
it's shape-similar to a real small fiber — the classifier needs explicit negative
examples of it, or it will learn "round = fiber" and keep making this mistake.

## QuPath steps

1. Open the image in QuPath.
2. Use the wand/brush tool (or polygon tool for tricky boundaries) to trace each
   object. Set the annotation's classification (right panel, or `Shift+click` a preset
   class) to `cross_sectional`, `longitudinal`, or `non_fiber`. Create these three
   classes once (Annotations panel -> right-click -> Add class) and reuse them.
3. Aim for at least ~50-100 annotated objects per class if possible — the classifier
   is a small RandomForest and doesn't need huge amounts of data, but needs enough of
   each class (especially `non_fiber` gap examples) to generalize.
4. Export: **File -> Export objects as GeoJSON** (or run a small Groovy script via
   **Automate -> Show script editor** using `exportObjectsToGeoJson` for consistency
   across images). Save each export to `data/ground_truth/<image_stem>.geojson`.

## Expected format

`03_train_orientation_classifier.ipynb` expects one GeoJSON per annotated image in
`data/ground_truth/`, where each feature has:
- a polygon geometry (fiber boundary)
- a `classification` property (or `properties.classification.name`) equal to one of
  `cross_sectional`, `longitudinal`, `non_fiber`

This is QuPath's default GeoJSON export shape — no extra formatting needed.

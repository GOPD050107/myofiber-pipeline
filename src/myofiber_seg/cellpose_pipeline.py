"""Cellpose segmentation pipeline (Reinbigler et al. 2022 / "MyoSOTHES").

`cellpose` (and a GPU) is only available in the Colab environment — importing
it is deferred to inside the functions that need it so this module (and the
rest of `myofiber_seg`) still imports cleanly on a CPU-only local machine.

Written against Cellpose 4.x, whose API changed materially from the
2.x/3.x versions MyoSOTHES itself used: the default pretrained model is now
"cpsam_v2" (Cellpose-SAM, a ~1.15GB SAM-backbone model, selected via
`pretrained_model=`, not the old `model_type="cyto2"`), and `.eval()` now
expects the full 3-channel RGB image rather than a single grayscale plane
duplicated into a 2-channel input — this module passes `image_rgb` directly
instead of `preprocess`-ing down to one channel.

IMPORTANT — CPU is not viable for this model. Measured directly on this
project's hardware: loading cpsam_v2 and running inference on a single
500x500px crop took ~15.5 minutes on CPU (929s), which extrapolates to
several hours per full 2160x1620px image. This is a SAM-backbone model, not
the lightweight U-net the original MyoSOTHES paper fine-tuned — it needs an
actual GPU (a Colab T4 or better) to be usable at all; don't attempt a CPU
run of this module against real data, it isn't a matter of patience.

At the image size the user's scans are captured at (2160x1620 px, see
`config/pipeline_config.yaml`), tiling is usually unnecessary — Cellpose can
process the whole image in one call on a Colab GPU. `run` therefore checks
`PipelineConfig.should_tile` and only falls back to the MyoSOTHES tiled
inference + stitching strategy for larger scans (e.g. full slide images added
later).
"""
from __future__ import annotations

import numpy as np

from myofiber_seg.config import PipelineConfig
from myofiber_seg.io_utils import Tile, stitch_label_tiles, tile_image
from myofiber_seg.shape_features import compute_shape_features


def _load_model(gpu: bool, pretrained_path: str | None = None):
    from cellpose import models  # deferred import: GPU-only environment

    if pretrained_path:
        return models.CellposeModel(gpu=gpu, pretrained_model=pretrained_path)
    return models.CellposeModel(gpu=gpu)  # defaults to "cpsam_v2" in Cellpose 4.x


def _run_model(model, image_rgb: np.ndarray, diameter_px: int, flow_threshold: float, resample: bool) -> np.ndarray:
    masks, _flows, _styles = model.eval(
        image_rgb,  # v4 expects the full 3-channel image, not a single duplicated plane
        diameter=diameter_px,
        flow_threshold=flow_threshold,
        do_3D=False,
        resample=resample,
    )
    return masks.astype(np.int32)


def run_whole_image(
    image_rgb: np.ndarray, config: PipelineConfig, pretrained_path: str | None = None
) -> np.ndarray:
    """Run Cellpose on the full image in a single call (default for the
    user's 2160x1620 px images). GPU only -- see module docstring."""
    model = _load_model(config.cellpose["gpu"], pretrained_path)
    return _run_model(
        model,
        image_rgb,
        diameter_px=config.cellpose_diameter_px(),
        flow_threshold=config.cellpose["flow_threshold"],
        resample=config.cellpose["resample"],
    )


def run_tiled(
    image_rgb: np.ndarray, config: PipelineConfig, pretrained_path: str | None = None
) -> np.ndarray:
    """MyoSOTHES-style tiled inference + stitching, for images large enough
    that whole-image inference would exceed GPU memory. GPU only -- see
    module docstring."""
    tile_size = config.tile_size_px()
    overlap = config.tile_overlap_px()
    tiles = tile_image(image_rgb, tile_size=tile_size, overlap=overlap)

    model = _load_model(config.cellpose["gpu"], pretrained_path)

    tile_labels: list[tuple[Tile, np.ndarray]] = []
    for tile in tiles:
        masks = _run_model(
            model,
            tile.array,
            diameter_px=config.cellpose_diameter_px(),
            flow_threshold=config.cellpose["flow_threshold"],
            resample=config.cellpose["resample"],
        )
        tile_labels.append((tile, masks))

    return stitch_label_tiles(tile_labels, full_shape=image_rgb.shape, overlap=overlap)


def segment(
    image_rgb: np.ndarray, config: PipelineConfig, pretrained_path: str | None = None
) -> np.ndarray:
    """Entry point: picks whole-image vs. tiled inference based on image size."""
    if config.should_tile(image_rgb.shape):
        return run_tiled(image_rgb, config, pretrained_path=pretrained_path)
    return run_whole_image(image_rgb, config, pretrained_path=pretrained_path)


def filter_fiber_scale(label_image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    """Drop myonucleus-scale detections from raw Cellpose output, keeping
    only fiber-scale objects. See `config.cellpose["min_fiber_area_um2"]`
    for how this threshold was derived (a real, measured bimodal gap in
    object area, not an assumed constant) -- without this step, Cellpose's
    default model's nuclei-scale false "cells" would swamp any CSA analysis
    of its raw output.
    """
    if label_image.max() == 0:
        return label_image
    shape_df = compute_shape_features(label_image, config)
    min_area = config.cellpose["min_fiber_area_um2"]
    accepted_labels = shape_df.index[shape_df["area_um2"] >= min_area]
    filtered = np.where(np.isin(label_image, accepted_labels), label_image, 0)
    return filtered.astype(label_image.dtype)


def fine_tune(
    train_images: list[np.ndarray],
    train_masks: list[np.ndarray],
    config: PipelineConfig,
    save_path: str,
    n_epochs: int = 100,
):
    """Fine-tune Cellpose on a handful of hand-annotated patches, following
    the retraining strategy in Reinbigler et al. 2022 (Methods -> "Cellpose
    retraining strategy"): a small, diverse set of patches (their paper used
    9) is enough to specialize the generalist model to this tissue/stain.

    NOTE: written against the Cellpose 4.x `train_seg` signature as of this
    writing (RGB input, no `channels=`/`model_type=` args), but not
    exercised end-to-end -- CPU inference alone was measured at ~15.5 min
    for a single 500x500px crop (929s), so a training run could not be
    practically validated on this machine. Sanity-check `train.train_seg`'s
    current signature in Colab before trusting this as-is; it is far more
    likely to have drifted than the inference path above, which was checked
    directly. Must be run in an environment with `cellpose` + GPU (Colab).
    """
    from cellpose import models, train  # deferred import: GPU-only environment

    model = _load_model(config.cellpose["gpu"])
    train.train_seg(
        model.net,
        train_data=train_images,
        train_labels=train_masks,
        n_epochs=n_epochs,
        save_path=save_path,
    )
    return save_path

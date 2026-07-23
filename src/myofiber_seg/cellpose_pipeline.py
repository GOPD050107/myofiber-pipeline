"""Cellpose segmentation pipeline (Reinbigler et al. 2022 / "MyoSOTHES").

`cellpose` (and a GPU) is only available in the Colab environment — importing
it is deferred to inside the functions that need it so this module (and the
rest of `myofiber_seg`) still imports cleanly on a CPU-only local machine.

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

_CHANNEL_INDEX = {"red": 0, "green": 1, "blue": 2, "gray": None}


def _select_channel(image_rgb: np.ndarray, channel: str) -> np.ndarray:
    idx = _CHANNEL_INDEX.get(channel)
    if idx is None:
        gray = image_rgb.mean(axis=-1)
        return gray.astype(np.float32)
    return image_rgb[..., idx].astype(np.float32)


def _load_model(model_type: str, gpu: bool, pretrained_path: str | None = None):
    from cellpose import models  # deferred import: GPU-only environment

    if pretrained_path:
        return models.CellposeModel(gpu=gpu, pretrained_model=pretrained_path)
    return models.CellposeModel(gpu=gpu, model_type=model_type)


def _run_model(model, plane: np.ndarray, diameter_px: int, flow_threshold: float, resample: bool) -> np.ndarray:
    masks, _flows, _styles = model.eval(
        plane,
        diameter=diameter_px,
        channels=[0, 0],  # single-channel grayscale plane selected up-front
        flow_threshold=flow_threshold,
        do_3D=False,
        resample=resample,
    )
    return masks.astype(np.int32)


def run_whole_image(
    image_rgb: np.ndarray, config: PipelineConfig, pretrained_path: str | None = None
) -> np.ndarray:
    """Run Cellpose on the full image in a single call (default for the
    user's 2160x1620 px images)."""
    plane = _select_channel(image_rgb, config.cellpose["channel"])
    model = _load_model(
        config.cellpose["model_type"], config.cellpose["gpu"], pretrained_path
    )
    return _run_model(
        model,
        plane,
        diameter_px=config.cellpose_diameter_px(),
        flow_threshold=config.cellpose["flow_threshold"],
        resample=config.cellpose["resample"],
    )


def run_tiled(
    image_rgb: np.ndarray, config: PipelineConfig, pretrained_path: str | None = None
) -> np.ndarray:
    """MyoSOTHES-style tiled inference + stitching, for images large enough
    that whole-image inference would exceed GPU memory."""
    tile_size = config.tile_size_px()
    overlap = config.tile_overlap_px()
    tiles = tile_image(image_rgb, tile_size=tile_size, overlap=overlap)

    model = _load_model(
        config.cellpose["model_type"], config.cellpose["gpu"], pretrained_path
    )

    tile_labels: list[tuple[Tile, np.ndarray]] = []
    for tile in tiles:
        plane = _select_channel(tile.array, config.cellpose["channel"])
        masks = _run_model(
            model,
            plane,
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


def fine_tune(
    train_images: list[np.ndarray],
    train_masks: list[np.ndarray],
    config: PipelineConfig,
    save_path: str,
    n_epochs: int = 100,
    base_model_type: str = "cyto2",
):
    """Fine-tune Cellpose on a handful of hand-annotated patches, following
    the retraining strategy in Reinbigler et al. 2022 (Methods -> "Cellpose
    retraining strategy"): a small, diverse set of patches (their paper used
    9) is enough to specialize the generalist model to this tissue/stain.

    Must be run in an environment with `cellpose` + GPU installed (Colab).
    """
    from cellpose import models, train  # deferred import: GPU-only environment

    planes = [_select_channel(img, config.cellpose["channel"]) for img in train_images]
    model = models.CellposeModel(gpu=config.cellpose["gpu"], model_type=base_model_type)
    train.train_seg(
        model.net,
        train_data=planes,
        train_labels=train_masks,
        channels=[0, 0],
        n_epochs=n_epochs,
        save_path=save_path,
    )
    return save_path

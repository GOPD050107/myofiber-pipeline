"""TIFF I/O, tissue detection, and whole-slide tiling/stitching.

The stitching algorithm follows the reconstruction strategy described in
Reinbigler et al. 2022 ("MyoSOTHES", Methods -> "Tiling and reconstruction
strategy"): tiles are extracted with an overlap so no fiber is cut by a tile
boundary, each tile is segmented independently, and then duplicate mask
fragments introduced by the overlap are resolved before placing every mask on
the full-image canvas.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
from skimage import filters, measure, morphology
from skimage.color import rgb2gray


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_tif(path: str | Path) -> np.ndarray:
    """Load a `.tif` into a standard (H, W, 3) uint8 RGB array.

    Handles the CZT-style multi-plane axes some scanners emit (e.g. C=3, Z=1,
    T=1 stored as separate planes rather than an interleaved RGB array) by
    reading the series' axes order from tifffile and reassembling accordingly.
    """
    with tifffile.TiffFile(str(path)) as tif:
        series = tif.series[0]
        data = series.asarray()
        axes = series.axes or _guess_axes(data.shape)
    return _to_hwc_uint8_rgb(data, axes)


def _guess_axes(shape: tuple[int, ...]) -> str:
    if len(shape) == 2:
        return "YX"
    if len(shape) == 3:
        # Assume channel-last if the last dim looks like a small channel count.
        return "YXC" if shape[-1] in (1, 3, 4) else "CYX"
    raise ValueError(f"Cannot guess axes for array shape {shape}")


def _to_hwc_uint8_rgb(data: np.ndarray, axes: str) -> np.ndarray:
    axes = axes.upper().replace("S", "C")  # some tools call channel dim "S" (samples)

    for singleton_axis in ("Z", "T", "I"):
        if singleton_axis in axes:
            idx = axes.index(singleton_axis)
            if data.shape[idx] == 1:
                data = np.squeeze(data, axis=idx)
                axes = axes.replace(singleton_axis, "")
            else:
                # Multiple Z/T planes present with no way to disambiguate here:
                # take the first plane rather than silently averaging/guessing.
                data = np.take(data, 0, axis=idx)
                axes = axes.replace(singleton_axis, "")

    if axes == "YXC":
        rgb = data
    elif axes == "CYX":
        rgb = np.moveaxis(data, 0, -1)
    elif axes == "YX":
        rgb = data[..., None]
    else:
        raise ValueError(f"Unsupported TIFF axes order {axes!r} for shape {data.shape}")

    if rgb.shape[-1] == 1:
        rgb = np.repeat(rgb, 3, axis=-1)
    elif rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    elif rgb.shape[-1] != 3:
        raise ValueError(f"Expected 1, 3, or 4 channels, got shape {rgb.shape}")

    return _ensure_uint8(rgb)


def _ensure_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, (0.5, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return arr.astype(np.uint8)


def get_microns_per_pixel(path: str | Path, fallback: Optional[float] = None) -> Optional[float]:
    """Best-effort read of pixel size from TIFF resolution tags.

    Returns `fallback` (default None) if the tags are missing or unparsable —
    callers should fall back to `PipelineConfig.microns_per_pixel` in that case
    rather than trusting an unverified per-file value.
    """
    try:
        with tifffile.TiffFile(str(path)) as tif:
            page = tif.pages[0]
            x_res = page.tags.get("XResolution")
            unit = page.tags.get("ResolutionUnit")
            if x_res is None:
                return fallback
            num, den = x_res.value
            if den == 0:
                return fallback
            pixels_per_unit = num / den
            unit_value = unit.value if unit is not None else 3  # default: centimeter
            unit_to_um = {2: 25_400.0, 3: 10_000.0}  # inch, centimeter -> microns
            um_per_unit = unit_to_um.get(int(unit_value))
            if um_per_unit is None or pixels_per_unit == 0:
                return fallback
            return um_per_unit / pixels_per_unit
    except Exception:
        return fallback


# --------------------------------------------------------------------------
# Tissue detection (used to skip empty background when tiling large scans)
# --------------------------------------------------------------------------
def detect_tissue_bbox(image: np.ndarray, padding: int = 32) -> tuple[int, int, int, int]:
    """Return (row_min, col_min, row_max, col_max) bounding box of tissue."""
    gray = rgb2gray(image)
    thresh = filters.threshold_otsu(gray)
    tissue = gray < thresh  # tissue is darker than the pale background
    tissue = morphology.remove_small_objects(tissue, min_size=256)
    tissue = morphology.binary_closing(tissue, morphology.disk(5))
    if not tissue.any():
        return (0, 0, image.shape[0], image.shape[1])
    rows = np.any(tissue, axis=1)
    cols = np.any(tissue, axis=0)
    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]
    row_min = max(0, row_min - padding)
    col_min = max(0, col_min - padding)
    row_max = min(image.shape[0], row_max + padding)
    col_max = min(image.shape[1], col_max + padding)
    return (int(row_min), int(col_min), int(row_max), int(col_max))


# --------------------------------------------------------------------------
# Tiling
# --------------------------------------------------------------------------
@dataclass
class Tile:
    array: np.ndarray
    row: int  # tile grid row index
    col: int  # tile grid col index
    y0: int  # pixel offset (top-left) in the full image
    x0: int
    n_rows: int  # total tile grid rows
    n_cols: int  # total tile grid cols

    @property
    def is_top(self) -> bool:
        return self.row == 0

    @property
    def is_left(self) -> bool:
        return self.col == 0

    @property
    def is_bottom(self) -> bool:
        return self.row == self.n_rows - 1

    @property
    def is_right(self) -> bool:
        return self.col == self.n_cols - 1


def tile_image(image: np.ndarray, tile_size: int, overlap: int) -> list[Tile]:
    """Split `image` into overlapping tiles covering the full array.

    Overlap ensures no object near a tile boundary is only partially captured
    in every tile that contains it (mirrors MyoSOTHES's 200px overlap at their
    scale, see `PipelineConfig.tiling`).
    """
    h, w = image.shape[:2]
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("overlap must be smaller than tile_size")

    y_starts = list(range(0, max(h - tile_size, 0) + 1, stride))
    if not y_starts or y_starts[-1] + tile_size < h:
        y_starts.append(max(h - tile_size, 0))
    x_starts = list(range(0, max(w - tile_size, 0) + 1, stride))
    if not x_starts or x_starts[-1] + tile_size < w:
        x_starts.append(max(w - tile_size, 0))
    y_starts = sorted(set(y_starts))
    x_starts = sorted(set(x_starts))

    tiles = []
    for row, y0 in enumerate(y_starts):
        for col, x0 in enumerate(x_starts):
            y1 = min(y0 + tile_size, h)
            x1 = min(x0 + tile_size, w)
            tiles.append(
                Tile(
                    array=image[y0:y1, x0:x1],
                    row=row,
                    col=col,
                    y0=y0,
                    x0=x0,
                    n_rows=len(y_starts),
                    n_cols=len(x_starts),
                )
            )
    return tiles


def _clean_tile_mask(label_tile: np.ndarray, tile: Tile, overlap: int) -> np.ndarray:
    """Apply the MyoSOTHES per-tile cleaning rules before placing on the canvas.

    1. Components entirely inside the top/left overlap strip (and not touching
       the strip's inner boundary line) are dropped — they're duplicates of
       what the neighbouring tile already captures cleanly.
    2. Components touching the tile's own right/bottom edge are dropped when
       that edge is an internal (non-WSI-boundary) seam — the neighbouring
       tile holds the complete version of that object.
    """
    label_tile = label_tile.copy()
    h, w = label_tile.shape
    props = measure.regionprops(label_tile)

    keep = set(range(1, label_tile.max() + 1))

    if not tile.is_top or not tile.is_left:
        for region in props:
            lbl = region.label
            min_row, min_col, max_row, max_col = region.bbox
            touches_top_line = (not tile.is_top) and min_row < overlap and max_row > overlap
            touches_left_line = (not tile.is_left) and min_col < overlap and max_col > overlap
            fully_in_top_strip = (not tile.is_top) and max_row <= overlap
            fully_in_left_strip = (not tile.is_left) and max_col <= overlap
            if (fully_in_top_strip and not touches_top_line) or (
                fully_in_left_strip and not touches_left_line
            ):
                keep.discard(lbl)

    for region in props:
        lbl = region.label
        if lbl not in keep:
            continue
        min_row, min_col, max_row, max_col = region.bbox
        touches_right_edge = (not tile.is_right) and max_col >= w
        touches_bottom_edge = (not tile.is_bottom) and max_row >= h
        if touches_right_edge or touches_bottom_edge:
            keep.discard(lbl)

    cleaned = np.where(np.isin(label_tile, list(keep)), label_tile, 0)
    return cleaned


def stitch_label_tiles(
    tile_labels: list[tuple[Tile, np.ndarray]], full_shape: tuple[int, int], overlap: int
) -> np.ndarray:
    """Reassemble per-tile label images into one full-image label image.

    `tile_labels` is a list of (Tile, label_array) pairs, where each
    label_array is the Cellpose/CED output for that tile (0 = background,
    1..N = per-object labels local to that tile).
    """
    canvas = np.zeros(full_shape[:2], dtype=np.int32)
    next_label = 1

    for tile, label_tile in tile_labels:
        cleaned = _clean_tile_mask(label_tile, tile, overlap)
        for region in measure.regionprops(cleaned):
            mask = cleaned == region.label
            rows, cols = np.nonzero(mask)
            global_rows = rows + tile.y0
            global_cols = cols + tile.x0

            existing = canvas[global_rows, global_cols]
            overlapping_labels = set(existing[existing > 0].tolist())
            if overlapping_labels:
                # Resolve nested/duplicate masks introduced at the overlap by
                # keeping the larger of the two, per MyoSOTHES's approach.
                sizes = {lbl: int((canvas == lbl).sum()) for lbl in overlapping_labels}
                largest_existing = max(sizes, key=sizes.get)
                if sizes[largest_existing] >= mask.sum():
                    continue
                for lbl in overlapping_labels:
                    canvas[canvas == lbl] = 0

            canvas[global_rows, global_cols] = next_label
            next_label += 1

    return canvas

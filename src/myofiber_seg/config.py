"""Loads pipeline_config.yaml and resolves physical (um) parameters to pixel units.

Every spatial parameter in the config file is expressed in physical units (um / um^2)
because the reference papers (Strange et al. 2014, Reinbigler et al. 2022) were tuned
at their own scanners' resolution, not ours. Converting through `microns_per_pixel`
here means the whole pipeline only has one number to change if the scanner or
magnification changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "pipeline_config.yaml"


@dataclass
class PipelineConfig:
    """Typed, unit-aware view over pipeline_config.yaml."""

    raw: dict[str, Any]
    root: Path = REPO_ROOT

    # -- calibration ---------------------------------------------------------
    @property
    def microns_per_pixel(self) -> float:
        return float(self.raw["microns_per_pixel"])

    def px(self, microns: float) -> int:
        """Convert a physical length (um) to whole pixels at this calibration."""
        return max(1, round(microns / self.microns_per_pixel))

    def area_px(self, microns_sq: float) -> int:
        """Convert a physical area (um^2) to whole pixels^2 at this calibration."""
        return max(1, round(microns_sq / (self.microns_per_pixel**2)))

    def um(self, pixels: float) -> float:
        """Convert pixels back to physical length (um)."""
        return pixels * self.microns_per_pixel

    def um_sq(self, pixels_sq: float) -> float:
        return pixels_sq * (self.microns_per_pixel**2)

    # -- sections -------------------------------------------------------------
    @property
    def tiling(self) -> dict:
        return self.raw["tiling"]

    @property
    def cellpose(self) -> dict:
        return self.raw["cellpose"]

    @property
    def ced(self) -> dict:
        return self.raw["ced"]

    @property
    def classical(self) -> dict:
        return self.raw["classical"]

    @property
    def classical_filter(self) -> dict:
        return self.raw["classical_filter"]

    @property
    def evaluation(self) -> dict:
        return self.raw["evaluation"]

    @property
    def classifier(self) -> dict:
        return self.raw["classifier"]

    @property
    def sampling(self) -> dict:
        return self.raw["sampling"]

    @property
    def paths(self) -> dict:
        return self.raw["paths"]

    # -- derived pixel-space parameters ---------------------------------------
    def cellpose_diameter_px(self) -> int:
        return self.px(self.cellpose["diameter_um"])

    def tile_size_px(self) -> int:
        return self.px(self.tiling["tile_size_um"])

    def tile_overlap_px(self) -> int:
        return self.px(self.tiling["overlap_um"])

    def should_tile(self, image_shape: tuple[int, int]) -> bool:
        threshold = self.tiling["size_threshold_px"]
        return max(image_shape[:2]) > threshold

    def ced_params_px(self) -> dict:
        c = self.ced
        return {
            "tau": float(c["tau"]),
            "n_iter": int(c["n_iter"]),
            "sigma": self.px(c["sigma_um"]),
            "rho": self.px(c["rho_um"]),
            "c1": float(c["c1"]),
            "c2": float(c["c2"]),
            "min_area_px": self.area_px(c["min_area_um2"]),
            "closing_radius_px": self.px(c["closing_radius_um"]),
            "erosion_px": self.px(c["erosion_um"]),
        }

    def classical_params_px(self) -> dict:
        c = self.classical
        return {
            "denoise_sigma_px": self.px(c["denoise_sigma_um"]),
            "closing_radius_px": self.px(c["closing_radius_um"]),
            "min_area_px": self.area_px(c["min_area_um2"]),
            "h_maxima_prominence_px": self.px(c["h_maxima_prominence_um"]),
        }

    def classical_filter_params_px(self) -> dict:
        f = self.classical_filter
        return {
            "min_area_px": self.area_px(f["min_area_um2"]),
            "max_area_px": self.area_px(f["max_area_um2"]),
            "min_aspect_ratio": float(f["min_aspect_ratio"]),
            "min_solidity": float(f["min_solidity"]),
            "min_circularity": float(f["min_circularity"]),
            "min_red_minus_blue": float(f["min_red_minus_blue"]),
            "min_boundary_support": float(f["min_boundary_support"]),
        }

    # -- paths ------------------------------------------------------------
    def resolve_path(self, key: str) -> Path:
        return self.root / self.paths[key]

    @property
    def raw_dir(self) -> Path:
        return self.resolve_path("raw_dir")

    @property
    def tiles_dir(self) -> Path:
        return self.resolve_path("tiles_dir")

    @property
    def ground_truth_dir(self) -> Path:
        return self.resolve_path("ground_truth_dir")

    @property
    def models_dir(self) -> Path:
        return self.resolve_path("models_dir")

    @property
    def results_dir(self) -> Path:
        return self.resolve_path("results_dir")

    @property
    def sample_sheet_path(self) -> Path:
        return self.root / self.paths["sample_sheet"]


def load_config(path: Optional[Path] = None) -> PipelineConfig:
    """Load `pipeline_config.yaml` (or a given path) into a `PipelineConfig`."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    root = config_path.resolve().parents[1]
    return PipelineConfig(raw=raw, root=root)

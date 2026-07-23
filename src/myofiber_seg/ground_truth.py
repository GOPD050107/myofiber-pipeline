"""Load QuPath GeoJSON annotation exports (see
`notebooks/02_ground_truth_annotation.md`) into label images + per-label
class assignments, for training the orientation classifier and for
evaluating the CED/Cellpose segmentation methods against ground truth.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from skimage.draw import polygon2mask


def load_geojson_annotations(path: str | Path) -> list[dict]:
    """Parse a QuPath GeoJSON export into a list of
    {"class": str | None, "coords": Nx2 array of (x, y)} dicts.

    Handles both flavors of QuPath's classification property layout
    (`properties.classification.name` and a flat `properties.classification`
    string), and both `Polygon` and `MultiPolygon` geometries (using the
    outer ring of the first polygon part for the latter).
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    features = data.get("features", data) if isinstance(data, dict) else data

    annotations = []
    for feature in features:
        geometry = feature.get("geometry", {})
        geom_type = geometry.get("type")
        coordinates = geometry.get("coordinates")
        if geom_type == "Polygon":
            ring = coordinates[0]
        elif geom_type == "MultiPolygon":
            ring = coordinates[0][0]
        else:
            continue

        props = feature.get("properties", {})
        classification = props.get("classification")
        if isinstance(classification, dict):
            class_name = classification.get("name")
        else:
            class_name = classification or props.get("class")

        annotations.append({"class": class_name, "coords": np.array(ring)})
    return annotations


def rasterize_annotations(
    annotations: list[dict], image_shape: tuple[int, int]
) -> tuple[np.ndarray, dict[int, str]]:
    """Rasterize annotation polygons into a label image (0 = background,
    1..N = one label per annotated object) plus a {label: class_name} map.
    """
    label_image = np.zeros(image_shape[:2], dtype=np.int32)
    label_to_class: dict[int, str] = {}
    for i, annotation in enumerate(annotations, start=1):
        coords_xy = annotation["coords"]
        coords_rc = coords_xy[:, ::-1]  # GeoJSON is (x, y); polygon2mask wants (row, col)
        mask = polygon2mask(image_shape[:2], coords_rc)
        if not mask.any():
            continue
        label_image[mask] = i
        label_to_class[i] = annotation["class"]
    return label_image, label_to_class


def load_ground_truth_label_image(
    path: str | Path, image_shape: tuple[int, int]
) -> tuple[np.ndarray, dict[int, str]]:
    """Convenience wrapper: GeoJSON path -> (label_image, label_to_class)."""
    annotations = load_geojson_annotations(path)
    return rasterize_annotations(annotations, image_shape)

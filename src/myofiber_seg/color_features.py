"""Per-object color statistics, used to reject non-fiber tissue (blood
vessels, nerve bundles, connective tissue) that classical shape rules alone
let through.

Discovered empirically on this dataset (see the QC overlays that motivated
it): a blood vessel/connective-tissue band running through otherwise
well-segmented tissue gets fragmented by the watershed step into several
small blobs that individually pass the shape filter (roughly round,
solid). What distinguishes them from real fibers is color, not shape — H&E
eosin-stained fiber sarcoplasm is consistently strongly red relative to
blue (mean red-channel minus mean blue-channel roughly 30-59 across one
test image), while the vessel/connective fragments cluster distinctly lower
(roughly -2 to 22 in the same image) — a clean, real bimodal gap in the
measured data, not an assumed constant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import regionprops


def compute_color_features(image_rgb: np.ndarray, label_image: np.ndarray) -> pd.DataFrame:
    """Per-label mean R/G/B and the red-minus-blue discriminator."""
    r_channel = image_rgb[..., 0].astype(np.float64)
    g_channel = image_rgb[..., 1].astype(np.float64)
    b_channel = image_rgb[..., 2].astype(np.float64)

    records = []
    for region in regionprops(label_image):
        mask = label_image == region.label
        r_mean = r_channel[mask].mean()
        g_mean = g_channel[mask].mean()
        b_mean = b_channel[mask].mean()
        records.append(
            {
                "label": region.label,
                "mean_red": r_mean,
                "mean_green": g_mean,
                "mean_blue": b_mean,
                "red_minus_blue": r_mean - b_mean,
            }
        )
    return pd.DataFrame.from_records(records).set_index("label") if records else pd.DataFrame()

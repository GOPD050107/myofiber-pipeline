"""Fiber-level and group-level morphometrics.

Includes the balanced per-mouse subsampling requested by the user: mice were
sampled unevenly (more images/fibers available for some animals than others),
so pooling every detected fiber into group statistics would let
heavily-sampled mice dominate the result. `balanced_subsample` caps each
mouse's contribution to a common target count *before* any pooling; the
group-level stats additionally use a mixed-effects model (animal as random
effect) to guard against residual pseudoreplication from measuring many
fibers per animal.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def variability_coefficient(diameters_um: pd.Series) -> float:
    """VC = 1000 * std / mean, per Strange et al. (Methods -> Morphometric
    measures, Eq. 6). VC < 250 is considered normal for a healthy population.
    """
    diameters_um = diameters_um.dropna()
    if len(diameters_um) == 0 or diameters_um.mean() == 0:
        return float("nan")
    return float(1000 * diameters_um.std() / diameters_um.mean())


def balanced_subsample(
    df: pd.DataFrame,
    group_col: str = "mouse_id",
    n: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Subsample `df` so every `group_col` value (mouse) contributes exactly
    `n` rows (fibers), chosen without replacement.

    If `n` is None, uses the smallest group size found in `df` — fully
    data-driven, no magic number, and guarantees every mouse can supply the
    requested count. Raises if an explicit `n` exceeds some group's size,
    since silently sampling with replacement would fabricate data for the
    under-sampled animal.
    """
    counts = df.groupby(group_col).size()
    if n is None:
        n = int(counts.min())
    elif counts.min() < n:
        short = counts[counts < n]
        raise ValueError(
            f"target_fibers_per_mouse={n} exceeds available count for: "
            f"{short.to_dict()}. Lower the target or exclude those mice."
        )
    # Deliberately avoid groupby(...).apply(...) here: recent pandas versions
    # (the `include_groups` change) can silently drop the grouping column
    # from what the applied function sees/returns, which would strip
    # `group_col` right out of the result. Sampling indices per-group and
    # re-selecting with .loc sidesteps that entirely.
    sampled_index = []
    for _, group_df in df.groupby(group_col):
        sampled_index.extend(group_df.sample(n=n, random_state=seed).index)
    return df.loc[sampled_index].reset_index(drop=True)


def balanced_subsample_images(
    sample_sheet: pd.DataFrame,
    group_col: str = "mouse_id",
    image_col: str = "filename",
    n: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Same idea as `balanced_subsample`, applied at the image/ROI level —
    caps how many images per mouse enter the analysis, for cases where the
    imbalance is in how many sections were imaged per animal rather than
    (or in addition to) how many fibers were detected per image.
    """
    return balanced_subsample(sample_sheet, group_col=group_col, n=n, seed=seed).rename(
        columns={image_col: image_col}
    )


def aggregate_by_group(
    fiber_df: pd.DataFrame,
    group_cols: list[str],
    diameter_col: str = "feret_min_um",
    area_col: str = "area_um2",
    animal_col: str = "animal_id",
) -> pd.DataFrame:
    """Per-group (e.g. genotype x diet) summary: mean/median CSA, mean
    diameter, and variability coefficient, mirroring the metrics reported in
    Strange et al. Table 2 and Reinbigler et al. Fig. 6.
    """
    def _summarize(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "n_fibers": len(g),
                "n_animals": g[animal_col].nunique() if animal_col in g else np.nan,
                "mean_csa_um2": g[area_col].mean(),
                "mean_diameter_um": g[diameter_col].mean(),
                "std_diameter_um": g[diameter_col].std(),
                "variability_coefficient": variability_coefficient(g[diameter_col]),
            }
        )

    return fiber_df.groupby(group_cols).apply(_summarize).reset_index()


def fit_mixed_effects(
    fiber_df: pd.DataFrame,
    outcome_col: str,
    fixed_effects: list[str],
    group_col: str = "mouse_id",
):
    """Fit a linear mixed-effects model with `group_col` (animal) as a random
    intercept, so per-fiber measurements within the same mouse aren't treated
    as independent samples (pseudoreplication). Requires `statsmodels`.

    `fixed_effects` should be categorical columns already present in
    `fiber_df` (e.g. ["genotype", "diet"]); an interaction term is added
    automatically when both are supplied.
    """
    import statsmodels.formula.api as smf

    if len(fixed_effects) == 2:
        formula = f"{outcome_col} ~ C({fixed_effects[0]}) * C({fixed_effects[1]})"
    else:
        terms = " + ".join(f"C({col})" for col in fixed_effects)
        formula = f"{outcome_col} ~ {terms}"

    model = smf.mixedlm(formula, data=fiber_df, groups=fiber_df[group_col])
    return model.fit()

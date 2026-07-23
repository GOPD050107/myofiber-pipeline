"""Coherence-Enhancing Diffusion (CED) segmentation pipeline (Strange et al. 2014).

There is no off-the-shelf Python package for CED filtering, so the structure
tensor / diffusion tensor equations from the paper (Methods -> "Coherence-
Enhancing Diffusion (CED) filters", Eqs. 1-4) are implemented directly here,
followed by the paper's Otsu threshold -> morphological closing ->
marker-controlled watershed post-processing (Methods -> "Morphological
filtering and watershed transform").

Runs entirely on CPU/numpy/scipy — no GPU or training data required.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation
from skimage.filters import threshold_otsu

from myofiber_seg.config import PipelineConfig
from myofiber_seg.preprocess import preprocess_for_ced


def _structure_tensor(image: np.ndarray, sigma: float, rho: float):
    """J_rho(grad u_sigma) from Eq. 2: regularise with sigma, take gradients,
    form the outer product field, regularise again with rho (integration
    scale)."""
    smoothed = ndi.gaussian_filter(image, sigma=sigma) if sigma > 0 else image
    gy, gx = np.gradient(smoothed)
    j11 = ndi.gaussian_filter(gx * gx, sigma=rho)
    j22 = ndi.gaussian_filter(gy * gy, sigma=rho)
    j12 = ndi.gaussian_filter(gx * gy, sigma=rho)
    return j11, j12, j22


def _eigen_field(j11: np.ndarray, j12: np.ndarray, j22: np.ndarray):
    """Eigen-decomposition of the field of symmetric 2x2 structure-tensor
    matrices, via `numpy.linalg.eigh` batched over the (H, W) grid.

    Returns (mu1, mu2, v1, v2): mu1 >= mu2 are the eigenvalues, v1 the unit
    eigenvector for mu1 (direction of maximum contrast, i.e. across a
    boundary), v2 the eigenvector for mu2 (coherence orientation, i.e. along
    a boundary/fibre structure).
    """
    h, w = j11.shape
    matrices = np.empty((h, w, 2, 2), dtype=np.float64)
    matrices[..., 0, 0] = j11
    matrices[..., 0, 1] = j12
    matrices[..., 1, 0] = j12
    matrices[..., 1, 1] = j22
    eigvals, eigvecs = np.linalg.eigh(matrices)  # ascending order
    mu2, mu1 = eigvals[..., 0], eigvals[..., 1]
    v2, v1 = eigvecs[..., :, 0], eigvecs[..., :, 1]
    return mu1, mu2, v1, v2


def _diffusion_tensor(mu1, mu2, v1, v2, c1: float, c2: float):
    """Assemble the CED diffusion tensor D from Eqs. 3-4: lambda1 := c1
    (suppressed diffusion across a coherent structure), lambda2 grows toward
    1 as coherence (mu1 - mu2)^2 increases (strong diffusion along a
    structure / within a uniform fibre interior)."""
    diff_sq = (mu1 - mu2) ** 2
    with np.errstate(divide="ignore", over="ignore"):
        lambda2 = np.where(
            diff_sq < 1e-12, c1, c1 + (1 - c1) * np.exp(-c2 / np.maximum(diff_sq, 1e-12))
        )
    lambda1 = np.full_like(lambda2, c1)

    v1x, v1y = v1[..., 0], v1[..., 1]
    v2x, v2y = v2[..., 0], v2[..., 1]

    d11 = lambda1 * v1x**2 + lambda2 * v2x**2
    d22 = lambda1 * v1y**2 + lambda2 * v2y**2
    d12 = lambda1 * v1x * v1y + lambda2 * v2x * v2y
    return d11, d12, d22


def _diffusion_step(u: np.ndarray, d11, d12, d22, dt: float) -> np.ndarray:
    """One explicit finite-difference step of du/dt = div(D grad u)."""
    uy, ux = np.gradient(u)
    flux_x = d11 * ux + d12 * uy
    flux_y = d12 * ux + d22 * uy
    _, dflux_x_dx = np.gradient(flux_x)
    dflux_y_dy, _ = np.gradient(flux_y)
    divergence = dflux_x_dx + dflux_y_dy
    return u + dt * divergence


def ced_filter(
    image: np.ndarray, sigma: float, rho: float, c1: float, c2: float, tau: float, n_iter: int
) -> np.ndarray:
    """Apply n_iter steps of Coherence-Enhancing Diffusion to a float [0, 1]
    grayscale image. The structure tensor is recomputed each iteration
    (nonlinear diffusion) from the current image state.

    The explicit scheme is only conditionally stable, so each requested
    outer step of size `tau` is internally subdivided into enough smaller
    sub-steps to satisfy a conservative CFL-like bound — this keeps `tau`
    matching the paper's published parameter while staying numerically
    stable regardless of its magnitude.
    """
    u = image.astype(np.float64).copy()
    for _ in range(n_iter):
        j11, j12, j22 = _structure_tensor(u, sigma=sigma, rho=rho)
        mu1, mu2, v1, v2 = _eigen_field(j11, j12, j22)
        d11, d12, d22 = _diffusion_tensor(mu1, mu2, v1, v2, c1=c1, c2=c2)

        d_max = float(np.max(d11 + d22)) + 1e-8
        dt_stable = 0.2 / d_max
        n_substeps = max(1, int(np.ceil(tau / dt_stable)))
        dt = tau / n_substeps

        for _ in range(n_substeps):
            u = _diffusion_step(u, d11, d12, d22, dt)
        u = np.clip(u, 0.0, 1.0)
    return u


def segment(image_rgb: np.ndarray, config: PipelineConfig, clear_image_border: bool = True) -> np.ndarray:
    """Full CED pipeline: pre-process -> CED filter -> Otsu threshold ->
    morphological closing -> marker-controlled watershed -> small-object
    removal. Returns an int32 label image (0 = background).
    """
    params = config.ced_params_px()

    gray = preprocess_for_ced(image_rgb)
    filtered = ced_filter(
        gray,
        sigma=params["sigma"],
        rho=params["rho"],
        c1=params["c1"],
        c2=params["c2"],
        tau=params["tau"],
        n_iter=params["n_iter"],
    )

    threshold = threshold_otsu(filtered)
    boundary_mask = filtered > threshold
    # Boundaries should be a thin minority network, not the majority of the
    # image — auto-correct polarity in case the stain-separation step
    # produced the opposite convention from Strange et al.'s NMF unmixing.
    if boundary_mask.mean() > 0.5:
        boundary_mask = ~boundary_mask

    boundary_mask = morphology.closing(boundary_mask, morphology.disk(params["closing_radius_px"]))
    fiber_mask = ~boundary_mask

    sure_fg = morphology.erosion(fiber_mask, morphology.disk(params["erosion_px"]))
    markers = measure.label(sure_fg)
    distance = ndi.distance_transform_edt(fiber_mask)
    labels = segmentation.watershed(-distance, markers, mask=fiber_mask)

    # NOTE: do not re-label by connectivity here — adjacent watershed regions
    # touch with no background gap between them, so a connectivity-based
    # relabel would silently merge separate fibers back together. Each
    # watershed label already uniquely identifies one fiber.
    labels = morphology.remove_small_objects(labels, min_size=params["min_area_px"])
    if clear_image_border:
        labels = segmentation.clear_border(labels)
    return labels.astype(np.int32)

"""Segmentation quality metrics for comparing the CED and Cellpose pipelines
against manually-annotated ground truth.

Implements:
  - IoU-based True Positive / False Positive / False Negative matching and
    F1-score, RMSE on a chosen morphometric (diameter/area), following
    Reinbigler et al. 2022 (Methods -> "Segmentation quality measure").
  - Fragmentation and congealment, following Strange et al. 2014
    (Evaluation -> "Fragmentation and congealment").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.measure import regionprops


def _iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection / union) if union > 0 else 0.0


@dataclass
class MatchResult:
    true_positives: list[tuple[int, int]]  # (pred_label, gt_label)
    false_positives: list[int]  # pred labels with no matching gt
    false_negatives: list[int]  # gt labels with no matching pred

    @property
    def precision(self) -> float:
        tp = len(self.true_positives)
        denom = tp + len(self.false_positives)
        return tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        tp = len(self.true_positives)
        denom = tp + len(self.false_negatives)
        return tp / denom if denom else 0.0

    @property
    def f1_score(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def match_predictions_to_ground_truth(
    pred_labels: np.ndarray, gt_labels: np.ndarray, iou_threshold: float = 0.5
) -> MatchResult:
    """One-to-one match predicted regions to ground-truth regions by IoU."""
    pred_regions = {r.label: r for r in regionprops(pred_labels)}
    gt_regions = {r.label: r for r in regionprops(gt_labels)}

    best_iou: dict[int, tuple[int, float]] = {}  # pred_label -> (gt_label, iou)
    for gt_label, gt_region in gt_regions.items():
        gt_mask = gt_labels == gt_label
        min_row, min_col, max_row, max_col = gt_region.bbox
        candidate_pred_labels = np.unique(pred_labels[min_row:max_row, min_col:max_col])
        candidate_pred_labels = candidate_pred_labels[candidate_pred_labels > 0]
        for pred_label in candidate_pred_labels:
            pred_mask = pred_labels == pred_label
            iou = _iou(pred_mask, gt_mask)
            if iou < iou_threshold:
                continue
            if pred_label not in best_iou or iou > best_iou[pred_label][1]:
                best_iou[pred_label] = (gt_label, iou)

    matched_gt = set()
    true_positives = []
    for pred_label, (gt_label, _iou_value) in sorted(best_iou.items(), key=lambda kv: -kv[1][1]):
        if gt_label in matched_gt:
            continue
        matched_gt.add(gt_label)
        true_positives.append((pred_label, gt_label))

    matched_pred = {p for p, _ in true_positives}
    false_positives = [p for p in pred_regions if p not in matched_pred]
    false_negatives = [g for g in gt_regions if g not in matched_gt]

    return MatchResult(true_positives, false_positives, false_negatives)


def diameter_rmse(
    pred_labels: np.ndarray,
    gt_labels: np.ndarray,
    matches: MatchResult,
    diameter_fn,
) -> float:
    """RMSE between predicted and ground-truth diameter over matched (TP) pairs.

    `diameter_fn(region)` should return a scalar diameter for a
    `skimage.measure._regionprops.RegionProperties` object (e.g. minor axis
    length), matching Strange et al.'s use of the minor axis as the diameter
    least affected by oblique sectioning.
    """
    if not matches.true_positives:
        return float("nan")
    pred_props = {r.label: r for r in regionprops(pred_labels)}
    gt_props = {r.label: r for r in regionprops(gt_labels)}
    errors = []
    for pred_label, gt_label in matches.true_positives:
        pred_d = diameter_fn(pred_props[pred_label])
        gt_d = diameter_fn(gt_props[gt_label])
        errors.append((pred_d - gt_d) ** 2)
    return float(np.sqrt(np.mean(errors)))


def fragmentation(gt_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """F = p/n: fraction of ground-truth fibers split into multiple predicted
    components (Strange et al., Evaluation -> Fragmentation and congealment).
    """
    gt_regions = regionprops(gt_labels)
    if not gt_regions:
        return 0.0
    fragmented = 0
    for region in gt_regions:
        mask = gt_labels == region.label
        n_components = len(np.unique(pred_labels[mask])[np.unique(pred_labels[mask]) > 0])
        if n_components > 1:
            fragmented += 1
    return fragmented / len(gt_regions)


def congealment(gt_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """C = q/n: fraction of ground-truth fibers whose predicted region spans
    multiple ground-truth fibers (Strange et al., same section).
    """
    gt_regions = regionprops(gt_labels)
    n = len(gt_regions)
    if n == 0:
        return 0.0
    congealed_gt_labels = set()
    for pred_region in regionprops(pred_labels):
        mask = pred_labels == pred_region.label
        overlapping_gt = np.unique(gt_labels[mask])
        overlapping_gt = overlapping_gt[overlapping_gt > 0]
        if len(overlapping_gt) > 1:
            congealed_gt_labels.update(overlapping_gt.tolist())
    return len(congealed_gt_labels) / n


def summarize_method(
    pred_labels: np.ndarray,
    gt_labels: np.ndarray,
    iou_threshold: float,
    diameter_fn,
) -> dict:
    """One-stop metric bundle for comparing a segmentation method against
    ground truth: precision, recall, F1, diameter RMSE, fragmentation,
    congealment."""
    matches = match_predictions_to_ground_truth(pred_labels, gt_labels, iou_threshold)
    return {
        "precision": matches.precision,
        "recall": matches.recall,
        "f1_score": matches.f1_score,
        "n_true_positive": len(matches.true_positives),
        "n_false_positive": len(matches.false_positives),
        "n_false_negative": len(matches.false_negatives),
        "diameter_rmse": diameter_rmse(pred_labels, gt_labels, matches, diameter_fn),
        "fragmentation": fragmentation(gt_labels, pred_labels),
        "congealment": congealment(gt_labels, pred_labels),
    }

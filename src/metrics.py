# -*- coding: utf-8 -*-
"""Evaluation metrics matching the cluster-level fair NMS protocol (Proposition 2 & 3)."""

from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
from scipy import ndimage


def blob_area_a_cell(det_masks: Iterable[np.ndarray], guard_masks: Iterable[np.ndarray]) -> float:
    """Compute average background connected-component blob area A_cell (8-connectivity).

    A_cell == 1.00 under KxK NMS suppression when detections collapse to isolated single peaks.
    """
    n_fg = 0
    n_comp = 0
    struct = np.ones((3, 3), dtype=np.int8)
    for det, gm in zip(det_masks, guard_masks):
        bg_det = np.asarray(det, dtype=bool) & (~np.asarray(gm, dtype=bool))
        if not bg_det.any():
            continue
        n_fg += int(bg_det.sum())
        _, nc = ndimage.label(bg_det, structure=struct)
        n_comp += int(nc)
    return float(n_fg / max(n_comp, 1)) if n_comp > 0 else 1.0


def cluster_fa_and_pd(
    det_masks: List[np.ndarray],
    guard_masks: List[np.ndarray],
    target_boxes_per_frame: List[List[Tuple[int, int, int, int]]],
    pfa_nominal: float = 1.0e-4,
) -> Dict[str, float]:
    """Evaluate frame-averaged false alarms per frame, cell Pfa, deploy drift, and box-hit Pd.

    Each entry in `target_boxes_per_frame[t]` is `(r0, r1, c0, c1)` half-open box coordinates.
    """
    fa_cells = 0
    fa_clusters = 0
    total_bg_cells = 0
    hits = 0
    total_targets = 0
    struct = np.ones((3, 3), dtype=np.int8)

    for det, gm, boxes in zip(det_masks, guard_masks, target_boxes_per_frame):
        det_b = np.asarray(det, dtype=bool)
        gm_b = np.asarray(gm, dtype=bool)
        bg = det_b & (~gm_b)
        fa_cells += int(bg.sum())
        total_bg_cells += int((~gm_b).sum())
        if bg.any():
            _, nc = ndimage.label(bg, structure=struct)
            fa_clusters += int(nc)
        for r0, r1, c0, c1 in boxes:
            total_targets += 1
            if det_b[r0:r1, c0:c1].any():
                hits += 1

    n_fr = max(len(det_masks), 1)
    pfa_obs = float(fa_cells / max(total_bg_cells, 1))
    return dict(
        pd_pct=float(100.0 * hits / max(total_targets, 1)),
        fa_clusters_per_frame=float(fa_clusters / n_fr),
        fa_cells_per_frame=float(fa_cells / n_fr),
        pfa_obs=pfa_obs,
        drift_ratio=float(pfa_obs / float(pfa_nominal)),
        a_cell=float(fa_cells / max(fa_clusters, 1)) if fa_clusters > 0 else 1.0,
    )


def deploy_drift_ratio(pfa_observed: float, pfa_nominal: float = 1.0e-4) -> float:
    """Compute operational false-alarm drift ratio Pfa_hat / Pfa_nom."""
    return float(pfa_observed) / float(pfa_nominal)

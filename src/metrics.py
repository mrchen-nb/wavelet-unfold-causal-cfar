# -*- coding: utf-8 -*-
"""Evaluation metrics for fair NMS cluster protocols (Remark 1 & Theorem 2)
and cross-protocol connected-component / IR pixel mask benchmarks (Tables S-XIII & S-XIV).
"""

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from scipy import ndimage

_STRUCT_8 = np.ones((3, 3), dtype=np.int32)


def blob_area_a_cell(det_masks: Iterable[np.ndarray], guard_masks: Iterable[np.ndarray]) -> float:
    """Compute average background connected-component blob area A_cell (8-connectivity).

    A_cell == 1.00 under KxK NMS suppression when detections collapse to isolated single peaks.
    """
    n_fg = 0
    n_comp = 0
    for det, gm in zip(det_masks, guard_masks):
        bg_det = np.asarray(det, dtype=bool) & (~np.asarray(gm, dtype=bool))
        if not bg_det.any():
            continue
        n_fg += int(bg_det.sum())
        _, nc = ndimage.label(bg_det, structure=_STRUCT_8)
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

    for det, gm, boxes in zip(det_masks, guard_masks, target_boxes_per_frame):
        det_b = np.asarray(det, dtype=bool)
        gm_b = np.asarray(gm, dtype=bool)
        bg = det_b & (~gm_b)
        fa_cells += int(bg.sum())
        total_bg_cells += int((~gm_b).sum())
        if bg.any():
            _, nc = ndimage.label(bg, structure=_STRUCT_8)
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


def _cc_stats_8conn(
    mask_bool: np.ndarray,
    score_map: Optional[np.ndarray] = None,
    min_area: int = 1,
) -> List[Dict[str, object]]:
    lab, n = ndimage.label(np.asarray(mask_bool, dtype=bool).astype(np.int32), structure=_STRUCT_8)
    if n == 0:
        return []
    rr, cc = np.nonzero(lab)
    if rr.size == 0:
        return []
    lbl = lab[rr, cc]
    areas = np.bincount(lbl, minlength=n + 1)
    r_sum = np.bincount(lbl, weights=rr, minlength=n + 1)
    c_sum = np.bincount(lbl, weights=cc, minlength=n + 1)
    h, w = mask_bool.shape
    r_min = np.full(n + 1, h, dtype=np.int32)
    r_max = np.full(n + 1, -1, dtype=np.int32)
    c_min = np.full(n + 1, w, dtype=np.int32)
    c_max = np.full(n + 1, -1, dtype=np.int32)
    np.minimum.at(r_min, lbl, rr)
    np.maximum.at(r_max, lbl, rr)
    np.minimum.at(c_min, lbl, cc)
    np.maximum.at(c_max, lbl, cc)
    s_max = None
    if score_map is not None:
        s_max = np.full(n + 1, -1e9, dtype=np.float64)
        np.maximum.at(s_max, lbl, score_map[rr, cc].astype(np.float64))

    out: List[Dict[str, object]] = []
    for k in np.nonzero(areas[1:] >= int(min_area))[0] + 1:
        ak = int(areas[k])
        out.append(
            dict(
                area=ak,
                cy=float(r_sum[k] / ak),
                cx=float(c_sum[k] / ak),
                box=[float(c_min[k]), float(r_min[k]), float(c_max[k] + 1), float(r_max[k] + 1)],
                score=float(s_max[k]) if s_max is not None else 1.0,
            )
        )
    return out


def compute_ir_mask_metrics(
    score_maps: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    thr: float = 0.0,
    centroid_dist_px: float = 3.0,
) -> Dict[str, float]:
    """Compute pixel IoU, image-mean nIoU, F1, centroid Pd (<3 px), and pixel Fa (x1e-6)."""
    tot_tp = tot_fp = tot_fn = 0
    tot_pixels = tot_gt_tgts = tot_matched_tgts = tot_fa_pixels = 0
    img_ious: List[float] = []

    for sc, gt_raw in zip(score_maps, gt_masks):
        pred = np.asarray(sc, dtype=np.float32) > float(thr)
        gt = np.asarray(gt_raw, dtype=bool)
        tot_pixels += int(gt.size)

        tp = int(np.logical_and(pred, gt).sum())
        fp = int(np.logical_and(pred, ~gt).sum())
        fn = int(np.logical_and(~pred, gt).sum())
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        if gt.any() or pred.any():
            img_ious.append(tp / max(tp + fp + fn, 1))

        pred_ccs = _cc_stats_8conn(pred)
        gt_ccs = _cc_stats_8conn(gt)
        tot_gt_tgts += len(gt_ccs)

        pairs = []
        for gi, g_c in enumerate(gt_ccs):
            for pi, p_c in enumerate(pred_ccs):
                dist = math.hypot(float(g_c["cy"]) - float(p_c["cy"]), float(g_c["cx"]) - float(p_c["cx"]))
                if dist < float(centroid_dist_px):
                    pairs.append((dist, gi, pi))
        pairs.sort(key=lambda x: x[0])

        matched_g, matched_p = set(), set()
        for _, gi, pi in pairs:
            if gi not in matched_g and pi not in matched_p:
                matched_g.add(gi)
                matched_p.add(pi)

        tot_matched_tgts += len(matched_g)
        for pi, p_c in enumerate(pred_ccs):
            if pi not in matched_p:
                tot_fa_pixels += int(p_c["area"])

    return dict(
        IoU=float(100.0 * tot_tp / max(tot_tp + tot_fp + tot_fn, 1)),
        nIoU=float(100.0 * np.mean(img_ious)) if img_ious else 0.0,
        F1=float(100.0 * (2.0 * tot_tp) / max(2 * tot_tp + tot_fp + tot_fn, 1)),
        Pd=float(100.0 * tot_matched_tgts / max(tot_gt_tgts, 1)),
        Fa_1e6=float(1e6 * tot_fa_pixels / max(tot_pixels, 1)),
    )


def compute_cc_box_ap_f1(
    score_maps: Sequence[np.ndarray],
    gt_boxes_xywh: Sequence[Sequence[Tuple[float, float, float, float]]],
    thr: float = 0.0,
    min_area: int = 2,
) -> Dict[str, float]:
    """Compute PASCAL all-point connected-component AP50, AP75, and max F1@0.5."""
    all_preds: List[Tuple[float, int, List[float]]] = []
    gt_by_img: Dict[int, np.ndarray] = {}
    tot_gt = 0

    for idx, (sc, boxes) in enumerate(zip(score_maps, gt_boxes_xywh)):
        gboxes = [[float(x), float(y), float(x + w), float(y + h)] for x, y, w, h in boxes if w >= 2.0 and h >= 2.0]
        gt_by_img[idx] = np.asarray(gboxes, dtype=np.float64)
        tot_gt += len(gboxes)
        sc_arr = np.asarray(sc, dtype=np.float32)
        ccs = _cc_stats_8conn(sc_arr > float(thr), score_map=sc_arr, min_area=min_area)
        for c in ccs:
            all_preds.append((float(c["score"]), idx, c["box"]))

    if tot_gt == 0 or not all_preds:
        return dict(AP50=0.0, AP75=0.0, best_F1_50=0.0, n_preds=float(len(all_preds)), n_gt=float(tot_gt))

    all_preds.sort(key=lambda x: x[0], reverse=True)
    n_p = len(all_preds)

    def _eval(iou_thr: float) -> Tuple[float, float]:
        used = {idx: np.zeros(len(gt_by_img[idx]), dtype=bool) for idx in gt_by_img}
        tp = np.zeros(n_p, dtype=np.float64)
        fp = np.zeros(n_p, dtype=np.float64)
        for pi, (_, idx, bx) in enumerate(all_preds):
            gbs = gt_by_img[idx]
            if len(gbs) == 0:
                fp[pi] = 1.0
                continue
            p = np.asarray([bx], dtype=np.float64)
            ix0 = np.maximum(p[:, None, 0], gbs[None, :, 0])
            iy0 = np.maximum(p[:, None, 1], gbs[None, :, 1])
            ix1 = np.minimum(p[:, None, 2], gbs[None, :, 2])
            iy1 = np.minimum(p[:, None, 3], gbs[None, :, 3])
            inter = np.maximum(ix1 - ix0, 0.0) * np.maximum(iy1 - iy0, 0.0)
            ap = (p[0, 2] - p[0, 0]) * (p[0, 3] - p[0, 1])
            ag = (gbs[:, 2] - gbs[:, 0]) * (gbs[:, 3] - gbs[:, 1])
            ious = inter[0] / np.maximum(ap + ag - inter[0], 1e-9)
            j_best = int(np.argmax(ious))
            if ious[j_best] >= iou_thr and not used[idx][j_best]:
                used[idx][j_best] = True
                tp[pi] = 1.0
            else:
                fp[pi] = 1.0
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        rec = tp_c / float(tot_gt)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        k_idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap_val = float(np.sum((mrec[k_idx + 1] - mrec[k_idx]) * mpre[k_idx + 1]) * 100.0)
        f1_arr = (2.0 * prec * rec) / np.maximum(prec + rec, 1e-9)
        return ap_val, float(np.max(f1_arr) * 100.0)

    ap50, best_f1 = _eval(0.50)
    ap75, _ = _eval(0.75)
    return dict(AP50=ap50, AP75=ap75, best_F1_50=best_f1, n_preds=float(n_p), n_gt=float(tot_gt))

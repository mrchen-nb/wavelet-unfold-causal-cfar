# -*- coding: utf-8 -*-
"""Upper-tail NMS Peak pAUC loss, dual-pol Bragg-unmasking mask (Remark 1 & Lemma 1), and SoftIoU segmentation control."""

from typing import Dict, Optional
import torch
import torch.nn.functional as F


def build_pol_and_ignore_mask(
    base_unlabeled_mask: torch.Tensor,
    scr_vv: torch.Tensor,
    scr_hh: torch.Tensor,
    scr_thr: float = 5.0,
) -> torch.Tensor:
    """Construct dual-pol conjunction ignore mask `pol_and` (Remark 1).

    Ignores unknown bright metallic ships (`SCR_VV > thr & SCR_HH > thr`) while preserving
    100% of VV-dominant breaking Bragg sea spikes (`SCR_VV > thr & SCR_HH <= thr`) as active negatives.
    """
    return base_unlabeled_mask.bool() & (scr_vv > float(scr_thr)) & (scr_hh > float(scr_thr))


def ignore_focal_dice_loss(
    logit: torch.Tensor,
    target: torch.Tensor,
    ignore: Optional[torch.Tensor] = None,
    alpha: float = 0.75,
    gamma: float = 2.0,
    dice_w: float = 0.5,
) -> torch.Tensor:
    """Ignore-protected Focal-BCE + Soft-Dice loss."""
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    pt = target * p + (1.0 - target) * (1.0 - p)
    w = (alpha * target + (1.0 - alpha) * (1.0 - target)) * ((1.0 - pt) ** gamma)
    valid = (1.0 - ignore) if ignore is not None else torch.ones_like(target)
    valid = torch.clamp(valid + target, 0.0, 1.0)
    focal = (w * bce * valid).sum() / valid.sum().clamp(min=1.0)

    inter = (p * target * valid).sum(dim=(1, 2, 3))
    den = (p * valid).sum(dim=(1, 2, 3)) + (target * valid).sum(dim=(1, 2, 3)) + 1.0
    dice = (1.0 - (2.0 * inter + 1.0) / den).mean()
    return focal + dice_w * dice


def compute_rec_loss(
    aux: Optional[Dict[str, torch.Tensor]],
    target: torch.Tensor,
    ignore: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Self-supervised dual/single-pol low-rank clutter reconstruction Smooth-L1 loss."""
    if aux is None:
        return None
    valid = torch.ones_like(target) if ignore is None else torch.clamp(1.0 - ignore + target, 0.0, 1.0)
    denom = valid.sum().clamp(min=1.0)
    terms = []
    if "rec" in aux and "x_ref" in aux:
        terms.append((F.smooth_l1_loss(aux["rec"], aux["x_ref"], reduction="none") * valid).sum() / denom)
    if "rec_v" in aux and "x_ref_v" in aux:
        terms.append((F.smooth_l1_loss(aux["rec_v"], aux["x_ref_v"], reduction="none") * valid).sum() / denom)
    if "rec_h" in aux and "x_ref_h" in aux:
        terms.append((F.smooth_l1_loss(aux["rec_h"], aux["x_ref_h"], reduction="none") * valid).sum() / denom)
    if not terms:
        return None
    return sum(terms) / float(len(terms))


def peak_pauc_loss(
    logit: torch.Tensor,
    aux: Optional[Dict[str, torch.Tensor]],
    y_heat: Optional[torch.Tensor],
    y_mask: torch.Tensor,
    off_gt: Optional[torch.Tensor],
    peak_mask: Optional[torch.Tensor],
    ignore: Optional[torch.Tensor] = None,
    topk_patch: int = 16,
    topk_batch: int = 48,
    tau: float = 1.5,
    margin: float = 1.5,
    lam_pauc: float = 0.35,
    lam_rec: float = 0.15,
    tail_w: float = 0.08,
    pos_k: int = 7,
) -> torch.Tensor:
    """Smooth upper-tail partial-AUC peak ranking loss over 5x5 NMS surviving background peaks."""
    det_loss = ignore_focal_dice_loss(logit, y_mask, ignore=ignore)
    rec_loss = compute_rec_loss(aux, y_mask, ignore=ignore)
    total = det_loss if rec_loss is None else (det_loss + float(lam_rec) * rec_loss)

    ign_i2 = torch.zeros_like(y_mask) if ignore is None else ignore
    y_dil = F.max_pool2d(y_mask, kernel_size=5, stride=1, padding=2)
    valid_neg = torch.clamp(1.0 - ign_i2 - y_dil, 0.0, 1.0)
    lm5 = F.max_pool2d(logit, kernel_size=5, stride=1, padding=2)
    is_bg_peak = (logit >= (lm5 - 1e-5)) & (valid_neg > 0.5)

    b = logit.shape[0]
    neg_map = torch.where(is_bg_peak, logit, logit.new_full((), -30.0)).view(b, -1)
    k_p = min(int(topk_patch), neg_map.shape[1])
    neg_top_b, _ = torch.topk(neg_map, k=k_p, dim=1)

    all_bg_peaks = logit[is_bg_peak]
    if all_bg_peaks.numel() > 0:
        k_g = min(int(topk_batch), int(all_bg_peaks.numel()))
        neg_g, _ = torch.topk(all_bg_peaks, k=k_g)
        tail_loss = (
            float(tail_w) * (F.relu(neg_g + 1.2) ** 2).mean()
            if float(tail_w) > 0.0
            else logit.sum() * 0.0
        )
    else:
        neg_g = None
        tail_loss = logit.sum() * 0.0

    pauc_loss = logit.sum() * 0.0
    if peak_mask is not None and peak_mask.sum() > 0:
        pk = max(1, int(pos_k))
        lm_pos = F.max_pool2d(logit, kernel_size=pk, stride=1, padding=pk // 2) if pk > 1 else logit
        l_within = []
        pos_all = []
        for bi in range(b):
            pm_b = peak_mask[bi, 0] > 0.5
            if not pm_b.any():
                continue
            pos_b = lm_pos[bi, 0][pm_b]
            pos_all.append(pos_b)
            nv_b = neg_top_b[bi]
            nv_b = nv_b[nv_b > -29.0]
            if nv_b.numel() > 0:
                diff_w = torch.clamp((nv_b[None, :] - pos_b[:, None] + margin) * tau, min=-20.0, max=20.0)
                l_within.append(
                    (torch.logaddexp(diff_w.new_zeros(diff_w.shape[0]), torch.logsumexp(diff_w, dim=1)) / tau).mean()
                )
        l_w = sum(l_within) / float(len(l_within)) if l_within else logit.sum() * 0.0
        if pos_all and neg_g is not None:
            pos_cat = torch.cat(pos_all, dim=0)
            diff_c = torch.clamp((neg_g[None, :] - pos_cat[:, None] + margin) * tau, min=-20.0, max=20.0)
            l_c = (torch.logaddexp(diff_c.new_zeros(diff_c.shape[0]), torch.logsumexp(diff_c, dim=1)) / tau).mean()
        else:
            l_c = logit.sum() * 0.0
        pauc_loss = 0.5 * l_w + 0.5 * l_c

    return total + float(lam_pauc) * pauc_loss + tail_loss


def soft_iou_focal_loss(
    logit: torch.Tensor,
    target: torch.Tensor,
    aux: Optional[Dict[str, torch.Tensor]] = None,
    ignore: Optional[torch.Tensor] = None,
    lam_rec: float = 0.15,
) -> torch.Tensor:
    """SoftIoU + Focal-BCE (+ optional reconstruction) loss for segmentation controls (RI-WUNet-MS-Seg)."""
    p = torch.sigmoid(logit)
    valid = torch.ones_like(target) if ignore is None else torch.clamp(1.0 - ignore + target, 0.0, 1.0)
    inter = (p * target * valid).sum(dim=(1, 2, 3))
    union = ((p + target - p * target) * valid).sum(dim=(1, 2, 3))
    soft_iou = (1.0 - (inter + 1.0) / (union + 1.0)).mean()
    focal_bce = ignore_focal_dice_loss(logit, target, ignore=ignore, dice_w=0.0)
    total = soft_iou + 0.5 * focal_bce
    rec_loss = compute_rec_loss(aux, target, ignore=ignore)
    return total if rec_loss is None else (total + float(lam_rec) * rec_loss)

# -*- coding: utf-8 -*-
"""Three-Stage Operational Invariance and Zero-Leakage Causal Calibration
for Small-Target Detection in Sea Clutter.
"""

from .rectify import (
    guard_ring_bg,
    dual_pol_guard_ring_rectify,
    single_pol_ms_rectify,
    normalize_log_pol,
)
from .wavelet_unfold import (
    haar_dwt,
    haar_idwt,
    AnisoRadarBEM,
    PolRPCAStage,
    WaveletUnfoldNet,
    build_wavelet_rpca,
)
from .losses import (
    ignore_focal_dice_loss,
    build_pol_and_ignore_mask,
    peak_pauc_loss,
    compute_rec_loss,
    soft_iou_focal_loss,
)
from .causal_cfar import nms_suppress, CausalBlindCensoredCFAR
from .track_mn import CausalMNTracker
from .metrics import (
    blob_area_a_cell,
    cluster_fa_and_pd,
    deploy_drift_ratio,
    compute_cc_box_ap_f1,
    compute_ir_mask_metrics,
)

__all__ = [
    "guard_ring_bg",
    "dual_pol_guard_ring_rectify",
    "single_pol_ms_rectify",
    "normalize_log_pol",
    "haar_dwt",
    "haar_idwt",
    "AnisoRadarBEM",
    "PolRPCAStage",
    "WaveletUnfoldNet",
    "build_wavelet_rpca",
    "ignore_focal_dice_loss",
    "build_pol_and_ignore_mask",
    "peak_pauc_loss",
    "compute_rec_loss",
    "soft_iou_focal_loss",
    "nms_suppress",
    "CausalBlindCensoredCFAR",
    "CausalMNTracker",
    "blob_area_a_cell",
    "cluster_fa_and_pd",
    "deploy_drift_ratio",
    "compute_cc_box_ap_f1",
    "compute_ir_mask_metrics",
]

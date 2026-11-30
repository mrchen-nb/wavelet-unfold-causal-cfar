# -*- coding: utf-8 -*-
"""Radiometric-Invariant Wavelet Proximal Unfolding with Upper-Tail Peak Ranking
and Zero-Leakage Causal CFAR Calibration.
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
)
from .causal_cfar import nms_suppress, CausalBlindCensoredCFAR
from .track_mn import CausalMNTracker
from .metrics import blob_area_a_cell, cluster_fa_and_pd, deploy_drift_ratio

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
    "nms_suppress",
    "CausalBlindCensoredCFAR",
    "CausalMNTracker",
    "blob_area_a_cell",
    "cluster_fa_and_pd",
    "deploy_drift_ratio",
]

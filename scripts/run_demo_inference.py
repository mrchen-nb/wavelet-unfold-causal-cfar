# -*- coding: utf-8 -*-
"""End-to-end synthetic inference demo for WaveletUnfoldNet + Causal CFAR + M-of-N tracking."""

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rectify import normalize_log_pol
from src.wavelet_unfold import build_wavelet_rpca
from src.causal_cfar import CausalBlindCensoredCFAR, nms_suppress
from src.track_mn import CausalMNTracker
from src.metrics import cluster_fa_and_pd


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running WaveletUnfoldNet end-to-end demo on {device}...")

    model = build_wavelet_rpca("wavelet_rpca", cin=4, base_ch=32).to(device).eval()
    stats = dict(av_m=45.0, av_s=8.6, sv_m=44.0, sv_s=14.9, ah_m=38.0, ah_s=6.3, sh_m=37.0, sh_s=11.9)

    rng = np.random.default_rng(2026)
    h, w, n_frames = 128, 160, 12
    boxes_gt = [(58, 66, 76, 84)]

    nms_maps = []
    guard_masks = []
    target_boxes = []
    with torch.no_grad():
        for t in range(n_frames):
            bg_v = np.exp(rng.normal(2.2, 0.25, (h, w))).astype(np.float32)
            bg_h = np.exp(rng.normal(1.8, 0.22, (h, w))).astype(np.float32)
            amp_v = bg_v * np.exp(rng.normal(0.0, 0.18, (h, w))).astype(np.float32)
            amp_h = bg_h * np.exp(rng.normal(0.0, 0.16, (h, w))).astype(np.float32)
            # Inject persistent low-SCR dual-pol vessel + transient VV-dominant Bragg sea spike on frame t=4
            amp_v[61:64, 79:82] *= 4.5
            amp_h[61:64, 79:82] *= 4.2
            if t == 4:
                amp_v[24:27, 110:113] *= 7.5  # VV-dominant single-frame spike

            x = normalize_log_pol(amp_v, bg_v, amp_h, bg_h, stats, shared_sigma=True)
            logit = model(torch.from_numpy(x[None]).to(device))[0, 0].cpu().numpy()
            nms_maps.append(nms_suppress(logit, kernel_size=5))
            gm = np.zeros((h, w), dtype=bool)
            gm[55:69, 73:87] = True
            guard_masks.append(gm)
            target_boxes.append(boxes_gt)

    cfar = CausalBlindCensoredCFAR(pfa_cell=2.0e-4, k_win=6, max_censor=4)
    thrs, dets_1of1 = cfar.run_sequence(nms_maps)
    tracker = CausalMNTracker(m_req=2, n_win=3, gate_r=5, gate_c=5)
    dets_2of3 = tracker.run_sequence(dets_1of1)

    m_single = cluster_fa_and_pd(dets_1of1, guard_masks, target_boxes, pfa_nominal=2.0e-4)
    m_track = cluster_fa_and_pd(dets_2of3, guard_masks, target_boxes, pfa_nominal=2.0e-4)
    print(f"  1/1 Single-Frame Causal CFAR: FA/frame={m_single['fa_clusters_per_frame']:.2f}, A_cell={m_single['a_cell']:.2f}")
    print(f"  2/3 Causal M-of-N Track:      FA/frame={m_track['fa_clusters_per_frame']:.2f}, A_cell={m_track['a_cell']:.2f}")
    print("DEMO_COMPLETE_OK")


if __name__ == "__main__":
    main()

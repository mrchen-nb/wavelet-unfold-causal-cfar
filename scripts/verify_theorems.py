# -*- coding: utf-8 -*-
"""Verify Theorem 1, Remark 1 & Lemma 1, and Theorem 2 mathematically in seconds (CPU/GPU)."""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rectify import dual_pol_guard_ring_rectify, normalize_log_pol
from src.wavelet_unfold import build_wavelet_rpca, haar_dwt, haar_idwt
from src.losses import build_pol_and_ignore_mask, peak_pauc_loss
from src.causal_cfar import CausalBlindCensoredCFAR, nms_suppress
from src.track_mn import CausalMNTracker
from src.metrics import blob_area_a_cell


def check_theorem_1():
    print("[Theorem 1] Checking Gain-Invariance, Shared-Sigma Zero-Drift & Haar Parseval Energy...")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    m4 = build_wavelet_rpca("wavelet_rpca", cin=4, base_ch=32).eval()
    m26 = build_wavelet_rpca("wavelet_rpca_iq", cin=26, base_ch=32).eval()
    p4 = sum(p.numel() for p in m4.parameters())
    p26 = sum(p.numel() for p in m26.parameters())
    assert p4 == 285841, f"Expected 285841 params for 4ch, got {p4}"
    assert p26 == 296665, f"Expected 296665 params for 26ch, got {p26}"
    print(f"  - Exact parameter counts verified: 4ch={p4:,}, 26ch+IQ={p26:,}")

    # Synthetic dual-pol scene (amplitude + reference background)
    h, w = 128, 160
    av = np.exp(rng.normal(2.2, 0.35, (h, w))).astype(np.float32)
    sv = np.exp(rng.normal(2.1, 0.25, (h, w))).astype(np.float32)
    ah = np.exp(rng.normal(1.8, 0.30, (h, w))).astype(np.float32)
    sh = np.exp(rng.normal(1.7, 0.22, (h, w))).astype(np.float32)
    stats_indep = dict(av_m=44.0, av_s=8.5, sv_m=42.0, sv_s=14.8, ah_m=36.0, ah_s=6.4, sh_m=34.0, sh_s=11.9)

    x0_indep = torch.from_numpy(normalize_log_pol(av, sv, ah, sh, stats_indep, shared_sigma=False)[None])
    x0_shared = torch.from_numpy(normalize_log_pol(av, sv, ah, sh, stats_indep, shared_sigma=True)[None])
    scale = 10.0 ** (12.0 / 20.0)
    x12_indep = torch.from_numpy(normalize_log_pol(av * scale, sv * scale, ah * scale, sh * scale, stats_indep, shared_sigma=False)[None])
    x12_shared = torch.from_numpy(normalize_log_pol(av * scale, sv * scale, ah * scale, sh * scale, stats_indep, shared_sigma=True)[None])

    with torch.no_grad():
        rv0_i, rh0_i, _ = dual_pol_guard_ring_rectify(x0_indep)
        rv12_i, rh12_i, _ = dual_pol_guard_ring_rectify(x12_indep)
        err_indep = float(max((rv12_i - rv0_i).abs().max(), (rh12_i - rh0_i).abs().max()))

        rv0_s, rh0_s, _ = dual_pol_guard_ring_rectify(x0_shared)
        rv12_s, rh12_s, _ = dual_pol_guard_ring_rectify(x12_shared)
        err_shared = float(max((rv12_s - rv0_s).abs().max(), (rh12_s - rh0_s).abs().max()))

        z0_s = m4(x0_shared)
        z12_s = m4(x12_shared)
        net_err_s = float((z12_s - z0_s).abs().max())

        # Asymmetric channel drift: +12 dB VV only, 0 dB HH under exact additive log shift
        x_asym = x0_shared.clone()
        x_asym[:, 0:2] += 12.0 / stats_indep["av_s"]
        net_err_exact_shift = float((m4(x_asym) - z0_s).abs().max())

    assert err_indep > 0.2, f"Expected significant independent-sigma drift, got {err_indep}"
    assert err_shared < 5e-3, f"Expected tiny floor residual under shared_sigma, got {err_shared}"
    assert net_err_s < 5e-2, f"Expected bounded shared-sigma net perturbation, got {net_err_s}"
    assert net_err_exact_shift < 1e-4, f"Expected exact zero-shift invariance, got {net_err_exact_shift}"
    print(f"  - Theorem 1(1)-(2) verified: +12 dB rectify L_inf: indep={err_indep:.4f} vs shared={err_shared:.6f} "
          f"(net exact shift err={net_err_exact_shift:.2e})")

    # Haar Parseval conservation
    f = torch.randn(2, 24, 64, 80)
    ll, lh, hl, hh = haar_dwt(f)
    e_in = float((f ** 2).sum())
    e_sub = float((ll ** 2 + lh ** 2 + hl ** 2 + hh ** 2).sum())
    e_rec = float((haar_idwt(ll, lh, hl, hh) - f).abs().max())
    assert abs(e_in - e_sub) / e_in < 1e-5 and e_rec < 1e-5
    print(f"  - Theorem 1(3) Haar Parseval verified: E_in={e_in:.2f}, E_sub={e_sub:.2f}, max_rec_err={e_rec:.2e}")


def check_remark1_and_lemma1():
    print("[Remark 1 & Lemma 1] Checking NMS A_cell Collapse & pol_and Bragg Unmasking...")
    rng = np.random.default_rng(7)
    score = rng.normal(0.0, 0.35, (1, 128, 128)).astype(np.float32)
    score[0, 30:35, 40:46] += 4.5
    score[0, 90:94, 80:84] += 4.2
    gm = np.zeros_like(score, dtype=bool)
    raw_det = score > 2.2
    nms_det = nms_suppress(score[0], 5)[None] > 2.2
    a_raw = blob_area_a_cell(raw_det, gm)
    a_nms = blob_area_a_cell(nms_det, gm)
    assert a_raw > 10.0 and abs(a_nms - 1.0) < 1e-6, f"Expected A_raw>10, A_nms=1; got {a_raw}, {a_nms}"

    # pol_and check: preserves VV spike (SCR_VV=8, SCR_HH=1.5), masks bright unlabeled ship (SCR_VV=8, SCR_HH=8)
    base_unlab = torch.ones(1, 1, 8, 8, dtype=torch.bool)
    scr_vv = torch.full((1, 1, 8, 8), 8.0)
    scr_hh = torch.full((1, 1, 8, 8), 1.5)
    scr_hh[0, 0, 2, 2] = 8.0
    ign = build_pol_and_ignore_mask(base_unlab, scr_vv, scr_hh, scr_thr=5.0)
    assert bool(ign[0, 0, 2, 2]) is True and bool(ign[0, 0, 5, 5]) is False

    lg = torch.randn(1, 1, 32, 32, requires_grad=True)
    ym = torch.zeros(1, 1, 32, 32)
    ym[0, 0, 14:18, 14:18] = 1.0
    pm = torch.zeros_like(ym)
    pm[0, 0, 16, 16] = 1.0
    loss = peak_pauc_loss(lg, None, ym, ym, None, pm)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(lg.grad).all()
    print(f"  - Remark 1 & Lemma 1 verified: A_raw={a_raw:.2f} -> A_nms={a_nms:.2f}; pol_and unmasks VV Bragg spike.")


def check_theorem_2():
    print("[Theorem 2] Checking Causal Zero-Future Leakage & 40% Burst Breakdown Robustness...")
    rng = np.random.default_rng(99)
    seq_len = 25
    seq = [nms_suppress(rng.normal(0, 1, (128, 128)).astype(np.float32), 5) for _ in range(seq_len)]
    cfar_a = CausalBlindCensoredCFAR(pfa_cell=1e-4, k_win=10, max_censor=8)
    thrs_a, _ = cfar_a.run_sequence(seq)

    # Corrupt frames 12..24 strongly and verify prefix frames 0..12 thresholds are bit-identical
    seq_mut = [s.copy() for s in seq]
    for t in range(12, seq_len):
        seq_mut[t] = seq_mut[t] + 50.0
    thrs_b, _ = cfar_a.run_sequence(seq_mut)
    assert thrs_a[:13] == thrs_b[:13], "Future leakage detected!"

    # 40% extreme burst (4 out of 10 past frames severely bursty) -> median threshold bounded
    cfar_burst = CausalBlindCensoredCFAR(pfa_cell=1e-4, k_win=10, max_censor=8)
    calm = [nms_suppress(rng.normal(0, 1, (128, 128)).astype(np.float32), 5) for _ in range(6)]
    burst = [nms_suppress(rng.normal(0, 1, (128, 128)).astype(np.float32) + 20.0, 5) for _ in range(4)]
    thrs_calm, _ = cfar_burst.run_sequence(calm + [calm[0]])
    thrs_40pct, _ = cfar_burst.run_sequence(calm + burst + [calm[0]])
    assert abs(thrs_40pct[-1] - thrs_calm[-1]) < 1.0, f"Threshold blew up under 40% burst: {thrs_calm[-1]} vs {thrs_40pct[-1]}"

    # Causal M-of-N tracker rejects 1-frame spike and keeps persistent target
    trk = CausalMNTracker(m_req=2, n_win=3, gate_r=4, gate_c=4)
    d0 = np.zeros((32, 32), dtype=bool)
    d0[10, 10] = True  # persistent target
    d0[25, 25] = True  # transient 1-frame spike
    d1 = np.zeros((32, 32), dtype=bool)
    d1[11, 10] = True  # persistent target moves 1 px
    outs = trk.run_sequence([d0, d1])
    assert bool(outs[1][11, 10]) is True and bool(outs[0][25, 25]) is False and bool(outs[1][25, 25]) is False
    print("  - Theorem 2 verified: exact zero-future-leakage, 40% breakdown immunity & M/N spike rejection.")


if __name__ == "__main__":
    check_theorem_1()
    check_remark1_and_lemma1()
    check_theorem_2()
    print("\nALL THEOREM VERIFICATIONS PASSED.")

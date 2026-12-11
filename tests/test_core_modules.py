# -*- coding: utf-8 -*-
"""Unit and property tests for WaveletUnfoldNet, losses, causal CFAR, and causal tracking."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rectify import dual_pol_guard_ring_rectify, guard_ring_bg, normalize_log_pol, single_pol_ms_rectify
from src.wavelet_unfold import build_wavelet_rpca, haar_dwt, haar_idwt
from src.losses import build_pol_and_ignore_mask, ignore_focal_dice_loss, peak_pauc_loss, soft_iou_focal_loss
from src.causal_cfar import CausalBlindCensoredCFAR, nms_suppress
from src.track_mn import CausalMNTracker
from src.metrics import blob_area_a_cell, cluster_fa_and_pd, compute_cc_box_ap_f1, compute_ir_mask_metrics


def test_exact_parameter_counts_and_odd_shapes():
    m4 = build_wavelet_rpca("wavelet_rpca", cin=4, base_ch=32)
    m_ms = build_wavelet_rpca("wavelet_rpca_ms", cin=4, base_ch=32)
    m26 = build_wavelet_rpca("wavelet_rpca_iq", cin=26, base_ch=32)
    assert sum(p.numel() for p in m4.parameters()) == 285841
    assert sum(p.numel() for p in m_ms.parameters()) == 285841
    assert sum(p.numel() for p in m26.parameters()) == 296665

    with torch.no_grad():
        for h, w in ((127, 193), (55, 79)):
            out4, aux4 = m4.eval()(torch.randn(1, 4, h, w), return_aux=True)
            out26, aux26 = m26.eval()(torch.randn(1, 26, h, w), return_aux=True)
            outms = m_ms.eval()(torch.randn(1, 4, h, w))
            assert out4.shape == (1, 1, h, w) and aux4["rec_v"].shape == (1, 1, h, w)
            assert out26.shape == (1, 1, h, w) and aux26["feat"].shape[1] == 48
            assert outms.shape == (1, 1, h, w)


def test_guard_ring_partition_of_unity_and_shift_invariance():
    c = torch.full((1, 1, 48, 64), 3.75)
    bg = guard_ring_bg(c, r_out=6, r_in=2)
    assert torch.allclose(bg, c, atol=1e-5)

    x = torch.randn(1, 4, 64, 64)
    xs = x.clone()
    xs[:, 0:2] += 4.2  # equal-scale VV log shift
    xs[:, 2:4] -= 3.1  # equal-scale HH log shift
    rv0, rh0, _ = dual_pol_guard_ring_rectify(x)
    rv1, rh1, _ = dual_pol_guard_ring_rectify(xs)
    assert float((rv1 - rv0).abs().max()) < 1e-5
    assert float((rh1 - rh0).abs().max()) < 1e-5


def test_shared_sigma_cancels_physical_gain_drift():
    rng = np.random.default_rng(123)
    av = np.exp(rng.normal(2.5, 0.3, (64, 64))).astype(np.float32)
    sv = np.exp(rng.normal(2.4, 0.2, (64, 64))).astype(np.float32)
    ah = np.exp(rng.normal(2.0, 0.3, (64, 64))).astype(np.float32)
    sh = np.exp(rng.normal(1.9, 0.2, (64, 64))).astype(np.float32)
    stats = dict(av_m=45.0, av_s=8.6, sv_m=44.0, sv_s=14.9, ah_m=38.0, ah_s=6.3, sh_m=37.0, sh_s=11.9)

    g = 10.0 ** (12.0 / 20.0)
    x0_ind = torch.from_numpy(normalize_log_pol(av, sv, ah, sh, stats, shared_sigma=False)[None])
    x1_ind = torch.from_numpy(normalize_log_pol(av * g, sv * g, ah * g, sh * g, stats, shared_sigma=False)[None])
    x0_shr = torch.from_numpy(normalize_log_pol(av, sv, ah, sh, stats, shared_sigma=True)[None])
    x1_shr = torch.from_numpy(normalize_log_pol(av * g, sv * g, ah * g, sh * g, stats, shared_sigma=True)[None])

    rv0i, _, _ = dual_pol_guard_ring_rectify(x0_ind)
    rv1i, _, _ = dual_pol_guard_ring_rectify(x1_ind)
    rv0s, _, _ = dual_pol_guard_ring_rectify(x0_shr)
    rv1s, _, _ = dual_pol_guard_ring_rectify(x1_shr)
    assert float((rv1i - rv0i).abs().max()) > 0.2
    assert float((rv1s - rv0s).abs().max()) < 2e-3


def test_haar_orthonormal_parseval_and_single_pol_ms():
    x = torch.randn(2, 16, 40, 48)
    ll, lh, hl, hh = haar_dwt(x)
    rec = haar_idwt(ll, lh, hl, hh)
    assert torch.allclose(rec, x, atol=1e-5)
    e_in = (x ** 2).sum()
    e_out = (ll ** 2 + lh ** 2 + hl ** 2 + hh ** 2).sum()
    assert torch.allclose(e_in, e_out, rtol=1e-5)

    xs = torch.randn(1, 4, 48, 48, dtype=torch.float32)
    xs_s = xs.clone()
    xs_s[:, 0:1] += 3.5
    xv0, xh0, iq0 = single_pol_ms_rectify(xs)
    xv1, xh1, _ = single_pol_ms_rectify(xs_s)
    assert iq0 is None and xv0.shape == (1, 3, 48, 48)
    assert float((xh1 - xh0).abs().max()) < 2e-5
    # Exact analytical zero in float64 (removes 4225-tap float32 avg_pool2d accumulation ULP)
    xs64 = xs.double()
    xs64_s = xs64.clone()
    xs64_s[:, 0:1] += 3.5
    _, xh0_64, _ = single_pol_ms_rectify(xs64)
    _, xh1_64, _ = single_pol_ms_rectify(xs64_s)
    assert float((xh1_64 - xh0_64).abs().max()) < 1e-12


def test_pol_and_and_peak_pauc_loss_backward():
    unlab = torch.ones(1, 1, 6, 6, dtype=torch.bool)
    scr_v = torch.full((1, 1, 6, 6), 7.5)
    scr_h = torch.full((1, 1, 6, 6), 1.2)
    scr_h[0, 0, 1, 1] = 6.5
    mask = build_pol_and_ignore_mask(unlab, scr_v, scr_h, scr_thr=5.0)
    assert bool(mask[0, 0, 1, 1]) is True
    assert bool(mask[0, 0, 4, 4]) is False

    lg = torch.randn(2, 1, 32, 32, requires_grad=True)
    ym = torch.zeros(2, 1, 32, 32)
    ym[:, 0, 12:16, 12:16] = 1.0
    pm = torch.zeros_like(ym)
    pm[:, 0, 14, 14] = 1.0
    loss = peak_pauc_loss(lg, None, ym, ym, None, pm, ignore=torch.zeros_like(ym))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(lg.grad).all()
    assert torch.isfinite(ignore_focal_dice_loss(lg.detach(), ym))


def test_causal_cfar_no_future_leak_and_mn_tracker():
    rng = np.random.default_rng(11)
    seq = [nms_suppress(rng.normal(0, 1, (96, 96)).astype(np.float32), 5) for _ in range(16)]
    cfar = CausalBlindCensoredCFAR(pfa_cell=1e-4, k_win=10, max_censor=8)
    thrs1, _ = cfar.run_sequence(seq)
    seq_corr = [s.copy() for s in seq]
    for t in range(8, 16):
        seq_corr[t] += 40.0
    thrs2, _ = cfar.run_sequence(seq_corr)
    assert thrs1[:9] == thrs2[:9]

    trk = CausalMNTracker(m_req=2, n_win=3, gate_r=2, gate_c=2)
    d0 = np.zeros((32, 32), dtype=bool)
    d1 = np.zeros((32, 32), dtype=bool)
    d2 = np.zeros((32, 32), dtype=bool)
    d0[5, 5] = True  # transient clutter
    d0[15, 15] = True
    d1[16, 15] = True  # persistent target
    d2[16, 16] = True
    out = trk.run_sequence([d0, d1, d2])
    assert not out[0].any()
    assert out[1][16, 15] and not out[1][5, 5]
    assert out[2][16, 16]

    gm = [np.zeros((32, 32), dtype=bool) for _ in range(3)]
    res = cluster_fa_and_pd(out, gm, [[], [(14, 19, 14, 19)], [(14, 19, 14, 19)]])
    assert res["pd_pct"] == pytest.approx(100.0)
    assert blob_area_a_cell(out, gm) == pytest.approx(1.0)


def test_causal_mn_variable_pulse_height():
    """Verify M-of-N tracker aligns slightly varying azimuth pulse counts cleanly across scans."""
    trk = CausalMNTracker(m_req=2, n_win=3, gate_r=4, gate_c=4)
    f0 = np.zeros((556, 80), dtype=bool)
    f1 = np.zeros((546, 80), dtype=bool)
    f2 = np.zeros((552, 80), dtype=bool)
    f0[278, 40] = True
    f0[50, 10] = True   # transient spike
    f1[273, 41] = True  # proportional midpoint under 546 rows (~0.5 * 546 = 273)
    f2[276, 41] = True
    out = trk.run_sequence([f0, f1, f2])
    assert out[0].shape == (556, 80) and not out[0].any()
    assert out[1].shape == (546, 80) and bool(out[1][273, 41]) is True and not out[1][50, 10]
    assert out[2].shape == (552, 80) and bool(out[2][276, 41]) is True


def test_cross_protocol_seg_loss_and_metrics():
    """Verify SoftIoU+Focal segmentation control loss and CC-box/IR-mask evaluators."""
    lg = torch.full((1, 1, 32, 32), -4.0, requires_grad=True)
    with torch.no_grad():
        lg[:, :, 10:15, 12:17] = 4.0
    ym = torch.zeros(1, 1, 32, 32)
    ym[:, :, 10:15, 12:17] = 1.0
    seg_l = soft_iou_focal_loss(lg, ym)
    seg_l.backward()
    assert torch.isfinite(seg_l) and torch.isfinite(lg.grad).all()

    sc = lg.detach().numpy()[0, 0]
    gt = ym.numpy()[0, 0] > 0.5
    ir_m = compute_ir_mask_metrics([sc], [gt], thr=0.0)
    assert ir_m["IoU"] == pytest.approx(100.0) and ir_m["Pd"] == pytest.approx(100.0) and ir_m["Fa_1e6"] == pytest.approx(0.0)

    box_m = compute_cc_box_ap_f1([sc], [[(12.0, 10.0, 5.0, 5.0)]], thr=0.0)
    assert box_m["AP50"] == pytest.approx(100.0) and box_m["AP75"] == pytest.approx(100.0) and box_m["best_F1_50"] == pytest.approx(100.0)

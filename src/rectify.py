# -*- coding: utf-8 -*-
"""Radiometric-invariant local guard-ring rectification and log-domain calibration (Theorem 1)."""

from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def guard_ring_bg(x: torch.Tensor, r_out: int = 6, r_in: int = 2) -> torch.Tensor:
    """Compute reflect-padded hollow annular background mean around each pixel.

    Evaluates the normalized mean over the outer (2*r_out+1)^2 window excluding the
    inner (2*r_in+1)^2 guard square to prevent target self-masking (weights sum identically to 1).
    """
    k_out = 2 * int(r_out) + 1
    k_in = 2 * int(r_in) + 1
    h, w = x.shape[-2], x.shape[-1]
    mode_o = "reflect" if (h > r_out and w > r_out) else "replicate"
    mode_i = "reflect" if (h > r_in and w > r_in) else "replicate"
    xo = F.pad(x, (r_out, r_out, r_out, r_out), mode=mode_o)
    s_out = F.avg_pool2d(xo, kernel_size=k_out, stride=1, padding=0)
    xi = F.pad(x, (r_in, r_in, r_in, r_in), mode=mode_i)
    s_in = F.avg_pool2d(xi, kernel_size=k_in, stride=1, padding=0)
    a_out = float(k_out * k_out)
    a_in = float(k_in * k_in)
    return (a_out * s_out - a_in * s_in) / max(a_out - a_in, 1.0)


def dual_pol_guard_ring_rectify(
    xp: torch.Tensor, use_v55_isomorphic: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Construct local contrast streams for dual-pol 4ch or 26ch inputs (Theorem 1).

    Args:
        xp: Tensor of shape `(B, C, H, W)` where `C=4` (`[av, sv, ah, sh]`) or `C=26`.
        use_v55_isomorphic: When `C=26`, use isomorphic `[lv, rv, dv]` / `[lh, rh, dh]` streams
            matching the `C=4` branch while forwarding zero-gain 9ch I/Q coherence features.

    Returns:
        `(x_v [B, 3, H, W], x_h [B, 3, H, W], x_iq [B, 9, H, W] | None)`
    """
    c = xp.shape[1]
    if c == 4:
        lv = xp[:, 0:1] - xp[:, 1:2]
        lh = xp[:, 2:3] - xp[:, 3:4]
        rv = lv - guard_ring_bg(lv, r_out=6, r_in=2)
        rh = lh - guard_ring_bg(lh, r_out=6, r_in=2)
        dv = xp[:, 0:1] - guard_ring_bg(xp[:, 0:1], r_out=6, r_in=2)
        dh = xp[:, 2:3] - guard_ring_bg(xp[:, 2:3], r_out=6, r_in=2)
        return torch.cat([lv, rv, dv], dim=1), torch.cat([lh, rh, dh], dim=1), None
    if c == 26:
        x_iq = torch.cat([xp[:, 7:11], xp[:, 18:22], xp[:, 25:26]], dim=1)
        if use_v55_isomorphic:
            lv = xp[:, 0:1] - xp[:, 1:2]
            lh = xp[:, 11:12] - xp[:, 12:13]
            rv = lv - guard_ring_bg(lv, r_out=6, r_in=2)
            rh = lh - guard_ring_bg(lh, r_out=6, r_in=2)
            dv = xp[:, 0:1] - guard_ring_bg(xp[:, 0:1], r_out=6, r_in=2)
            dh = xp[:, 11:12] - guard_ring_bg(xp[:, 11:12], r_out=6, r_in=2)
            return torch.cat([lv, rv, dv], dim=1), torch.cat([lh, rh, dh], dim=1), x_iq
        lv = xp[:, 2:3]
        lh = xp[:, 13:14]
        rv1 = lv - guard_ring_bg(lv, r_out=6, r_in=2)
        rh1 = lh - guard_ring_bg(lh, r_out=6, r_in=2)
        rv2 = lv - guard_ring_bg(lv, r_out=10, r_in=3)
        rh2 = lh - guard_ring_bg(lh, r_out=10, r_in=3)
        return torch.cat([lv, rv1, rv2], dim=1), torch.cat([lh, rh1, rh2], dim=1), x_iq
    base = xp[:, :1]
    r1 = base - guard_ring_bg(base, r_out=6, r_in=2)
    r2 = base - guard_ring_bg(base, r_out=10, r_in=3)
    stream = torch.cat([base, r1, r2], dim=1)
    return stream, stream, None


def single_pol_ms_rectify(xp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, None]:
    """Single-polarization multi-scale guard-ring rectification interface (for SAR/IR transfer)."""
    lav = xp[:, 0:1]
    scr1 = xp[:, 2:3] if xp.shape[1] >= 3 else lav
    scr2 = xp[:, 3:4] if xp.shape[1] >= 4 else scr1
    pad_mode = "reflect" if (lav.shape[-2] > 32 and lav.shape[-1] > 32) else "replicate"
    bg65 = F.avg_pool2d(F.pad(lav, (32, 32, 32, 32), mode=pad_mode), kernel_size=65, stride=1)
    lv = scr1
    lh = lav - bg65
    rv = lv - guard_ring_bg(lv, r_out=6, r_in=2)
    rh = lh - guard_ring_bg(lh, r_out=6, r_in=2)
    dv = lav - guard_ring_bg(lav, r_out=6, r_in=2)
    dh = scr2 - guard_ring_bg(scr2, r_out=6, r_in=2)
    return torch.cat([lv, rv, dv], dim=1), torch.cat([lh, rh, dh], dim=1), None


def normalize_log_pol(
    amp_v: np.ndarray,
    bg_v: np.ndarray,
    amp_h: np.ndarray,
    bg_h: np.ndarray,
    stats: Dict[str, float],
    shared_sigma: bool = True,
    eps0: float = 1.0e-3,
) -> np.ndarray:
    """Log-domain standardization with optional Theorem 1(2) shared-sigma tie (`sv_s = av_s, sh_s = ah_s`).

    When `shared_sigma=True`, all additive log-domain shifts (and uniform amplitude shifts far from
    the `eps0` noise floor) cancel identically inside `dual_pol_guard_ring_rectify`.
    """
    lav = 20.0 * np.log10(np.maximum(amp_v, 0.0) + eps0)
    lsv = 20.0 * np.log10(np.maximum(bg_v, 0.0) + eps0)
    lah = 20.0 * np.log10(np.maximum(amp_h, 0.0) + eps0)
    lsh = 20.0 * np.log10(np.maximum(bg_h, 0.0) + eps0)

    av_s = float(stats["av_s"])
    ah_s = float(stats["ah_s"])
    sv_s = av_s if shared_sigma else float(stats["sv_s"])
    sh_s = ah_s if shared_sigma else float(stats["sh_s"])

    nav = (lav - float(stats["av_m"])) / av_s
    nsv = (lsv - float(stats["sv_m"])) / sv_s
    nah = (lah - float(stats["ah_m"])) / ah_s
    nsh = (lsh - float(stats["sh_m"])) / sh_s
    return np.stack([nav, nsv, nah, nsh], axis=0).astype(np.float32)

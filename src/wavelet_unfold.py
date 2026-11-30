# -*- coding: utf-8 -*-
"""Orthogonal 2D Haar Wavelet Proximal Unfolding Network (WaveletUnfoldNet, Theorem 1)."""

from typing import Dict, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rectify import dual_pol_guard_ring_rectify, single_pol_ms_rectify


def _pad_to_mult(x: torch.Tensor, mult: int = 16) -> Tuple[torch.Tensor, int, int]:
    h, w = x.shape[-2], x.shape[-1]
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x, h, w
    mode = "reflect" if (h > ph and w > pw) else "replicate"
    return F.pad(x, (0, pw, 0, ph), mode=mode), h, w


def _norm2d(ch: int) -> nn.GroupNorm:
    groups = 8 if ch >= 8 and ch % 8 == 0 else (4 if ch % 4 == 0 else 1)
    return nn.GroupNorm(groups, ch)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, ch: int, r: int = 4) -> None:
        super().__init__()
        mid = max(ch // r, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (channel + spatial attention)."""

    def __init__(self, ch: int, r: int = 4) -> None:
        super().__init__()
        mid = max(ch // r, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1, bias=False),
        )
        self.sa = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = torch.sigmoid(
            self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1))
        )
        x = x * ca
        sa = torch.sigmoid(
            self.sa(torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], dim=1))
        )
        return x * sa


class ResBlock(nn.Module):
    """Residual convolutional stem/fusion block with optional channel/spatial attention."""

    def __init__(self, cin: int, cout: int, attn=None) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            _norm2d(cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            _norm2d(cout),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), _norm2d(cout))
            if cin != cout
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)
        self.attn = attn(cout) if attn is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.attn(self.conv(x)) + self.skip(x))


def haar_dwt(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthonormal 2D Haar DWT returning `(LL, LH, HL, HH)` with Parseval energy conservation."""
    x00 = x[..., 0::2, 0::2]
    x01 = x[..., 0::2, 1::2]
    x10 = x[..., 1::2, 0::2]
    x11 = x[..., 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 - x01 + x10 - x11)
    hl = 0.5 * (x00 + x01 - x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh


def haar_idwt(
    ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor
) -> torch.Tensor:
    """Exact inverse orthonormal 2D Haar DWT."""
    b, c, h2, w2 = ll.shape
    x00 = 0.5 * (ll + lh + hl + hh)
    x01 = 0.5 * (ll - lh + hl - hh)
    x10 = 0.5 * (ll + lh - hl - hh)
    x11 = 0.5 * (ll - lh - hl + hh)
    top = torch.stack([x00, x01], dim=-1).reshape(b, c, h2, w2 * 2)
    bot = torch.stack([x10, x11], dim=-1).reshape(b, c, h2, w2 * 2)
    return torch.stack([top, bot], dim=-2).reshape(b, c, h2 * 2, w2 * 2)


class AnisoRadarBEM(nn.Module):
    """Anisotropic sea-clutter background estimator: 9x1 dwell + 1x9 range + dilation-3 guard."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        sub = max(ch // 2, 4)
        self.st = nn.Sequential(nn.Conv2d(ch, sub, (9, 1), padding=(4, 0), bias=False), _norm2d(sub), nn.GELU())
        self.rg = nn.Sequential(nn.Conv2d(ch, sub, (1, 9), padding=(0, 4), bias=False), _norm2d(sub), nn.GELU())
        self.gd = nn.Sequential(nn.Conv2d(ch, sub, 3, padding=3, dilation=3, bias=False), _norm2d(sub), nn.GELU())
        self.proj = nn.Sequential(
            nn.Conv2d(sub * 3, ch, 1, bias=False),
            _norm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([self.st(x), self.rg(x), self.gd(x)], dim=1))


class PolRPCAStage(nn.Module):
    """Dual-pol coupled low-rank + l_{2,1}/l_1 group soft-shrinkage proximal unfolding stage."""

    def __init__(self, ch: int, use_iq_gate: bool = False, iq_zero_init: bool = False) -> None:
        super().__init__()
        self.bem_v = AnisoRadarBEM(ch)
        self.bem_h = AnisoRadarBEM(ch)
        self.tem_v = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), _norm2d(ch), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
        )
        self.tem_h = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), _norm2d(ch), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
        )
        self.theta_grp = nn.Parameter(torch.full((1, ch, 1, 1), -1.0))
        self.theta_v = nn.Parameter(torch.full((1, ch, 1, 1), -0.5))
        self.theta_h = nn.Parameter(torch.full((1, ch, 1, 1), -0.5))
        self.use_iq_gate = bool(use_iq_gate)
        self.iq_zero_init = bool(iq_zero_init)
        if self.use_iq_gate:
            hid = max(ch // 2, 8)
            if self.iq_zero_init:
                self.iq_gate = nn.Sequential(
                    nn.Conv2d(9, hid, 3, padding=1, bias=False),
                    _norm2d(hid),
                    nn.GELU(),
                    nn.Conv2d(hid, ch, 1),
                )
                nn.init.zeros_(self.iq_gate[-1].weight)
                nn.init.zeros_(self.iq_gate[-1].bias)
            else:
                self.iq_gate = nn.Sequential(
                    nn.Conv2d(9, hid, 3, padding=1, bias=False),
                    nn.GELU(),
                    nn.Conv2d(hid, ch, 1),
                )
        self.mrm_v = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 3, padding=1, bias=False), _norm2d(ch), nn.GELU(),
            nn.Conv2d(ch, ch, 1, bias=False),
        )
        self.mrm_h = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 3, padding=1, bias=False), _norm2d(ch), nn.GELU(),
            nn.Conv2d(ch, ch, 1, bias=False),
        )
        self.step_v = nn.Parameter(torch.tensor(0.5))
        self.step_h = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        dv: torch.Tensor,
        tv: torch.Tensor,
        dh: torch.Tensor,
        th: torch.Tensor,
        iq_down: torch.Tensor = None,
    ):
        bv = self.bem_v(dv - tv)
        bh = self.bem_h(dh - th)
        tv_raw = tv + self.tem_v(dv - bv)
        th_raw = th + self.tem_h(dh - bh)

        norm_vh = torch.sqrt(tv_raw * tv_raw + th_raw * th_raw + 1e-6)
        thr_grp = F.softplus(self.theta_grp)
        if self.use_iq_gate and iq_down is not None:
            if self.iq_zero_init:
                thr_grp = thr_grp * torch.exp(torch.clamp(self.iq_gate(iq_down), -1.0, 1.0))
            else:
                thr_grp = thr_grp * (0.5 + 1.5 * torch.sigmoid(self.iq_gate(iq_down)))
        shrink = F.relu(1.0 - thr_grp / norm_vh)
        tv_ind = torch.sign(tv_raw) * F.relu(torch.abs(tv_raw) - F.softplus(self.theta_v))
        th_ind = torch.sign(th_raw) * F.relu(torch.abs(th_raw) - F.softplus(self.theta_h))
        tv_next = shrink * tv_raw + 0.15 * tv_ind
        th_next = shrink * th_raw + 0.15 * th_ind

        dv_hat = self.mrm_v(torch.cat([bv, tv_next], dim=1))
        dh_hat = self.mrm_h(torch.cat([bh, th_next], dim=1))
        dv_next = dv + torch.clamp(self.step_v, 0.05, 1.0) * (dv - dv_hat)
        dh_next = dh + torch.clamp(self.step_h, 0.05, 1.0) * (dh - dh_hat)
        return dv_next, tv_next, dv_hat, dh_next, th_next, dh_hat


class WaveletUnfoldNet(nn.Module):
    """Orthogonal 2D Haar wavelet-domain dual-pol proximal unfolding detector."""

    def __init__(
        self,
        cin: int = 4,
        base: int = 24,
        stages: int = 4,
        use_iq_gate: bool = False,
        drop_p: float = 0.0,
        single_pol_ms: bool = False,
    ) -> None:
        super().__init__()
        self.cin = int(cin)
        self.use_iq_gate = bool(use_iq_gate)
        self.single_pol_ms = bool(single_pol_ms)
        self.stem_v = ResBlock(3, base, SEBlock)
        self.stem_h = ResBlock(3, base, SEBlock)
        self.stages = nn.ModuleList([
            PolRPCAStage(base, use_iq_gate=self.use_iq_gate, iq_zero_init=self.use_iq_gate)
            for _ in range(stages)
        ])
        self.hf_gate = nn.Sequential(
            nn.Conv2d(base * 2, base, 3, padding=1, bias=False), _norm2d(base), nn.GELU(),
            nn.Conv2d(base, base * 6, 1),
        )
        if self.use_iq_gate:
            self.hf_iq_gate = nn.Sequential(
                nn.Conv2d(9, base, 3, padding=1, bias=False), _norm2d(base), nn.GELU(),
                nn.Conv2d(base, base * 6, 1),
            )
            nn.init.zeros_(self.hf_iq_gate[-1].weight)
            nn.init.zeros_(self.hf_iq_gate[-1].bias)
        else:
            self.hf_iq_gate = None
        self.hf_theta = nn.Parameter(torch.full((1, base * 6, 1, 1), -1.2))
        self.drop = nn.Dropout2d(float(drop_p)) if float(drop_p) > 0.0 else nn.Identity()
        self.fuse = ResBlock(base * 2, base, CBAMBlock)
        self.out_head = nn.Conv2d(base, 1, 1)
        self.rec_v_head = nn.Conv2d(base, 1, 1)
        self.rec_h_head = nn.Conv2d(base, 1, 1)

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        xp, h, w = _pad_to_mult(x, 16)
        if self.single_pol_ms:
            xv, xh, x_iq = single_pol_ms_rectify(xp)
        else:
            xv, xh, x_iq = dual_pol_guard_ring_rectify(xp, use_v55_isomorphic=self.use_iq_gate)
        sv = self.stem_v(xv)
        sh = self.stem_h(xh)
        iq_down = F.avg_pool2d(x_iq, kernel_size=2, stride=2) if (self.use_iq_gate and x_iq is not None) else None

        ll_v, lh_v, hl_v, hh_v = haar_dwt(sv)
        ll_h, lh_h, hl_h, hh_h = haar_dwt(sh)
        dv, dh = ll_v, ll_h
        tv = torch.zeros_like(dv)
        th = torch.zeros_like(dh)
        dv_hat, dh_hat = dv, dh
        for st in self.stages:
            dv, tv, dv_hat, dh, th, dh_hat = st(dv, tv, dh, th, iq_down=iq_down)

        hf_all = torch.cat([lh_v, hl_v, hh_v, lh_h, hl_h, hh_h], dim=1)
        logits_hf = self.hf_gate(torch.cat([tv, th], dim=1))
        if self.hf_iq_gate is not None and iq_down is not None:
            logits_hf = logits_hf + self.hf_iq_gate(iq_down)
        gate_hf = torch.sigmoid(logits_hf)
        hf_thr = F.softplus(self.hf_theta) * (1.2 - gate_hf)
        hf_shr = torch.sign(hf_all) * F.relu(torch.abs(hf_all) - hf_thr)
        lh_vs, hl_vs, hh_vs, lh_hs, hl_hs, hh_hs = torch.chunk(hf_shr, 6, dim=1)

        rec_tv = haar_idwt(tv, lh_vs, hl_vs, hh_vs)
        rec_th = haar_idwt(th, lh_hs, hl_hs, hh_hs)
        feat = self.fuse(self.drop(torch.cat([rec_tv, rec_th], dim=1)))
        logit = self.out_head(feat)[..., :h, :w]
        if return_aux:
            rv_full = haar_idwt(dv_hat, lh_v, hl_v, hh_v)
            rh_full = haar_idwt(dh_hat, lh_h, hl_h, hh_h)
            return logit, {
                "rec_v": self.rec_v_head(rv_full)[..., :h, :w],
                "rec_h": self.rec_h_head(rh_full)[..., :h, :w],
                "x_ref_v": xv[:, :1, :h, :w].detach(),
                "x_ref_h": xh[:, :1, :h, :w].detach(),
                "feat": torch.cat([tv, th], dim=1),
            }
        return logit


def build_wavelet_rpca(arch: str = "wavelet_rpca", cin: int = 4, base_ch: int = 32) -> WaveletUnfoldNet:
    """Factory matching training-time width convention (`v5_ch = max((base_ch * 3) // 4, 16)`).

    With `base_ch=32` (`v5_ch=24`):
      - `wavelet_rpca` (`cin=4`): 285,841 parameters
      - `wavelet_rpca_ms` (`cin=4`): 285,841 parameters
      - `wavelet_rpca_iq` (`cin=26`): 296,665 parameters
    """
    v5_ch = max((int(base_ch) * 3) // 4, 16)
    a = arch.lower()
    if a == "wavelet_rpca":
        return WaveletUnfoldNet(cin=cin, base=v5_ch, stages=4, use_iq_gate=False, drop_p=0.0)
    if a == "wavelet_rpca_ms":
        return WaveletUnfoldNet(cin=cin, base=v5_ch, stages=4, use_iq_gate=False, drop_p=0.0, single_pol_ms=True)
    if a == "wavelet_rpca_iq":
        return WaveletUnfoldNet(cin=cin, base=v5_ch, stages=4, use_iq_gate=(cin == 26), drop_p=0.05)
    raise ValueError(f"Unsupported WaveletUnfoldNet variant: {arch}")

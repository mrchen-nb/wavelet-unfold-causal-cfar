# Three-Stage Operational Invariance and Zero-Leakage Causal Calibration for Small-Target Detection in Sea Clutter

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](requirements.txt)
[![IEEE TGRS](https://img.shields.io/badge/IEEE-TGRS-navy.svg)](#citation)

Official open-science code repository accompanying the *IEEE Transactions on Geoscience and Remote Sensing* (IEEE TGRS) paper:

> **Three-Stage Operational Invariance and Zero-Leakage Causal Calibration for Small-Target Detection in Sea Clutter**  
> Zehao Chen (First Author, ORCID: [`0009-0008-7008-5173`](https://orcid.org/0009-0008-7008-5173)), Yu Cao (Second & Corresponding Author, ORCID: [`0009-0006-7562-5680`](https://orcid.org/0009-0006-7562-5680), `caoyu@lnpu.edu.cn`), and Xu Cheng (Third Author, ORCID: [`0000-0002-9559-7721`](https://orcid.org/0000-0002-9559-7721))  
> *Funding:* Applied Basic Research Program of the Department of Science and Technology of Liaoning Province (`2026JH2/101300198`); Fundamental Scientific Research Project of the Educational Department of Liaoning Province (`LJ212410148031`).

---

## Graphical Abstract

![Graphical Abstract](assets/graphical_abstract.png)

> *RI-WUNet unifies radiometric-invariant Haar proximal unfolding, post-nonmaximum-suppression upper-tail partial-AUC ranking, and online conformal causal constant false-alarm rate calibration for sea-clutter radar and inshore synthetic aperture radar detection.*

---

## Architecture Overview

![End-to-End Architecture Overview](assets/fig0_architecture_overview.png)

All theoretical modules and evaluation operators are implemented in `src/` and verified in `scripts/verify_theorems.py` and `tests/test_core_modules.py`:

1. **First Operational Stage (`Stages A–B`, `src/rectify.py` & `src/wavelet_unfold.py`, Theorem 1)**:
   - Reflect-padded hollow annular guard-ring rectification `guard_ring_bg` (`13×13` outer window minus `5×5` inner guard, exact partition of unity to image borders) paired with dual-polarization (`dual_pol_guard_ring_rectify`) and single-polarization (`single_pol_ms_rectify`) invariant streams.
   - Guarantees exact equal-scale log-shift invariance, explicit physical scaling `L_inf` perturbation bounds (`shared_sigma=True` reduces `+12 dB` fixed-threshold FA climb from `2.80` to `0.97` across `4/4` groups and logit `L_inf` by `4.3×`), and orthonormal 2-D Haar Parseval energy conservation (`haar_dwt` / `haar_idwt`).
   - Parameter counts & RTX A6000 FP32 full-frame latency (`556×800`, Batch=1): **`RI-WUNet`** (`285,841` params, `68.3 ms`, `14.6 FPS`, `36.6×` within the `2.5 s` scan); **`RI-WUNet-IQ`** (`296,665` params, `70.9 ms`, `14.1 FPS`, `35.3×`).
2. **Second Operational Stage (`Stage C`, `src/losses.py`, Remark 1 & Lemma 1)**:
   - Formalizes cell–frame false-alarm budget dilution (`P_fa^eff = FA_bar · A_cell / N_bg`) and enforces `5×5` nonmaximum suppression (NMS) peak parity (`A_nms ≡ 1.00`).
   - Polarimetric conjunction ignore mask `build_pol_and_ignore_mask` (`SCR_VV > 5 & SCR_HH > 5`) protects unlogged metallic vessels while unmasking `100%` of typical VV-dominant Bragg spikes under `peak_pauc_loss`, cutting `@FA=1` Bragg false-alarm share to `6.2%–7.7%` (vs. `16.8%–23.2%` for unmasked controls).
   - Also includes `soft_iou_focal_loss` (`RI-WUNet-MS-Seg`) for transparent peak-versus-contour trade-off audits.
3. **Third Operational Stage (`Stage D`, `src/causal_cfar.py` & `src/track_mn.py`, Theorem 2)**:
   - Online blind-censored conformal CFAR calibrator (`CausalBlindCensoredCFAR`, past `K = 10` unlabeled `5×5` NMS frames, top `m_tau <= 8` censored) proves feedback-free decoupling, dual-regime finite-sample drift bounds (`0.54×–0.60×` nominal vs. `2.0×–14.3×` static runaway), a `40%` temporal breakdown point, and self-masking limits.
   - Optional `40×12` causal `M-of-N` tracker (`CausalMNTracker`) accommodates scan-to-scan pulse-count jitter (`H_t ∈ [539, 571]`).

---

## Verified Benchmark Summary

### 1. Date-Disjoint 4-Fold Cross-Validation on MTDSP (`F1–F4`, 14 Scenes, 4,545 Frames, 32,166 Targets)

| Detector | Params | `FA1(M)` | `FA10(M)` | `4F 0.25°ref` (`5×5`) | `14-Sc. Eq.` `0.25°ref` | `Causal CEN` (`K=10, m≤8`) |
|---|---:|---:|---:|---:|---:|---|
| `SO-CFAR (HH)` | — | 52.6±13.8 | 72.9±7.3 | 77.7±8.4 | 77.82 | 4.7% / 0.01× *(self-masking)* |
| `Cone-Tyler (VH)` | — | 57.7±11.0 | 78.6±5.7 | 83.1±8.2 | 83.61 | 4.9% / 0.01× *(self-masking)* |
| `UNet-W3` | 2,112,785 | 53.7±11.3 | 82.3±5.5 | 89.6±5.4 | 90.16 | 86.1% / 0.68× |
| `Diff-NP` (TGRS'23) | 2,112,785 | 68.3±12.9 | 88.7±5.7 | 89.9±6.9 | 89.87 | 86.2% / 0.44× |
| `CFARnet-H0` (SP'24) | 2,112,785 | 66.2±15.4 | 87.1±8.6 | 90.8±7.6 | 91.58 | 87.3% / 0.59× |
| `RPCANet` (WACV'24) | 138,210 | 64.8±18.4 | 87.2±8.1 | 90.0±5.9 | 89.46 | 88.0% / 0.61× |
| `DRPCA-Net` (TGRS'25) | 158,466 | 68.2±16.8 | 88.3±7.8 | 92.4±5.3 | 92.67 | 89.2% / 0.56× |
| `STF-FACC` *(26ch ref.)* | 335,982 | 67.2±14.2 | 87.3±9.4 | 92.3±6.8 | 93.04 | 88.9% / 0.53× |
| `RPCANet + Stage-C` *(PnP)* | 138,210 | 70.5±13.4 | 90.6±6.3 | 96.0±2.6 | 95.81 | 94.9% / 0.61× |
| `DRPCA-Net + Stage-C` *(PnP)* | 158,466 | 70.0±14.7 | 90.9±6.3 | 95.2±4.3 | 95.58 | 94.2% / 0.80× |
| **`RI-WUNet` (Ours 4ch)** | **285,841** | **68.9±10.8** | **91.7±4.8** | **96.4±1.9** | **96.33** | **95.0% / 0.60×** |
| **`RI-WUNet-IQ` (Ours 26ch)** | **296,665** | 67.9±10.8 | 91.0±4.6 | 95.3±2.3 | 95.12 | **94.2% / 0.54×** |

### 2. Highlighted Audits (Unbiased `ep150`, Physics, Radiometry, and Cross-Protocol SAR/IR)
- **Unbiased Fixed `ep150` 4-Fold Audit (No Early-Stopping Bias)**: `RI-WUNet` leads at **`95.4% ± 2.8%`** (`FA1: 67.9% ± 9.8%`), outperforming Stage-C transfers on `RPCANet` (`94.4% ± 4.6%`, `FA1: 57.6% ± 27.8%`) and `DRPCA-Net` (`92.2% ± 5.9%`, `FA1: 50.6% ± 33.6%`) while uniquely retaining `±12 dB` invariance.
- **Weak Targets (`<24 dB`) & Rough Seas (`BF 5–6`)**: Under `2.0° <24 dB`, `RI-WUNet-IQ` reaches **`74.2%`** (`Q1_dim: 92.3%`); under strict `0.25°ref <24 dB` (`n = 1,009`), `RI-WUNet` leads at **`45.8%`** (vs. `40.3%` / `38.8%` for Stage-C transfers). In rough `BF 5–6` seas, `RI-WUNet`/`RI-WUNet-IQ` hold `95.32%`/`95.16%` (`92.73%`/`92.53%` causal `F3+F4`).
- **Radiometric Drift & Shared-Sigma Closure**: Under `±12 dB` log shifts, `RI-WUNet`/`RI-WUNet-IQ` hold `3.7e-3`–`7.0e-3` and `4.8e-4`–`5.0e-4` logit drift (3.3–4.5 orders below Stage-C transfers `12.4–16.8`). Under 150-epoch training-time shared sigma (`dev/F3/F4`), `+12 dB` climb locks to `0.95–0.98` (mean `0.97` vs. `2.80`) with `4.3×` lower `L_inf` and `-1.35 pp` baseline delta (vs. `-10.95 pp` for post-hoc substitution).
- **Spaceborne SAR (`HRSID-5603`) & Peak-vs.-Contour Trade-off Audits**:
  - `128×128` 60-epoch transfer: `RI-WUNet-MS` sweeps **HRSID Inshore `6/6`** (`93.0% Loose / 82.3% Core50 / 33.0% Strict / 38.6% FA1 / 50.2% FA3 / 69.3% FA10`) and reaches `96.5% / 89.7% / 85.0%` on Full HRSID.
  - Independent `256×256` cross-protocol audit: `RI-WUNet-MS` achieves **`86.1%` Full `FA10`** and **`71.3%` Inshore `FA10`**; switching only the loss to `RI-WUNet-MS-Seg` (`soft_iou_focal_loss`) attains **`#1` box `F1@0.5` (`70.37%`)** and **`#2` `AP75` (`48.27%`)** on HRSID, plus `71.43%` `NUAA-SIRST` `IoU` and `88.44%` `NUDT-SIRST` `IoU` (`98.6% Core50`).

---

## Repository Structure

```text
release_github/
├── README.md
├── LICENSE                          # MIT License
├── requirements.txt
├── assets/
│   ├── fig0_architecture_overview.png
│   └── graphical_abstract.png
├── splits/
│   └── mtdsp_5fold_date_disjoint.json
├── src/
│   ├── __init__.py
│   ├── rectify.py                   # Guard-ring operator & shared-sigma normalization (Theorem 1)
│   ├── wavelet_unfold.py            # Haar DWT/IDWT + 4-stage pol-coupled unfolding (WaveletUnfoldNet)
│   ├── losses.py                    # Smooth PU-pAUC loss, pol_and mask, and SoftIoU segmentation loss
│   ├── causal_cfar.py               # 5x5 NMS & blind-censored conformal causal CFAR (Theorem 2)
│   ├── track_mn.py                  # Causal sliding-window M-of-N tracker with H_t alignment
│   └── metrics.py                   # Cluster-level A_cell/Pfa/Pd, IR pixel IoU/nIoU/Pd/Fa, and CC box AP/F1
├── scripts/
│   ├── verify_theorems.py           # Proof checks for Theorem 1, Remark 1 & Lemma 1, and Theorem 2
│   └── run_demo_inference.py        # Self-contained synthetic dual-pol sequence inference demo
└── tests/
    └── test_core_modules.py         # Pytest unit & property verification suite
```

---

## Quickstart & Automated Verification

```bash
git clone https://github.com/mrchen-nb/wavelet-unfold-causal-cfar.git
cd wavelet-unfold-causal-cfar
pip install -r requirements.txt

# 1. Verify Theorem 1, Remark 1 & Lemma 1, and Theorem 2 numerically
python scripts/verify_theorems.py

# 2. Run synthetic dual-pol sequence inference + causal CFAR + M-of-N demo
python scripts/run_demo_inference.py

# 3. Run the automated unit & invariant test suite
pytest -v
```

---

## Dataset Access (MTDSP & Cross-Sensor Benchmarks)

Raw radar echo binaries and proprietary target annotations are **not redistributed** in this repository. Please obtain the **MTDSP** dual-polarization X-band marine radar dataset from its official authors:

- **MTDSP**: N. Liu *et al.*, *Journal of Radars (雷达学报)*, vol. 14, no. 3, pp. 754–780, 2025, DOI: [`10.12000/JR25001`](https://doi.org/10.12000/JR25001).
- Use `splits/mtdsp_5fold_date_disjoint.json` to reproduce our strictly date-disjoint 4-fold (`F1–F4`) + `dev` partition.
- Cross-sensor evaluations follow the official public splits of `HRSID`, `NUAA-SIRST`, and `NUDT-SIRST`.

---

## Citation

```bibtex
@article{chen2026threestage,
  title   = {Three-Stage Operational Invariance and Zero-Leakage Causal Calibration for Small-Target Detection in Sea Clutter},
  author  = {Chen, Zehao and Cao, Yu and Cheng, Xu},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  url     = {https://github.com/mrchen-nb/wavelet-unfold-causal-cfar}
}
```

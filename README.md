# Radiometric-Invariant Wavelet Proximal Unfolding with Upper-Tail Peak Ranking and Zero-Leakage Causal CFAR Calibration

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](requirements.txt)
[![IEEE TGRS Open Science](https://img.shields.io/badge/IEEE%20TGRS-Open%20Science-navy.svg)](#citation)

Official open-science release for **IEEE Transactions on Geoscience and Remote Sensing (IEEE TGRS)** Open Science reproducibility, providing the complete operator suite, model definitions (`WaveletUnfoldNet`), upper-tail peak pAUC loss (`peak_pauc_loss + pol_and`), zero-leakage causal blind-censored CFAR calibrator (`CausalBlindCensoredCFAR`), causal `M-of-N` track confirmation filter (`CausalMNTracker`), date-disjoint 5-fold MTDSP split protocol, theorem verification suite, and unit tests.

---

## Graphical Abstract

![Graphical Abstract](assets/graphical_abstract.png)

> *Radiometric-invariant Haar wavelet unfolding paired with upper-tail peak ranking and zero-leakage causal CFAR calibration achieves stable maritime radar and inshore SAR small-target detection under calibration drifts.*

---

## Architecture Overview

![End-to-End Architecture Overview](assets/fig0_architecture_overview.png)

Key theoretical and algorithmic components verified in code (`scripts/verify_theorems.py`, `tests/test_core_modules.py`):

1. **Radiometric-Invariant Guard-Ring Rectification (`src/rectify.py`, Theorem 1)**:
   - Reflect-padded hollow annular background operator `guard_ring_bg` (`13x13` outer window minus `5x5` inner guard, normalized partition of unity).
   - Eliminates additive log-dB shifts exactly under shared reference scaling (`sv_s = av_s`, `sh_s = ah_s`), and bounds physical multiplicative amplitude gain perturbations under `±12 dB` channel drifts.
   - Includes single-polarization multi-scale path (`single_pol_ms_rectify`) for cross-sensor SAR (`HRSID`) and infrared (`NUDT-SIRST`, `NUAA-SIRST`) transfer without extra external features.
2. **Orthogonal 2D Haar Proximal Unfolding (`src/wavelet_unfold.py`, Theorem 1)**:
   - Parameter-free orthonormal 2D Haar DWT/IDWT (`haar_dwt`, `haar_idwt`, exact Parseval energy conservation) coupled with 4 anisotropic low-rank BEM (`9x1`, `1x9`, `3x3 d=3`) + `l_{2,1}/l_1` group soft-shrinkage unfolding stages (`285,841` params for 4ch; `296,665` params for 26ch + zero-init slow-time I/Q gate).
   - Real-time GPU inference at `47.1 ms` (4ch) / `49.2 ms` (26ch+IQ) per frame within the `2,500 ms` (`24 rpm`) radar scan budget.
3. **Upper-Tail Peak Ranking & Bragg Unmasking (`src/losses.py`, Proposition 2)**:
   - Smooth partial-AUC upper-tail ranking over `5x5` NMS surviving background peaks (`peak_pauc_loss`) resolves false-alarm-budget dilution caused by dilated segmentation blobs (`A_raw in [1.9, 71.1] -> A_nms = 1.00`).
   - Dual-pol conjunction ignore mask `build_pol_and_ignore_mask` (`SCR_VV > 5 & SCR_HH > 5`) protects unlabeled metallic ships while leaving 100% of VV-dominant Bragg sea spikes unmasked as active negative samples.
4. **Zero-Leakage Causal Blind-Censored CFAR & M-of-N Tracking (`src/causal_cfar.py`, `src/track_mn.py`, Proposition 3)**:
   - Computes quantile thresholds strictly from past `K <= 10` continuous NMS frames after blindly censoring top `m <= 8` candidate peaks—with zero future-frame leakage, zero label access, and zero binary-feedback hysteresis.
   - Optional causal `M-of-N` track confirmation (`CausalMNTracker`) handles variable per-scan azimuth pulse counts (`H_t`) and ownship azimuth jitter (`gate_r=40, gate_c=12`).

---

## Verified Benchmark Results

### 1. Date-Disjoint 5-Fold Cross-Validation on Real X-Band Dual-Pol MTDSP Dataset
Evaluated identically across all 14 MTDSP scenes (`4,545` frames, `32,166` ground-truth targets, [date-disjoint split](splits/mtdsp_5fold_date_disjoint.json)) under symmetrical `5x5` NMS alignment (`A_nms = 1.00`):

| Detector | Params | `0.25°ref` Pd (%) | `2.0°` Pd (%) | `FA=1` Pd (%) | `<24 dB` Weak Pd (%) | `F3/F4` Static -> Causal Drift (`causal_cen_k10`) |
|---|---|---|---|---|---|---|
| `SO-T8_HH` (Classical) | — | 78.49 | 87.40 | 54.53 | 26.4 | 2.39× -> 0.01× *(Regime II)* |
| `Cone-Tyler` (MIG) | — | 83.31 | 92.9 | 59.5 | 39.4 | 3.30× -> 0.01× *(Regime II)* |
| `U-Net Focal` | 2,112,785 | 89.59 | 95.70 | 56.48 | 52.98 | 1.08× -> 0.57× |
| `Diff-NP` (TGRS'23) | 2,112,785 | 90.23 | 97.04 | 68.46 | 63.05 | 4.86× -> 0.38× |
| `STF-FACC` *(26ch engineered ref. baseline)* | 335,982 | 91.04 | 97.39 | 67.47 | 65.52 | 2.97× -> 0.58× |
| `RPCANet` (WACV'24) | 138,210 | 91.15 | 96.68 | 66.45 | 66.55 | 2.51× -> 0.69× |
| `CFARnet-H0` (SP'24) | 2,112,785 | 91.63 | 95.91 | 67.20 | 66.29 | 2.05× -> 0.55× |
| `DRPCA-Net` (TGRS'25) | 158,466 | 92.43 | 97.20 | 68.14 | 65.72 | 3.21× -> 0.55× |
| **`Ours-4ch` (`wavelet_rpca`)** | **285,841** | **96.35** | **98.05** | **69.88** | 69.84 | 4.29× -> **0.65×** (`92.73%` Pd) |
| **`Ours-26ch+IQ` (`wavelet_rpca_iq`)** | **296,665** | **95.74** | **97.84** | **69.01** | **72.76** | 2.14× -> **0.51×** (`92.53%` Pd) |

*Note: 5-fold pooled causal deploy performance across all splits (`dev + F1–F4`): `94.40% Pd` at `0.59×` drift (`Ours-4ch`) and `94.34% Pd` at `0.52×` drift (`Ours-26ch+IQ`). Across the 14 disjoint test-fold scenes (`F1–F4`, equally weighted `All-14`), `Cone-Tyler` averages `83.61%` and `SO-T8_HH` `77.82%`, vs `96.33%` (`Ours-4ch`) and `95.12%` (`Ours-26ch+IQ`).*

### 2. Geo-Physical Sea-State & Cross-Sensor Generalization (Audited Results)
- **Calm (`BF 1–2, Hs=0.20 m`) vs High-Wind / Rough (`BF 5–6, 8.1–12.1 m/s`)**: `STF-FACC (26ch)` drops `-10.99 pp` (`97.63% -> 86.64%`) and `CFARnet-H0` drops `-10.08 pp` (`95.93% -> 85.85%`), whereas `Ours-4ch` maintains **`96.04% -> 95.32%`** (`-0.72 pp`) and `Ours-26ch+IQ` maintains **`93.86% -> 95.16%`** (`+1.30 pp`).
- **Shared-Sigma Drift Closure (150-Epoch Real Checkpoints + Operator Verification, Theorem 1(2))**: On full 150-epoch `ckpt_best.pt` weights (`dev/F3/F4` × `4ch/26ch`, 6 groups), enforcing `sv_s = av_s, sh_s = ah_s` cuts the `+12 dB` fixed-threshold FA climb ratio `drift(+12dB)/drift(0dB)` from **`2.54` down to `0.93`** (`6/6` groups, locking `26ch` drift in **`0.93×–1.15×`**) and shrinks Logit $L_\infty$ by `3.4×` (`11.51 -> 3.44`); in controlled Track A log-shift audits, `+12 dB` `Logit L_inf` drops from `3.58` to **`0.0002`** (`asym`: `2.67 -> 0.0001`). Note that *post-hoc* σ replacement on models trained with independent σ induces a train/test background scale mismatch (`-10.95 pp` on `0.25°ref`), so shared σ must be enforced during training (or compensated without retraining via `causal_cen_k10`, which drops `F4 4ch` `+12 dB` drift from `14.25×` to `0.58×`).
- **Causal M-of-N Confirmation (150-Epoch `40×12` Azimuth Gate)**: At matched actual FA rates (~22–29 FA/frame on dense BF 5 `fish-b`), `Ours-26ch` (`89.01%`) and `Ours-4ch` (`87.05%`) lead `DRPCA-Net` (`72.75%`) and `STF-FACC` (`67.61%`) by `+14` to `+21 pp` (and lead up to `+4.8 pp` at FA≈40 on `chem0312`, while comparable `-0.9 pp` around FA≈20), with binary `M-of-N` trading `1.1×–1.5×` fewer FAs for `3–8 pp` Pd.
- **Cross-Sensor Single-Pol Transfer**: `HRSID-5603 Full` (`96.45%` overall loose Pd; **`93.03% Pd_loose / 82.32% core50 / 69.26% FA=10`** on complex inshore scenes), `NUAA-SIRST` (`99.24%` Pd), `NUDT-SIRST` (`97.88%` Pd).

---

## Repository Structure

```text
release_github/
├── README.md
├── LICENSE                          # MIT License
├── requirements.txt                 # Minimal runtime dependencies
├── assets/
│   ├── fig0_architecture_overview.png
│   └── graphical_abstract.png
├── splits/
│   └── mtdsp_5fold_date_disjoint.json
├── src/
│   ├── __init__.py
│   ├── rectify.py                   # Guard-ring operator & shared-sigma log normalization (Thm. 1)
│   ├── wavelet_unfold.py            # Haar DWT/IDWT + 4-stage pol-coupled unfolding (285,841 / 296,665 params)
│   ├── losses.py                    # Peak pAUC ranking loss & pol_and mask (Prop. 2)
│   ├── causal_cfar.py               # 5x5 NMS & blind-censored past-K CFAR calibrator (Prop. 3)
│   ├── track_mn.py                  # Causal sliding-window M-of-N tracker with variable-H_t alignment (R5)
│   └── metrics.py                   # Cluster-level A_cell, Pfa drift, and box-hit Pd metrics
├── scripts/
│   ├── verify_theorems.py           # Numerical proof checks for Theorem 1, Prop. 2, and Prop. 3
│   └── run_demo_inference.py        # Self-contained synthetic dual-pol end-to-end sequence demo
└── tests/
    └── test_core_modules.py         # Pytest unit & property verification suite
```

---

## Quickstart & Verification

```bash
git clone https://github.com/mrchen-nb/wavelet-unfold-causal-cfar.git
cd wavelet-unfold-causal-cfar
pip install -r requirements.txt

# 1. Verify Theorem 1 (gain invariance & Parseval), Proposition 2 (NMS + pol_and), and Proposition 3 (causal CFAR)
python scripts/verify_theorems.py

# 2. Run synthetic dual-pol sequence inference + causal CFAR + M-of-N confirmation demo
python scripts/run_demo_inference.py

# 3. Run the automated unit & invariant test suite
pytest -v
```

---

## Dataset Access (MTDSP & External Benchmarks)

Raw radar echo binaries and proprietary target annotations are **not redistributed** in this repository. Please obtain the **MTDSP** dual-polarization maritime X-band radar dataset from its official authors:

- **MTDSP Dataset**: Liu et al., *Journal of Radars (雷达学报)*, 2025, DOI: [`10.12000/JR25001`](https://doi.org/10.12000/JR25001).
- Use `splits/mtdsp_5fold_date_disjoint.json` to reproduce our strict date-disjoint 4-fold + `dev` cross-validation protocol with zero same-day temporal leakage.
- Cross-sensor benchmarks follow official `HRSID`, `NUAA-SIRST`, and `NUDT-SIRST` public releases.

---

## Citation

If you find this theoretical framework, operators, or benchmark protocol useful in your research, please cite our *IEEE TGRS* submission (BibTeX placeholder to be updated with final DOI upon publication):

```bibtex
@article{wavelet_unfold_causal_cfar_tgrs,
  title={Radiometric-Invariant Wavelet Proximal Unfolding with Upper-Tail Peak Ranking and Zero-Leakage Causal CFAR Calibration for Maritime Radar Small Target Detection},
  author={Authors, Anonymous or Listed on Manuscript},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026},
  url={https://github.com/mrchen-nb/wavelet-unfold-causal-cfar},
  note={Under Review}
}
```

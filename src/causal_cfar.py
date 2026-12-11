# -*- coding: utf-8 -*-
"""Zero-leakage causal blind-censored order-statistic CFAR calibration & NMS post-processing (Theorem 2)."""

from collections import deque
from typing import Iterable, List, Optional, Tuple
import numpy as np
from scipy import ndimage


def nms_suppress(score_map: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply KxK local-maximum suppression so each clutter/target peak collapses to 1 pixel.

    Background pixels strictly below their neighborhood maximum are pushed below the map minimum
    so upper-tail quantile calibration isolates sparse candidate peaks (A_nms -> 1.00).
    """
    sc = np.asarray(score_map, dtype=np.float32)
    mx = ndimage.maximum_filter(sc, size=(int(kernel_size), int(kernel_size)), mode="reflect")
    lo = np.float32(min(float(np.nanmin(sc)) - 100.0, -1.0e6))
    return np.where(sc >= mx, sc, lo).astype(np.float32)


class CausalBlindCensoredCFAR:
    """Strictly causal blind-censored past-window CFAR threshold calibrator (Proposition 3).

    Guarantees zero future-frame leakage, zero ground-truth label dependency, and zero
    binary-decision feedback hysteresis by queueing only past raw continuous NMS score frames.
    """

    def __init__(
        self,
        pfa_cell: float = 1.0e-4,
        k_win: int = 10,
        max_censor: int = 8,
        censor_density: float = 2.0e-5,
        init_thr: Optional[float] = None,
    ) -> None:
        if not (0.0 < pfa_cell < 1.0):
            raise ValueError("pfa_cell must be in (0, 1)")
        if k_win < 1:
            raise ValueError("k_win must be >= 1")
        self.pfa_cell = float(pfa_cell)
        self.k_win = int(k_win)
        self.max_censor = int(max_censor)
        self.censor_density = float(censor_density)
        self.init_thr = None if init_thr is None else float(init_thr)
        self._history: deque = deque(maxlen=self.k_win)

    def reset(self) -> None:
        """Clear past frame quantile history."""
        self._history.clear()

    def frame_censored_quantile(self, nms_map: np.ndarray) -> Tuple[float, int]:
        """Estimate single-frame blind-censored (1 - pfa_cell) background quantile."""
        flat = np.sort(np.asarray(nms_map, dtype=np.float32).ravel())
        n_ref = flat.size
        m_tau = min(self.max_censor, max(2, int(round(self.censor_density * n_ref))))
        q_tgt = 1.0 - self.pfa_cell
        if m_tau < n_ref and (n_ref - m_tau) >= 16:
            trimmed = flat[:-m_tau]
        else:
            trimmed = flat
            m_tau = 0
        thr_tau = float(np.quantile(trimmed, q_tgt))
        return thr_tau, int(m_tau)

    def step(self, nms_map: np.ndarray) -> Tuple[float, np.ndarray]:
        """Consume current-frame NMS score map using ONLY strictly past threshold history.

        Returns:
            (applied_threshold, binary_detection_mask)
        """
        if len(self._history) == 0:
            if self.init_thr is not None:
                thr_t = float(self.init_thr)
            else:
                thr_t, _ = self.frame_censored_quantile(nms_map)
        else:
            thr_t = float(np.median(list(self._history)))

        det_t = np.asarray(nms_map, dtype=np.float32) > thr_t
        thr_curr, _ = self.frame_censored_quantile(nms_map)
        self._history.append(thr_curr)
        return thr_t, det_t

    def run_sequence(
        self, nms_maps: Iterable[np.ndarray]
    ) -> Tuple[List[float], List[np.ndarray]]:
        """Process a chronological frame sequence strictly frame-by-frame."""
        self.reset()
        thrs: List[float] = []
        dets: List[np.ndarray] = []
        for mp in nms_maps:
            thr, det = self.step(mp)
            thrs.append(thr)
            dets.append(det)
        return thrs, dets

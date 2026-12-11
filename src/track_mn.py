# -*- coding: utf-8 -*-
"""Zero-leakage causal M-of-N spatio-temporal binary track confirmation (Stage D)."""

from collections import deque
from typing import Iterable, List
import numpy as np
from scipy import ndimage


class CausalMNTracker:
    """Strictly causal sliding-window M-of-N spatial-temporal confirmation filter.

    Retains a single-frame candidate detection at frame t only if at least M frames within
    the causal window [t - N + 1, ..., t] contain a candidate inside a (2*gate_r+1) x (2*gate_c+1)
    spatial association gate. Preserves A_nms == 1.00 by strictly subsetting input peaks.
    """

    def __init__(
        self,
        m_req: int = 2,
        n_win: int = 3,
        gate_r: int = 10,
        gate_c: int = 10,
    ) -> None:
        if m_req < 1 or n_win < m_req:
            raise ValueError("Require 1 <= m_req <= n_win")
        self.m_req = int(m_req)
        self.n_win = int(n_win)
        self.gate_r = int(gate_r)
        self.gate_c = int(gate_c)
        self._win: deque = deque(maxlen=self.n_win)

    def reset(self) -> None:
        """Clear past spatial occupancy buffers."""
        self._win.clear()

    def step(self, det_t: np.ndarray) -> np.ndarray:
        """Confirm frame-t NMS detections using strictly causal occupancy history [t-N+1 .. t].

        Supports frame-to-frame varying azimuth pulse counts (`H_t`) via proportional azimuth
        index alignment across the causal scan queue.
        """
        det_b = np.asarray(det_t, dtype=bool)
        if self.m_req == 1 and self.n_win == 1:
            return det_b.copy()
        sz = (2 * self.gate_r + 1, 2 * self.gate_c + 1)
        dil = ndimage.maximum_filter(det_b.astype(np.uint8), size=sz, mode="constant", cval=0) > 0
        self._win.append(dil)
        if len(self._win) < self.m_req:
            return np.zeros_like(det_b, dtype=bool)
        ht, wt = det_b.shape
        acc = np.zeros((ht, wt), dtype=np.int16)
        for w in self._win:
            if w.shape == (ht, wt):
                acc += w
            else:
                idx_r = np.round(np.linspace(0, w.shape[0] - 1, ht)).astype(np.int64)
                wm = min(wt, w.shape[1])
                acc[:, :wm] += w[idx_r, :wm]
        return det_b & (acc >= self.m_req)

    def run_sequence(self, det_seq: Iterable[np.ndarray]) -> List[np.ndarray]:
        """Filter an entire chronological detection sequence."""
        self.reset()
        return [self.step(d) for d in det_seq]

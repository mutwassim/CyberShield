"""OpenMP-parallel feature extraction and attack-counter reductions (FR-4, FR-8).

* ``extract_features`` — ``#pragma omp parallel for`` over flows:
  non-finite values -> 0, derived ratio features, signed log1p, z-score.
* ``count_attacks``    — the two OpenMP reduction idioms:
    1. scalar ``reduction(+:total)`` (a Numba ``prange`` reduction)
    2. array reduction through thread-private histograms that are combined
       after the parallel loop — the portable form of ``reduction(+:counts[:C])``.
"""
from __future__ import annotations

import numpy as np
from numba import get_num_threads, njit, prange


@njit(cache=True, inline="always")
def _signed_log(v):
    """sign(v) * log(1 + |v|): compresses heavy-tailed counts and rates."""
    return np.sign(v) * np.log1p(np.abs(v))


def _extract_impl(Xraw, ratio_num, ratio_den, mean, std):
    """Raw columns (n, r) -> features (n, r + k), k = number of ratio features.

    ``mean``/``std`` empty = return unscaled features (used while fitting)."""
    n, r = Xraw.shape
    k = ratio_num.shape[0]
    d = r + k
    standardise = mean.shape[0] == d
    F = np.empty((n, d), dtype=np.float32)
    for i in prange(n):                              # <-- OpenMP parallel for
        for j in range(r):                           # raw columns
            v = Xraw[i, j]
            if not np.isfinite(v):                   # Infinity / NaN in CIC data
                v = 0.0
            F[i, j] = _signed_log(v)
        for t in range(k):                           # ratio a / (|b| + 1)
            a = Xraw[i, ratio_num[t]]
            b = Xraw[i, ratio_den[t]]
            if not np.isfinite(a):
                a = 0.0
            if not np.isfinite(b):
                b = 0.0
            F[i, r + t] = _signed_log(a / (np.abs(b) + 1.0))
        if standardise:
            for j in range(d):
                F[i, j] = (F[i, j] - mean[j]) / std[j]
    return F


extract_features = njit(parallel=True, cache=True)(_extract_impl)
extract_features_serial = njit(parallel=False, cache=True)(_extract_impl)


@njit(parallel=True, cache=True)
def column_stats(F):
    """Mean and standard deviation of every column (parallel over columns)."""
    n, d = F.shape
    mean = np.zeros(d, dtype=np.float64)
    std = np.zeros(d, dtype=np.float64)
    for j in prange(d):
        total = 0.0
        for i in range(n):
            total += F[i, j]
        m = total / n
        squares = 0.0
        for i in range(n):
            squares += (F[i, j] - m) ** 2
        mean[j] = m
        std[j] = np.sqrt(squares / n)
    for j in range(d):
        if std[j] < 1e-6:                            # constant column: avoid / 0
            std[j] = 1.0
    return mean, std


def _count_impl(pred, n_classes):
    """Returns (number of attack flows, flows per class)."""
    n = pred.shape[0]

    # (1) scalar reduction: Numba turns `total += ...` in prange into reduction(+:total)
    total = 0
    for i in prange(n):
        if pred[i] != 0:
            total += 1

    # (2) array reduction with thread-private histograms.
    # Each thread counts into its own freshly allocated histogram and copies it
    # out once. An earlier version incremented rows of one shared (T x C) array:
    # with C = 8 int64 a row is 64 bytes, so neighbouring threads shared cache
    # lines and 8 threads ran slower than 1 (false sharing, defect D-2).
    T = get_num_threads()
    per_thread = np.zeros((T, n_classes), dtype=np.int64)
    chunk = (n + T - 1) // T
    for t in prange(T):                              # one iteration per thread
        hist = np.zeros(n_classes, dtype=np.int64)
        for i in range(t * chunk, min(n, (t + 1) * chunk)):
            hist[pred[i]] += 1
        per_thread[t, :] = hist

    counts = np.zeros(n_classes, dtype=np.int64)     # combine (sequential, T x C adds)
    for t in range(T):
        counts += per_thread[t]
    return total, counts


# get_num_threads() is evaluated at run time, so these two cannot be cached on disk.
count_attacks = njit(parallel=True)(_count_impl)
count_attacks_serial = njit(parallel=False)(_count_impl)


class FeatureExtractor:
    """Holds the ratio definitions and the fitted scaler; turns raw columns into features."""

    def __init__(self, ratio_num, ratio_den, mean=None, std=None):
        self.ratio_num = np.asarray(ratio_num, dtype=np.int64)   # numerator column slots
        self.ratio_den = np.asarray(ratio_den, dtype=np.int64)   # denominator column slots
        self.mean = np.zeros(0) if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = np.zeros(0) if std is None else np.asarray(std, dtype=np.float64)

    def fit(self, Xraw: np.ndarray) -> FeatureExtractor:
        """Learn the z-score mean/std from training data."""
        unscaled = extract_features(Xraw, self.ratio_num, self.ratio_den,
                                    np.zeros(0), np.zeros(0))
        self.mean, self.std = column_stats(unscaled.astype(np.float64))
        return self

    def transform(self, Xraw: np.ndarray, parallel: bool = True) -> np.ndarray:
        kernel = extract_features if parallel else extract_features_serial
        return kernel(Xraw, self.ratio_num, self.ratio_den, self.mean, self.std)

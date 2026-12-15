"""k-nearest-neighbour classifier: prototype selection, NumPy and OpenMP inference.

Brute-force k-NN over a stratified *prototype* set (default 8,000 training
points) keeps the cost per window bounded (n x m x D), so the 1-second SLA holds.
Vote rule (identical in every backend, including CUDA): majority of the k
nearest; ties go to the smallest class id; confidence = votes / k.
The CUDA version lives in ``cuda_kernels.py``.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


def select_prototypes(X: np.ndarray, y: np.ndarray, m: int, n_classes: int,
                      seed: int = 42, min_per_class: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Stratified sampling: each class gets prototypes in proportion to its
    frequency (so the dense benign region stays well covered, keeping the
    false-positive rate low) with a floor of ``min_per_class`` for rare attacks.

    Design note: an equal number per class was tried first and gave a 15 %
    false-positive rate; proportional allocation gives < 2 % (test report §4)."""
    rng = np.random.default_rng(seed)
    count = np.bincount(y, minlength=n_classes)
    proportional = (count / count.sum() * m).astype(int)
    alloc = np.minimum(np.maximum(np.minimum(count, min_per_class), proportional), count)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), alloc[c], replace=False)
                          for c in range(n_classes) if alloc[c] > 0])
    return X[idx].astype(np.float32), y[idx].astype(np.int32)


def _vote(nn_labels: np.ndarray, n_classes: int):
    """Majority vote over the labels of the k nearest prototypes of each query."""
    n, k = nn_labels.shape
    votes = np.zeros((n, n_classes), dtype=np.int32)
    np.add.at(votes, (np.repeat(np.arange(n), k), nn_labels.ravel()), 1)
    pred = votes.argmax(1).astype(np.int32)            # ties -> smallest class id
    conf = (votes.max(1) / k).astype(np.float32)
    return pred, conf


def predict_numpy(R: np.ndarray, Ry: np.ndarray, X: np.ndarray, k: int, n_classes: int,
                  block: int = 2048):
    """Distances as matrix products, ||x-r||^2 = ||x||^2 - 2 x.r + ||r||^2, in blocks
    of ``block`` queries to bound memory (block x m distance matrix)."""
    X = X.astype(np.float32, copy=False)
    r_norm = (R * R).sum(1)
    preds, confs = [], []
    for s in range(0, X.shape[0], block):
        q = X[s:s + block]
        dist = (q * q).sum(1)[:, None] - 2.0 * (q @ R.T) + r_norm[None, :]
        nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
        p, c = _vote(Ry[nearest], n_classes)
        preds.append(p)
        confs.append(c)
    return np.concatenate(preds), np.concatenate(confs)


@njit(parallel=True, cache=True, fastmath=True)
def _knn_omp(X, R, Ry, k, n_classes):
    """Brute-force k-NN, one query per loop iteration, top-k kept by insertion sort."""
    n, D = X.shape
    m = R.shape[0]
    pred = np.empty(n, dtype=np.int32)
    conf = np.empty(n, dtype=np.float32)
    for i in prange(n):                              # <-- OpenMP parallel for
        best_dist = np.full(k, np.inf, dtype=np.float32)    # sorted top-k distances
        best_label = np.full(k, -1, dtype=np.int32)
        for r in range(m):
            dist = np.float32(0.0)
            for d in range(D):
                t = X[i, d] - R[r, d]
                dist += t * t
            if dist < best_dist[k - 1]:                     # insertion into sorted list
                pos = k - 1
                while pos > 0 and best_dist[pos - 1] > dist:
                    best_dist[pos] = best_dist[pos - 1]
                    best_label[pos] = best_label[pos - 1]
                    pos -= 1
                best_dist[pos] = dist
                best_label[pos] = Ry[r]
        votes = np.zeros(n_classes, dtype=np.int32)    # majority vote
        for t in range(k):
            if best_label[t] >= 0:
                votes[best_label[t]] += 1
        best = 0
        for c in range(1, n_classes):
            if votes[c] > votes[best]:
                best = c
        pred[i] = best
        conf[i] = votes[best] / k
    return pred, conf


def predict_omp(R, Ry, X, k, n_classes):
    return _knn_omp(np.ascontiguousarray(X, dtype=np.float32), R, Ry, k, n_classes)

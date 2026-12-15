"""CUDA kernels for batch classification of flows (CCP CUDA requirement, FR-7).

Written with Numba-CUDA, i.e. the CUDA programming model in Python:
``cuda.grid``, thread blocks, ``cuda.shared.array``, ``cuda.syncthreads``.

* ``mlp_kernel`` — one thread per flow; fused 3-layer MLP + softmax.
* ``knn_kernel`` — one thread per query flow; the reference prototypes are
  streamed through **shared memory** in tiles of ``TILE`` rows, loaded
  cooperatively by the block; each thread keeps a sorted top-k list in local
  memory and finishes with a majority vote.

Without a GPU the kernels can be executed by Numba's CUDA *simulator*
(``NUMBA_ENABLE_CUDASIM=1``), which is how the test-suite validates them on
any laptop. On a real GPU the same code is compiled to PTX.
"""
from __future__ import annotations

import math

import numpy as np
from numba import cuda, float32, int32

TILE = 128          # prototypes per shared-memory tile
MAX_D = 64          # max feature dimension
MAX_K = 16          # max k
MAX_C = 16          # max classes
MAX_H = 128         # max hidden width
BIG = 3.0e38


@cuda.jit
def knn_kernel(Q, R, Ry, k, n_classes, pred, conf):
    sR = cuda.shared.array(shape=(TILE, MAX_D), dtype=float32)
    sY = cuda.shared.array(shape=TILE, dtype=int32)
    q = cuda.local.array(MAX_D, dtype=float32)
    best_dist = cuda.local.array(MAX_K, dtype=float32)
    best_label = cuda.local.array(MAX_K, dtype=int32)
    votes = cuda.local.array(MAX_C, dtype=int32)

    i = cuda.grid(1)
    tx = cuda.threadIdx.x
    bdim = cuda.blockDim.x
    n = Q.shape[0]
    m = R.shape[0]
    D = Q.shape[1]
    active = i < n

    for t in range(k):
        best_dist[t] = BIG
        best_label[t] = -1
    if active:
        for d in range(D):
            q[d] = Q[i, d]

    for base in range(0, m, TILE):
        # ---- cooperative load of one tile of prototypes into shared memory ----
        r = tx
        while r < TILE:
            if base + r < m:
                for d in range(D):
                    sR[r, d] = R[base + r, d]
                sY[r] = Ry[base + r]
            r += bdim
        cuda.syncthreads()
        # ---- every thread scans the tile -------------------------------------
        if active:
            lim = min(TILE, m - base)
            for r2 in range(lim):
                dist = float32(0.0)
                for d in range(D):
                    t = q[d] - sR[r2, d]
                    dist += t * t
                if dist < best_dist[k - 1]:
                    pos = k - 1
                    while pos > 0 and best_dist[pos - 1] > dist:
                        best_dist[pos] = best_dist[pos - 1]
                        best_label[pos] = best_label[pos - 1]
                        pos -= 1
                    best_dist[pos] = dist
                    best_label[pos] = sY[r2]
        cuda.syncthreads()

    if active:
        for c in range(n_classes):
            votes[c] = 0
        for t in range(k):
            if best_label[t] >= 0:
                votes[best_label[t]] += 1
        best = 0
        for c in range(1, n_classes):
            if votes[c] > votes[best]:
                best = c
        pred[i] = best
        conf[i] = votes[best] / k


@cuda.jit
def mlp_kernel(X, W1, b1, W2, b2, W3, b3, pred, conf):
    h1 = cuda.local.array(MAX_H, dtype=float32)
    h2 = cuda.local.array(MAX_H, dtype=float32)
    out = cuda.local.array(MAX_C, dtype=float32)
    i = cuda.grid(1)
    n, d = X.shape
    if i >= n:
        return
    h1n = W1.shape[1]
    h2n = W2.shape[1]
    cn = W3.shape[1]
    for j in range(h1n):
        s = b1[j]
        for k in range(d):
            s += X[i, k] * W1[k, j]
        h1[j] = s if s > 0 else float32(0.0)
    for j in range(h2n):
        s = b2[j]
        for k in range(h1n):
            s += h1[k] * W2[k, j]
        h2[j] = s if s > 0 else float32(0.0)
    best = 0
    for j in range(cn):
        s = b3[j]
        for k in range(h2n):
            s += h2[k] * W3[k, j]
        out[j] = s
        if s > out[best]:
            best = j
    z = float32(0.0)
    for j in range(cn):
        z += math.exp(out[j] - out[best])
    pred[i] = best
    conf[i] = 1.0 / z


# --------------------------------------------------------------------------
# host-side wrappers
# --------------------------------------------------------------------------
class CudaClassifier:
    """Keeps model parameters resident on the device across windows."""

    def __init__(self, threads_per_block: int = 256):
        self.tpb = threads_per_block
        self._dev: dict[str, object] = {}

    def _to_dev(self, key: str, arr: np.ndarray):
        if key not in self._dev:
            self._dev[key] = cuda.to_device(np.ascontiguousarray(arr))
        return self._dev[key]

    def mlp(self, W: dict, X: np.ndarray):
        n = X.shape[0]
        assert X.shape[1] <= MAX_D and max(W["W1"].shape[1], W["W2"].shape[1]) <= MAX_H
        dX = cuda.to_device(np.ascontiguousarray(X, dtype=np.float32))
        dp = cuda.device_array(n, dtype=np.int32)
        dc = cuda.device_array(n, dtype=np.float32)
        args = [self._to_dev(k, W[k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3")]
        blocks = (n + self.tpb - 1) // self.tpb
        mlp_kernel[blocks, self.tpb](dX, *args, dp, dc)
        return dp.copy_to_host(), dc.copy_to_host()

    def knn(self, R: np.ndarray, Ry: np.ndarray, X: np.ndarray, k: int, n_classes: int):
        n = X.shape[0]
        assert X.shape[1] <= MAX_D and k <= MAX_K and n_classes <= MAX_C
        dX = cuda.to_device(np.ascontiguousarray(X, dtype=np.float32))
        dR = self._to_dev("R", R.astype(np.float32))
        dY = self._to_dev("Ry", Ry.astype(np.int32))
        dp = cuda.device_array(n, dtype=np.int32)
        dc = cuda.device_array(n, dtype=np.float32)
        blocks = (n + self.tpb - 1) // self.tpb
        knn_kernel[blocks, self.tpb](dX, dR, dY, k, n_classes, dp, dc)
        return dp.copy_to_host(), dc.copy_to_host()

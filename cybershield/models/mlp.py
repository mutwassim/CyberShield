"""Multi-layer perceptron: NumPy training, NumPy/OpenMP inference (FR-6, FR-7).

Architecture:  D inputs -> H1 (ReLU) -> H2 (ReLU) -> C classes (softmax).
Training:      mini-batch Adam, cosine learning-rate schedule, class-weighted
               cross-entropy (CIC traffic is ~75 % benign). After every epoch the
               model is scored on a 10 % validation split and the best epoch is kept.
The CUDA version of the inference lives in ``cuda_kernels.py``.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

ADAM_BETA1, ADAM_BETA2, ADAM_EPS = 0.9, 0.999, 1e-8
WEIGHT_DECAY = 1e-5


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def init_weights(d: int, hidden: tuple[int, int], c: int, seed: int) -> dict:
    """He-initialised weights {W1, b1, W2, b2, W3, b3} (float32)."""
    rng = np.random.default_rng(seed)
    sizes = [d, *hidden, c]
    W = {}
    for layer in range(3):
        fan_in, fan_out = sizes[layer], sizes[layer + 1]
        W[f"W{layer + 1}"] = (rng.standard_normal((fan_in, fan_out))
                              * np.sqrt(2.0 / fan_in)).astype(np.float32)
        W[f"b{layer + 1}"] = np.zeros(fan_out, dtype=np.float32)
    return W


def forward(W: dict, X: np.ndarray):
    """Class probabilities plus the intermediate values needed for backprop."""
    z1 = X @ W["W1"] + W["b1"]
    a1 = np.maximum(z1, 0)                            # ReLU
    z2 = a1 @ W["W2"] + W["b2"]
    a2 = np.maximum(z2, 0)
    logits = a2 @ W["W3"] + W["b3"]
    logits = logits - logits.max(axis=1, keepdims=True)    # numerically stable softmax
    e = np.exp(logits)
    probs = e / e.sum(axis=1, keepdims=True)
    return probs, (X, z1, a1, z2, a2)


def _gradients(W: dict, cache, probs, y, sample_w) -> dict:
    """Backpropagation of the weighted cross-entropy loss."""
    x0, z1, a1, z2, a2 = cache
    n = y.size
    d_logits = probs.copy()
    d_logits[np.arange(n), y] -= 1.0                  # softmax + cross-entropy
    d_logits *= (sample_w / n)[:, None]
    grads = {"W3": a2.T @ d_logits, "b3": d_logits.sum(0)}
    d2 = (d_logits @ W["W3"].T) * (z2 > 0)            # through ReLU 2
    grads["W2"], grads["b2"] = a1.T @ d2, d2.sum(0)
    d1 = (d2 @ W["W2"].T) * (z1 > 0)                  # through ReLU 1
    grads["W1"], grads["b1"] = x0.T @ d1, d1.sum(0)
    return grads


def train_mlp(X: np.ndarray, y: np.ndarray, n_classes: int, hidden=(64, 32),
              epochs: int = 12, batch: int = 512, lr: float = 2e-3, seed: int = 42,
              val_frac: float = 0.1, verbose: bool = True) -> tuple[dict, list[dict]]:
    """Train and return (best weights, per-epoch history)."""
    rng = np.random.default_rng(seed)
    X = X.astype(np.float32)

    # --- train / validation split ----------------------------------------------
    order = rng.permutation(X.shape[0])
    n_val = int(len(order) * val_frac)
    X_val, y_val = X[order[:n_val]], y[order[:n_val]]
    X_tr, y_tr = X[order[n_val:]], y[order[n_val:]]

    # --- class weights 1/sqrt(frequency), normalised to mean 1 ------------------
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
    class_w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    class_w = (class_w / class_w[counts > 0].mean()).astype(np.float32)

    W = init_weights(X.shape[1], hidden, n_classes, seed)
    adam_m = {k: np.zeros_like(v) for k, v in W.items()}     # 1st moment
    adam_v = {k: np.zeros_like(v) for k, v in W.items()}     # 2nd moment
    step = 0
    history, best_acc, best_W = [], -1.0, None

    for epoch in range(epochs):
        lr_epoch = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))   # cosine schedule
        shuffled = rng.permutation(X_tr.shape[0])
        loss_sum = 0.0
        for s in range(0, len(shuffled), batch):
            rows = shuffled[s:s + batch]
            xb, yb = X_tr[rows], y_tr[rows]
            probs, cache = forward(W, xb)
            sample_w = class_w[yb]
            loss_sum += float(-(sample_w * np.log(probs[np.arange(yb.size), yb] + 1e-9)).sum())

            grads = _gradients(W, cache, probs, yb, sample_w)
            step += 1
            for k in W:                                       # Adam update
                g = grads[k] + (WEIGHT_DECAY * W[k] if k.startswith("W") else 0)
                adam_m[k] = ADAM_BETA1 * adam_m[k] + (1 - ADAM_BETA1) * g
                adam_v[k] = ADAM_BETA2 * adam_v[k] + (1 - ADAM_BETA2) * g * g
                m_hat = adam_m[k] / (1 - ADAM_BETA1 ** step)
                v_hat = adam_v[k] / (1 - ADAM_BETA2 ** step)
                W[k] = (W[k] - lr_epoch * m_hat / (np.sqrt(v_hat) + ADAM_EPS)).astype(np.float32)

        val_probs, _ = forward(W, X_val)
        val_acc = float((val_probs.argmax(1) == y_val).mean()) if n_val else 0.0
        mean_loss = loss_sum / len(shuffled)
        history.append({"epoch": epoch + 1, "loss": mean_loss, "val_acc": val_acc})
        if verbose:
            print(f"  epoch {epoch + 1:2d}/{epochs}  loss={mean_loss:.4f}  val_acc={val_acc:.4f}")
        if val_acc >= best_acc:                               # keep the best epoch
            best_acc, best_W = val_acc, {k: a.copy() for k, a in W.items()}
    return best_W, history


# ----------------------------------------------------------------------------
# inference
# ----------------------------------------------------------------------------
def predict_numpy(W: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inference with NumPy matrix products (BLAS, itself multi-threaded)."""
    probs, _ = forward(W, X.astype(np.float32, copy=False))
    return probs.argmax(1).astype(np.int32), probs.max(1).astype(np.float32)


@njit(parallel=True, cache=True, fastmath=True)
def _mlp_omp(X, W1, b1, W2, b2, W3, b3):
    """Fused 3-layer forward pass, one flow per loop iteration (OpenMP)."""
    n, d = X.shape
    n_h1, n_h2, n_out = W1.shape[1], W2.shape[1], W3.shape[1]
    pred = np.empty(n, dtype=np.int32)
    conf = np.empty(n, dtype=np.float32)
    for i in prange(n):                               # <-- OpenMP parallel for
        h1 = np.empty(n_h1, dtype=np.float32)
        h2 = np.empty(n_h2, dtype=np.float32)
        out = np.empty(n_out, dtype=np.float32)
        for j in range(n_h1):                         # layer 1 + ReLU
            s = b1[j]
            for k in range(d):
                s += X[i, k] * W1[k, j]
            h1[j] = s if s > 0 else 0.0
        for j in range(n_h2):                         # layer 2 + ReLU
            s = b2[j]
            for k in range(n_h1):
                s += h1[k] * W2[k, j]
            h2[j] = s if s > 0 else 0.0
        best = 0
        for j in range(n_out):                        # output layer + arg-max
            s = b3[j]
            for k in range(n_h2):
                s += h2[k] * W3[k, j]
            out[j] = s
            if s > out[best]:
                best = j
        z = 0.0                                       # softmax probability of `best`
        for j in range(n_out):
            z += np.exp(out[j] - out[best])
        pred[i] = best
        conf[i] = 1.0 / z
    return pred, conf


def predict_omp(W: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _mlp_omp(np.ascontiguousarray(X, dtype=np.float32), W["W1"], W["b1"],
                    W["W2"], W["b2"], W["W3"], W["b3"])

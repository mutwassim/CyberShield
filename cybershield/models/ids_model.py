"""IDSModel — everything needed to classify flows, in one object and one file.

It bundles the feature scaler, the MLP weights and the k-NN prototypes, and
dispatches ``predict`` to the chosen backend (CUDA, OpenMP or NumPy).
The model is saved as a single ``.npz`` file (no pickle), which rank 0 loads and
broadcasts to all MPI ranks.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..backend import resolve_backend
from ..config import Config
from ..data.schema import FAMILIES, N_FAMILIES, get_profile
from ..features.extract import FeatureExtractor
from . import knn, mlp


class IDSModel:
    def __init__(self, profile: str, extractor: FeatureExtractor, mlp_weights: dict,
                 knn_X: np.ndarray, knn_y: np.ndarray, knn_k: int,
                 classes: list[str] | None = None, meta: dict | None = None):
        self.profile = profile                   # dataset profile the model was trained on
        self.extractor = extractor               # ratio features + fitted z-score scaler
        self.W = mlp_weights                     # {"W1", "b1", "W2", "b2", "W3", "b3"}
        self.knn_X = knn_X.astype(np.float32)    # k-NN prototypes (standardised features)
        self.knn_y = knn_y.astype(np.int32)      # their family ids
        self.knn_k = int(knn_k)
        self.classes = classes or list(FAMILIES)
        self.n_classes = len(self.classes)
        self.meta = meta or {}                   # training history, class counts, ...
        self._cuda = None                        # created on first CUDA use

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, Xraw: np.ndarray, y: np.ndarray, cfg: Config,
              verbose: bool = True) -> IDSModel:
        """Fit the scaler, train the MLP and pick the k-NN prototypes."""
        profile = get_profile(cfg.profile)
        slot = {name: i for i, name in enumerate(profile.raw_features)}
        extractor = FeatureExtractor([slot[num] for _, num, _ in profile.ratios],
                                     [slot[den] for _, _, den in profile.ratios]).fit(Xraw)
        F = extractor.transform(Xraw)

        t0 = time.perf_counter()
        W, history = mlp.train_mlp(F, y, N_FAMILIES, cfg.hidden, cfg.epochs, cfg.batch_size,
                                   cfg.learning_rate, cfg.seed, verbose=verbose)
        train_seconds = time.perf_counter() - t0

        R, Ry = knn.select_prototypes(F, y, cfg.knn_prototypes, N_FAMILIES, cfg.seed)
        meta = {"history": history, "train_rows": int(F.shape[0]),
                "train_seconds": train_seconds, "feature_names": profile.feature_names,
                "class_counts": np.bincount(y, minlength=N_FAMILIES).tolist()}
        return cls(cfg.profile, extractor, W, R, Ry, cfg.knn_k, meta=meta)

    # ----------------------------------------------------------------- inference
    def transform(self, Xraw: np.ndarray) -> np.ndarray:
        """Raw parsed columns -> standardised feature matrix (OpenMP)."""
        return self.extractor.transform(Xraw)

    def predict(self, F: np.ndarray, classifier: str = "mlp",
                backend: str = "auto") -> tuple[np.ndarray, np.ndarray]:
        """Classify a batch. Returns (family id per flow, confidence per flow)."""
        backend = resolve_backend(backend)
        if F.shape[0] == 0:
            return np.zeros(0, np.int32), np.zeros(0, np.float32)

        if classifier == "mlp":
            if backend == "cuda":
                return self._cuda_classifier().mlp(self.W, F)
            if backend == "omp":
                return mlp.predict_omp(self.W, F)
            return mlp.predict_numpy(self.W, F)

        if classifier == "knn":
            args = (self.knn_X, self.knn_y, F, self.knn_k, self.n_classes)
            if backend == "cuda":
                return self._cuda_classifier().knn(*args)
            if backend == "omp":
                return knn.predict_omp(*args)
            return knn.predict_numpy(*args)

        raise ValueError(f"unknown classifier {classifier!r} (use 'mlp' or 'knn')")

    def _cuda_classifier(self):
        if self._cuda is None:                   # imported lazily: CUDA is optional
            from .cuda_kernels import CudaClassifier
            self._cuda = CudaClassifier()
        return self._cuda

    # ------------------------------------------------------------- persistence
    def to_arrays(self) -> dict:
        """All parameters as plain NumPy arrays (for saving and for MPI bcast)."""
        arrays = {f"mlp_{k}": v for k, v in self.W.items()}
        arrays.update(mean=self.extractor.mean, std=self.extractor.std,
                      ratio_num=self.extractor.ratio_num, ratio_den=self.extractor.ratio_den,
                      knn_X=self.knn_X, knn_y=self.knn_y, knn_k=np.array(self.knn_k),
                      profile=np.array(self.profile), classes=np.array(self.classes),
                      meta=np.array(json.dumps(self.meta)))
        return arrays

    @classmethod
    def from_arrays(cls, d: dict) -> IDSModel:
        W = {k.removeprefix("mlp_"): np.asarray(v) for k, v in d.items() if k.startswith("mlp_")}
        extractor = FeatureExtractor(d["ratio_num"], d["ratio_den"], d["mean"], d["std"])
        return cls(str(d["profile"]), extractor, W, np.asarray(d["knn_X"]),
                   np.asarray(d["knn_y"]), int(d["knn_k"]), [str(c) for c in d["classes"]],
                   json.loads(str(d["meta"])))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.to_arrays())
        return path

    @classmethod
    def load(cls, path: str | Path) -> IDSModel:
        with np.load(path, allow_pickle=False) as z:
            return cls.from_arrays({k: z[k] for k in z.files})

"""Central configuration: every tunable value and every project path.

Experiments are reproducible because nothing is hard-coded elsewhere; the CLI
overrides individual fields (see ``cli.py``).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---- project folders ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"            # CSV datasets (generated or downloaded)
MODEL_DIR = PROJECT_ROOT / "models"         # trained model files (.npz)
RESULTS_DIR = PROJECT_ROOT / "results"      # reports, alert logs, run summaries
FIGURES_DIR = RESULTS_DIR / "figures"       # benchmark charts


@dataclass
class Config:
    # ---- data / stream -------------------------------------------------------
    profile: str = "cic-ids2017"           # dataset feature profile (data/schema.py)
    window_size: int = 10_000              # flows per window (CCP: 10,000)
    sla_seconds: float = 1.0               # CCP: alerts within 1 s per window
    stream_rate: float | None = None       # replay speed in flows/s (None = no limit)
    follow: bool = False                   # tail a growing CSV (live gateway mode)
    max_windows: int | None = None         # stop after this many windows

    # ---- model training ------------------------------------------------------
    hidden: tuple[int, int] = (64, 32)     # MLP hidden layer sizes
    epochs: int = 12
    batch_size: int = 512
    learning_rate: float = 2e-3
    knn_k: int = 5                         # neighbours that vote
    knn_prototypes: int = 8_000            # stratified reference set size
    seed: int = 42

    # ---- inference -----------------------------------------------------------
    classifier: str = "mlp"                # "mlp" | "knn"
    backend: str = "auto"                  # "auto" | "cuda" | "omp" | "numpy"

    # ---- alerting ------------------------------------------------------------
    escalate_after: int = 20               # attack flows from one source -> HIGH
    low_confidence: float = 0.80           # below this confidence -> LOW
    alerts_path: str | None = str(RESULTS_DIR / "alerts.jsonl")   # None = don't write
    print_alerts: int = 3                  # top sources printed per window

    # ---- parallelism ---------------------------------------------------------
    threads: int = field(default_factory=lambda: os.cpu_count() or 1)  # OpenMP threads

    # ---- files ---------------------------------------------------------------
    model_path: str = str(MODEL_DIR / "cybershield_model.npz")

    def to_dict(self) -> dict:
        """Plain dict (picklable) — used to send the config to MPI ranks."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "hidden" in d:
            d["hidden"] = tuple(d["hidden"])
        return cls(**d)


def ensure_dirs() -> None:
    """Create the data / models / results folders if they do not exist."""
    for path in (DATA_DIR, MODEL_DIR, RESULTS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)

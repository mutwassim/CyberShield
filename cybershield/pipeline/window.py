"""Processing of one window of flows on one rank (design stages S4-S6).

Every rank — including rank 0 — runs ``WindowProcessor.process`` on the flows it
received from the MPI scatter:

    S4  parse raw CSV bytes + extract features      OpenMP (features/)
    S5  classify the batch                          CUDA | OpenMP | NumPy (models/)
    S6  count attacks (OpenMP reductions), update per-source state, build alerts
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..data.loader import labels_to_families
from ..data.schema import N_FAMILIES, ColumnMap
from ..features.extract import count_attacks
from ..features.parser import decode_spans, parse_lines, split_lines
from ..models.ids_model import IDSModel
from .alerts import SourceTracker, build_alerts


@dataclass
class WindowResult:
    """What one rank produced for one window."""
    n: int                        # flows processed by this rank
    pred: np.ndarray              # predicted family id per flow
    counts: np.ndarray            # flows per family   (OpenMP array reduction)
    attacks: int                  # non-benign flows    (OpenMP scalar reduction)
    alerts: list[dict]            # one alert record per attack flow
    y_true: np.ndarray | None     # ground-truth labels, if the stream is labelled
    bad_fields: int               # malformed numeric fields that were replaced by 0
    timings: dict = field(default_factory=dict)

    def message(self) -> dict:
        """The part sent back to rank 0 with MPI gather (counts go via reduce)."""
        return {"n": self.n, "attacks": self.attacks, "alerts": self.alerts,
                "pred": self.pred, "y_true": self.y_true,
                "bad_fields": self.bad_fields, "timings": self.timings}


class WindowProcessor:
    """Runs stages S4-S6 and keeps the per-source attack history of this rank."""

    def __init__(self, model: IDSModel, cmap: ColumnMap, cfg: Config):
        self.model = model
        self.cmap = cmap
        self.cfg = cfg
        self.tracker = SourceTracker(cfg.escalate_after)

    def warmup(self) -> None:
        """Compile (or load from cache) every kernel before timing starts.

        Numba compiles separate versions for read-only arrays (bytes read from a
        file) and writable arrays (buffers received through MPI scatter), so a
        tiny fake window is processed in both forms (defect D-5)."""
        fake_line = ",".join(["1"] * len(self.cmap.header)).encode() + b"\n"
        read_only = np.frombuffer(fake_line * 4, dtype=np.uint8)
        for buf in (read_only, read_only.copy()):
            self.process(buf, window=-1, flow_idx=np.arange(4))
        self.tracker.counts.clear()            # forget the fake sources

    def process(self, buf: np.ndarray, window: int, flow_idx: np.ndarray,
                rank: int = 0) -> WindowResult:
        """Process the CSV lines in ``buf``; ``flow_idx`` are their global flow numbers."""
        cm, cfg = self.cmap, self.cfg
        t0 = time.perf_counter()

        # S4a: parse the needed columns, hash the source IP, locate text fields
        starts, ends = split_lines(buf)
        X, src_hash, spans, bad = parse_lines(buf, starts, ends, cm.col_map, cm.n_raw,
                                              cm.src_col, cm.label_col)
        t1 = time.perf_counter()

        # S4b: feature extraction (sanitise, ratios, log, z-score)
        F = self.model.transform(X)
        t2 = time.perf_counter()

        # S5: classification on the configured backend
        pred, conf = self.model.predict(F, cfg.classifier, cfg.backend)
        t3 = time.perf_counter()

        # S6: shared attack counters (OpenMP reductions) and alerts
        attacks, counts = count_attacks(pred.astype(np.int64), N_FAMILIES)
        attack_rows = np.flatnonzero(pred != 0)
        alerts = self._alerts(buf, X, src_hash, spans, pred, conf, attack_rows,
                              flow_idx, window, rank)
        t4 = time.perf_counter()

        # Ground truth exists only when replaying a labelled file; it is used for
        # evaluation, so it is decoded after the timed detection stages.
        y_true = (labels_to_families(decode_spans(buf, spans, 1))
                  if cm.label_col >= 0 else None)

        timings = {"parse": t1 - t0, "features": t2 - t1, "classify": t3 - t2,
                   "alerts": t4 - t3}
        return WindowResult(X.shape[0], pred, counts, int(attacks), alerts, y_true,
                            int(bad.sum()), timings)

    def _alerts(self, buf, X, src_hash, spans, pred, conf, rows, flow_idx,
                window, rank) -> list[dict]:
        """Build one alert per attack flow and update the per-source history."""
        if rows.size == 0:
            return []
        cm, cfg = self.cmap, self.cfg
        running = self.tracker.update(src_hash[rows])
        if cm.src_col >= 0:
            ips = decode_spans(buf, spans, 0, rows)
        else:                                   # dataset without an IP column
            ips = [f"hash:{h:08x}" for h in src_hash[rows].tolist()]
        ports = X[rows, cm.dst_port_slot] if cm.dst_port_slot >= 0 else np.zeros(rows.size)
        return build_alerts(window, rank, flow_idx[rows], ips, ports, pred[rows],
                            conf[rows], running, cfg.escalate_after, cfg.low_confidence)

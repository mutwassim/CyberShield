"""Alerts (FR-11, FR-12): per-source attack history, alert records, JSON-lines output."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..data.schema import FAMILIES


class SourceTracker:
    """Number of attack flows seen so far from each source (keyed by IP hash).

    Flows are partitioned by source IP, so all flows of one source always reach
    the same rank: escalating a repeat attacker needs no communication."""

    def __init__(self, escalate_after: int):
        self.escalate_after = escalate_after
        self.counts: dict[int, int] = {}

    def update(self, src_hashes: np.ndarray) -> np.ndarray:
        """Record one attack flow per hash; return each source's running count."""
        running = np.empty(src_hashes.size, dtype=np.int64)
        for i, h in enumerate(src_hashes.tolist()):
            self.counts[h] = self.counts.get(h, 0) + 1
            running[i] = self.counts[h]
        return running


def build_alerts(window: int, rank: int, flow_idx: np.ndarray, src_ip: list[str],
                 dst_port: np.ndarray, pred: np.ndarray, conf: np.ndarray,
                 running: np.ndarray, escalate_after: int, low_conf: float) -> list[dict]:
    """One alert dict per attack flow.

    Severity: HIGH when the source already sent ``escalate_after`` attack flows,
    otherwise MEDIUM (confident prediction) or LOW (confidence < ``low_conf``)."""
    severity = np.where(running >= escalate_after, "HIGH",
                        np.where(conf >= low_conf, "MEDIUM", "LOW"))
    rows = zip(flow_idx.tolist(), src_ip, dst_port.tolist(), pred.tolist(), conf.tolist(),
               severity.tolist(), strict=True)
    return [{"window": window, "flow": int(f), "src_ip": ip, "dst_port": int(port),
             "family": FAMILIES[int(fam)], "confidence": round(float(c), 3),
             "severity": str(sev), "rank": rank}
            for f, ip, port, fam, c, sev in rows]


class AlertSink:
    """Writes alerts to a JSON-lines file and summarises them for the console."""

    def __init__(self, path: str | Path | None, echo: int = 3):
        self.path = Path(path) if path else None
        self.echo = echo                 # sources shown per window on the console
        self.total = 0
        self._file = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "w", encoding="utf-8")  # noqa: SIM115 - closed in close()

    def write(self, alerts: list[dict]) -> None:
        self.total += len(alerts)
        if self._file and alerts:
            self._file.write("\n".join(json.dumps(a) for a in alerts) + "\n")

    def digest(self, alerts: list[dict]) -> str:
        """Top offending sources of a window, e.g. '172.16.0.3 DoS x412 [HIGH]'."""
        if not alerts:
            return ""
        per_source = Counter((a["src_ip"], a["family"]) for a in alerts)
        high = {a["src_ip"] for a in alerts if a["severity"] == "HIGH"}
        return "; ".join(f"{ip} {fam} x{n}{' [HIGH]' if ip in high else ''}"
                         for (ip, fam), n in per_source.most_common(self.echo))

    def close(self) -> None:
        if self._file:
            self._file.close()

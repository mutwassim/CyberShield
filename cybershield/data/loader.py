"""Loading of CIC-IDS2017 / CICIoT2023 CSV files (FR-1).

Training and live detection use *the same* OpenMP parser, so the features seen
by the model offline are bit-identical to those computed online.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..features.parser import decode_spans, parse_lines, split_lines, to_buffer
from .schema import Profile, build_column_map, get_profile, label_to_family


@dataclass
class FlowData:
    """A parsed dataset."""
    Xraw: np.ndarray            # (n, n_raw) float64 raw feature columns
    y: np.ndarray               # (n,) family ids (-1 when the file has no labels)
    src_hash: np.ndarray        # (n,) uint32 FNV-1a hash of the source IP
    bad_fields: int             # malformed numeric fields (stored as 0)
    files: list[str]            # files that were read

    @property
    def n(self) -> int:
        return self.Xraw.shape[0]


def labels_to_families(labels: list[str]) -> np.ndarray:
    """Map label strings to family ids (with a cache: there are few distinct labels)."""
    cache: dict[str, int] = {}
    out = np.empty(len(labels), dtype=np.int64)
    for i, s in enumerate(labels):
        f = cache.get(s)
        if f is None:
            f = cache[s] = label_to_family(s)
        out[i] = f
    return out


def parse_csv_bytes(data: bytes, profile: Profile, header_line: str | None = None):
    """Parse a CSV byte string. If ``header_line`` is None the first line is the header."""
    if header_line is None:
        cut = data.index(b"\n")
        header_line = data[:cut].decode("utf-8", "replace")
        data = data[cut + 1:]
    cmap = build_column_map(header_line, profile)
    buf = to_buffer(data)
    starts, ends = split_lines(buf)
    X, h, spans, bad = parse_lines(buf, starts, ends, cmap.col_map, cmap.n_raw,
                                   cmap.src_col, cmap.label_col)
    if cmap.label_col >= 0:
        y = labels_to_families(decode_spans(buf, spans, 1))
    else:
        y = np.full(X.shape[0], -1, dtype=np.int64)
    return X, y, h, int(bad.sum()), cmap


def load_flows(path: str | Path, profile: str | Profile = "cic-ids2017",
               max_rows: int | None = None, seed: int = 0) -> FlowData:
    """Load one CSV or every CSV inside a folder (e.g. the 8 CIC-IDS2017 days)."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no CSV files found at {path}")
    Xs, ys, hs, bad = [], [], [], 0
    for f in files:
        X, y, h, b, _ = parse_csv_bytes(f.read_bytes(), prof)
        Xs.append(X)
        ys.append(y)
        hs.append(h)
        bad += b
    X, y, h = np.concatenate(Xs), np.concatenate(ys), np.concatenate(hs)
    if max_rows is not None and X.shape[0] > max_rows:
        idx = np.random.default_rng(seed).choice(X.shape[0], max_rows, replace=False)
        idx.sort()
        X, y, h = X[idx], y[idx], h[idx]
    return FlowData(X, y, h, bad, [str(f) for f in files])

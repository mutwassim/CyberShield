"""Domain decomposition: flows -> ranks by source-IP hash (FR-9)."""
from __future__ import annotations

import numpy as np

from ..features.parser import gather_lines, hash_sources, split_lines


def owners(src_hash: np.ndarray, size: int) -> np.ndarray:
    """owner(flow) = FNV-1a(source IP) mod P — all flows of one host go to one rank."""
    return (src_hash % np.uint32(size)).astype(np.int64)


def bucket(buf: np.ndarray, starts: np.ndarray, ends: np.ndarray, owner: np.ndarray,
           size: int, base_index: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split one window into ``size`` payloads: (line bytes, global flow indices)."""
    out = []
    for r in range(size):
        idx = np.flatnonzero(owner == r)
        out.append((gather_lines(buf, starts, ends, idx), idx + base_index))
    return out


def imbalance(loads) -> float:
    """max load / mean load (1.0 = perfect balance)."""
    loads = np.asarray(loads, dtype=np.float64)
    return float(loads.max() / loads.mean()) if loads.size and loads.mean() > 0 else 1.0


def warmup(src_col: int) -> None:
    """Compile the root-side partitioning kernels before timing starts."""
    buf = np.frombuffer(b"1,10.0.0.1,3\n1,10.0.0.2,4\n", dtype=np.uint8)
    starts, ends = split_lines(buf)
    h = hash_sources(buf, starts, ends, src_col)
    bucket(buf, starts, ends, owners(h, 2), 2)

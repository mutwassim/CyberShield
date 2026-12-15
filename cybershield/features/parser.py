"""OpenMP-parallel parsing of raw CICFlowMeter CSV bytes (FR-3, FR-5).

``parse_lines`` is the Python equivalent of::

    #pragma omp parallel for
    for (i = 0; i < n_lines; i++)  parse_one_flow(buf, start[i], end[i], ...);

Numba compiles the loop to machine code and runs the ``prange`` iterations on
its OpenMP threading layer. Iteration ``i`` writes only row ``i`` of the
outputs, so no locks or atomics are needed.

Each kernel is compiled twice from the same source — ``parallel=True`` (OpenMP)
and ``parallel=False`` (serial) — so speed-ups are measured on identical code.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

# Byte values used by the parser (Numba kernels compare raw uint8 bytes).
COMMA, NEWLINE, CR, SPACE, QUOTE, TAB = (ord(c) for c in ",\n\r \"\t")
MINUS, PLUS, DOT, DIGIT_0, DIGIT_9 = (ord(c) for c in "-+.09")
EXP_LOWER, EXP_UPPER = ord("e"), ord("E")
INF_LOWER, INF_UPPER, NAN_LOWER, NAN_UPPER = (ord(c) for c in "iINn")

# 32-bit FNV-1a constants
FNV_OFFSET, FNV_PRIME, MASK_32 = 2166136261, 16777619, 0xFFFFFFFF


# ----------------------------------------------------------------------------
# scalar helpers (inlined into the kernels)
# ----------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _trim(buf, p, q):
    """Shrink [p, q) to skip surrounding spaces, tabs, quotes and '\\r'."""
    while p < q and (buf[p] == SPACE or buf[p] == QUOTE or buf[p] == TAB):
        p += 1
    while q > p and (buf[q - 1] == SPACE or buf[q - 1] == QUOTE or buf[q - 1] == CR
                     or buf[q - 1] == TAB):
        q -= 1
    return p, q


@njit(cache=True, inline="always")
def _is_digit(b):
    return DIGIT_0 <= b <= DIGIT_9


@njit(cache=True, inline="always")
def parse_float(buf, p, q):
    """Parse ``buf[p:q]`` as a float. Returns (value, ok).

    Accepts sign, decimals, exponent, ``Infinity``/``inf`` and ``NaN`` (both occur
    in CIC-IDS2017). Empty or malformed fields return (0.0, False)."""
    p, q = _trim(buf, p, q)
    if p >= q:
        return 0.0, False

    sign = 1.0
    if buf[p] == MINUS:
        sign = -1.0
        p += 1
    elif buf[p] == PLUS:
        p += 1
    if p >= q:
        return 0.0, False
    if buf[p] == INF_UPPER or buf[p] == INF_LOWER:
        return sign * np.inf, True
    if buf[p] == NAN_UPPER or buf[p] == NAN_LOWER:
        return np.nan, True

    value = 0.0
    digits = 0
    while p < q and _is_digit(buf[p]):               # integer part
        value = value * 10.0 + (buf[p] - DIGIT_0)
        p += 1
        digits += 1
    if p < q and buf[p] == DOT:                      # fractional part
        p += 1
        scale = 0.1
        while p < q and _is_digit(buf[p]):
            value += (buf[p] - DIGIT_0) * scale
            scale *= 0.1
            p += 1
            digits += 1
    if digits == 0:
        return 0.0, False

    if p < q and (buf[p] == EXP_LOWER or buf[p] == EXP_UPPER):   # exponent
        p += 1
        exp_sign = 1
        if p < q and buf[p] == MINUS:
            exp_sign = -1
            p += 1
        elif p < q and buf[p] == PLUS:
            p += 1
        exponent = 0
        while p < q and _is_digit(buf[p]):
            exponent = exponent * 10 + (buf[p] - DIGIT_0)
            p += 1
        value *= 10.0 ** (exp_sign * exponent)

    if p != q:                                       # trailing garbage
        return 0.0, False
    return sign * value, True


@njit(cache=True, inline="always")
def fnv1a(buf, p, q):
    """32-bit FNV-1a hash of the trimmed bytes ``buf[p:q]``.

    Computed in 64-bit arithmetic and masked to 32 bits after every step:
    Numba widens uint32 * uint32 to 64 bits, so without the mask the function
    returned a 64-bit number (defect D-1)."""
    p, q = _trim(buf, p, q)
    h = np.uint64(FNV_OFFSET)
    for k in range(p, q):
        h = ((h ^ np.uint64(buf[k])) * np.uint64(FNV_PRIME)) & np.uint64(MASK_32)
    return np.uint32(h)


# ----------------------------------------------------------------------------
# parallel kernels
# ----------------------------------------------------------------------------
def _parse_lines_impl(buf, starts, ends, col_map, n_out, src_col, label_col):
    """Parse every line. Returns:

    X        (n, n_out) float64   the selected numeric columns
    src_hash (n,)       uint32    FNV-1a of the source IP (or of the whole line)
    spans    (n, 4)     int64     byte offsets: source IP start/end, label start/end
    bad      (n,)       int32     malformed numeric fields per line (stored as 0)
    """
    n = starts.shape[0]
    X = np.zeros((n, n_out), dtype=np.float64)
    src_hash = np.zeros(n, dtype=np.uint32)
    spans = np.zeros((n, 4), dtype=np.int64)
    bad = np.zeros(n, dtype=np.int32)
    n_cols = col_map.shape[0]
    # The loop body is deliberately written out here instead of calling a helper:
    # passing the shared arrays to a function makes Numba update their reference
    # counts atomically on every call, and all threads then fight over one cache
    # line — the loop stopped scaling completely (defect D-3).
    for i in prange(n):                              # <-- OpenMP parallel for
        p = starts[i]
        end = ends[i]
        field = 0
        n_bad = 0                                    # private to this iteration
        while p <= end:
            q = p                                    # find the end of this field
            while q < end and buf[q] != COMMA:
                q += 1
            if field < n_cols:
                slot = col_map[field]                # -1 = column not needed
                if slot >= 0:
                    value, ok = parse_float(buf, p, q)
                    X[i, slot] = value
                    if not ok:
                        n_bad += 1
            if field == src_col:
                src_hash[i] = fnv1a(buf, p, q)
                a, b = _trim(buf, p, q)
                spans[i, 0] = a
                spans[i, 1] = b
            if field == label_col:
                a, b = _trim(buf, p, q)
                spans[i, 2] = a
                spans[i, 3] = b
            field += 1
            p = q + 1                                # skip the comma
        if src_col < 0:                              # dataset without an IP column
            src_hash[i] = fnv1a(buf, starts[i], end)
        bad[i] = n_bad
    return X, src_hash, spans, bad


def _hash_sources_impl(buf, starts, ends, src_col):
    """Only the source-IP hash of every line (rank 0 uses it to partition)."""
    n = starts.shape[0]
    out = np.zeros(n, dtype=np.uint32)
    for i in prange(n):                              # <-- OpenMP parallel for
        if src_col < 0:
            out[i] = fnv1a(buf, starts[i], ends[i])
            continue
        p = starts[i]
        end = ends[i]
        field = 0
        while p <= end:
            q = p
            while q < end and buf[q] != COMMA:
                q += 1
            if field == src_col:
                out[i] = fnv1a(buf, p, q)
                break
            field += 1
            p = q + 1
    return out


def _gather_lines_impl(buf, starts, ends, idx):
    """Copy lines ``idx`` into one new newline-terminated buffer (an MPI payload)."""
    m = idx.shape[0]
    offsets = np.zeros(m + 1, dtype=np.int64)       # prefix sum of line lengths
    for t in range(m):
        offsets[t + 1] = offsets[t] + (ends[idx[t]] - starts[idx[t]] + 1)
    out = np.empty(offsets[m], dtype=np.uint8)
    for t in prange(m):                              # <-- OpenMP parallel copy
        src = starts[idx[t]]
        length = offsets[t + 1] - offsets[t] - 1
        for k in range(length):
            out[offsets[t] + k] = buf[src + k]
        out[offsets[t] + length] = NEWLINE
    return out


parse_lines = njit(parallel=True, cache=True)(_parse_lines_impl)
parse_lines_serial = njit(parallel=False, cache=True)(_parse_lines_impl)
hash_sources = njit(parallel=True, cache=True)(_hash_sources_impl)
gather_lines = njit(parallel=True, cache=True)(_gather_lines_impl)


# ----------------------------------------------------------------------------
# Python-side helpers
# ----------------------------------------------------------------------------
def to_buffer(data: bytes | bytearray | np.ndarray) -> np.ndarray:
    """View bytes as a uint8 array (no copy)."""
    if isinstance(data, np.ndarray):
        return data.astype(np.uint8, copy=False)
    return np.frombuffer(data, dtype=np.uint8)


def split_lines(buf: np.ndarray, skip_headers: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Start/end offsets of every line (vectorised). Drops '\\r', blank lines and,
    optionally, header lines.

    A header line (CIC files repeat it when files are concatenated) starts with a
    letter, possibly after one space; data rows start with a digit."""
    newlines = np.flatnonzero(buf == NEWLINE)
    starts = np.concatenate(([0], newlines + 1)).astype(np.int64)
    ends = np.concatenate((newlines, [buf.shape[0]])).astype(np.int64)
    ends -= (ends > starts) & (buf[np.maximum(ends - 1, 0)] == CR)     # strip '\r'
    keep = ends > starts                                               # drop blank lines
    starts, ends = starts[keep], ends[keep]
    if skip_headers and starts.size:
        last = buf.shape[0] - 1
        first = buf[np.minimum(starts, last)].copy()
        after_space = first == SPACE
        first[after_space] = buf[np.minimum(starts[after_space] + 1, last)]
        is_letter = ((first >= ord("A")) & (first <= ord("Z"))) | \
                    ((first >= ord("a")) & (first <= ord("z")))
        starts, ends = starts[~is_letter], ends[~is_letter]
    return starts, ends


def decode_spans(buf: np.ndarray, spans: np.ndarray, field: int,
                 rows: np.ndarray | None = None) -> list[str]:
    """Text of a field for the given rows: ``field`` 0 = source IP, 1 = label."""
    start, end = spans[:, 2 * field], spans[:, 2 * field + 1]
    rows = np.arange(spans.shape[0]) if rows is None else rows
    data = buf.tobytes()          # slicing bytes is much faster than per-row array slices
    return [data[start[r]:end[r]].decode("utf-8", "replace") for r in rows]

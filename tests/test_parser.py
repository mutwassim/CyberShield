import numba
import numpy as np
import pandas as pd
import pytest
from numba import njit

from cybershield.data.loader import load_flows
from cybershield.data.schema import CIC_IDS2017, build_column_map
from cybershield.features.parser import (
    decode_spans,
    fnv1a,
    gather_lines,
    hash_sources,
    parse_float,
    parse_lines,
    parse_lines_serial,
    split_lines,
    to_buffer,
)


@njit
def _pf(buf):
    return parse_float(buf, 0, buf.shape[0])


@pytest.mark.parametrize("text,value,ok", [
    ("0", 0.0, True), ("42", 42.0, True), ("-3.5", -3.5, True), ("+7", 7.0, True),
    (" 12.25 ", 12.25, True), ("1e3", 1000.0, True), ("2.5E-2", 0.025, True),
    ("123456789.125", 123456789.125, True), (".5", 0.5, True),
    ("", 0.0, False), ("abc", 0.0, False), ("12x", 0.0, False), ('"8"', 8.0, True),
])
def test_parse_float(text, value, ok):
    v, good = _pf(np.frombuffer(text.encode(), dtype=np.uint8))
    assert good == ok
    assert v == pytest.approx(value, rel=1e-12)


def test_parse_float_special_values():
    for s in ("Infinity", "inf", "-Infinity"):
        v, ok = _pf(np.frombuffer(s.encode(), dtype=np.uint8))
        assert ok and np.isinf(v)
    v, ok = _pf(np.frombuffer(b"NaN", dtype=np.uint8))
    assert ok and np.isnan(v)


@njit
def _h(buf):
    return fnv1a(buf, 0, buf.shape[0])


def test_fnv1a_reference_values():
    # published FNV-1a 32-bit test vectors
    assert _h(np.frombuffer(b"a", dtype=np.uint8)) == 0xE40C292C
    assert _h(np.frombuffer(b"foobar", dtype=np.uint8)) == 0xBF9CF968
    assert _h(np.frombuffer(b" a ", dtype=np.uint8)) == 0xE40C292C   # trimmed


def test_split_lines_crlf_blank_and_headers():
    raw = b"Flow ID, Source IP\r\n1,10.0.0.1\r\n\r\n2,10.0.0.2\n Destination Port,x\n3,10.0.0.3"
    buf = to_buffer(raw)
    s, e = split_lines(buf)
    lines = [bytes(buf[a:b]) for a, b in zip(s, e, strict=True)]
    assert lines == [b"1,10.0.0.1", b"2,10.0.0.2", b"3,10.0.0.3"]


def test_parse_matches_pandas(train_csv):
    d = load_flows(train_csv)
    p = pd.read_csv(train_csv, skipinitialspace=True)
    p.columns = [c.strip() for c in p.columns]
    ref = p[list(CIC_IDS2017.raw_features)].to_numpy(float)
    both_nan = np.isnan(ref) & np.isnan(d.Xraw)
    close = np.isclose(ref, d.Xraw, rtol=1e-12, atol=0) | both_nan
    assert close.all()
    assert d.bad_fields == 0


def test_parallel_parse_is_bit_identical_to_serial(train_csv):
    raw = train_csv.read_bytes()
    cut = raw.index(b"\n")
    cm = build_column_map(raw[:cut].decode(), CIC_IDS2017)
    buf = to_buffer(raw[cut + 1:])
    s, e = split_lines(buf)
    args = (buf, s, e, cm.col_map, cm.n_raw, cm.src_col, cm.label_col)
    ref = parse_lines_serial(*args)
    for t in (1, 2, numba.config.NUMBA_NUM_THREADS):
        numba.set_num_threads(t)
        out = parse_lines(*args)
        for a, b in zip(ref, out, strict=True):
            np.testing.assert_array_equal(a, b)
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)


def test_spans_and_hashes(train_csv):
    raw = train_csv.read_bytes()
    cut = raw.index(b"\n")
    cm = build_column_map(raw[:cut].decode(), CIC_IDS2017)
    buf = to_buffer(raw[cut + 1:])
    s, e = split_lines(buf)
    X, h, spans, bad = parse_lines(buf, s, e, cm.col_map, cm.n_raw, cm.src_col, cm.label_col)
    p = pd.read_csv(train_csv, skipinitialspace=True)
    p.columns = [c.strip() for c in p.columns]
    rows = np.arange(50)
    assert decode_spans(buf, spans, 0, rows) == p["Source IP"].iloc[:50].tolist()
    assert decode_spans(buf, spans, 1, rows) == p["Label"].iloc[:50].tolist()
    np.testing.assert_array_equal(hash_sources(buf, s, e, cm.src_col), h)
    # same IP -> same hash
    ips = p["Source IP"].to_numpy()
    first = {}
    for ip, hv in zip(ips, h, strict=True):
        assert first.setdefault(ip, hv) == hv


def test_malformed_fields_are_counted_not_fatal():
    header = "Source IP, Destination Port, Flow Duration, Label"
    cm = build_column_map(header, CIC_IDS2017)
    buf = to_buffer(b"10.0.0.1,80,abc,BENIGN\n10.0.0.2,,5,BENIGN\n")
    s, e = split_lines(buf)
    X, h, spans, bad = parse_lines(buf, s, e, cm.col_map, cm.n_raw, cm.src_col, cm.label_col)
    assert bad.tolist() == [1, 1]
    assert X[0, 1] == 0.0 and X[1, 1] == 5.0


def test_gather_lines_roundtrip():
    buf = to_buffer(b"a,1\nbb,2\nccc,3\n")
    s, e = split_lines(buf, skip_headers=False)
    out = gather_lines(buf, s, e, np.array([2, 0]))
    assert bytes(out) == b"ccc,3\na,1\n"

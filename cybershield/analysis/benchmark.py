"""Performance experiments (FR-16): serial vs OpenMP threads vs MPI ranks vs CUDA.

    E1  parse + feature extraction       naive Python / compiled serial / OpenMP
    E2  attack-counter reduction          serial / OpenMP
    E3  classification (MLP, k-NN)        NumPy-BLAS / OpenMP / CUDA (if a GPU exists)
    E4  full pipeline                     1, 2, 4, 8 ranks (hybrid with OpenMP)
    E5  load balance of source-IP hashing

Writes ``results/benchmarks.md`` and ``results/figures/*.png``.
"""
from __future__ import annotations

import csv
import io
import os
import time
from pathlib import Path

import numba
import numpy as np

from ..backend import cuda_info, summary
from ..config import FIGURES_DIR, RESULTS_DIR, Config
from ..data.schema import N_FAMILIES, ColumnMap, build_column_map, get_profile
from ..features.extract import (
    count_attacks,
    count_attacks_serial,
    extract_features,
    extract_features_serial,
)
from ..features.parser import hash_sources, parse_lines, parse_lines_serial, split_lines, to_buffer
from ..models import knn, mlp
from ..models.ids_model import IDSModel
from ..parallel.comm import launch
from ..parallel.partition import imbalance, owners
from ..pipeline.runner import run_pipeline
from .charts import make_charts

MAX_THREADS = numba.config.NUMBA_NUM_THREADS
THREADS = [t for t in (1, 2, 4, 8, 16) if t <= MAX_THREADS]


# ----------------------------------------------------------------------------
# timing helpers
# ----------------------------------------------------------------------------
def best_time(fn, repeat: int = 7) -> float:
    """Best-of-N wall time after one warm-up (JIT) call."""
    fn()
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def interleaved_times(variants: dict, repeat: int = 7) -> dict:
    """Best-of-N times of several variants, measured round-robin.

    ``variants`` maps a name to (threads, function). Timing all serial runs
    first and all parallel runs afterwards is unfair on a laptop, whose CPU
    boosts while cool and throttles when hot (defect D-4). Round-robin gives
    every variant the same conditions."""
    for threads, fn in variants.values():           # warm-up / JIT
        numba.set_num_threads(threads)
        fn()
    best = dict.fromkeys(variants, float("inf"))
    for _ in range(repeat):
        for name, (threads, fn) in variants.items():
            numba.set_num_threads(threads)
            t = time.perf_counter()
            fn()
            best[name] = min(best[name], time.perf_counter() - t)
    numba.set_num_threads(MAX_THREADS)
    return best


def read_lines(path: Path, n: int) -> tuple[str, bytes]:
    """Header line and the first ``n`` data lines of a CSV file."""
    with open(path, "rb") as f:
        header = f.readline().decode()
        lines = []
        for _ in range(n):
            line = f.readline()
            if not line:
                break
            lines.append(line)
    return header, b"".join(lines)


def naive_python_parse(raw: bytes, cmap: ColumnMap) -> np.ndarray:
    """Baseline: a straightforward single-threaded Python parser (csv + float)."""
    selected = [(col, int(slot)) for col, slot in enumerate(cmap.col_map) if slot >= 0]
    rows = []
    for record in csv.reader(io.StringIO(raw.decode())):
        values = np.zeros(cmap.n_raw)
        for col, slot in selected:
            try:
                x = float(record[col])
            except ValueError:
                x = 0.0
            values[slot] = x if np.isfinite(x) else 0.0
        rows.append(values)
    X = np.array(rows)
    return np.sign(X) * np.log1p(np.abs(X))


# ----------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------
def exp_features(raw: bytes, cmap: ColumnMap, model: IDSModel) -> dict:
    """E1: parse + feature extraction for the given lines."""
    buf = to_buffer(raw)
    starts, ends = split_lines(buf)
    n = starts.size
    ext = model.extractor
    args = (buf, starts, ends, cmap.col_map, cmap.n_raw, cmap.src_col, cmap.label_col)

    def stage(parallel: bool) -> None:
        parse = parse_lines if parallel else parse_lines_serial
        extract = extract_features if parallel else extract_features_serial
        extract(parse(*args)[0], ext.ratio_num, ext.ratio_den, ext.mean, ext.std)

    # The naive baseline is slow, so it is timed on 2,000 lines and scaled up.
    k = min(2000, n)
    sample = b"".join(raw.splitlines(keepends=True)[:k])
    t_naive = best_time(lambda: naive_python_parse(sample, cmap), repeat=2) * n / k

    variants = {"serial": (1, lambda: stage(False))}
    variants.update({t: (t, lambda: stage(True)) for t in THREADS})
    best = interleaved_times(variants)
    return {"flows": n, "naive_python": t_naive, "compiled_serial": best["serial"],
            "openmp": {t: best[t] for t in THREADS}}


def exp_reduction() -> dict:
    """E2: per-family attack counters over 20 million predictions."""
    pred = np.random.default_rng(0).integers(0, N_FAMILIES, 20_000_000)
    variants = {"serial": (1, lambda: count_attacks_serial(pred, N_FAMILIES))}
    variants.update({t: (t, lambda: count_attacks(pred, N_FAMILIES)) for t in THREADS})
    best = interleaved_times(variants, repeat=5)
    correct = (count_attacks(pred, N_FAMILIES)[1] == np.bincount(pred, minlength=N_FAMILIES))
    return {"elements": pred.size, "serial": best["serial"],
            "openmp": {t: best[t] for t in THREADS}, "matches_bincount": bool(correct.all())}


def exp_classify(F: np.ndarray, model: IDSModel) -> dict:
    """E3: MLP and k-NN inference on one window, every backend."""
    W, R, Ry, k = model.W, model.knn_X, model.knn_y, model.knn_k
    variants = {"mlp_numpy": (MAX_THREADS, lambda: mlp.predict_numpy(W, F)),
                "knn_numpy": (MAX_THREADS, lambda: knn.predict_numpy(R, Ry, F, k, N_FAMILIES))}
    for t in THREADS:
        variants[("mlp", t)] = (t, lambda: mlp.predict_omp(W, F))
        variants[("knn", t)] = (t, lambda: knn.predict_omp(R, Ry, F, k, N_FAMILIES))
    best = interleaved_times(variants, repeat=4)
    out = {"flows": F.shape[0],
           "mlp_numpy_blas": best["mlp_numpy"], "knn_numpy_blas": best["knn_numpy"],
           "mlp_openmp": {t: best[("mlp", t)] for t in THREADS},
           "knn_openmp": {t: best[("knn", t)] for t in THREADS}}
    cuda = cuda_info()
    if cuda["available"] and not cuda["simulator"]:
        out["mlp_cuda"] = best_time(lambda: model.predict(F, "mlp", "cuda"))
        out["knn_cuda"] = best_time(lambda: model.predict(F, "knn", "cuda"))
    else:
        out["cuda_note"] = ("No NVIDIA GPU on this machine: the CUDA kernels were validated "
                            "with the Numba CUDA simulator (tests/test_cuda_kernels.py), "
                            "not timed.")
    return out


def exp_pipeline(stream: Path, windows: int) -> list[dict]:
    """E4: the whole pipeline with 1, 2, 4 (and 8) ranks sharing the cores."""
    cpus = os.cpu_count() or 1
    configs = [(1, cpus), (2, cpus // 2), (4, cpus // 4)] + ([(8, 1)] if cpus >= 8 else [])
    rows = []
    for ranks, threads in configs:
        cfg = Config(max_windows=windows, threads=max(1, threads), alerts_path=None)
        res = launch(run_pipeline, ranks, cfg.to_dict(), str(stream), True)
        rows.append({"ranks": ranks, "threads_per_rank": res["threads_per_rank"],
                     "comm": res["comm"], "throughput": res["throughput_flows_per_s"],
                     "latency_mean": res["latency_mean"], "latency_p95": res["latency_p95"],
                     "sla_met": res["sla_met_fraction"], "imbalance": res["mean_imbalance"],
                     "stages": res["stage_means"]})
        print(f"    {ranks} rank(s) x {res['threads_per_rank']} thread(s): "
              f"{res['throughput_flows_per_s']:,.0f} flows/s, "
              f"p95 latency {res['latency_p95'] * 1e3:.1f} ms")
    return rows


def exp_imbalance(raw: bytes, cmap: ColumnMap, window: int = 10_000) -> dict:
    """E5: max/mean flows per rank when windows are split by source-IP hash."""
    buf = to_buffer(raw)
    starts, ends = split_lines(buf)
    src_hash = hash_sources(buf, starts, ends, cmap.src_col)
    out = {}
    for ranks in (2, 4, 8, 16):
        per_window = [imbalance(np.bincount(owners(src_hash[s:s + window], ranks),
                                            minlength=ranks))
                      for s in range(0, src_hash.size, window)]
        out[ranks] = float(np.mean(per_window))
    return out


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
def _ms(seconds: float, digits: int = 1) -> str:
    return f"{seconds * 1e3:.{digits}f}"


def report_markdown(res: dict) -> str:
    env, fe, f100 = res["env"], res["features"], res["features_100k"]
    red, cl = res["reduction"], res["classify"]
    has_gpu = env["cuda"]["available"] and not env["cuda"]["simulator"]
    md = ["# Benchmark results", "",
          f"Machine: {env['platform']}, {env['cpu_count']} logical CPUs, "
          f"Numba threading layer **{env['openmp'].get('threading_layer')}**, "
          f"CUDA: {'yes' if has_gpu else 'no GPU'}, "
          f"MPI runtime: {'yes' if env['mpi']['available'] else 'no (LocalComm used)'}", "",
          "All times are best-of-N, measured round-robin (see `analysis/benchmark.py`).", ""]

    md += ["## E1 — Parse + feature extraction (OpenMP), one 10,000-flow window", "",
           "| Version | Time (ms) | Speed-up vs naive Python | Speed-up vs compiled serial |",
           "|---|---|---|---|",
           f"| Naive Python (csv + float) | {_ms(fe['naive_python'])} | 1.0x | — |",
           f"| Compiled serial | {_ms(fe['compiled_serial'], 2)} | "
           f"{fe['naive_python'] / fe['compiled_serial']:.0f}x | 1.0x |"]
    md += [f"| OpenMP {t} thread(s) | {_ms(v, 2)} | {fe['naive_python'] / v:.0f}x | "
           f"{fe['compiled_serial'] / v:.2f}x |" for t, v in fe["openmp"].items()]

    md += ["", "Same stage on a 100,000-flow batch (scaling study):", "",
           "| Version | Time (ms) | Speed-up vs compiled serial |", "|---|---|---|",
           f"| Compiled serial | {_ms(f100['compiled_serial'])} | 1.0x |"]
    md += [f"| OpenMP {t} thread(s) | {_ms(v)} | {f100['compiled_serial'] / v:.2f}x |"
           for t, v in f100["openmp"].items()]

    md += ["", "## E2 — Attack-counter reduction (20 M predictions)", "",
           "| Version | Time (ms) | Speed-up |", "|---|---|---|",
           f"| Serial | {_ms(red['serial'], 2)} | 1.0x |"]
    md += [f"| OpenMP {t} thread(s) | {_ms(v, 2)} | {red['serial'] / v:.2f}x |"
           for t, v in red["openmp"].items()]
    md += ["", f"Result identical to `np.bincount`: **{red['matches_bincount']}**"]

    md += ["", f"## E3 — Classification of {cl['flows']:,} flows", "",
           "| Backend | MLP (ms) | k-NN (ms) |", "|---|---|---|",
           f"| NumPy / BLAS | {_ms(cl['mlp_numpy_blas'], 2)} | {_ms(cl['knn_numpy_blas'])} |"]
    md += [f"| OpenMP {t} thread(s) | {_ms(cl['mlp_openmp'][t], 2)} | "
           f"{_ms(cl['knn_openmp'][t])} |" for t in cl["mlp_openmp"]]
    if "mlp_cuda" in cl:
        md.append(f"| CUDA | {_ms(cl['mlp_cuda'], 2)} | {_ms(cl['knn_cuda'])} |")
    else:
        md += ["| CUDA | n/a | n/a |", "", f"> {cl['cuda_note']}"]

    md += ["", "## E4 — Full pipeline (MPI ranks x OpenMP threads per rank)", "",
           "| Ranks | Threads/rank | Comm | Throughput (flows/s) | Mean latency (ms) | "
           "p95 latency (ms) | SLA met | Imbalance |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['ranks']} | {r['threads_per_rank']} | {r['comm']} | {r['throughput']:,.0f} | "
           f"{_ms(r['latency_mean'])} | {_ms(r['latency_p95'])} | {r['sla_met'] * 100:.0f}% | "
           f"{r['imbalance']:.2f} |" for r in res["mpi"]]
    stage_keys = ("partition", "t_parse", "t_features", "t_classify", "t_alerts", "comm", "output")
    md += ["", "Mean time per stage (ms per window, slowest rank):", "",
           "| Ranks | partition | parse | features | classify | alerts | gather+reduce | write |",
           "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['ranks']} | " + " | ".join(_ms(r["stages"].get(k, 0.0)) for k in stage_keys)
           + " |" for r in res["mpi"]]

    md += ["", "## E5 — Load balance of source-IP partitioning", "",
           "| Ranks P | Mean imbalance (max/mean flows per rank) |", "|---|---|"]
    md += [f"| {p} | {v:.3f} |" for p, v in res["imbalance"].items()]

    md += ["", "## Figures", ""] + [f"![{f}](figures/{f})" for f in res["figures"]]
    return "\n".join(md) + "\n"


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------
def run_all(stream: Path, quick: bool = False) -> dict:
    cfg = Config()
    model = IDSModel.load(cfg.model_path)
    header, window = read_lines(stream, cfg.window_size)
    cmap = build_column_map(header, get_profile(cfg.profile))
    buf = to_buffer(window)
    starts, ends = split_lines(buf)
    X = parse_lines(buf, starts, ends, cmap.col_map, cmap.n_raw, cmap.src_col,
                    cmap.label_col)[0]
    F = model.transform(X)

    res = {"env": summary()}
    print("E1 parse + features ...")
    res["features"] = exp_features(window, cmap, model)
    res["features_100k"] = exp_features(read_lines(stream, 100_000)[1], cmap, model)
    print("E2 reduction ...")
    res["reduction"] = exp_reduction()
    print("E3 classification ...")
    res["classify"] = exp_classify(F, model)
    print("E4 full pipeline ...")
    res["mpi"] = exp_pipeline(stream, 5 if quick else 15)
    print("E5 load balance ...")
    res["imbalance"] = exp_imbalance(read_lines(stream, 10**9)[1], cmap)

    res["figures"] = make_charts(res, THREADS, FIGURES_DIR)
    out = RESULTS_DIR / "benchmarks.md"
    out.write_text(report_markdown(res), encoding="utf-8")
    print(f"-> {out}")
    return res

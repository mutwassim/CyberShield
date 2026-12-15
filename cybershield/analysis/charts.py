"""Benchmark charts (PNG) for the report. Called by ``analysis.benchmark``."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Fixed categorical palette (colour-blind validated), always used in this order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Shared look: left-aligned title, light horizontal grid, no top/right spines."""
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_MUTED, fontsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8)


def _label_bars(ax, bars, values, fmt: str) -> None:
    for bar, v in zip(bars, values, strict=True):
        ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 4),
                    textcoords="offset points", ha="center", color=INK, fontsize=8)


def make_charts(res: dict, threads: list[int], out_dir: Path) -> list[str]:
    """Draw the four report figures; return their file names."""
    import matplotlib
    matplotlib.use("Agg")                         # no display needed
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(out_dir / name)
        plt.close(fig)
        files.append(name)

    # 1) OpenMP speed-up vs threads, against the ideal (linear) line
    series = [("Parse + features (100k flows)", res["features_100k"]["openmp"]),
              ("MLP inference", res["classify"]["mlp_openmp"]),
              ("k-NN inference", res["classify"]["knn_openmp"])]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.plot(threads, threads, color="#bdbdbd", linewidth=1.5, linestyle="--")
    ax.text(threads[-1], threads[-1], " ideal", color=INK_MUTED, fontsize=8, va="center")
    label_y = 0.0
    for color, (name, times) in zip(SERIES, series, strict=False):
        speedup = [times[1] / times[t] for t in threads]
        label_y = max(speedup[-1], label_y + 0.35)       # keep end labels from overlapping
        ax.plot(threads, speedup, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        ax.annotate(f"{speedup[-1]:.1f}x", (threads[-1], label_y), xytext=(6, 0),
                    textcoords="offset points", color=INK, fontsize=8, va="center")
    ax.set_xticks(threads)
    _style(ax, "OpenMP speed-up vs threads", "OpenMP threads", "Speed-up over 1 thread")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "openmp_speedup.png")

    # 2) parse + features: naive Python vs compiled serial vs OpenMP (log scale)
    fe = res["features"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    labels = ["Naive Python\n(csv + float)", "Compiled\nserial", f"OpenMP\n{threads[-1]} threads"]
    values = [fe["naive_python"] * 1e3, fe["compiled_serial"] * 1e3,
              fe["openmp"][threads[-1]] * 1e3]
    bars = ax.bar(labels, values, color=SERIES[0], width=0.55, edgecolor="white", linewidth=2)
    ax.set_yscale("log")
    _label_bars(ax, bars, values, "{:,.1f} ms")
    _style(ax, "Parse + feature extraction time per 10,000 flows", "", "ms (log scale)")
    save(fig, "feature_baselines.png")

    # 3) per-window latency split by pipeline stage, per MPI configuration
    rows = res["mpi"]
    stages = [("t_parse", "Parse"), ("t_features", "Features"), ("t_classify", "Classify"),
              ("t_alerts", "Counters + alerts"), ("comm", "Gather + reduce"),
              ("output", "Write alerts (root)")]
    xlabels = [f"{r['ranks']} rank{'s' if r['ranks'] > 1 else ''}\nx {r['threads_per_rank']} thr"
               for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    bottom = np.zeros(len(rows))
    for color, (key, name) in zip(SERIES, stages, strict=True):
        v = np.array([r["stages"].get(key, 0.0) * 1e3 for r in rows])
        ax.bar(xlabels, v, bottom=bottom, color=color, width=0.55, edgecolor="white",
               linewidth=2, label=name)
        bottom += v
    for x, r, top in zip(xlabels, rows, bottom, strict=True):
        ax.annotate(f"p95 {r['latency_p95'] * 1e3:.0f} ms", (x, top), xytext=(0, 4),
                    textcoords="offset points", ha="center", color=INK, fontsize=8)
    _style(ax, "Per-window latency by stage (MPI ranks x OpenMP threads)", "", "ms per window")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    save(fig, "mpi_latency.png")

    # 4) end-to-end throughput per MPI configuration
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    throughput = [r["throughput"] for r in rows]
    bars = ax.bar(xlabels, throughput, color=SERIES[0], width=0.55, edgecolor="white",
                  linewidth=2)
    _label_bars(ax, bars, throughput, "{:,.0f}")
    ax.axhline(10_000, color=INK_MUTED, linewidth=1, linestyle="--")
    ax.text(len(rows) - 0.5, 10_000, "required 10,000 flows/s", color=INK_MUTED, fontsize=8,
            ha="right", va="bottom")
    _style(ax, "End-to-end throughput", "", "flows per second")
    save(fig, "mpi_throughput.png")
    return files

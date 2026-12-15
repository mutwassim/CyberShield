"""High-level operations of CyberShield, used by the command line (``cli.py``).

Each function is one user-facing task and can also be called from Python:

    generate_datasets()  -> synthetic CIC-IDS2017-style CSV files
    train_model()        -> models/cybershield_model.npz + results/training_report.md
    evaluate_model()     -> detection metrics on a labelled CSV
    run_detection()      -> stream detection on 1 rank or many (MPI)
    run_demo()           -> all of the above, end to end
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .analysis.metrics import compute_metrics, metrics_markdown
from .config import DATA_DIR, RESULTS_DIR, Config, ensure_dirs
from .data import synthetic
from .data.loader import load_flows
from .data.schema import N_FAMILIES
from .models.ids_model import IDSModel
from .parallel.comm import launch
from .pipeline.runner import run_pipeline


def generate_datasets(out_dir: Path = DATA_DIR, train_rows: int = 300_000,
                      test_rows: int = 60_000, stream_rows: int = 200_000,
                      seed: int = 42, attack_scale: float = 1.0) -> list[Path]:
    """Write train.csv, test.csv and stream.csv (different seeds, same schema)."""
    paths = []
    for offset, (name, rows) in enumerate((("train", train_rows), ("test", test_rows),
                                           ("stream", stream_rows))):
        t0 = time.perf_counter()
        df = synthetic.generate(rows, seed=seed + offset, attack_scale=attack_scale)
        path = synthetic.write_csv(df, Path(out_dir) / f"{name}.csv")
        print(f"  {path}  rows={rows:,}  ({time.perf_counter() - t0:.1f} s)")
        paths.append(path)
    return paths


def train_model(cfg: Config, data: Path, test: Path | None = None,
                max_rows: int | None = None) -> IDSModel:
    """Train on ``data`` (file or folder); evaluate both classifiers on ``test``."""
    ensure_dirs()
    t0 = time.perf_counter()
    flows = load_flows(data, cfg.profile, max_rows, cfg.seed)
    print(f"loaded {flows.n:,} flows from {len(flows.files)} file(s) in "
          f"{time.perf_counter() - t0:.2f} s (malformed fields: {flows.bad_fields})")
    print("flows per family:", np.bincount(flows.y, minlength=N_FAMILIES).tolist())

    model = IDSModel.train(flows.Xraw, flows.y, cfg)
    model.save(cfg.model_path)
    print(f"model saved -> {cfg.model_path}")

    if test is not None:
        sections = []
        held_out = load_flows(test, cfg.profile)
        F = model.transform(held_out.Xraw)
        for classifier in ("mlp", "knn"):
            t0 = time.perf_counter()
            pred, _ = model.predict(F, classifier, cfg.backend)
            seconds = time.perf_counter() - t0
            m = compute_metrics(held_out.y, pred)
            print(f"  {classifier}: F1={m['binary']['f1']:.4f}  FPR={m['binary']['fpr']:.4f}"
                  f"  multi-class accuracy={m['multiclass']['accuracy']:.4f}")
            sections.append(metrics_markdown(
                m, f"{classifier.upper()} on the held-out test set "
                   f"({seconds:.3f} s for {held_out.n:,} flows)"))
        report = RESULTS_DIR / "training_report.md"
        report.write_text("# Training and evaluation report\n\n" + "\n".join(sections),
                          encoding="utf-8")
        print(f"report -> {report}")
    return model


def evaluate_model(cfg: Config, data: Path) -> dict:
    """Print detection metrics of the saved model on a labelled CSV."""
    model = IDSModel.load(cfg.model_path)
    flows = load_flows(data, cfg.profile)
    F = model.transform(flows.Xraw)
    t0 = time.perf_counter()
    pred, _ = model.predict(F, cfg.classifier, cfg.backend)
    m = compute_metrics(flows.y, pred)
    print(metrics_markdown(m, f"{cfg.classifier} / {cfg.backend} "
                              f"({time.perf_counter() - t0:.3f} s)"))
    return m


def run_detection(cfg: Config, stream: Path, nprocs: int = 1, tag: str = "detect") -> dict:
    """Run the pipeline on ``nprocs`` ranks (or under mpiexec); save a JSON summary."""
    ensure_dirs()
    res = launch(run_pipeline, nprocs, cfg.to_dict(), str(stream))
    if not res:                          # non-root rank under mpiexec
        return {}
    print(f"\n== {tag}: {res['flows']:,} flows in {res['windows']} windows on "
          f"{res['ranks']} rank(s) [{res['comm']}] x {res['threads_per_rank']} OpenMP "
          f"threads, {res['classifier']}/{res['backend']}")
    print(f"   throughput {res['throughput_flows_per_s']:,.0f} flows/s | latency per window: "
          f"mean {res['latency_mean'] * 1e3:.1f} ms, p95 {res['latency_p95'] * 1e3:.1f} ms, "
          f"max {res['latency_max'] * 1e3:.1f} ms | SLA (<= {res['sla_seconds']} s) met in "
          f"{res['sla_met_fraction'] * 100:.1f}% of windows")
    print(f"   attacks: {res['attacks_by_family']}")
    print(f"   alerts written: {res['alerts_written']:,} -> {res['alerts_path']}")
    if "metrics" in res:
        b = res["metrics"]["binary"]
        print(f"   detection quality: F1 {b['f1']:.4f}, recall {b['recall']:.4f}, "
              f"FPR {b['fpr']:.4f}, multi-class accuracy "
              f"{res['metrics']['multiclass']['accuracy']:.4f}")
    summary_path = RESULTS_DIR / f"{tag}_summary.json"
    summary_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res


def run_demo(rows: int = 300_000, nprocs: int = 4) -> None:
    """Generate data, train, then detect on 1 rank (MLP and k-NN) and on ``nprocs`` ranks."""
    data = DATA_DIR
    print("== 1/5 generate synthetic CIC-IDS2017-style data")
    generate_datasets(data, rows, rows // 5, rows * 2 // 3)
    print("== 2/5 train the MLP and the k-NN")
    train_model(Config(), data / "train.csv", data / "test.csv")
    print("== 3/5 single-node detection (MLP, OpenMP)")
    run_detection(Config(), data / "stream.csv")
    print("== 4/5 single-node detection (k-NN, 5 windows)")
    run_detection(Config(classifier="knn", max_windows=5), data / "stream.csv")
    print(f"== 5/5 distributed detection on {nprocs} ranks")
    run_detection(Config(), data / "stream.csv", nprocs, tag="distributed")

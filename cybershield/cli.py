"""Command-line interface (FR-17).  Run ``python -m cybershield <command> --help``.

    info          show which OpenMP / MPI / CUDA back-ends are available
    generate      create synthetic CIC-IDS2017-style datasets
    train         train the MLP and the k-NN, write the training report
    evaluate      metrics of the saved model on a labelled CSV
    detect        detection on one node             (--follow for live traffic)
    distributed   detection on --np ranks   (or under mpiexec -n 4 ... distributed)
    benchmark     speed-up experiments and charts
    demo          generate -> train -> detect -> distributed

This module only parses arguments; the work is done in ``commands.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

from . import commands
from .config import DATA_DIR, Config

# CLI options that map one-to-one onto Config fields
CONFIG_FIELDS = {f.name for f in fields(Config)}


def config_from_args(args: argparse.Namespace) -> Config:
    """Default Config, overridden by every option the user actually gave."""
    cfg = Config()
    for name, value in vars(args).items():
        if name in CONFIG_FIELDS and value is not None:
            setattr(cfg, name, value)
    return cfg


# ------------------------------------------------------------------ parser
def _model_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model-path", dest="model_path", help="model file (.npz)")
    p.add_argument("--profile", choices=["cic-ids2017", "ciciot2023"], help="dataset schema")
    p.add_argument("--classifier", choices=["mlp", "knn"])
    p.add_argument("--backend", choices=["auto", "cuda", "omp", "numpy"])
    p.add_argument("--threads", type=int, help="OpenMP threads (per rank)")


def _stream_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--stream", type=Path, default=DATA_DIR / "stream.csv",
                   help="CSV of flows to analyse")
    p.add_argument("--window", dest="window_size", type=int, help="flows per window")
    p.add_argument("--max-windows", dest="max_windows", type=int)
    p.add_argument("--rate", dest="stream_rate", type=float,
                   help="replay speed in flows/s (default: as fast as possible)")
    p.add_argument("--follow", action="store_true", default=None,
                   help="keep reading a growing CSV (live CICFlowMeter output)")
    p.add_argument("--alerts", dest="alerts_path", help="alert output file (.jsonl)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cybershield", description="Parallel network intrusion detection "
                                        "(OpenMP + MPI + CUDA)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="show available OpenMP / MPI / CUDA back-ends")

    p = sub.add_parser("generate", help="create synthetic CIC-IDS2017-style datasets")
    p.add_argument("--out-dir", type=Path, default=DATA_DIR)
    p.add_argument("--train-rows", type=int, default=300_000)
    p.add_argument("--test-rows", type=int, default=60_000)
    p.add_argument("--stream-rows", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attack-scale", type=float, default=1.0,
                   help="multiply the share of every attack family")

    p = sub.add_parser("train", help="train the MLP and the k-NN")
    p.add_argument("--data", type=Path, default=DATA_DIR / "train.csv",
                   help="CSV file or folder of CSVs (e.g. the CIC-IDS2017 files)")
    p.add_argument("--test", type=Path, default=DATA_DIR / "test.csv")
    p.add_argument("--max-rows", type=int, help="random sample of the training data")
    p.add_argument("--epochs", type=int)
    p.add_argument("--knn-k", dest="knn_k", type=int)
    p.add_argument("--knn-prototypes", dest="knn_prototypes", type=int)
    _model_options(p)

    p = sub.add_parser("evaluate", help="metrics of the saved model on a labelled CSV")
    p.add_argument("--data", type=Path, default=DATA_DIR / "test.csv")
    _model_options(p)

    p = sub.add_parser("detect", help="detection on one node")
    _model_options(p)
    _stream_options(p)

    p = sub.add_parser("distributed", help="detection on several MPI ranks")
    p.add_argument("--np", type=int, default=4, help="ranks to start when not under mpiexec")
    _model_options(p)
    _stream_options(p)

    p = sub.add_parser("benchmark", help="speed-up experiments and charts")
    p.add_argument("--stream", type=Path, default=DATA_DIR / "stream.csv")
    p.add_argument("--quick", action="store_true", help="fewer windows in experiment E4")

    p = sub.add_parser("demo", help="generate -> train -> detect -> distributed")
    p.add_argument("--rows", type=int, default=300_000, help="training rows")
    p.add_argument("--np", type=int, default=4)
    return parser


# ------------------------------------------------------------------ dispatch
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)

    if args.command == "info":
        from .backend import summary
        print(json.dumps(summary(), indent=2))
    elif args.command == "generate":
        commands.generate_datasets(args.out_dir, args.train_rows, args.test_rows,
                                   args.stream_rows, args.seed, args.attack_scale)
    elif args.command == "train":
        commands.train_model(cfg, args.data, args.test, args.max_rows)
    elif args.command == "evaluate":
        commands.evaluate_model(cfg, args.data)
    elif args.command == "detect":
        commands.run_detection(cfg, args.stream, nprocs=1, tag="detect")
    elif args.command == "distributed":
        commands.run_detection(cfg, args.stream, nprocs=args.np, tag="distributed")
    elif args.command == "benchmark":
        from .analysis.benchmark import run_all
        run_all(args.stream, quick=args.quick)
    elif args.command == "demo":
        commands.run_demo(args.rows, args.np)
    return 0


if __name__ == "__main__":
    sys.exit(main())

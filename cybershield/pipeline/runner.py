"""The detection pipeline: one SPMD program for a single node or many MPI ranks.

Every rank executes ``run_pipeline``. ``parallel.comm.launch`` decides whether
the ranks are real MPI processes (mpiexec), LocalComm processes, or one serial
process::

    rank 0 : load model  ────────── bcast ──────────► all ranks
    rank 0 : read header ────────── bcast ──────────► all ranks
    for every window of 10,000 flows:
      rank 0 : read window, hash source IPs (OpenMP), bucket by hash mod P
      all    : scatter      each rank receives the flows of *its* source IPs
      all    : parse + features (OpenMP) -> classify (CUDA/OpenMP) -> counters
      all    : gather (alerts, labels, timings) and reduce (per-family counts)
      rank 0 : write alerts, print the window line, check the 1-second SLA
    end    : allreduce (global totals)

Hybrid MPI + OpenMP: each rank uses ``cores / ranks_per_node`` OpenMP threads so
that the machine is not oversubscribed.
"""
from __future__ import annotations

import os
import time

import numba
import numpy as np

from ..analysis.metrics import compute_metrics
from ..backend import resolve_backend
from ..backend import summary as backend_summary
from ..config import Config
from ..data.schema import FAMILIES, N_FAMILIES, build_column_map, get_profile
from ..features.parser import hash_sources, split_lines, to_buffer
from ..models.ids_model import IDSModel
from ..parallel.partition import bucket, imbalance, owners
from ..parallel.partition import warmup as warmup_partition
from .alerts import AlertSink
from .stream import FlowStream
from .window import WindowProcessor

ROOT = 0


# ----------------------------------------------------------------------------
# entry point (runs on every rank)
# ----------------------------------------------------------------------------
def run_pipeline(comm, cfg_dict: dict, stream_path: str, quiet: bool = False) -> dict | None:
    """Process the whole stream. Returns the run summary on rank 0, None elsewhere."""
    cfg = Config.from_dict(cfg_dict)
    is_root = comm.rank == ROOT
    _set_threads_per_rank(comm, cfg.threads)

    # -- set-up: the model and the CSV header are broadcast from rank 0 ---------
    model_arrays = IDSModel.load(cfg.model_path).to_arrays() if is_root else None
    model = IDSModel.from_arrays(comm.bcast(model_arrays, root=ROOT))
    stream = (FlowStream(stream_path, cfg.window_size, cfg.stream_rate, cfg.follow,
                         cfg.max_windows) if is_root else None)
    header = comm.bcast(stream.header if is_root else None, root=ROOT)
    cmap = build_column_map(header, get_profile(cfg.profile))

    processor = WindowProcessor(model, cmap, cfg)
    processor.warmup()
    if is_root and comm.size > 1:
        warmup_partition(cmap.src_col)
    comm.barrier()                                   # start timing together

    report = RunReport(cfg, quiet) if is_root else None
    windows = iter(stream) if is_root else None
    next_flow = 0                                    # global index of the next flow
    local_flows = 0

    # -- main loop: one iteration per window ------------------------------------
    while True:
        payloads = t_release = t_partition = None
        if is_root:
            payloads, t_release, t_partition, next_flow = _read_and_partition(
                windows, cmap.src_col, comm.size, next_flow)

        mine = comm.scatter(payloads, root=ROOT)     # MPI scatter by source IP
        if mine is None:                             # rank 0 signalled end of stream
            break
        window_id, lines, flow_idx = mine

        result = processor.process(lines, window_id, flow_idx, comm.rank)
        local_flows += result.n

        t_comm = time.perf_counter()
        messages = comm.gather(result.message(), root=ROOT)          # MPI gather
        counts = comm.reduce(result.counts, op="sum", root=ROOT)     # MPI reduce
        if is_root:
            report.add_window(window_id, messages, counts, t_release, t_partition, t_comm)

    # -- global totals: distinct attacking sources are disjoint across ranks ----
    # (source-IP partitioning), so a plain sum is exact.
    totals = comm.allreduce(np.array([len(processor.tracker.counts), local_flows],
                                     dtype=np.int64), op="sum")
    return report.finish(comm, totals) if is_root else None


# ----------------------------------------------------------------------------
# helpers used by rank 0
# ----------------------------------------------------------------------------
def _set_threads_per_rank(comm, max_threads: int) -> None:
    """Give each rank an equal share of the node's cores (hybrid MPI + OpenMP)."""
    ranks_per_node = 1
    for var in ("OMPI_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS", "MV2_COMM_WORLD_LOCAL_SIZE"):
        if var in os.environ:                        # set by the MPI launcher
            ranks_per_node = max(1, int(os.environ[var]))
            break
    else:
        if comm.kind in ("local", "mpi"):            # assume all ranks share this node
            ranks_per_node = comm.size
    threads = max(1, min(max_threads, (os.cpu_count() or 1) // ranks_per_node))
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))


def _read_and_partition(windows, src_col: int, size: int, first_flow: int):
    """Read the next window and split it into one payload per rank.

    Returns (payloads, release_time, partition_seconds, next_first_flow).
    At the end of the stream every payload is ``None``, which stops all ranks."""
    item = next(windows, None)
    if item is None:
        return [None] * size, None, 0.0, first_flow
    window_id, raw, _n_lines, t_release = item

    t0 = time.perf_counter()
    buf = to_buffer(raw)
    starts, ends = split_lines(buf)
    if size == 1:
        parts = [(buf, np.arange(starts.size) + first_flow)]
    else:
        src_hash = hash_sources(buf, starts, ends, src_col)          # OpenMP
        parts = bucket(buf, starts, ends, owners(src_hash, size), size, first_flow)
    payloads = [(window_id, lines, flow_idx) for lines, flow_idx in parts]
    return payloads, t_release, time.perf_counter() - t0, first_flow + starts.size


class RunReport:
    """Collects per-window results on rank 0, prints progress, builds the summary."""

    def __init__(self, cfg: Config, quiet: bool):
        self.cfg = cfg
        self.quiet = quiet
        self.sink = AlertSink(cfg.alerts_path, cfg.print_alerts)
        self.log: list[dict] = []
        self.y_true: list[np.ndarray] = []
        self.y_pred: list[np.ndarray] = []
        self.counts = np.zeros(N_FAMILIES, dtype=np.int64)
        self.t_start = time.perf_counter()

    def add_window(self, window_id, messages, counts, t_release, t_partition, t_comm):
        t_gathered = time.perf_counter()
        alerts = sorted((a for m in messages for a in m["alerts"]), key=lambda a: a["flow"])
        self.sink.write(alerts)
        t_done = time.perf_counter()

        self.counts += counts
        if messages[0]["y_true"] is not None:
            self.y_true += [m["y_true"] for m in messages]
            self.y_pred += [m["pred"] for m in messages]
        loads = [m["n"] for m in messages]
        latency = t_done - t_release
        # stage time of a window = time of the slowest rank
        stages = {f"t_{k}": max(m["timings"][k] for m in messages)
                  for k in messages[0]["timings"]}
        record = {"window": window_id, "flows": int(sum(loads)),
                  "attacks": int(sum(m["attacks"] for m in messages)),
                  "latency": latency, "partition": t_partition,
                  "comm": t_gathered - t_comm, "output": t_done - t_gathered,
                  "imbalance": imbalance(loads),
                  "bad_fields": sum(m["bad_fields"] for m in messages), **stages}
        self.log.append(record)
        if not self.quiet:
            self._print_window(record, counts, alerts)

    def _print_window(self, rec: dict, counts: np.ndarray, alerts: list[dict]) -> None:
        status = "OK " if rec["latency"] <= self.cfg.sla_seconds else "MISS"
        families = ", ".join(f"{FAMILIES[c]} {int(counts[c])}"
                             for c in range(1, N_FAMILIES) if counts[c])
        print(f"[win {rec['window']:3d}] {rec['flows']:6d} flows | attacks "
              f"{rec['attacks']:5d} ({families}) | latency {rec['latency'] * 1000:7.1f} ms "
              f"[{status}] | imbalance {rec['imbalance']:.2f}", flush=True)
        top = self.sink.digest(alerts)
        if top:
            print(f"           top: {top}", flush=True)

    def finish(self, comm, totals: np.ndarray) -> dict:
        self.sink.close()
        cfg, log = self.cfg, self.log
        wall = time.perf_counter() - self.t_start
        lat = np.array([r["latency"] for r in log]) if log else np.zeros(1)
        flows = int(sum(r["flows"] for r in log))
        stage_keys = [k for k in (log[0] if log else {})
                      if k.startswith("t_") or k in ("partition", "comm", "output")]
        summary = {
            "ranks": comm.size, "comm": comm.kind,
            "threads_per_rank": numba.get_num_threads(),
            "classifier": cfg.classifier,
            "backend": resolve_backend(cfg.backend),
            "windows": len(log), "flows": flows, "wall_seconds": wall,
            "throughput_flows_per_s": flows / wall if wall > 0 else 0.0,
            "latency_mean": float(lat.mean()),
            "latency_p50": float(np.percentile(lat, 50)),
            "latency_p95": float(np.percentile(lat, 95)),
            "latency_max": float(lat.max()),
            "sla_seconds": cfg.sla_seconds,
            "sla_met_fraction": float((lat <= cfg.sla_seconds).mean()),
            "attacks_by_family": {FAMILIES[c]: int(self.counts[c]) for c in range(N_FAMILIES)},
            "alerts_written": self.sink.total, "alerts_path": cfg.alerts_path,
            "distinct_attacking_sources": int(totals[0]),
            "flows_processed_allreduce": int(totals[1]),
            "mean_imbalance": float(np.mean([r["imbalance"] for r in log])) if log else 1.0,
            "stage_means": {k: float(np.mean([r[k] for r in log])) for k in stage_keys},
            "windows_log": log,
            "environment": backend_summary(),
        }
        if self.y_true:
            summary["metrics"] = compute_metrics(np.concatenate(self.y_true),
                                                 np.concatenate(self.y_pred))
        return summary

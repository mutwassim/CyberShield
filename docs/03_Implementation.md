# Phase 3 — Implementation

## 1. Environment used for development

| Item | Value |
|---|---|
| CPU | Intel Core i5-8350U — 4 cores / 8 hardware threads, 15 W laptop part |
| OS | Windows 11 Pro |
| Python | 3.13, NumPy 2.4, pandas 2.3, Numba 0.68, scikit-learn 1.9 |
| OpenMP | Numba threading layer = **`omp`** (verified by `python -m cybershield info`) |
| MPI | `mpi4py` installed, **no MPI runtime** on the laptop → built-in `LocalComm` used; code is MPI-ready (`mpiexec`) |
| CUDA | **No NVIDIA GPU** → kernels validated with the Numba CUDA simulator; run natively on any CUDA GPU |

## 2. Source tree

```
cybershield/                       ~3,100 lines of Python
├── config.py, backend.py          configuration, back-end detection / fallback
├── data/      schema.py synthetic.py loader.py
├── features/  parser.py extract.py              <- OpenMP
├── models/    mlp.py knn.py cuda_kernels.py ids_model.py   <- CUDA + OpenMP
├── parallel/  comm.py partition.py selftest.py  <- MPI
├── pipeline/  stream.py alerts.py window.py runner.py
├── analysis/  metrics.py benchmark.py charts.py
├── commands.py, cli.py, __main__.py
tests/         7 test modules, 89 test cases
scripts/       gateway_simulator.py (live demo), slurm_cybershield.sh (cluster)
docs/          the six SDLC documents + final report
results/       reports, figures/, alert logs (runtime)
```

## 3. How each CCP technology is implemented

### 3.1 OpenMP (Numba `prange`, OpenMP threading layer)

| Where | Parallel construct | OpenMP equivalent |
|---|---|---|
| `features/parser.py::_parse_lines_impl` | `for i in prange(n)` — one CSV line per iteration, hand-written float parser, FNV-1a hash of the source IP | `#pragma omp parallel for` |
| `features/parser.py::_hash_sources_impl` | root-side hashing for partitioning | `#pragma omp parallel for` |
| `features/parser.py::_gather_lines_impl` | parallel copy of each rank's lines into its send buffer | `#pragma omp parallel for` |
| `features/extract.py::_extract_impl` | sanitise, ratio features, signed log, z-score | `#pragma omp parallel for` |
| `features/extract.py::column_stats` | per-feature mean/std (scaler fit) | `parallel for` over columns |
| `features/extract.py::_count_impl` | `total += 1` in `prange` | `reduction(+:total)` |
| same | thread-private histograms + combine | array `reduction(+:counts[:C])` |
| `models/mlp.py::_mlp_omp`, `models/knn.py::_knn_omp` | one flow per iteration | `#pragma omp parallel for` |

Every kernel is compiled **twice from the same source** (`parallel=True` and
`parallel=False`), so the serial baseline is exactly the same code. The thread count
is set with `numba.set_num_threads(t)` (= `omp_set_num_threads`).

### 3.2 MPI (`mpi4py`, or `LocalComm`)

`pipeline/runner.py::run_pipeline` is a single SPMD program:

```python
model  = IDSModel.from_arrays(comm.bcast(arrays, root=0))        # MPI_Bcast
header = comm.bcast(stream.header, root=0)
while True:
    if rank == 0:                                                 # read + hash + bucket
        h = hash_sources(buf, starts, ends, src_col)              # OpenMP
        payloads = bucket(buf, starts, ends, owners(h, size), size)  # hash(src IP) mod P
    mine = comm.scatter(payloads, root=0)                          # MPI_Scatter
    out = proc.process(rbuf, ...)                                  # OpenMP + CUDA
    parts = comm.gather((out.alerts, ...), root=0)                 # MPI_Gather
    counts = comm.reduce(out.counts, op="sum", root=0)             # MPI_Reduce(SUM)
totals = comm.allreduce([n_sources, n_flows], op="sum")            # MPI_Allreduce
```

`parallel/comm.py` gives three interchangeable communicators with the same API:

* `MPIComm` — `mpi4py` `COMM_WORLD`; NumPy arrays use the buffer-based `Reduce`/`Allreduce`.
* `LocalComm` — separate OS processes (spawn) with one inbox queue each; point-to-point
  `send`/`recv` with (source, tag) matching and an out-of-order buffer; collectives built
  from point-to-point messages with per-collective tags (linear algorithms).
* `SerialComm` — size 1.

`launch(fn, n)` picks real MPI when started under `mpiexec`, otherwise `LocalComm`.
Hybrid MPI + OpenMP: each rank uses `cores / ranks_per_node` OpenMP threads.

### 3.3 CUDA (Numba-CUDA kernels, `models/cuda_kernels.py`)

* `mlp_kernel[blocks, 256]` — thread `i = cuda.grid(1)` evaluates the 28→64→32→8 MLP
  for flow `i` with per-thread local arrays; weights stay resident on the device
  (`CudaClassifier._to_dev`), so only the batch is copied each window.
* `knn_kernel[blocks, 256]` — prototypes are streamed through a
  `cuda.shared.array((128, 64))` tile loaded cooperatively by the block, separated by
  `cuda.syncthreads()`; each thread maintains a sorted top-k in local memory, then votes.

## 4. Key implementation decisions (and why)

| Decision | Reason |
|---|---|
| Parse raw bytes ourselves instead of `pandas.read_csv` | `read_csv` is single-threaded and dominates latency; the custom kernel parses only the 24 needed columns, in parallel, and also yields the IP hash and label offsets in the same pass. |
| Same parser for training and live detection | Guarantees identical features offline and online. |
| Partition by **source IP** (not round-robin) | Per-source attack history (escalation to HIGH severity) stays local to one rank — no communication. Hashing keeps imbalance ≤ 1.07 up to 8 ranks. |
| Scatter **raw line bytes**, not parsed matrices | Lines are smaller than 28 float64 features (≈ 260 B vs 224 B + the strings needed for alerts) and parsing is then parallel across ranks too. |
| Stratified k-NN prototypes | Equal per-class sampling gave 15 % false positives; proportional gives 1.65 %. |
| MLP as default classifier | Higher accuracy (F1 0.989 vs 0.958) and ~13× cheaper than k-NN on CPU. |
| Fallbacks everywhere | The project must run on a student laptop without GPU/MPI (constraint C1). |

## 5. Coding standards
* PEP 8, type hints on public functions, a docstring on every module.
* No global mutable state; all tunables in `config.Config`.
* Every parallel kernel has a serial twin and an equality test.

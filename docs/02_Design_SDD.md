# Phase 2 — System Design (Software Design Description)

## 1. Architecture overview

CyberShield is a **pipeline of data-parallel stages** applied to a *window* of
10,000 flows. Each stage is parallelised with the technology that fits it best.

```
                     ┌───────────────────────── rank 0 (root) ─────────────────────────┐
 CSV stream ──► S0 read window ──► S1 split lines ──► S2 hash src-IP (OpenMP prange)    │
 (file / follow)                                         │                              │
                                                         ▼                              │
                                   S3 bucket by hash mod P ──► MPI scatter ─────────────┘
                                                                     │
        ┌────────────────────────────┬───────────────────────────────┼──────────────────┐
        ▼                            ▼                               ▼                  ▼
   rank 0                        rank 1             ...         rank P-1           (each rank)
   S4 parse + features (OpenMP prange)                                     
   S5 classify batch (CUDA kernel │ OpenMP kernel │ BLAS)
   S6 attack counters (OpenMP reduction) + per-source state + local alerts
        │                            │                               │
        └──────── MPI gather(alerts) ┴──── MPI reduce(counts, SUM) ──┘
                                      ▼
                         rank 0: S7 alerts.jsonl, global statistics, SLA check
```

### 1.1 Mapping of the CCP requirements to the design

| Requirement | Where | How |
|---|---|---|
| OpenMP parallel parsing | `features/parser.py::parse_lines` | `numba.prange` over lines; each iteration parses one flow with a hand-written float parser. Numba's threading layer is **OpenMP** (`numba.threading_layer() == 'omp'`). |
| OpenMP feature extraction | `features/extract.py::extract_features` | `prange` over flows: sanitise, ratios, signed-log, z-score. |
| OpenMP reductions on shared counters | `features/extract.py::count_attacks` | Scalar `+=` reduction for the total and the classic OpenMP pattern of **thread-private histograms + combine** for per-family counters. |
| MPI scatter by source IP | `pipeline/runner.py` | Root hashes the source IP (FNV-1a), owner = `hash % P`, lines are bucketed and `comm.scatter`-ed. |
| MPI gather / reduce | `pipeline/runner.py` | `comm.gather(alerts)`, `comm.reduce(counts, op=SUM)`, `comm.allreduce` for stats, `comm.bcast` of the model. |
| CUDA classification | `models/cuda_kernels.py` | `knn_kernel` (shared-memory tiled distance + per-thread top-k + vote) and `mlp_kernel` (one thread per flow, fused 3-layer MLP + softmax). |

## 2. Technology decisions

| Decision | Choice | Rationale |
|---|---|---|
| Language | Python 3 | Required preference; rich data tooling. |
| OpenMP in Python | **Numba `@njit(parallel=True)` + `prange`** | Compiles to native code; uses the OpenMP runtime as threading layer; supports reductions. Same semantics as `#pragma omp parallel for reduction(+:x)`. |
| MPI in Python | **mpi4py** | De-facto standard binding; works with MS-MPI, Open MPI, MPICH. |
| MPI fallback | `parallel/comm.py::LocalComm` | A message-passing communicator built on `multiprocessing` queues implementing the same collective API (bcast/scatter/gather/reduce/allreduce/barrier). Lets the distributed code run on a laptop with no MPI runtime. |
| CUDA in Python | **Numba CUDA** (`@cuda.jit`) | Kernels written in CUDA programming model (grid/block/threads, shared memory, `syncthreads`). Can be validated without a GPU using the **CUDA simulator** (`NUMBA_ENABLE_CUDASIM=1`). |
| CPU inference fallback | NumPy (BLAS) and OpenMP kernels | Always available. |
| Model | MLP (24+4 → 64 → 32 → 8) + k-NN (k = 5, stratified prototypes) | MLP is cheap at inference (≈ 4 k MACs/flow); k-NN is the classic GPU-friendly brute-force kernel. |

## 3. Module (package) design

```
cybershield/
├── config.py            # all tunables (window size, k, layer sizes, SLA, paths)
├── backend.py           # detects OpenMP / MPI / CUDA availability, reports it
├── data/
│   ├── schema.py        # column names, feature profiles, label → family mapping
│   ├── synthetic.py     # CIC-IDS2017-schema synthetic traffic generator
│   └── loader.py        # loads real CIC CSVs (single file or folder)
├── features/
│   ├── parser.py        # OpenMP: CSV bytes → float matrix, src-IP hash, label spans
│   └── extract.py       # OpenMP: feature engineering, scaler, attack-count reductions
├── models/
│   ├── mlp.py           # NumPy training (Adam), NumPy/OpenMP inference
│   ├── knn.py           # prototype selection, NumPy/OpenMP inference
│   ├── cuda_kernels.py  # CUDA kernels for k-NN and MLP
│   └── ids_model.py     # IDSModel: scaler + MLP + k-NN, save/load, backend dispatch
├── parallel/
│   ├── comm.py          # MPI wrapper + LocalComm fallback + launcher
│   ├── partition.py     # source-IP → rank mapping, bucketing
│   └── selftest.py      # collective-operation self-test (mpiexec smoke test)
├── pipeline/
│   ├── stream.py        # FlowStream: replay at rate / follow growing file
│   ├── alerts.py        # per-source state, alert records, JSON-lines sink
│   ├── window.py        # WindowProcessor: stages S1–S5 for one window on one rank
│   └── runner.py        # run_pipeline: SPMD MPI program (1 rank = single node)
├── analysis/
│   ├── metrics.py       # detection metrics, confusion matrix, Markdown tables
│   ├── benchmark.py     # speed-up experiments E1–E5 → results/benchmarks.md
│   └── charts.py        # benchmark figures → results/figures/
├── commands.py          # generate / train / evaluate / detect / demo operations
├── cli.py               # argument parsing only (calls commands.py)
└── __main__.py          # `python -m cybershield`
```

## 4. Data design

### 4.1 Input record (CIC-IDS2017, TrafficLabelling variant)
`Flow ID, Source IP, Source Port, Destination IP, Destination Port, Protocol, Timestamp,
Flow Duration, … 76 statistics …, Label` — column names may have a leading space; the
parser normalises them with `strip()`.

### 4.2 Feature vector (CIC-IDS2017 profile, 28 features)
24 raw columns:
`Destination Port, Flow Duration, Total Fwd Packets, Total Backward Packets,
Total Length of Fwd Packets, Total Length of Bwd Packets, Fwd Packet Length Max,
Fwd Packet Length Mean, Bwd Packet Length Max, Bwd Packet Length Mean, Flow Bytes/s,
Flow Packets/s, Flow IAT Mean, Flow IAT Std, Flow IAT Max, Fwd IAT Mean, Bwd IAT Mean,
FIN Flag Count, SYN Flag Count, RST Flag Count, PSH Flag Count, ACK Flag Count,
Init_Win_bytes_forward, Init_Win_bytes_backward`

4 derived ratio features `a / (b + 1)`:
`Fwd/Bwd packets, Fwd bytes per packet, Bwd bytes per packet, SYN/ACK flags`.

Transform per value: non-finite → 0, `x' = sign(x)·log1p(|x|)`, then `z = (x' − μ) / σ`.

### 4.3 Label → family mapping

| Family id | Family | CIC-IDS2017 labels | CICIoT2023 prefixes |
|---|---|---|---|
| 0 | BENIGN | BENIGN | BenignTraffic |
| 1 | DoS | DoS Hulk, GoldenEye, slowloris, Slowhttptest, Heartbleed | DoS-* |
| 2 | DDoS | DDoS | DDoS-*, Mirai-* |
| 3 | PortScan | PortScan | Recon-* |
| 4 | BruteForce | FTP-Patator, SSH-Patator | DictionaryBruteForce |
| 5 | WebAttack | Web Attack – Brute Force / XSS / Sql Injection | SqlInjection, XSS, CommandInjection, Backdoor, Uploading |
| 6 | Bot | Bot | — |
| 7 | Other | Infiltration, anything unknown | Spoofing, MITM, … |

### 4.4 Model file (`.npz`)
`feature_names, mean, std, W1,b1,W2,b2,W3,b3, knn_X, knn_y, knn_k, classes, profile`.

### 4.5 Alert record (JSON line)
```json
{"window": 3, "flow": 1172, "src_ip": "172.16.0.1", "dst_port": 80,
 "family": "DDoS", "confidence": 0.993, "severity": "HIGH", "rank": 2}
```
Severity: `LOW` (confidence < 0.8), `MEDIUM`, `HIGH` (source has ≥ `escalate_after`
attack flows so far — per-source state, FR-11).

## 5. Parallel algorithm design

### 5.1 S1–S2: line splitting and source-IP hashing (root)
`newline positions = np.flatnonzero(buf == '\n')` (vectorised), then a `prange` loop
over lines walks to the source-IP field and computes **FNV-1a 32-bit** over its bytes.
Embarrassingly parallel: O(n / T) time.

### 5.2 S3: decomposition — scatter by source IP
`owner(flow) = fnv1a(src_ip) mod P`. All flows from one host land on the same rank,
so per-source state (FR-11) needs **no communication**. Each rank receives a contiguous
byte buffer of its lines plus the original flow indices (so alerts refer to the global
flow index). Cost: one `scatter` of ≈ n·L/P bytes per rank (L ≈ 300–700 B/line).

*Load-balance risk:* a DDoS from few sources is not uniform. Hashing spreads *distinct*
sources uniformly; a single extremely heavy source cannot be split without losing
locality — this trade-off is quantified in the test report (imbalance factor
`max_rank_load / mean_rank_load`).

### 5.3 S4: OpenMP parse + feature extraction (pseudocode)
```
#pragma omp parallel for            ← numba prange
for i in 0..n-1:
    field = 0; p = line_start[i]
    while p < line_end[i]:
        q = p; while q < end and buf[q] != ',': q++
        j = col_map[field]                    # −1 if column unused
        if j >= 0: X[i, j] = parse_float(buf[p:q])   # Infinity/NaN/empty handled
        if field == src_col:  hash[i] = fnv1a(buf[p:q])
        if field == label_col: lbl_span[i] = (p, q)
        field++; p = q + 1
```
then a second `prange` loop builds derived ratios and standardises. No shared writes →
no synchronisation; perfectly parallel.

### 5.4 S5: CUDA kernels

**MLP kernel** (`mlp_kernel`) — grid of ⌈n/256⌉ blocks × 256 threads, thread *i*
handles flow *i*: three dense layers held in per-thread local arrays, ReLU, softmax,
writes `(argmax, max prob)`. Weights live in global memory (read-only, cached); the
work per thread is ≈ 28·64 + 64·32 + 32·8 ≈ 4,100 FMAs.

**k-NN kernel** (`knn_kernel`) — thread *i* handles query *i*; reference prototypes are
streamed through **shared memory in tiles of 128 × D** (cooperative load, `cuda.syncthreads()`),
each thread keeps a sorted top-k list in registers/local memory (insertion sort, k ≤ 16)
and finally does a majority vote. Complexity O(n·m·D / #cores). Tiling reduces global
memory traffic by the block size (256×).

Host side: copy batch → device, launch, copy back; device-resident weights are cached
across windows to avoid re-copy.

### 5.5 S6: OpenMP reductions on shared counters
```
total_attacks = 0
#pragma omp parallel for reduction(+:total_attacks)
for i: if pred[i] != 0: total_attacks += 1

# per-family counters: thread-private histogram, then combine (OpenMP array reduction)
local[T][C] = 0
#pragma omp parallel for
for t in 0..T-1: for i in chunk(t): local[t][pred[i]] += 1
counts = sum_t local[t]
```

### 5.6 S7: MPI gather + reduce
```
alerts_all = comm.gather(local_alerts, root=0)
counts     = comm.reduce(local_counts, op=SUM, root=0)      # per-family numpy array
n_total    = comm.allreduce(n_local, op=SUM)
```

## 6. Performance model

Let *n* = 10,000 flows, *T* threads, *P* ranks.

* Parse + features: t ≈ n·c_p / (P·T); serial Python ≈ 20–40 µs/flow; compiled serial
  ≈ 1–2 µs/flow ⇒ ≈ 15 ms/window serial-compiled, ≈ 3 ms with 8 threads.
* MLP inference: 4.1 k FMA × 10 k = 41 MFLOP ⇒ < 10 ms on CPU, < 1 ms on GPU.
* k-NN: n·m·D = 10 k × 8 k × 28 ≈ 2.2 GFLOP ⇒ ≈ 0.1–0.3 s on CPU (BLAS), ≈ 10 ms on GPU.
* Communication: scatter of ≈ 4 MB ⇒ a few ms on shared memory / InfiniBand.

**Amdahl:** the serial fraction is mainly window I/O and alert writing (≈ 5–10 %), so
the expected maximum speed-up of the whole pipeline is ~10–20×; each compute stage
alone scales close to linearly. Expected end-to-end latency ≪ 1 s → SLA met with margin.

## 7. Error handling
* Malformed numeric field → 0.0 and the line's `bad_fields` counter is incremented.
* Header lines repeated inside CIC files are detected (first byte not a digit/IP) and skipped.
* Backend failures (no GPU, no MPI) → logged warning + fallback (constraint C1).

## 8. Interface design (CLI)
```
python -m cybershield info
python -m cybershield generate  --rows 300000 --out data/synthetic_train.csv
python -m cybershield train     --data data/synthetic_train.csv
python -m cybershield detect    --stream data/synthetic_stream.csv --model knn|mlp --backend auto|cuda|omp|numpy [--rate N] [--follow]
python -m cybershield distributed --stream ... --np 4          # or: mpiexec -n 4 python -m cybershield distributed ...
python -m cybershield evaluate  --data data/synthetic_test.csv
python -m cybershield benchmark
```

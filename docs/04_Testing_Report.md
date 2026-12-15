# Phase 4 — Testing (Test Plan and Test Report)

## 1. Test strategy

| Level | What | How |
|---|---|---|
| Unit | float parser, FNV-1a, line splitting, label mapping, scaler, reductions, MLP/k-NN, metrics | `pytest` with fixed vectors and reference implementations (pandas, NumPy, `np.bincount`, brute-force distances) |
| Parallel correctness | parallel output == serial output for every kernel and thread count | bit-equality tests at 1, 2, 8 threads |
| CUDA | kernels vs CPU result, multiple blocks and shared-memory tiles | Numba CUDA **simulator** in a subprocess (`NUMBA_ENABLE_CUDASIM=1`) |
| MPI | every collective on 2, 3, 4 ranks; out-of-order message matching; error propagation | `LocalComm` processes; same test runs under `mpiexec` with real MPI |
| Integration | full pipeline on 1 rank vs 3 ranks: identical counts, identical alert set, each source handled by one rank | `test_pipeline.py` |
| System | live follow mode with a concurrent writer (incl. half-written line), rate-limited replay, CLI | `test_pipeline.py`, `scripts/gateway_simulator.py` |
| Performance | speed-up, latency, SLA, throughput, load balance | `python -m cybershield benchmark` |
| Acceptance | requirements FR-1…FR-17, NFR-1…NFR-9 | §5 below |

## 2. Test environment
Intel i5-8350U (4 cores / 8 threads), Windows 11, Python 3.13, Numba 0.68 (OpenMP layer),
no GPU, no MPI runtime (LocalComm). Data: synthetic CIC-IDS2017 schema — 300k training,
60k test and 200k stream flows.

## 3. Test execution result

```
python -m pytest tests -q
89 passed in 65 s
```
(full log: `results/test_report.txt`)

| Module | Tests | Covers |
|---|---|---|
| `test_data.py` | 28 | FR-1, FR-2 — 22 label spellings (CIC-IDS2017 + CICIoT2023), generator schema, CIC quirks, column map |
| `test_parser.py` | 21 | FR-3, FR-5, NFR-5, NFR-7 — float edge cases, Infinity/NaN, FNV-1a reference vectors, pandas equality, parallel == serial, malformed fields |
| `test_features.py` | 10 | FR-4, FR-8 — parallel == serial features, sanitisation, scaler, reductions at 1/2/4/8 threads |
| `test_models.py` | 11 | FR-6, FR-7, FR-15 — learning, OpenMP == NumPy, k-NN vs brute force, stratified prototypes, persistence |
| `test_cuda_kernels.py` | 1 | FR-7 — CUDA MLP and k-NN kernels == CPU (3 blocks, 3 shared-memory tiles) |
| `test_parallel.py` | 10 | FR-9, FR-10 — collectives on 2/3/4 ranks, message matching, error propagation, partitioning |
| `test_pipeline.py` | 8 | FR-11…FR-14, FR-17 — streams, follow mode, escalation, single vs distributed equivalence, CLI |

## 4. Detection-quality results (FR-15, NFR-4)

Held-out test set, 60,000 flows (`results/training_report.md`):

| Classifier | Accuracy | Precision | Recall | **F1** | **FPR** | Multi-class acc. | Inference (60k flows) |
|---|---|---|---|---|---|---|---|
| **MLP** | 0.9948 | 0.9821 | 0.9965 | **0.9893** | **0.57 %** | 0.9927 | 0.59 s (incl. JIT) |
| k-NN (k = 5, 8k prototypes) | — | — | — | 0.9584 | 1.65 % | 0.9713 | — |

Live stream (200,000 flows through the full pipeline, 1 rank and 4 ranks give identical
results): **F1 0.9883, recall 0.9969, FPR 0.64 %, multi-class accuracy 0.9923**.
Weakest pair: DoS ↔ DDoS (77 + 50 confusions) and BENIGN → DoS (210 false alarms) —
both are HTTP floods towards port 80 with overlapping statistics.

## 5. Performance results (`results/benchmarks.md`)

### 5.1 OpenMP speed-ups (8 threads on 4 physical cores)

| Stage | Serial | OpenMP 8 threads | Speed-up |
|---|---|---|---|
| Parse + features, 100k flows | 119.9 ms | 36.2 ms | **3.31×** |
| Parse + features, one 10k window | 12.3 ms | 6.4 ms (4 thr) | 1.94× (too little work per thread) |
| vs naive Python (`csv` + `float`) | 387 ms / 10k | 6.4 ms | **61×** |
| MLP inference, 10k flows | 29.2 ms | 8.3 ms | **3.51×** |
| k-NN inference, 10k × 8k prototypes | 440 ms | 112.7 ms | **3.90×** (BLAS version: 977 ms) |
| Attack-counter reduction, 20 M | 53.9 ms | 20.9 ms | 2.58× (memory-bandwidth bound) |

Scaling flattens after 4 threads because the CPU has 4 physical cores; threads 5–8 are
Hyper-Threads sharing the same execution units, and the 15 W chip lowers its clock
when all cores are busy.

### 5.2 MPI + OpenMP pipeline (15 windows × 10,000 flows)

| Ranks × threads | Throughput | Mean latency | p95 latency | SLA met | Imbalance |
|---|---|---|---|---|---|
| 1 × 8 | 87,048 flows/s | 94 ms | 102 ms | 100 % | 1.00 |
| 2 × 4 | 88,121 flows/s | 92 ms | 100 ms | 100 % | 1.02 |
| **4 × 2** | **130,427 flows/s** | **62 ms** | **81 ms** | 100 % | 1.03 |
| 8 × 1 | 108,768 flows/s | 76 ms | 87 ms | 100 % | 1.07 |

Best configuration: 4 ranks × 2 threads = **1.5× the throughput of 1 rank**. Beyond
that, the serial parts executed only on rank 0 (reading the window, hashing,
bucketing ≈ 10 ms, writing ≈ 2,500 JSON alerts ≈ 20–30 ms) dominate: Amdahl's law.
On a real cluster those costs are unchanged while per-rank compute keeps shrinking.

### 5.3 Load balance of source-IP partitioning

| P | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| max/mean flows per rank | 1.021 | 1.030 | 1.070 | 1.233 |

### 5.4 SLA (NFR-1)
In **every** run (single node, 2/4/8 ranks, MLP and k-NN, live follow mode) all windows
met the 1-second deadline; the worst window observed was 172 ms (MLP) and 334 ms (k-NN)
— a safety margin of 3–6×.

## 6. Defect log (bugs found by testing and benchmarking)

| ID | Found by | Symptom | Root cause | Fix |
|---|---|---|---|---|
| D-1 | `test_fnv1a_reference_values` | `fnv1a("a")` returned 36342608335481132 instead of 0xE40C292C | Numba widens `uint32 * uint32` to 64 bits | Explicit `& 0xFFFFFFFF` mask (stored hashes were already correct because the array is `uint32`) |
| D-2 | Benchmark E2 | Reduction got *slower* with more threads (0.63× at 8) | **False sharing**: each thread's histogram row was 64 B in one shared array | Private histogram allocated inside each thread, copied out once → 2.58× |
| D-3 | Benchmark E1 | Parsing stopped scaling after moving the loop body into a helper function | Passing shared arrays to a function makes Numba update their reference counts atomically on every call → one contended cache line | Loop body written directly inside `prange` (documented in code) → 3.31× |
| D-4 | Inconsistent benchmark numbers | Parallel versions looked slower than serial | Benchmark ran all serial timings first while the laptop CPU was cool and boosting, then the parallel ones on a hot, throttled chip | Round-robin (interleaved) best-of-N timing |
| D-5 | First distributed run | First window took 40 s | JIT compiled again because scattered buffers are *writable* arrays and the warm-up used *read-only* ones (different Numba types) | Warm-up with both array kinds + partition kernels |
| D-6 | Training report | k-NN false-positive rate 15 % | Class-balanced prototypes under-represented benign traffic | Stratified prototypes → 1.65 % |
| D-7 | Numba warning | `count_attacks` could not be cached | `get_num_threads()` is a dynamic global | Caching disabled for that kernel only |
| D-8 | Full benchmark re-run | The run hung for an hour | Windows ran out of memory and killed one rank; `launch()` waited forever for its result | `launch()` checks every second that all ranks are alive and raises an error (`test_launch_detects_dead_rank`) |

## 7. Acceptance (requirements verification)

| Req | Result | Evidence |
|---|---|---|
| FR-1 … FR-17 | **Pass** | Test modules in §3, CLI runs (`results/*_summary.json`) |
| NFR-1 latency ≤ 1 s / 10k (p95) | **Pass** — p95 81–170 ms | §5.2, §5.4 |
| NFR-2 ≥ 10k flows/s | **Pass** — 55k–130k flows/s | §5.2 |
| NFR-3 ≥ 3× at 8 threads (features) | **Pass** — 3.31× (100k batch); a single 10k window gives 1.94× because there is too little work per thread | §5.1 |
| NFR-4 F1 ≥ 0.95, FPR ≤ 2 % | **Pass** — MLP F1 0.989 / FPR 0.57 %; k-NN F1 0.958 / FPR 1.65 % | §4 |
| NFR-5 parallel == serial | **Pass** — bit-identical parse/features, identical counts & alerts 1 vs 3 ranks | `test_parser`, `test_pipeline` |
| NFR-6 runs without GPU / MPI | **Pass** — this whole report was produced without either | `backend.py`, §2 |
| NFR-7 malformed input | **Pass** | `test_malformed_fields_are_counted_not_fatal` |
| NFR-8 ≥ 25 tests | **Pass** — 89 | §3 |
| NFR-9 CLI | **Pass** | `python -m cybershield --help` |

### Limitations (honest statement)
* CUDA kernels are **functionally** verified (simulator) but not **timed** — no GPU was
  available. Expected GPU time from the design model: < 1 ms (MLP) and ≈ 10 ms (k-NN) per window.
* MPI runs used `LocalComm` processes on one machine; the same code path with `mpi4py`
  is exercised only when an MPI runtime is installed (see deployment guide).
* Results are on synthetic CIC-IDS2017-schema data. The loader accepts the real files
  unchanged; retrain on the real files to obtain real-data accuracy (published CIC-IDS2017 studies commonly report 0.97–0.99).

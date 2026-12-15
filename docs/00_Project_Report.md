# CyberShield: Parallel and Distributed Network Intrusion Detection on Live Traffic

**Course:** Parallel and Distributed Computing — Complex Computing Problem No. 1
**Group:** CyberShield
**Language / stack:** Python 3 · Numba (OpenMP threading layer and CUDA) · mpi4py · NumPy

---

## Abstract
CyberShield is a network intrusion detection system for a campus gateway. It
classifies every network flow (CIC-IDS2017 schema) as normal or one of seven attack
families, and raises alerts within the required **1 second per 10,000 flows**. Parsing
and feature extraction run as **OpenMP** parallel loops with **reductions** for the
attack counters. Flows are **scattered over MPI processes by source IP**, alerts are
**gathered** and global statistics are **reduced**. Classification uses a **k-NN** and an
**MLP** inference kernel written for **CUDA**, with equivalent OpenMP kernels on CPU.
On a 4-core laptop without a GPU, the system processes up to **130,000 flows/s**.
Per-window latency is **81–170 ms at p95**, a 6× safety margin. Detection reaches
**F1 0.989 at a 0.57 % false-positive rate**. 89 automated tests verify correctness,
including bit-identical serial and parallel results and simulator-verified CUDA kernels.

---

## 1. Problem (SDLC phase 1 — requirements)
* Input: thousands of flows/s from CICFlowMeter (≈ 80 columns per flow).
* Output: per-flow verdict and alerts, ≤ 1 s per 10,000 flows.
* Mandatory: OpenMP (parse, features, reductions), MPI (scatter by source IP, gather,
  reduce), CUDA (k-NN or NN inference).
* 17 functional and 9 non-functional requirements, with a requirement → module → test
  traceability matrix: [01_Requirements_SRS.md](01_Requirements_SRS.md).

## 2. Design (phase 2)
Each 10,000-flow window passes through a pipeline of data-parallel stages
([02_Design_SDD.md](02_Design_SDD.md)):

```
rank 0: read window ─► hash source IPs (OpenMP) ─► bucket by hash mod P ─► MPI_Scatter
all   : parse + features (OpenMP) ─► classify (CUDA | OpenMP) ─► counters (OpenMP reduction)
all   : MPI_Gather(alerts) + MPI_Reduce(per-family counts) ─► rank 0 writes alerts, checks SLA
```

Key design choices:
* **A custom byte-level CSV parser** instead of `pandas.read_csv`. It reads only the 24
  needed columns in parallel, and in the same pass produces the source-IP hash and the
  label offsets.
* **Source-IP partitioning** keeps each host's history on one rank, so attack
  escalation (LOW → MEDIUM → HIGH) needs no communication. The measured imbalance is
  ≤ 1.07 up to 8 ranks.
* **Hybrid MPI + OpenMP**: threads per rank = cores ÷ ranks per node.
* **Graceful fallbacks**: GPU → OpenMP → NumPy, and MPI → LocalComm → serial.

## 3. Implementation (phase 3)
About 3,100 lines of Python in 23 modules ([03_Implementation.md](03_Implementation.md)).
* **OpenMP**: 8 `prange` kernels; scalar `reduction(+)` and array reduction through
  thread-private histograms. Numba reports `threading_layer() == 'omp'`.
* **MPI**: one SPMD function using `bcast` (model, header), `scatter` (flows by IP),
  `gather` (alerts, labels, timings), `reduce` (counts) and `allreduce` (totals).
  `LocalComm` implements the same collectives on separate processes when no MPI
  runtime is installed.
* **CUDA**: `mlp_kernel` (one thread per flow, fused 3-layer MLP plus softmax) and
  `knn_kernel` (prototypes tiled through 128×64 shared memory with `syncthreads`,
  per-thread top-k insertion sort, then a vote). Model parameters stay resident on
  the device across windows.
* **Models**: MLP 28→64→32→8 trained with Adam and class weights. The k-NN uses
  k = 5 over 8,000 stratified prototypes.

## 4. Testing and results (phase 4)
Full report: [04_Testing_Report.md](04_Testing_Report.md); raw results in `results/`.

**Correctness:** 89/89 tests pass. Parallel parsing and features are bit-identical to
serial at every thread count. The CUDA kernels match the CPU exactly in the simulator.
A 3-rank run produces exactly the same alerts and counts as a single node.

**Detection quality** (60,000 held-out flows):

| | F1 | Recall | FPR | Multi-class accuracy |
|---|---|---|---|---|
| MLP | **0.989** | 0.997 | **0.57 %** | 0.993 |
| k-NN | 0.958 | — | 1.65 % | 0.971 |

**OpenMP speed-up** (8 threads, 4 physical cores):

![OpenMP speed-up](../results/figures/openmp_speedup.png)

| Stage | Serial → parallel | Speed-up |
|---|---|---|
| Parse + features (100k flows) | 119.9 → 36.2 ms | 3.31× |
| MLP inference (10k) | 29.2 → 8.3 ms | 3.51× |
| k-NN inference (10k × 8k) | 440 → 113 ms | 3.90× |
| Naive Python → OpenMP parsing | 387 → 6.4 ms | 61× |

**MPI + OpenMP pipeline:**

![Latency by stage](../results/figures/mpi_latency.png)
![Throughput](../results/figures/mpi_throughput.png)

| Ranks × threads | Throughput | p95 latency | SLA met |
|---|---|---|---|
| 1 × 8 | 87,048 flows/s | 102 ms | 100 % |
| 4 × 2 | **130,427 flows/s** | **81 ms** | 100 % |
| 8 × 1 | 108,768 flows/s | 87 ms | 100 % |

**Analysis.** Each compute stage scales well until the 4 physical cores are used up.
The end-to-end gain from MPI is 1.5×, and it is capped by **Amdahl's law**: rank 0
alone reads the window, partitions it, and serialises about 2,500 alerts per window
(≈ 30–40 ms in total), while the parallel compute parts shrink to about 20 ms. The
maintenance plan lists the fixes (asynchronous alert writing, MPI-IO reading, and
overlapping communication with computation).

**Defects found and fixed** (all documented with root causes): a 64-bit overflow in
the hash function; **false sharing** in the reduction; atomic **reference-count
contention** that stopped the parser from scaling; benchmark bias from **CPU thermal
throttling**; a JIT recompilation that stalled the first MPI window for 40 s; and a
k-NN prototype-sampling bias that caused 15 % false positives.

## 5. Deployment (phase 5)
The same code runs on a laptop (`python -m cybershield demo`), under `mpiexec` with
MS-MPI / Open MPI, on SLURM clusters (`scripts/slurm_cybershield.sh`) and on NVIDIA
GPUs (`--backend cuda`). It also works live behind CICFlowMeter using `--follow`.
See [05_Deployment_Guide.md](05_Deployment_Guide.md).

## 6. Maintenance (phase 6)
The maintenance plan covers model retraining for concept drift, operational checks,
and a performance roadmap ([06_Maintenance_Plan.md](06_Maintenance_Plan.md)).

## 7. Conclusion
All requirements are met. The system satisfies the 1-second SLA with a 6× margin on
modest hardware, without a GPU and without an MPI runtime. The three parallel models
each fill a distinct role: OpenMP for fine-grained loops and reductions inside a node,
MPI for coarse-grained decomposition by source IP across processes, and CUDA for the
massively parallel distance and inference kernels. The main lesson from the
measurements: once the parallel compute is fast, the serial I/O at the root
dominates, and reaching the next level of scalability means removing those serial
parts rather than adding more processors.

### Limitations
The CUDA kernels were validated in the simulator but not timed, because no GPU was
available. MPI was exercised with the built-in process communicator; the `mpi4py`
path activates automatically under `mpiexec`. The evaluation used synthetic data that
follows the CIC-IDS2017 schema; the real files are supported unchanged.

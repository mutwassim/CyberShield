# Phase 1 — Requirements Analysis (Software Requirements Specification)

**Project:** CyberShield — Parallel Network Intrusion Detection on Live Traffic
**Course:** Parallel and Distributed Computing — Complex Computing Problem (CCP) No. 1
**Group:** CyberShield

---

## 1. Introduction

### 1.1 Purpose
This document specifies the requirements of *CyberShield*, a parallel and distributed
network intrusion detection system (NIDS). The system receives network **flow records**
(as produced by CICFlowMeter on a campus gateway), classifies every flow as **normal** or
**attack** (and names the attack family), and raises alerts — all within a hard real-time
budget of **1 second per 10,000 flows**.

### 1.2 Problem statement (from the CCP brief)
> A campus gateway receives thousands of network flows per second. Build a system that
> classifies each flow as normal or attack and raises alerts within 1 s per 10,000 flows
> (data: CIC-IDS2017 or CICIoT2023).

| Technology | Required use |
|---|---|
| **OpenMP** | Parse flow records and extract features with parallel loops; update shared attack counters using reductions. |
| **MPI** | Scatter flows across processes by source IP; gather alerts and reduce global attack statistics. |
| **CUDA** | Classify large batches of flows with a k-NN or neural-network inference kernel. |

### 1.3 Why this is a *complex* computing problem
* **Volume + deadline:** 10,000 flows × ~80 columns must be parsed, transformed and
  classified in < 1 s, continuously. A naive single-threaded Python loop handles only
  a few thousand rows per second (measured in the test report), so parallelism is
  required, not optional.
* **Three levels of parallelism must cooperate:** shared memory (OpenMP threads),
  distributed memory (MPI ranks), and massively parallel accelerators (CUDA).
* **Statefulness:** attacks such as port scans or brute force are only visible across
  many flows from the *same source*, which constrains how data may be partitioned
  (by source IP), and in turn causes load-imbalance issues.
* **Heterogeneous, dirty data:** CIC-IDS2017 contains `Infinity`, `NaN`, negative
  durations, duplicated header lines and highly skewed class distributions.

### 1.4 Scope
In scope: flow ingestion (file replay and live "follow" of a growing CICFlowMeter CSV),
parallel parsing and feature extraction, model training (offline), parallel batch
inference (k-NN and MLP), distributed processing, alerting, statistics, benchmarking.

Out of scope: packet capture and flow assembly themselves (delegated to CICFlowMeter),
automatic blocking of traffic (IPS), and a graphical dashboard.

### 1.5 Definitions
| Term | Meaning |
|---|---|
| Flow | Bidirectional connection summary (5-tuple + ~80 statistics) |
| Window | A batch of consecutive flows (default 10,000) processed together |
| Rank | An MPI process |
| SLA | Service-level agreement: ≤ 1.0 s end-to-end latency per 10,000-flow window |
| Family | Attack group: DoS, DDoS, PortScan, BruteForce, WebAttack, Bot, Other |

### 1.6 Stakeholders
| Stakeholder | Interest |
|---|---|
| Campus network administrator | Timely, low-noise alerts with source IP and attack type |
| Security analyst | Global statistics, per-family counts, detection accuracy |
| Course instructor | Correct, measurable use of OpenMP, MPI and CUDA |
| Developers (group) | Maintainable, testable, portable code |

---

## 2. Overall description

### 2.1 Product perspective
```
 Gateway ──packets──► CICFlowMeter ──CSV flows──► CyberShield ──► alerts.jsonl / console / stats
```
CyberShield is a stand-alone Python 3 system. It runs on a laptop (single node, CPU only),
a multi-core workstation, a GPU node, or a cluster of nodes under MPI.

### 2.2 Operating environment
* Python ≥ 3.10, NumPy, pandas, Numba (OpenMP threading layer), scikit-learn (metrics only)
* Optional: mpi4py + MS-MPI / Open MPI / MPICH; NVIDIA GPU + CUDA toolkit for Numba-CUDA
* Windows 10/11, Linux (incl. HPC clusters with SLURM)

### 2.3 Constraints
* **C1** Must degrade gracefully: if no GPU, no MPI runtime or no OpenMP, the system must
  still run (with CPU / local-process / serial fallbacks) and report which backend it used.
* **C2** Must accept the original CIC-IDS2017 CSV files unchanged (column names with
  leading spaces, `Infinity`, `NaN`).
* **C3** Because the 8 GB dataset may not be available on every machine, a synthetic
  generator producing the same schema and the same attack families must be provided.

### 2.4 Assumptions
* Flow records arrive as CSV lines in CICFlowMeter format.
* The model is trained offline and loaded at start-up; it is not retrained online.

---

## 3. Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| **FR-1** | Load CIC-IDS2017 (and CICIoT2023) CSV files, normalising column names and mapping raw labels to attack families. | Must |
| **FR-2** | Generate a synthetic CIC-IDS2017-schema dataset with BENIGN + 7 attack families. | Must |
| **FR-3** | Parse raw CSV bytes into a numeric matrix **in parallel** (one loop iteration per flow), handling `Infinity`, `NaN`, empty and malformed fields. | Must |
| **FR-4** | Extract features in parallel: sanitise, derive ratio features, signed-log transform, z-score standardisation. | Must |
| **FR-5** | Hash the source IP of every flow (FNV-1a) in parallel to obtain a partition key. | Must |
| **FR-6** | Train an MLP classifier and build a k-NN prototype set offline; persist the model (scaler + weights + prototypes) to a single file. | Must |
| **FR-7** | Classify batches with **k-NN** and **MLP** inference on: CUDA GPU, OpenMP CPU, NumPy (BLAS). | Must |
| **FR-8** | Count attacks per family with a **parallel reduction** into shared counters. | Must |
| **FR-9** | **Scatter** each window's flows to MPI ranks by `hash(source IP) mod P`. | Must |
| **FR-10** | **Gather** alerts at the root rank and **reduce** global per-family statistics (`MPI.SUM`). | Must |
| **FR-11** | Maintain per-source state on the owning rank and escalate the alert severity when a source repeatedly attacks. | Should |
| **FR-12** | Raise alerts containing: window id, flow index, source IP, destination port, family, confidence, severity. Write them to a JSON-lines file. | Must |
| **FR-13** | Replay a CSV file as a live stream at a configurable rate, or *follow* a growing CSV (live gateway mode). | Must |
| **FR-14** | Measure and report latency per window and check the 1-second SLA. | Must |
| **FR-15** | Evaluate detection quality: accuracy, precision, recall, F1, false-positive rate, confusion matrix. | Must |
| **FR-16** | Benchmark serial vs parallel versions (threads, ranks, backends) and produce speed-up tables and charts. | Must |
| **FR-17** | Provide a command-line interface for all operations. | Must |

---

## 4. Non-functional requirements

| ID | Category | Requirement | Acceptance criterion |
|---|---|---|---|
| **NFR-1** | Performance | End-to-end latency per 10,000 flows | ≤ 1.0 s (p95) on an 8-core laptop, CPU only |
| **NFR-2** | Throughput | Sustained processing rate | ≥ 10,000 flows/s |
| **NFR-3** | Scalability | Parallel speed-up of the feature-extraction stage | ≥ 3× at 8 threads |
| **NFR-4** | Accuracy | Binary detection | F1 ≥ 0.95, FPR ≤ 2 % on held-out data |
| **NFR-5** | Correctness | Parallel results identical to serial results | Bit-identical parse; identical predictions |
| **NFR-6** | Portability | Runs without GPU and without MPI runtime | Automatic fallback, test-verified |
| **NFR-7** | Reliability | Malformed lines must not crash the pipeline | Bad fields become 0 and are counted |
| **NFR-8** | Maintainability | Modular packages, unit tests, documentation | ≥ 25 automated tests, all passing |
| **NFR-9** | Usability | One command per operation, `--help` on each | CLI provided |

---

## 5. Use cases

**UC-1 Train model** — Analyst runs `python -m cybershield train --data <csv>`; the
system loads data, fits the scaler, trains the MLP, samples k-NN prototypes, evaluates
on a hold-out split and saves `models/cybershield_model.npz` and a metrics report.

**UC-2 Detect on live traffic (single node)** — Administrator runs
`python -m cybershield detect --stream <csv> --follow`; every 10,000 new flows are
classified, alerts are written to `alerts.jsonl`, the console shows latency and counts.

**UC-3 Distributed detection** — On a cluster:
`mpiexec -n 4 python -m cybershield distributed --stream <csv>`. Rank 0 reads windows,
hashes source IPs, scatters, all ranks classify, rank 0 gathers alerts and reduced stats.
Without an MPI runtime the same command with `--np 4` uses the built-in local communicator.

**UC-4 Benchmark** — `python -m cybershield benchmark` produces `results/benchmarks.md`,
`results/benchmarks.md` and charts.

---

## 6. Data requirements
* **CIC-IDS2017** (Canadian Institute for Cybersecurity): 8 CSV files, ~2.8 M flows,
  78–84 features, labels: BENIGN, DoS Hulk/GoldenEye/slowloris/Slowhttptest, DDoS,
  PortScan, FTP-Patator, SSH-Patator, Bot, Web Attack (Brute Force/XSS/SQL Injection),
  Infiltration, Heartbleed.
* **CICIoT2023**: 46 features, 34 attack labels (DDoS-*, DoS-*, Recon-*, Mirai-*, …).
* Feature subset used by default (CIC-IDS2017 profile): 24 raw + 4 derived features
  (see design document §4).

## 7. Traceability matrix (requirement → design → test)

| Req | Module | Test |
|---|---|---|
| FR-1 | `data/loader.py`, `data/schema.py` | `test_data.py` |
| FR-2 | `data/synthetic.py` | `test_data.py` |
| FR-3, FR-5 | `features/parser.py` | `test_parser.py` |
| FR-4, FR-8 | `features/extract.py` | `test_features.py` |
| FR-6 | `models/mlp.py`, `models/knn.py`, `models/ids_model.py` | `test_models.py` |
| FR-7 | `models/cuda_kernels.py`, `models/knn.py`, `models/mlp.py` | `test_models.py`, `test_cuda_kernels.py` |
| FR-9, FR-10, FR-11 | `parallel/comm.py`, `parallel/partition.py`, `pipeline/runner.py` | `test_parallel.py`, `test_pipeline.py` |
| FR-12, FR-13, FR-14 | `pipeline/alerts.py`, `pipeline/stream.py`, `pipeline/window.py` | `test_pipeline.py` |
| FR-15 | `analysis/metrics.py` | `test_models.py` |
| FR-16 | `analysis/benchmark.py`, `analysis/charts.py` | run by `python -m cybershield benchmark` |
| FR-17 | `cli.py`, `commands.py` | `test_pipeline.py` |

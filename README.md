# CyberShield — Parallel Network Intrusion Detection on Live Traffic

**PDC Complex Computing Problem No. 1 — Group CyberShield**

A campus gateway sees thousands of network flows per second. CyberShield classifies
every flow as **normal or attack** (and names the attack family) and raises alerts
**within 1 second per 10,000 flows**, using

| | Used for | Implementation |
|---|---|---|
| **OpenMP** | parallel parsing of flow records, feature extraction, attack-counter **reductions** | Numba `prange` on the OpenMP threading layer |
| **MPI** | **scatter** flows to processes **by source IP**, **gather** alerts, **reduce** global statistics | `mpi4py` (or the built-in `LocalComm` fallback) |
| **CUDA** | batch classification with **k-NN** and **neural-network (MLP)** inference kernels | Numba-CUDA kernels (shared-memory tiling) |

## Results at a glance (4-core laptop, no GPU)

| Metric | Requirement | Achieved |
|---|---|---|
| Latency per 10,000 flows (p95) | ≤ 1 s | **81–170 ms** (SLA met in 100 % of windows) |
| Throughput | ≥ 10,000 flows/s | **87k (1 rank) – 130k (4 ranks) flows/s** |
| Detection F1 / false-positive rate | ≥ 0.95 / ≤ 2 % | **0.989 / 0.57 %** (MLP), 0.958 / 1.65 % (k-NN) |
| OpenMP speed-up at 8 threads | ≥ 3× | parse+features 3.3×, MLP 3.5×, k-NN 3.9× |
| vs naive Python parsing | — | **61× faster** |
| Automated tests | ≥ 25 | **89 passing** |

## Quick start

```powershell
python -m pip install -r requirements.txt
python -m cybershield demo
```

```powershell
python -m cybershield info
python -m cybershield generate
python -m cybershield train
python -m cybershield detect
python -m cybershield distributed --np 4
python -m cybershield benchmark
python -m pytest tests -q
```

With a real MPI runtime: `mpiexec -n 4 python -m cybershield distributed`.
With an NVIDIA GPU: `python -m cybershield detect --backend cuda`.
On the real dataset: `python -m cybershield train --data <folder of CIC-IDS2017 CSVs>`.

## SDLC documents

| Phase | Document |
|---|---|
| 1. Requirements | [docs/01_Requirements_SRS.md](docs/01_Requirements_SRS.md) |
| 2. Design | [docs/02_Design_SDD.md](docs/02_Design_SDD.md) |
| 3. Implementation | [docs/03_Implementation.md](docs/03_Implementation.md) |
| 4. Testing | [docs/04_Testing_Report.md](docs/04_Testing_Report.md) |
| 5. Deployment | [docs/05_Deployment_Guide.md](docs/05_Deployment_Guide.md) |
| 6. Maintenance | [docs/06_Maintenance_Plan.md](docs/06_Maintenance_Plan.md) |
| Final report | [docs/00_Project_Report.md](docs/00_Project_Report.md) |

Evidence lives in `results/`: `training_report.md`, `benchmarks.md`, `figures/*.png`
and `test_report.txt`. Each run also writes `alerts.jsonl` and `*_summary.json`
(runtime outputs, not kept in version control).

## Project layout

```
cybershield/                 the Python package
├── config.py                every setting and project path
├── backend.py               detects OpenMP / MPI / CUDA, picks a fallback
├── commands.py              generate, train, evaluate, detect, demo
├── cli.py, __main__.py      command line (`python -m cybershield ...`)
├── data/                    dataset schemas, synthetic generator, CSV loader
├── features/                OpenMP: CSV parsing, features, counter reductions
├── models/                  MLP and k-NN (NumPy / OpenMP / CUDA), IDSModel
├── parallel/                MPI: communicators, source-IP partitioning
├── pipeline/                stream -> window processing -> alerts, SPMD runner
└── analysis/                detection metrics, benchmarks, charts
tests/                       89 automated tests, one file per package (pytest)
scripts/                     gateway_simulator.py (live demo), slurm_cybershield.sh (cluster)
docs/                        final report + the six SDLC documents
data/  models/  results/     datasets, trained model, reports and figures
pyproject.toml               package metadata, pytest and ruff settings
```

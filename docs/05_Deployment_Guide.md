# Phase 5 — Deployment Guide

## 1. Laptop / workstation (CPU only) — works everywhere

```powershell
cd "Parallel And Distributed Computing"
python -m pip install -r requirements.txt
python -m cybershield info          # shows OpenMP / MPI / CUDA availability
python -m cybershield demo          # generate -> train -> detect -> distributed (≈ 3 min)
```

Individual steps:

```powershell
python -m cybershield generate                       # data/train.csv, test.csv, stream.csv
python -m cybershield train                          # models/cybershield_model.npz + results/training_report.md
python -m cybershield detect                         # single node, MLP, OpenMP
python -m cybershield detect --classifier knn        # k-NN instead of MLP
python -m cybershield distributed --np 4             # 4 ranks (LocalComm if no mpiexec)
python -m cybershield benchmark                      # results/benchmarks.md + charts
python -m pytest tests -q                            # 89 tests
```

## 2. Using the real CIC-IDS2017 / CICIoT2023 data

1. Download CIC-IDS2017 from the Canadian Institute for Cybersecurity (UNB) website.
   Use the **`GeneratedLabelledFlows` / `TrafficLabelling`** CSVs — they include the
   `Source IP` column needed for source-IP partitioning. (The `MachineLearningCVE`
   CSVs also work; without an IP column the whole line is hashed for partitioning.)
2. Put the 8 CSV files in e.g. `data/cicids2017/` and train on the folder:
   ```powershell
   python -m cybershield train --data data/cicids2017 --test data/cicids2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
   python -m cybershield detect --stream data/cicids2017/Wednesday-workingHours.pcap_ISCX.csv
   ```
   Some CIC files are Latin-1 encoded (`Web Attack � Brute Force`): the byte parser
   does not care, and the label mapper accepts all spellings.
3. CICIoT2023: add `--profile ciciot2023` to every command.

## 3. Real MPI

### Windows (MS-MPI)
1. Install **Microsoft MPI** (`msmpisetup.exe`, the runtime) from Microsoft's download page.
2. `python -m pip install mpi4py`
3. Run:
   ```powershell
   mpiexec -n 4 python -m cybershield distributed --stream data/stream.csv
   mpiexec -n 4 python -m cybershield.parallel.selftest
   ```
   `python -m cybershield info` must then show `"mpi": {"available": true, ...}`.

### Linux / cluster (Open MPI or MPICH)
```bash
sudo apt install openmpi-bin libopenmpi-dev      # or: module load openmpi
pip install mpi4py
mpiexec -n 4 python -m cybershield distributed
sbatch scripts/slurm_cybershield.sh              # SLURM: 2 nodes x 2 ranks x 8 threads (+ GPUs)
```

The program detects `mpiexec` automatically (`parallel/comm.py::mpi_world_size`); no
code change is needed. Set threads per rank with `--threads` or `OMP_NUM_THREADS`.

## 4. CUDA GPU

1. Install a recent NVIDIA driver.
2. `python -m pip install "numba-cuda[cu12]"` (Numba's CUDA target with bundled toolkit).
3. `python -m cybershield info` → `"cuda": {"available": true, "device": "..."}`.
4. Run: `python -m cybershield detect --backend cuda` (or `--backend auto`, which
   prefers the GPU). Distributed: one GPU per rank (`CUDA_VISIBLE_DEVICES`).

No GPU? Validate the kernels with the simulator:
```powershell
$env:NUMBA_ENABLE_CUDASIM="1"; python -m pytest tests/test_cuda_kernels.py -q
```

## 5. Live deployment on a gateway

```
mirror/SPAN port ──► CICFlowMeter (writes flows.csv continuously)
                              │
                              ▼
   python -m cybershield detect --stream /var/flows/flows.csv --follow \
          --alerts /var/log/cybershield/alerts.jsonl
                              │
                              ▼
      alerts.jsonl ──► SIEM / Filebeat / tail -f
```

* `--follow` tails the growing file; a window is emitted at 10,000 flows, or earlier
  after 2 s of silence so alerts are never delayed on a quiet network.
* Demo without a gateway (two terminals):
  ```powershell
  python scripts/gateway_simulator.py --rate 15000 --out data/live.csv
  python -m cybershield detect --stream data/live.csv --follow
  ```

## 6. Configuration reference (`cybershield/config.py`)

| Setting | Default | CLI flag |
|---|---|---|
| window size | 10,000 | `--window` |
| SLA | 1.0 s | — |
| classifier | `mlp` | `--classifier mlp\|knn` |
| backend | `auto` (CUDA > OpenMP) | `--backend auto\|cuda\|omp\|numpy` |
| OpenMP threads | all cores (÷ ranks per node) | `--threads` |
| replay rate | as fast as possible | `--rate` |
| escalation threshold | 20 attack flows / source | — |
| alert file | `results/alerts.jsonl` | `--alerts` |

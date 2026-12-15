# Phase 6 — Maintenance and Evolution

## 1. Maintenance types

| Type | Examples for CyberShield |
|---|---|
| **Corrective** | Fix mis-parsed fields from a new CICFlowMeter version; fix rank-level crashes. Every fix gets a regression test (as for D-1…D-7). |
| **Adaptive** | New dataset/profile (add a `Profile` in `data/schema.py`), new MPI library, new GPU generation, new Python/Numba versions. |
| **Perfective** | Performance work (see roadmap), new classifiers, dashboards. |
| **Preventive** | Re-run `pytest` and `benchmark` after any dependency upgrade; keep the defect log. |

## 2. Model life-cycle (concept drift)

Network traffic changes (new services, new attack tools), so the model must be maintained:

1. **Monitor** — weekly, sample alerts and benign flows and have an analyst label them;
   track precision and the false-positive rate. Watch the per-family counts produced by
   the MPI `reduce` for sudden shifts.
2. **Retrain** — `python -m cybershield train --data <new labelled folder>` (≈ 1 min for 300k flows).
3. **Validate** — `results/training_report.md` must still meet NFR-4 (F1 ≥ 0.95, FPR ≤ 2 %)
   before the new `models/cybershield_model.npz` replaces the old one.
4. **Roll back** — model files are self-contained `.npz` files; keep the previous one.

## 3. Operational checks
* `python -m cybershield info` after any installation change.
* Watch the per-window console line: `[MISS]` means a window exceeded the 1 s SLA;
  `imbalance` above ~1.5 means a few sources dominate traffic (e.g. a DDoS from few hosts).
* `bad_fields` in `results/*_summary.json` > 0 means the input format changed.

## 4. Known limitations and roadmap

| # | Improvement | Benefit |
|---|---|---|
| 1 | Write alerts in a background thread on rank 0 | Removes the largest serial part (20–30 ms/window) → better MPI scaling (Amdahl) |
| 2 | Parallel window reading (each rank reads its own byte range of the file, MPI-IO) | Removes the root reading bottleneck at many ranks |
| 3 | Overlap: read/scatter window *k+1* while classifying window *k* (non-blocking `Iscatter`) | Hides communication |
| 4 | Split very heavy sources across ranks (two-level hashing) | Bounds imbalance under single-source floods |
| 5 | Tensor-core / cuBLAS k-NN (`‖x‖² − 2x·r + ‖r‖²` as a GEMM on the GPU) | k-NN 10–50× faster on GPU |
| 6 | Online learning / periodic automatic retraining | Handles concept drift |
| 7 | Web dashboard over `alerts.jsonl` | Usability for administrators |

## 5. Version control and release
* Semantic versioning in `cybershield/__init__.py` (current 1.0.0).
* A release requires: all tests green, benchmark re-run, documents updated.

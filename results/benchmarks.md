# Benchmark results

Machine: Windows-11-10.0.26300-SP0, 8 logical CPUs, Numba threading layer **omp**, CUDA: no GPU, MPI runtime: no (LocalComm used)

Full run (15 windows), recorded before the final reorganisation of
the source files; the parallel kernels are unchanged. All times are best-of-N, measured round-robin (see `analysis/benchmark.py`).

## E1 — Parse + feature extraction (OpenMP), one 10,000-flow window

| Version | Time (ms) | Speed-up vs naive Python | Speed-up vs compiled serial |
|---|---|---|---|
| Naive Python (csv + float) | 387.3 | 1.0x | — |
| Compiled serial | 12.33 | 31x | 1.0x |
| OpenMP 1 thread(s) | 12.04 | 32x | 1.02x |
| OpenMP 2 thread(s) | 7.17 | 54x | 1.72x |
| OpenMP 4 thread(s) | 6.35 | 61x | 1.94x |
| OpenMP 8 thread(s) | 6.86 | 56x | 1.80x |

Same stage on a 100,000-flow batch (scaling study):

| Version | Time (ms) | Speed-up vs compiled serial |
|---|---|---|
| Compiled serial | 119.9 | 1.0x |
| OpenMP 1 thread(s) | 118.3 | 1.01x |
| OpenMP 2 thread(s) | 64.1 | 1.87x |
| OpenMP 4 thread(s) | 53.4 | 2.25x |
| OpenMP 8 thread(s) | 36.2 | 3.31x |

## E2 — Attack-counter reduction (20 M predictions)

| Version | Time (ms) | Speed-up |
|---|---|---|
| Serial | 53.93 | 1.0x |
| OpenMP 1 thread(s) | 34.57 | 1.56x |
| OpenMP 2 thread(s) | 22.18 | 2.43x |
| OpenMP 4 thread(s) | 22.62 | 2.38x |
| OpenMP 8 thread(s) | 20.89 | 2.58x |

Result identical to `np.bincount`: **True**

## E3 — Classification of 10,000 flows

| Backend | MLP (ms) | k-NN (ms) |
|---|---|---|
| NumPy / BLAS | 12.27 | 977.4 |
| OpenMP 1 thread(s) | 29.17 | 440.0 |
| OpenMP 2 thread(s) | 14.94 | 224.9 |
| OpenMP 4 thread(s) | 11.01 | 164.0 |
| OpenMP 8 thread(s) | 8.31 | 112.7 |
| CUDA | n/a | n/a |

> No NVIDIA GPU on this machine: the CUDA kernels were validated with the Numba CUDA simulator (tests/test_cuda_kernels.py), not timed.

## E4 — Full pipeline (MPI ranks x OpenMP threads per rank)

| Ranks | Threads/rank | Comm | Throughput (flows/s) | Mean latency (ms) | p95 latency (ms) | SLA met | Imbalance |
|---|---|---|---|---|---|---|---|
| 1 | 8 | serial | 87,048 | 94.4 | 101.7 | 100% | 1.00 |
| 2 | 4 | local | 88,121 | 92.3 | 99.9 | 100% | 1.02 |
| 4 | 2 | local | 130,427 | 61.7 | 81.3 | 100% | 1.03 |
| 8 | 1 | local | 108,768 | 76.1 | 86.6 | 100% | 1.07 |

Mean time per stage (ms per window, slowest rank):

| Ranks | partition | parse | features | classify | alerts | gather+reduce | write |
|---|---|---|---|---|---|---|---|
| 1 | 0.0 | 6.8 | 1.4 | 7.9 | 18.7 | 0.0 | 30.9 |
| 2 | 8.2 | 8.0 | 2.2 | 9.7 | 9.1 | 10.5 | 33.7 |
| 4 | 10.1 | 6.8 | 2.7 | 9.6 | 4.2 | 7.1 | 20.0 |
| 8 | 12.5 | 21.4 | 1.5 | 8.4 | 2.4 | 6.0 | 23.0 |

## E5 — Load balance of source-IP partitioning

| Ranks P | Mean imbalance (max/mean flows per rank) |
|---|---|
| 2 | 1.021 |
| 4 | 1.030 |
| 8 | 1.070 |
| 16 | 1.233 |

## Figures

![openmp_speedup.png](figures/openmp_speedup.png)
![feature_baselines.png](figures/feature_baselines.png)
![mpi_latency.png](figures/mpi_latency.png)
![mpi_throughput.png](figures/mpi_throughput.png)

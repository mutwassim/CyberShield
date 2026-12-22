# CyberShield

Network intrusion detection on live traffic with **OpenMP, MPI and CUDA**.
It reads network flows in windows of 10,000, classifies each flow as normal or
attack with k-NN, and writes alerts in under 1 second per window.

| Name | Roll number |
|---|---|
| Mutwassim Haider | 231988 |
| Abdul Basit | 232001 |
| Aashir Raja | 231964 |

## How it works

| Step | Technology | Code |
|---|---|---|
| 1. Read 10,000 flows and group them by source IP | process 0 | `src/main.c` |
| 2. Send each group to one process | MPI `Scatterv` | `src/main.c` |
| 3. Parse the lines and scale the features | OpenMP `parallel for` | `src/flow.c` |
| 4. Classify with k-NN | CUDA kernel, or OpenMP | `src/knn_gpu.cu`, `src/knn_cpu.c` |
| 5. Count the flows of each type | OpenMP `reduction` | `src/flow.c` |
| 6. Collect alerts and add up the counts | MPI `Gatherv`, `Reduce` | `src/main.c` |

## Results

200,000 real CIC-IDS2017 flows, Intel i5-12500H and NVIDIA RTX 3050 Laptop GPU:

| | |
|---|---|
| Time per 10,000 flows | 34.5 ms mean, 51.7 ms worst |
| Speed | 160,988 flows per second |
| Attack flows detected | 98.4 % (1.37 % false alarms, F1 0.965) |
| k-NN on the GPU | 49.4x faster than one CPU thread |

## Run it (Ubuntu 26.04 or WSL)

1. Download `GeneratedLabelledFlows.zip` of
   [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) and unzip it into
   `dataset/`, so that `dataset/TrafficLabelling/` holds 8 CSV files.
2. Install the tools once: `bash setup.sh`
3. Build, test and measure everything: `bash run_all.sh`

Run single parts by hand:

```bash
make && make test
mpirun -n 4 --bind-to none build/cybershield dataset/stream.csv gpu
tail -n +1 -f live.csv | mpirun -n 4 build/cybershield - gpu    # live traffic
```

Lines given as live traffic must use the CIC-IDS2017 columns, without a header line.

## Folders

```
prepare_data.py   makes stream.csv and train.csv from the dataset
src/              the program
tests/            unit tests
results/          log and measurements of the last run
submission/       report and presentation
dataset/          CIC-IDS2017 files (not in Git)
```

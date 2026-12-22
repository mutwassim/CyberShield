#!/bin/bash
# Builds the project, tests it and records every result in results/.
cd "$(dirname "$0")"
mkdir -p results
rm -f results/*.csv
exec > >(tee results/run_log.txt) 2>&1
set -e -o pipefail

CORES=$(nproc)
export PATH=$PATH:/usr/lib/wsl/lib          # where WSL keeps nvidia-smi
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# run <processes> <threads per process> <cpu|gpu>
run() {
    echo
    OMP_NUM_THREADS=$2 mpirun -n "$1" --bind-to none --map-by slot:OVERSUBSCRIBE build/cybershield dataset/stream.csv "$3"
}

echo "== Computer"
date
lscpu | grep "Model name"
echo "Logical cores: $CORES"
ompi_info --version | head -1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || echo "No NVIDIA GPU visible"

echo; echo "== Data"
[ -f dataset/stream.csv ] || python3 prepare_data.py
wc -l dataset/stream.csv dataset/train.csv

echo; echo "== Build and test"
make clean
if ! make all test; then
    echo "GPU VERSION FAILED: continuing with the CPU version only"
    make clean
    make all test NVCC=
fi

echo; echo "== Speed-up of each part"
build/benchmark

echo; echo "== Live input (flows arrive through a pipe)"
head -n 30000 dataset/stream.csv | OMP_NUM_THREADS=$(( (CORES + 3) / 4 )) \
    mpirun -n 4 --bind-to none --map-by slot:OVERSUBSCRIBE build/cybershield - cpu | grep -E "window|Latency"

echo; echo "== Full system"
echo "device,processes,threads,flows,flows_per_s,mean_ms,worst_ms,on_time,windows,balance,f1,share_ms,compute_ms,collect_ms,write_ms" > results/pipeline.csv

echo; echo "-- MPI only: 1 thread per process"
for p in 1 2 4 8; do
    run $p 1 cpu
    sort results/alerts.csv > /tmp/alerts_$p.txt
    cmp /tmp/alerts_1.txt /tmp/alerts_$p.txt      # stops here if they differ
    echo "Alerts are identical to the 1-process run"
done

echo; echo "-- MPI + OpenMP: all threads shared between the processes"
for p in 1 2 4 8; do
    run $p $(( (CORES + p - 1) / p )) cpu
done

if [ -f build/knn_gpu.o ]; then
    echo; echo "-- MPI + OpenMP + CUDA"
    for p in 1 2 4; do
        run $p $(( (CORES + p - 1) / p )) gpu
        sort results/alerts.csv > /tmp/alerts_gpu.txt
        echo "Alert lines that differ from the CPU run: $(diff /tmp/alerts_1.txt /tmp/alerts_gpu.txt | grep -c '^[<>]')"
    done
fi

echo; echo "ALL DONE"

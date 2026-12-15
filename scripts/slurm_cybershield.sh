#!/bin/bash
# SLURM job: hybrid MPI + OpenMP (+ CUDA) CyberShield run on an HPC cluster.
#   sbatch scripts/slurm_cybershield.sh
#SBATCH --job-name=cybershield
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2          # MPI ranks per node
#SBATCH --cpus-per-task=8            # OpenMP threads per rank
#SBATCH --gres=gpu:2                 # one GPU per rank (remove on CPU-only partitions)
#SBATCH --time=00:20:00
#SBATCH --output=results/slurm_%j.out

module load openmpi cuda python 2>/dev/null || true
source .venv/bin/activate 2>/dev/null || true

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_THREADING_LAYER=omp

python -m cybershield info
srun --mpi=pmix python -m cybershield distributed \
     --stream data/stream.csv --backend auto --threads "$SLURM_CPUS_PER_TASK"
srun --mpi=pmix python -m cybershield.parallel.selftest

#!/bin/bash
# Installs gcc, Open MPI and the CUDA compiler in Ubuntu 26.04 (WSL). Run once.
set -e
sudo apt-get update
sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev python3 wget

# Only the CUDA compiler and runtime, not the full toolkit (which is several GB).
# The GPU driver comes from Windows: never install a Linux GPU driver in WSL.
if [ ! -x /usr/local/cuda-13.4/bin/nvcc ]; then
    # CUDA 12.9 does not work with the compiler of Ubuntu 26.04
    sudo apt-get purge -y 'cuda-*' || true
    wget -O /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i /tmp/cuda-keyring.deb
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends cuda-nvcc-13-4 cuda-cudart-dev-13-4
    sudo apt-get clean
fi

# CUDA 13 needs Windows driver 580 or newer.
echo "GPU and driver version:"
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || echo "GPU not visible in WSL"
echo "Setup finished. Next: bash run_all.sh"

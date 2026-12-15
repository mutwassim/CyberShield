"""CyberShield — parallel & distributed network intrusion detection.

OpenMP  -> Numba prange (OpenMP threading layer): parsing, features, reductions
MPI     -> mpi4py (or the built-in LocalComm fallback): scatter by source IP, gather, reduce
CUDA    -> Numba CUDA kernels: k-NN and MLP batch inference
"""
__version__ = "1.0.0"

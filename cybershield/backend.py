"""Detection of the parallel back-ends available on this machine (constraint C1).

The system never *requires* a GPU or an MPI runtime: it checks what exists,
falls back gracefully, and always reports what it actually used
(``python -m cybershield info``).
"""
from __future__ import annotations

import os
import platform
from functools import cache


@cache
def openmp_info() -> dict:
    """Numba threading-layer information ('omp' means the OpenMP runtime is used)."""
    try:
        import numba
        from numba import njit, prange

        @njit(parallel=True)
        def _probe(n):                    # a tiny parallel loop starts the thread pool
            s = 0
            for i in prange(n):
                s += i
            return s

        _probe(16)
        layer = numba.threading_layer()
        return {"available": True, "threading_layer": layer, "is_openmp": layer == "omp",
                "threads": numba.get_num_threads(), "numba": numba.__version__}
    except Exception as exc:              # only without a working Numba installation
        return {"available": False, "error": str(exc)}


@cache
def cuda_info() -> dict:
    """CUDA availability. NUMBA_ENABLE_CUDASIM=1 selects the (CPU) CUDA simulator."""
    simulated = os.environ.get("NUMBA_ENABLE_CUDASIM", "0") == "1"
    try:
        from numba import cuda
        info = {"available": bool(cuda.is_available()), "simulator": simulated}
        if info["available"] and not simulated:
            dev = cuda.get_current_device()
            name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
            info.update(device=name, compute_capability=dev.compute_capability)
        return info
    except Exception as exc:
        return {"available": False, "simulator": simulated, "error": str(exc)}


@cache
def mpi_info() -> dict:
    """Whether mpi4py *and* an MPI runtime (MS-MPI, Open MPI, ...) can be loaded."""
    try:
        from mpi4py import MPI
        return {"available": True,
                "library": MPI.Get_library_version().strip().splitlines()[0],
                "world_size": MPI.COMM_WORLD.Get_size()}
    except Exception as exc:
        first_line = (str(exc).splitlines() or [type(exc).__name__])[0]
        return {"available": False, "error": first_line,
                "fallback": "LocalComm (multiprocessing message passing)"}


def resolve_backend(requested: str) -> str:
    """Turn 'auto' into a concrete backend; reject 'cuda' when there is no device."""
    if requested == "cuda" and not cuda_info()["available"]:
        raise RuntimeError("CUDA backend requested but no CUDA device is available "
                           "(set NUMBA_ENABLE_CUDASIM=1 to use the simulator).")
    if requested != "auto":
        return requested
    if cuda_info()["available"] and not cuda_info()["simulator"]:
        return "cuda"
    # On CPU the fused OpenMP kernels beat NumPy/BLAS for both classifiers
    # (results/benchmarks.md, experiment E3).
    return "omp"


def summary() -> dict:
    """Everything ``python -m cybershield info`` prints."""
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "openmp": openmp_info(),
            "cuda": cuda_info(), "mpi": mpi_info()}

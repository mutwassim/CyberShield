"""Validates the CUDA kernels without a GPU, using Numba's CUDA simulator.

The simulator must be enabled before numba is imported, so the check runs in a
fresh interpreter. The simulator executes every CUDA thread (including shared
memory and __syncthreads) in Python, so the problem is kept small; multiple
blocks and multiple shared-memory tiles are still exercised.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

SCRIPT = textwrap.dedent(r"""
    import sys, numpy as np
    sys.path.insert(0, sys.argv[2])
    from numba import cuda
    assert cuda.is_available()
    from cybershield.models.ids_model import IDSModel
    from cybershield.models.cuda_kernels import CudaClassifier, TILE
    from cybershield.data.loader import load_flows
    m = IDSModel.load(sys.argv[1])
    F = m.transform(load_flows(sys.argv[3]).Xraw[:70])      # 70 queries -> 3 blocks of 32
    m.knn_X, m.knn_y = m.knn_X[:2 * TILE + 17], m.knn_y[:2 * TILE + 17]   # 3 tiles
    m._cuda = CudaClassifier(threads_per_block=32)
    for clf in ("mlp", "knn"):
        pc, cc = m.predict(F, clf, "cuda")
        po, co = m.predict(F, clf, "omp")
        assert (pc == po).all(), clf
        assert np.abs(cc - co).max() < 1e-4, clf
    print("CUDA-SIM-OK")
""")


def test_cuda_kernels_in_simulator(model_cfg, stream_csv, tmp_path):
    script = tmp_path / "sim_check.py"
    script.write_text(SCRIPT)
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1")
    root = str(Path(__file__).resolve().parent.parent)
    r = subprocess.run([sys.executable, str(script), model_cfg.model_path, root,
                        str(stream_csv)], env=env, capture_output=True, text=True,
                       timeout=900)
    assert "CUDA-SIM-OK" in r.stdout, r.stdout + r.stderr

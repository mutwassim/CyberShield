"""SPMD self-test of the collectives (importable, so spawned ranks can run it).

    python -m cybershield.parallel.selftest            # LocalComm with 4 ranks
    mpiexec -n 4 python -m cybershield.parallel.selftest
"""
from __future__ import annotations

import sys

import numpy as np

from .comm import launch


def collectives_check(comm) -> dict:
    r, p = comm.rank, comm.size
    out = {}
    out["bcast"] = comm.bcast({"model": "w"} if r == 0 else None, root=0)
    out["scatter"] = comm.scatter([i * 10 for i in range(p)] if r == 0 else None, root=0)
    out["gather"] = comm.gather(r * r, root=0)
    out["reduce_arr"] = comm.reduce(np.arange(4, dtype=np.int64) * (r + 1), op="sum", root=0)
    out["reduce_max"] = comm.reduce(r, op="max", root=0)
    out["allreduce"] = comm.allreduce(r + 1, op="sum")
    comm.barrier()
    # every rank checks what it received
    assert out["bcast"] == {"model": "w"}
    assert out["scatter"] == r * 10
    assert out["allreduce"] == p * (p + 1) // 2
    allr = comm.gather(out["allreduce"], root=0)
    if r == 0:
        out["allreduce_all"] = allr
        out["size"] = p
        out["kind"] = comm.kind
    return out


def main(n: int = 4) -> int:
    res = launch(collectives_check, n)
    if not res:
        return 0
    p = res["size"]
    assert res["gather"] == [i * i for i in range(p)]
    assert res["reduce_arr"].tolist() == (np.arange(4) * sum(range(1, p + 1))).tolist()
    assert res["reduce_max"] == p - 1
    assert res["allreduce_all"] == [p * (p + 1) // 2] * p
    print(f"collectives OK on {p} ranks ({res['kind']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 4))

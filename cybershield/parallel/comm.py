"""Message-passing layer: mpi4py, or a faithful local fallback (FR-9, FR-10, C1).

All pipeline code talks to a ``Comm`` with the mpi4py lower-case collective API::

    comm.rank, comm.size
    comm.bcast(obj, root)           comm.scatter(seq, root)
    comm.gather(obj, root)          comm.reduce(obj, op, root)
    comm.allreduce(obj, op)         comm.barrier()

* ``MPIComm``   — thin wrapper over ``mpi4py.MPI.COMM_WORLD`` (real MPI: MS-MPI,
  Open MPI, MPICH, Intel MPI). NumPy arrays use the buffer-based ``Reduce``.
* ``LocalComm`` — *distributed-memory* processes (``multiprocessing``, spawn
  start method — no shared state) exchanging pickled messages through one
  inbox queue per rank. Collectives are built from point-to-point send/recv
  exactly as a textbook MPI implementation does (linear algorithms). This lets
  the very same SPMD program run on a laptop without an MPI runtime.
* ``SerialComm`` — size 1.

``launch(fn, nprocs, *args)`` runs ``fn(comm, *args)`` on every rank and
returns rank 0's result. Under ``mpiexec`` it uses the real MPI world.
"""
from __future__ import annotations

import multiprocessing as mp
import operator
import os
import queue
import time
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np

LIVENESS_CHECK_S = 1.0          # how often launch() checks that every rank is alive

_OPS = {"sum": operator.add, "max": np.maximum, "min": np.minimum}


def _fold(values: list, op: str):
    f = _OPS[op]
    acc = values[0]
    for v in values[1:]:
        acc = f(acc, v)
    return acc


class SerialComm:
    rank, size, kind = 0, 1, "serial"

    def bcast(self, obj, root=0): return obj
    def scatter(self, seq, root=0): return seq[0]
    def gather(self, obj, root=0): return [obj]
    def reduce(self, obj, op="sum", root=0): return obj
    def allreduce(self, obj, op="sum"): return obj
    def barrier(self): pass


class MPIComm:
    kind = "mpi"

    def __init__(self):
        from mpi4py import MPI
        self.MPI = MPI
        self.c = MPI.COMM_WORLD
        self.rank = self.c.Get_rank()
        self.size = self.c.Get_size()
        self._op = {"sum": MPI.SUM, "max": MPI.MAX, "min": MPI.MIN}

    def bcast(self, obj, root=0): return self.c.bcast(obj, root=root)
    def scatter(self, seq, root=0): return self.c.scatter(seq, root=root)
    def gather(self, obj, root=0): return self.c.gather(obj, root=root)

    def reduce(self, obj, op="sum", root=0):
        if isinstance(obj, np.ndarray):                       # buffer-based, no pickling
            out = np.empty_like(obj) if self.rank == root else None
            self.c.Reduce(np.ascontiguousarray(obj), out, op=self._op[op], root=root)
            return out
        return self.c.reduce(obj, op=self._op[op], root=root)

    def allreduce(self, obj, op="sum"):
        if isinstance(obj, np.ndarray):
            out = np.empty_like(obj)
            self.c.Allreduce(np.ascontiguousarray(obj), out, op=self._op[op])
            return out
        return self.c.allreduce(obj, op=self._op[op])

    def barrier(self): self.c.Barrier()


class LocalComm:
    """Point-to-point message passing between spawned processes + collectives."""
    kind = "local"

    def __init__(self, rank: int, size: int, inboxes: list):
        self.rank, self.size = rank, size
        self._inboxes = inboxes
        self._pending: dict[tuple[int, int], list] = {}
        self._seq = 0                       # collective sequence number -> message tag

    # -- point to point --------------------------------------------------------
    def send(self, obj: Any, dest: int, tag: int = 0) -> None:
        self._inboxes[dest].put((self.rank, tag, obj))

    def recv(self, source: int, tag: int = 0) -> Any:
        key = (source, tag)
        if self._pending.get(key):
            return self._pending[key].pop(0)
        while True:
            src, t, obj = self._inboxes[self.rank].get()
            if (src, t) == key:
                return obj
            self._pending.setdefault((src, t), []).append(obj)

    def _tag(self) -> int:
        self._seq += 1
        return -self._seq                   # negative tags reserved for collectives

    # -- collectives (linear algorithms rooted at `root`) ---------------------
    def bcast(self, obj=None, root: int = 0):
        tag = self._tag()
        if self.rank == root:
            for r in range(self.size):
                if r != root:
                    self.send(obj, r, tag)
            return obj
        return self.recv(root, tag)

    def scatter(self, seq=None, root: int = 0):
        tag = self._tag()
        if self.rank == root:
            assert len(seq) == self.size, "scatter needs one item per rank"
            for r in range(self.size):
                if r != root:
                    self.send(seq[r], r, tag)
            return seq[root]
        return self.recv(root, tag)

    def gather(self, obj, root: int = 0):
        tag = self._tag()
        if self.rank == root:
            out = [None] * self.size
            out[root] = obj
            for r in range(self.size):
                if r != root:
                    out[r] = self.recv(r, tag)
            return out
        self.send(obj, root, tag)
        return None

    def reduce(self, obj, op: str = "sum", root: int = 0):
        vals = self.gather(obj, root)
        return _fold(vals, op) if self.rank == root else None

    def allreduce(self, obj, op: str = "sum"):
        return self.bcast(self.reduce(obj, op, 0), 0)

    def barrier(self) -> None:
        self.allreduce(0)


# --------------------------------------------------------------------------
# launcher
# --------------------------------------------------------------------------
def mpi_world_size() -> int:
    """>1 only when started by mpiexec with a working MPI runtime."""
    if not any(k in os.environ for k in ("PMI_RANK", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE",
                                         "PMIX_RANK", "MPI_LOCALNRANKS", "MSMPI_RANK")):
        return 1
    try:
        from mpi4py import MPI
        return MPI.COMM_WORLD.Get_size()
    except Exception:
        return 1


def _rank_entry(fn, rank, size, inboxes, results, args):
    comm = LocalComm(rank, size, inboxes)
    try:
        out = fn(comm, *args)
        results.put(("ok", rank, out if rank == 0 else None))
    except BaseException:
        results.put(("error", rank, traceback.format_exc()))


def launch(fn: Callable, nprocs: int, *args, timeout: float | None = None):
    """Run ``fn(comm, *args)`` SPMD-style on ``nprocs`` ranks; return rank 0's value.

    Priority: real MPI world (mpiexec) > LocalComm processes > SerialComm.
    Raises RuntimeError if a rank fails or its process dies, and TimeoutError
    after ``timeout`` seconds (None = no limit)."""
    if mpi_world_size() > 1:
        comm = MPIComm()
        return fn(comm, *args)
    if nprocs <= 1:
        return fn(SerialComm(), *args)
    ctx = mp.get_context("spawn")
    inboxes = [ctx.Queue() for _ in range(nprocs)]
    results = ctx.Queue()
    procs = [ctx.Process(target=_rank_entry, args=(fn, r, nprocs, inboxes, results, args),
                         name=f"rank{r}") for r in range(nprocs)]
    for p in procs:
        p.start()
    value = None
    waiting = set(range(nprocs))                    # ranks that have not reported yet
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        while waiting:
            # A process killed by the OS (e.g. out of memory) never reports, and the
            # other ranks would wait for it forever, so look for dead ranks while
            # waiting (defect D-8). Checked *before* the get: a rank that reported
            # and then exited still has its message in the queue.
            dead = [r for r in waiting if procs[r].exitcode is not None]
            try:
                status, rank, payload = results.get(timeout=LIVENESS_CHECK_S)
            except queue.Empty:
                if dead:
                    codes = {r: procs[r].exitcode for r in dead}
                    raise RuntimeError(f"rank(s) died without a result, exit codes {codes}"
                                       " (out of memory?)") from None
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("distributed run timed out") from None
                continue
            if status == "error":
                raise RuntimeError(f"rank {rank} failed:\n{payload}")
            if rank == 0:
                value = payload
            waiting.discard(rank)
    finally:
        for p in procs:
            p.join(timeout=0.1 if waiting else 5)
            if p.is_alive():
                p.terminate()
    return value

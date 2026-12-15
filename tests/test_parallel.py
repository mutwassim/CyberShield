import os

import numpy as np
import pytest

from cybershield.features.parser import hash_sources, split_lines, to_buffer
from cybershield.parallel.comm import LocalComm, SerialComm, launch
from cybershield.parallel.partition import bucket, imbalance, owners
from cybershield.parallel.selftest import collectives_check
from cybershield.parallel.selftest import main as selftest_main


@pytest.mark.parametrize("n", [2, 3, 4])
def test_localcomm_collectives(n):
    assert selftest_main(n) == 0


def test_serialcomm_collectives():
    out = collectives_check(SerialComm())
    assert out["gather"] == [0] and out["allreduce"] == 1


def test_localcomm_message_matching_out_of_order():
    """recv() must buffer messages that arrive for a later tag/source."""
    import queue
    inboxes = [queue.Queue(), queue.Queue()]
    a, b = LocalComm(0, 2, inboxes), LocalComm(1, 2, inboxes)
    b.send("second", 0, tag=2)
    b.send("first", 0, tag=1)
    assert a.recv(1, tag=1) == "first"
    assert a.recv(1, tag=2) == "second"


def _boom(comm):
    if comm.rank == 1:
        raise ValueError("rank 1 exploded")
    return comm.bcast(1)


def test_launch_propagates_rank_errors():
    with pytest.raises(RuntimeError, match="rank 1 failed"):
        launch(_boom, 2, timeout=120)


def _die(comm):
    if comm.rank == 1:
        os._exit(9)                                   # like a process killed by the OS
    return comm.recv(1)                               # would wait forever


def test_launch_detects_dead_rank():
    """Defect D-8: a killed rank must raise an error, not hang the whole run."""
    with pytest.raises(RuntimeError, match="died without a result"):
        launch(_die, 2, timeout=120)


def test_owners_deterministic_and_by_ip():
    raw = b"x,10.0.0.1\ny,10.0.0.2\nz,10.0.0.1\nw,10.0.0.9\n"
    buf = to_buffer(raw)
    s, e = split_lines(buf, skip_headers=False)
    h = hash_sources(buf, s, e, 1)
    o = owners(h, 4)
    assert o[0] == o[2]                                 # same source IP -> same rank
    assert ((o >= 0) & (o < 4)).all()
    np.testing.assert_array_equal(o, owners(hash_sources(buf, s, e, 1), 4))


def test_bucket_preserves_every_flow():
    lines = [f"{i},10.0.{i % 7}.{i % 13}".encode() for i in range(500)]
    buf = to_buffer(b"\n".join(lines) + b"\n")
    s, e = split_lines(buf, skip_headers=False)
    o = owners(hash_sources(buf, s, e, 1), 3)
    parts = bucket(buf, s, e, o, 3, base_index=1000)
    idx = np.sort(np.concatenate([p[1] for p in parts]))
    np.testing.assert_array_equal(idx, np.arange(1000, 1500))
    for rb, gi in parts:
        got = bytes(rb).split(b"\n")[:-1]
        assert got == [lines[i - 1000] for i in gi]


def test_imbalance():
    assert imbalance([10, 10, 10]) == 1.0
    assert imbalance([30, 0, 0]) == 3.0

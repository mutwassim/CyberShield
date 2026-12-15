"""Flow sources (FR-13): replay a CSV file as live traffic, or follow a growing CSV.

On a gateway, CICFlowMeter appends finished flows to a CSV file. With
``follow=True`` the stream tails that file (like ``tail -f``) and emits a window
as soon as ``window`` flows have arrived — or a partial window after
``idle_timeout`` seconds of silence, so alerts are never held back on a quiet
network.
"""
from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path


class FlowStream:
    """Iterates over windows of raw CSV lines: (window_id, bytes, n_lines, release_time).

    ``release_time`` is the moment the window became complete; the pipeline
    measures each window's latency from that moment.
    """

    def __init__(self, path: str | Path, window: int = 10_000, rate: float | None = None,
                 follow: bool = False, max_windows: int | None = None,
                 idle_timeout: float = 2.0, poll: float = 0.1):
        self.path = Path(path)
        self.window = window              # flows per window
        self.rate = rate                  # replay speed in flows/s (None = no limit)
        self.follow = follow              # keep waiting for new lines at end of file
        self.max_windows = max_windows
        self.idle_timeout = idle_timeout  # follow mode: flush a partial window after this
        self.poll = poll                  # follow mode: sleep between end-of-file checks
        with open(self.path, "rb") as f:
            self.header = f.readline().decode("utf-8", "replace").rstrip("\r\n")

    def __iter__(self) -> Iterator[tuple[int, bytes, int, float]]:
        t_start = time.perf_counter()
        consumed = 0
        with open(self.path, "rb") as f:
            f.readline()                                  # skip the header
            window_id = 0
            while self.max_windows is None or window_id < self.max_windows:
                lines = self._next_lines(f)
                if not lines:
                    return
                consumed += len(lines)
                if self.rate:                             # pretend flows arrive at `rate`
                    wait = t_start + consumed / self.rate - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                yield window_id, b"".join(lines), len(lines), time.perf_counter()
                window_id += 1
                if len(lines) < self.window and not self.follow:
                    return                                # last, partial window of a file

    def _next_lines(self, f) -> list[bytes]:
        """Read up to ``window`` complete lines from the open file."""
        lines: list[bytes] = []
        last_data = time.perf_counter()
        while len(lines) < self.window:
            line = f.readline()
            unfinished = self.follow and line and not line.endswith(b"\n")
            if unfinished:                                # writer is mid-line:
                f.seek(-len(line), os.SEEK_CUR)           # rewind, re-read it later
            if not line or unfinished:                    # end of file (for now)
                if not self.follow:
                    break
                if lines and time.perf_counter() - last_data > self.idle_timeout:
                    break                                 # quiet network: flush early
                time.sleep(self.poll)
                continue
            lines.append(line)
            last_data = time.perf_counter()
        return lines

"""Simulates CICFlowMeter on a campus gateway: appends flow records to a CSV at a
given rate, so that `python -m cybershield detect --follow` can be demonstrated live.

    terminal 1:  python scripts/gateway_simulator.py --rate 15000 --out data/live.csv
    terminal 2:  python -m cybershield detect --stream data/live.csv --follow
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(ROOT / "data" / "stream.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "live.csv"))
    ap.add_argument("--rate", type=float, default=15_000, help="flows per second")
    ap.add_argument("--seconds", type=float, default=60)
    a = ap.parse_args()
    with open(a.source, "rb") as src, open(a.out, "wb") as out:
        out.write(src.readline())                       # header first
        out.flush()
        t0, sent, batch = time.perf_counter(), 0, max(1, int(a.rate / 20))
        while time.perf_counter() - t0 < a.seconds:
            lines = [src.readline() for _ in range(batch)]
            lines = [line for line in lines if line]
            if not lines:
                src.seek(0)
                src.readline()
                continue
            out.write(b"".join(lines))
            out.flush()
            sent += len(lines)
            wait = t0 + sent / a.rate - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
    print(f"wrote {sent:,} flows in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()

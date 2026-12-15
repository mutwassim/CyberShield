"""Synthetic CIC-IDS2017-schema traffic generator (constraint C3).

The real CIC-IDS2017 dataset is ~8 GB and not always available, so this module
creates flows with *the same column names, label strings and data quirks*
(``Infinity``/``NaN`` rates for zero-duration flows, leading spaces in the
header) and with per-family statistical signatures modelled on the published
dataset description:

* DoS (Hulk/slowloris...): long, slow flows, small requests, large responses
* DDoS (LOIC): many sources -> one web server, short bursts
* PortScan: 1-2 packet flows, SYN/RST flags, random destination ports
* BruteForce: FTP/SSH login loops, many small PSH packets
* WebAttack: HTTP flows with large request payloads
* Bot: periodic beacons to port 8080 from a few infected hosts
* Other (Infiltration): benign-looking flows to unusual ports

Because the parser is name-driven, the real CSV files can be used unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol",
    "Timestamp", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
    "Flow IAT Min", "Fwd IAT Mean", "Bwd IAT Mean", "Fwd Header Length", "Bwd Header Length",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "Active Mean", "Idle Mean", "Label",
]

# family: share, labels, src-pool (prefix, size), dst ports, duration (log-mean, log-sd, P(zero)),
#         fwd/bwd packet poisson means, fwd/bwd bytes per packet (log-mean, log-sd),
#         flag probabilities (fin, syn, rst, psh, ack), init windows fwd/bwd
FAMILY_SPEC = {
    "BENIGN": dict(share=0.76, labels=["BENIGN"], src=("192.168.10", 1500),
                   ports=[80, 443, 443, 443, 53, 53, 22, 123, 8080, 3389, 25, 993],
                   dur=(11.5, 2.6, 0.01), pk=(8.0, 9.0), by=((4.6, 1.0), (6.0, 1.3)),
                   flags=(0.35, 0.30, 0.05, 0.45, 0.60),
                   win=([8192, 29200, 65535, 256, -1, 1024], [-1, 0, 235, 28960, 65160, 2053])),
    "DoS": dict(share=0.08, labels=["DoS Hulk", "DoS Hulk", "DoS GoldenEye", "DoS slowloris",
                                    "DoS Slowhttptest"],
                src=("172.16.0", 4), ports=[80],
                dur=(15.0, 1.4, 0.0), pk=(5.0, 4.0), by=((4.0, 0.9), (7.6, 0.4)),
                flags=(0.15, 0.05, 0.02, 0.85, 0.95), win=([29200, 251], [235, 28960])),
    "DDoS": dict(share=0.06, labels=["DDoS"], src=("172.16.1", 250), ports=[80],
                 dur=(13.5, 1.2, 0.0), pk=(3.0, 3.0), by=((2.0, 0.6), (8.0, 0.25)),
                 flags=(0.05, 0.02, 0.01, 0.95, 0.98), win=([8192, 256], [229, 237])),
    "PortScan": dict(share=0.05, labels=["PortScan"], src=("172.16.2", 3), ports=None,
                     dur=(4.0, 1.0, 0.15), pk=(0.05, 0.6), by=((0.3, 0.3), (0.5, 0.5)),
                     flags=(0.01, 0.92, 0.65, 0.02, 0.10), win=([1024, 29200, 2048], [0, -1])),
    "BruteForce": dict(share=0.02, labels=["FTP-Patator", "SSH-Patator"], src=("172.16.3", 4),
                       ports=None, dur=(15.2, 0.6, 0.0), pk=(11.0, 15.0),
                       by=((3.3, 0.3), (3.8, 0.4)), flags=(0.90, 0.85, 0.05, 0.98, 0.99),
                       win=([29200], [227, 243])),
    "WebAttack": dict(share=0.015, labels=["Web Attack – Brute Force", "Web Attack – XSS",
                                           "Web Attack – Sql Injection"],
                      src=("172.16.4", 3), ports=[80], dur=(15.4, 0.7, 0.0), pk=(14.0, 9.0),
                      by=((6.1, 0.35), (6.6, 0.4)), flags=(0.80, 0.70, 0.05, 0.95, 0.99),
                      win=([29200], [28960])),
    "Bot": dict(share=0.01, labels=["Bot"], src=("192.168.10", 12), ports=[8080],
                dur=(11.0, 0.8, 0.0), pk=(3.0, 2.0), by=((5.0, 0.3), (4.5, 0.3)),
                flags=(0.50, 0.30, 0.05, 0.80, 0.90), win=([8192], [237])),
    "Other": dict(share=0.005, labels=["Infiltration"], src=("192.168.10", 6), ports=[444, 4444],
                  dur=(14.0, 1.5, 0.0), pk=(20.0, 25.0), by=((5.5, 0.8), (6.5, 0.8)),
                  flags=(0.50, 0.50, 0.10, 0.70, 0.90), win=([8192, 65535], [0, 1024])),
}


def _family_frame(name: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    s = FAMILY_SPEC[name]
    # --- addressing ------------------------------------------------------------
    prefix, pool = s["src"]
    host = rng.integers(2, 2 + pool, n)
    if pool > 250:                                  # spread big pools over two octets
        src = [f"{prefix[:-2]}.{1 + h // 250}.{h % 250 + 1}" for h in host]
    else:
        src = [f"{prefix}.{h}" for h in host]
    labels = rng.choice(s["labels"], n)
    if s["ports"] is None:
        if name == "PortScan":
            dport = rng.integers(1, 65536, n)
        else:  # BruteForce: port follows the tool
            dport = np.where(np.char.startswith(labels.astype(str), "FTP"), 21, 22)
    else:
        dport = rng.choice(s["ports"], n)
    if name == "BENIGN":                             # many external servers
        dst = np.array([f"{a}.{b}.{c}.{d}" for a, b, c, d in
                        rng.integers(1, 255, (n, 4))])
    else:                                            # the attacked campus web server
        dst = np.full(n, "192.168.10.50")
    sport = rng.integers(1024, 65536, n)
    proto = np.where(np.isin(dport, (53, 123)), 17, 6)      # DNS/NTP over UDP, rest TCP

    # --- volumes ------------------------------------------------------------------
    mu, sd, pzero = s["dur"]
    dur = np.exp(rng.normal(mu, sd, n)).astype(np.int64)
    dur[rng.random(n) < pzero] = 0
    fwd = 1 + rng.poisson(s["pk"][0], n)
    bwd = rng.poisson(s["pk"][1], n)
    (fm, fs), (bm, bs) = s["by"]
    fseg = np.exp(rng.normal(fm, fs, n))
    bseg = np.exp(rng.normal(bm, bs, n))
    if name == "PortScan":
        fseg = np.where(rng.random(n) < 0.8, 0.0, fseg)
        bseg = np.where(rng.random(n) < 0.8, 0.0, bseg)
    tot_f = np.round(fwd * fseg).astype(np.int64)
    tot_b = np.round(bwd * bseg).astype(np.int64)
    f_mean = tot_f / fwd
    b_mean = np.where(bwd > 0, tot_b / np.maximum(bwd, 1), 0.0)
    f_max = np.round(f_mean * (1 + rng.exponential(0.6, n)))
    b_max = np.round(b_mean * (1 + rng.exponential(0.6, n)))
    f_min = np.round(f_mean * rng.random(n) * 0.5)
    b_min = np.round(b_mean * rng.random(n) * 0.5)

    with np.errstate(divide="ignore", invalid="ignore"):
        bytes_s = (tot_f + tot_b) / (dur / 1e6)      # 0-duration -> inf, 0/0 -> NaN (as CIC)
        pkts_s = (fwd + bwd) / (dur / 1e6)
    npk = fwd + bwd
    iat_mean = dur / np.maximum(npk - 1, 1)
    iat_std = iat_mean * rng.gamma(1.5, 0.6, n)
    iat_max = iat_mean + iat_std * rng.uniform(1.0, 3.0, n)
    iat_min = iat_mean * rng.random(n) * 0.3
    fwd_iat = np.where(fwd > 1, dur / np.maximum(fwd - 1, 1), 0.0)
    bwd_iat = np.where(bwd > 1, dur / np.maximum(bwd - 1, 1), 0.0)

    pf, psyn, prst, ppsh, pack = s["flags"]
    flags = [(rng.random(n) < p).astype(np.int64) for p in (pf, psyn, prst, ppsh, pack)]
    win_f = rng.choice(s["win"][0], n)
    win_b = rng.choice(s["win"][1], n)

    flow_id = [f"{a}-{b}-{c}-{d}-{e}"
               for a, b, c, d, e in zip(src, dst, sport, dport, proto, strict=True)]
    minute = rng.integers(0, 60 * 8, n)
    ts = [f"7/7/2017 {9 + m // 60}:{m % 60:02d}" for m in minute]

    return pd.DataFrame({
        "Flow ID": flow_id, "Source IP": src, "Source Port": sport, "Destination IP": dst,
        "Destination Port": dport, "Protocol": proto, "Timestamp": ts,
        "Flow Duration": dur, "Total Fwd Packets": fwd, "Total Backward Packets": bwd,
        "Total Length of Fwd Packets": tot_f, "Total Length of Bwd Packets": tot_b,
        "Fwd Packet Length Max": f_max, "Fwd Packet Length Min": f_min,
        "Fwd Packet Length Mean": np.round(f_mean, 3),
        "Bwd Packet Length Max": b_max, "Bwd Packet Length Min": b_min,
        "Bwd Packet Length Mean": np.round(b_mean, 3),
        "Flow Bytes/s": bytes_s, "Flow Packets/s": pkts_s,
        "Flow IAT Mean": np.round(iat_mean, 3), "Flow IAT Std": np.round(iat_std, 3),
        "Flow IAT Max": np.round(iat_max), "Flow IAT Min": np.round(iat_min),
        "Fwd IAT Mean": np.round(fwd_iat, 3), "Bwd IAT Mean": np.round(bwd_iat, 3),
        "Fwd Header Length": fwd * 32, "Bwd Header Length": bwd * 32,
        "FIN Flag Count": flags[0], "SYN Flag Count": flags[1], "RST Flag Count": flags[2],
        "PSH Flag Count": flags[3], "ACK Flag Count": flags[4], "URG Flag Count": 0,
        "Down/Up Ratio": bwd // fwd, "Average Packet Size": np.round((tot_f + tot_b) / npk, 3),
        "Init_Win_bytes_forward": win_f, "Init_Win_bytes_backward": win_b,
        "Active Mean": 0, "Idle Mean": 0, "Label": labels,
    })


def generate(n_rows: int, seed: int = 42, attack_scale: float = 1.0) -> pd.DataFrame:
    """Generate ``n_rows`` flows. ``attack_scale`` multiplies all attack shares."""
    rng = np.random.default_rng(seed)
    shares = {k: v["share"] * (attack_scale if k != "BENIGN" else 1.0)
              for k, v in FAMILY_SPEC.items()}
    attack = sum(v for k, v in shares.items() if k != "BENIGN")
    shares["BENIGN"] = max(0.0, 1.0 - attack)
    counts = {k: int(round(v * n_rows)) for k, v in shares.items()}
    counts["BENIGN"] += n_rows - sum(counts.values())
    frames = [_family_frame(k, c, rng) for k, c in counts.items() if c > 0]
    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _fmt(col: pd.Series) -> pd.Series:
    """Format float columns like CICFlowMeter (Infinity / NaN, no trailing .0)."""
    v = col.to_numpy(dtype=np.float64)
    out = np.char.mod("%.10g", np.nan_to_num(v, nan=0.0, posinf=0.0)).astype(object)
    out[np.isposinf(v)] = "Infinity"
    out[np.isnan(v)] = "NaN"
    return pd.Series(out, index=col.index)


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Write the frame in CIC-IDS2017 style (header with ', ' separators)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = _fmt(df[c])
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(", ".join(COLUMNS) + "\n")         # leading spaces, exactly like CIC
        df[COLUMNS].to_csv(f, header=False, index=False, lineterminator="\n")
    return path

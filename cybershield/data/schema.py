"""Dataset schemas: column names, feature profiles and label -> family mapping.

Supports CIC-IDS2017 (both the *TrafficLabelling* files, which contain the
source IP, and the *MachineLearningCVE* files, which do not) and CICIoT2023.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# Attack families (model classes)
# --------------------------------------------------------------------------
FAMILIES: list[str] = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce",
                       "WebAttack", "Bot", "Other"]
N_FAMILIES = len(FAMILIES)
BENIGN = 0

_EXACT = {
    # CIC-IDS2017
    "benign": 0,
    "dos hulk": 1, "dos goldeneye": 1, "dos slowloris": 1, "dos slowhttptest": 1,
    "heartbleed": 1,
    "ddos": 2,
    "portscan": 3,
    "ftp-patator": 4, "ssh-patator": 4,
    "bot": 6,
    "infiltration": 7,
    # CICIoT2023
    "benigntraffic": 0,
    "dictionarybruteforce": 4,
    "sqlinjection": 5, "xss": 5, "commandinjection": 5, "backdoor_malware": 5,
    "uploading_attack": 5, "browserhijacking": 5,
}
_PREFIX = [("web attack", 5), ("ddos", 2), ("mirai", 2), ("dos", 1),
           ("recon", 3), ("vulnerabilityscan", 3), ("bot", 6)]


def label_to_family(label: str) -> int:
    """Map a raw dataset label (any of the CIC spellings) to a family id."""
    s = label.strip().strip('"').lower().replace("�", "-").replace("–", "-")
    if s in _EXACT:
        return _EXACT[s]
    for prefix, fam in _PREFIX:
        if s.startswith(prefix):
            return fam
    return 7  # Other


# --------------------------------------------------------------------------
# Feature profiles
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Profile:
    name: str
    raw_features: tuple[str, ...]
    ratios: tuple[tuple[str, str, str], ...] = ()      # (name, numerator, denominator)
    src_ip: str | None = None
    dst_port: str | None = None
    label: str = "Label"

    @property
    def feature_names(self) -> list[str]:
        return list(self.raw_features) + [r[0] for r in self.ratios]

    @property
    def n_features(self) -> int:
        return len(self.raw_features) + len(self.ratios)


CIC_IDS2017 = Profile(
    name="cic-ids2017",
    raw_features=(
        "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Total Length of Fwd Packets", "Total Length of Bwd Packets",
        "Fwd Packet Length Max", "Fwd Packet Length Mean",
        "Bwd Packet Length Max", "Bwd Packet Length Mean",
        "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
        "Fwd IAT Mean", "Bwd IAT Mean",
        "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
        "ACK Flag Count", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    ),
    ratios=(
        ("Fwd/Bwd Packets", "Total Fwd Packets", "Total Backward Packets"),
        ("Fwd Bytes/Packet", "Total Length of Fwd Packets", "Total Fwd Packets"),
        ("Bwd Bytes/Packet", "Total Length of Bwd Packets", "Total Backward Packets"),
        ("SYN/ACK Flags", "SYN Flag Count", "ACK Flag Count"),
    ),
    src_ip="Source IP",
    dst_port="Destination Port",
    label="Label",
)

CIC_IOT2023 = Profile(
    name="ciciot2023",
    raw_features=(
        "flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate",
        "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
        "ack_flag_number", "ece_flag_number", "cwr_flag_number",
        "ack_count", "syn_count", "fin_count", "urg_count", "rst_count",
        "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP",
        "DHCP", "ARP", "ICMP", "IPv", "LLC",
        "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number",
        "Magnitue", "Radius", "Covariance", "Variance", "Weight",
    ),
    ratios=(("SYN/ACK count", "syn_count", "ack_count"),),
    src_ip=None,          # CICIoT2023 CSVs carry no IP -> line hash is used for partitioning
    dst_port=None,
    label="label",
)

PROFILES = {p.name: p for p in (CIC_IDS2017, CIC_IOT2023)}


def get_profile(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {list(PROFILES)}") from None


@dataclass
class ColumnMap:
    """Positions of the needed columns inside one particular CSV header."""
    header: list[str]
    col_map: np.ndarray            # CSV column index -> raw feature slot (or -1)
    src_col: int                   # -1 if absent
    label_col: int                 # -1 if absent
    dst_port_slot: int             # raw-feature slot of the destination port (or -1)
    ratio_num: np.ndarray          # raw-feature slots
    ratio_den: np.ndarray
    n_raw: int
    missing: list[str] = field(default_factory=list)


def build_column_map(header_line: str, profile: Profile) -> ColumnMap:
    """Build the column map for a CSV header line (names are whitespace-normalised)."""
    header = [h.strip().strip('"') for h in header_line.strip().split(",")]
    index: dict[str, int] = {}
    for i, h in enumerate(header):
        index.setdefault(h, i)          # CIC has a duplicated 'Fwd Header Length'
    col_map = np.full(len(header), -1, dtype=np.int64)
    missing = []
    for slot, name in enumerate(profile.raw_features):
        if name in index:
            col_map[index[name]] = slot
        else:
            missing.append(name)
    if len(missing) == len(profile.raw_features):
        raise ValueError(f"CSV header does not match profile {profile.name!r}")
    slot_of = {n: i for i, n in enumerate(profile.raw_features)}
    ratio_num = np.array([slot_of[r[1]] for r in profile.ratios], dtype=np.int64)
    ratio_den = np.array([slot_of[r[2]] for r in profile.ratios], dtype=np.int64)
    src_col = index.get(profile.src_ip, -1) if profile.src_ip else -1
    label_col = index.get(profile.label, -1)
    dst_slot = slot_of.get(profile.dst_port, -1) if profile.dst_port else -1
    return ColumnMap(header, col_map, src_col, label_col, dst_slot,
                     ratio_num, ratio_den, len(profile.raw_features), missing)

"""Builds two small files from the CIC-IDS2017 CSV files.

dataset/stream.csv : 200,000 random flows, kept in time order (the "live" traffic)
dataset/train.csv  : about 20,000 other flows that the k-NN learns from
No flow is used in both files.
"""
import random

FOLDER = "dataset/TrafficLabelling/"
FILES = [                                   # in the order they were recorded
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]
STREAM_FLOWS = 200_000
NORMAL_FLOWS = 15_000                       # normal flows in train.csv
ATTACK_FLOWS = 500                          # at most this many of each attack label

random.seed(42)                             # same files every time


def read_flows():
    """Yield every non-empty data line as bytes."""
    for name in FILES:
        with open(FOLDER + name, "rb") as f:
            f.readline()                    # skip the header
            for line in f:
                if not line.startswith(b","):   # one file has 288,602 empty rows
                    yield line


# Pass 1: choose the stream, and group the remaining line numbers by label.
labels = [line.strip().rsplit(b",", 1)[1] for line in read_flows()]
stream = set(random.sample(range(len(labels)), STREAM_FLOWS))
groups = {}
for number, label in enumerate(labels):
    if number not in stream:
        groups.setdefault(label, []).append(number)

train = set()
for label, numbers in groups.items():
    limit = NORMAL_FLOWS if label == b"BENIGN" else ATTACK_FLOWS
    train.update(random.sample(numbers, min(limit, len(numbers))))

# Pass 2: collect the chosen lines and write the two files.
stream_lines, train_lines = [], []
for number, line in enumerate(read_flows()):
    if number in stream:
        stream_lines.append(line)
    elif number in train:
        train_lines.append(line)

with open("dataset/stream.csv", "wb") as f:
    f.write(b"".join(stream_lines))
with open("dataset/train.csv", "wb") as f:
    f.write(b"".join(train_lines))

print(f"{len(labels):,} flows read, {len(stream):,} for the stream, {len(train):,} for training")

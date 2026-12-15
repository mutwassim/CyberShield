import pytest

from cybershield.data import synthetic
from cybershield.data.schema import (
    CIC_IDS2017,
    CIC_IOT2023,
    FAMILIES,
    build_column_map,
    get_profile,
    label_to_family,
)


@pytest.mark.parametrize("label,fam", [
    ("BENIGN", "BENIGN"), (" DoS Hulk", "DoS"), ("DoS slowloris", "DoS"),
    ("Heartbleed", "DoS"), ("DDoS", "DDoS"), ("PortScan", "PortScan"),
    ("FTP-Patator", "BruteForce"), ("SSH-Patator", "BruteForce"),
    ("Web Attack – Brute Force", "WebAttack"), ("Web Attack � XSS", "WebAttack"),
    ("Web Attack – Sql Injection", "WebAttack"), ("Bot", "Bot"), ("Infiltration", "Other"),
    ("BenignTraffic", "BENIGN"), ("DDoS-ICMP_Flood", "DDoS"), ("Mirai-greeth_flood", "DDoS"),
    ("DoS-SYN_Flood", "DoS"), ("Recon-PortScan", "PortScan"),
    ("DictionaryBruteForce", "BruteForce"), ("SqlInjection", "WebAttack"),
    ("MITM-ArpSpoofing", "Other"), ("something new", "Other"),
])
def test_label_to_family(label, fam):
    assert FAMILIES[label_to_family(label)] == fam


def test_generator_schema_and_classes():
    df = synthetic.generate(4000, seed=1)
    assert list(df.columns) == synthetic.COLUMNS
    assert len(df) == 4000
    fams = {FAMILIES[label_to_family(s)] for s in df["Label"].unique()}
    assert fams == set(FAMILIES)                       # all 8 families present
    assert (df["Label"] == "BENIGN").mean() > 0.6


def test_generator_reproducible():
    a = synthetic.generate(500, seed=3)
    b = synthetic.generate(500, seed=3)
    assert a.equals(b)


def test_csv_has_cic_quirks(tmp_path):
    p = synthetic.write_csv(synthetic.generate(3000, seed=2), tmp_path / "x.csv")
    text = p.read_text(encoding="utf-8")
    header = text.splitlines()[0]
    assert ", Source IP," in header                    # leading spaces like CIC
    assert "Infinity" in text                          # zero-duration flows


def test_column_map_handles_spaces_and_duplicates():
    header = "Flow ID, Source IP, Destination Port, Flow Duration, Fwd Header Length, " \
             "Fwd Header Length, Total Fwd Packets, Label"
    cm = build_column_map(header, CIC_IDS2017)
    assert cm.src_col == 1 and cm.label_col == 7
    assert cm.col_map[2] == CIC_IDS2017.raw_features.index("Destination Port")
    assert "Flow Bytes/s" in cm.missing                # missing columns are reported


def test_column_map_rejects_foreign_header():
    with pytest.raises(ValueError):
        build_column_map("a,b,c", CIC_IDS2017)


def test_profiles():
    assert get_profile("ciciot2023") is CIC_IOT2023
    assert CIC_IDS2017.n_features == 28
    with pytest.raises(ValueError):
        get_profile("nope")

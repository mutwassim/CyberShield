import json
import threading
import time

import numpy as np

from cybershield.cli import main as cli_main
from cybershield.parallel.comm import SerialComm, launch
from cybershield.pipeline.alerts import SourceTracker, build_alerts
from cybershield.pipeline.runner import run_pipeline
from cybershield.pipeline.stream import FlowStream


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _cfg(model_cfg, path, **kw):
    d = model_cfg.to_dict()
    d.update(alerts_path=str(path), **kw)
    return d


def test_stream_windows(stream_csv):
    wins = list(FlowStream(stream_csv, window=1200))
    assert [w[2] for w in wins] == [1200, 1200, 1200, 1200, 200]
    assert wins[0][1].count(b"\n") == 1200


def test_stream_rate_limit(stream_csv):
    t = time.perf_counter()
    list(FlowStream(stream_csv, window=1000, rate=20_000, max_windows=3))
    assert time.perf_counter() - t >= 0.14            # 3000 flows at 20k flows/s


def test_stream_follow_mode(tmp_path, stream_csv):
    """Live mode: a writer appends flows (with a half-written line) while we read."""
    lines = stream_csv.read_bytes().split(b"\n")
    live = tmp_path / "live.csv"
    live.write_bytes(lines[0] + b"\n")

    def writer():
        with open(live, "ab") as f:
            for i in range(1, 251):
                if i == 100:                          # split one line in two writes
                    f.write(lines[i][:10])
                    f.flush()
                    time.sleep(0.05)
                    f.write(lines[i][10:] + b"\n")
                else:
                    f.write(lines[i] + b"\n")
                f.flush()
                if i % 50 == 0:
                    time.sleep(0.05)

    th = threading.Thread(target=writer)
    th.start()
    got = list(FlowStream(live, window=100, follow=True, max_windows=3, idle_timeout=0.5,
                          poll=0.02))
    th.join()
    assert [w[2] for w in got] == [100, 100, 50]
    assert b"".join(w[1] for w in got) == b"\n".join(lines[1:251]) + b"\n"


def test_source_tracker_escalation():
    t = SourceTracker(escalate_after=3)
    run = t.update(np.array([7, 7, 8, 7], dtype=np.uint32))
    assert run.tolist() == [1, 2, 1, 3]
    al = build_alerts(0, 0, np.arange(4), ["a", "a", "b", "a"], np.array([80] * 4),
                      np.array([2, 2, 3, 2]), np.array([0.99, 0.5, 0.9, 0.9]), run, 3, 0.8)
    assert [a["severity"] for a in al] == ["MEDIUM", "LOW", "MEDIUM", "HIGH"]
    assert al[0]["family"] == "DDoS"


def test_single_node_pipeline(model_cfg, stream_csv, tmp_path):
    res = run_pipeline(SerialComm(), _cfg(model_cfg, tmp_path / "a.jsonl"), str(stream_csv),
                       True)
    assert res["flows"] == 5000 and res["windows"] == 5
    assert res["sla_met_fraction"] == 1.0
    assert res["metrics"]["binary"]["f1"] > 0.9
    alerts = _read_jsonl(tmp_path / "a.jsonl")
    assert len(alerts) == sum(v for k, v in res["attacks_by_family"].items() if k != "BENIGN")
    assert {"window", "flow", "src_ip", "dst_port", "family", "confidence",
            "severity", "rank"} <= set(alerts[0])
    assert len({a["flow"] for a in alerts}) == len(alerts)       # global, unique indices


def test_distributed_equals_single_node(model_cfg, stream_csv, tmp_path):
    single = run_pipeline(SerialComm(), _cfg(model_cfg, tmp_path / "s.jsonl"),
                          str(stream_csv), True)
    dist = launch(run_pipeline, 3, _cfg(model_cfg, tmp_path / "d.jsonl"), str(stream_csv),
                  True)
    assert dist["ranks"] == 3 and dist["comm"] == "local"
    assert dist["flows"] == single["flows"] == dist["flows_processed_allreduce"]
    assert dist["attacks_by_family"] == single["attacks_by_family"]   # MPI reduce == serial
    a = sorted((x["flow"], x["family"], x["src_ip"]) for x in _read_jsonl(tmp_path / "s.jsonl"))
    b = sorted((x["flow"], x["family"], x["src_ip"]) for x in _read_jsonl(tmp_path / "d.jsonl"))
    assert a == b                                     # gather returns the same alerts
    # source-IP partitioning: every source was handled by exactly one rank
    by_src = {}
    for x in _read_jsonl(tmp_path / "d.jsonl"):
        by_src.setdefault(x["src_ip"], set()).add(x["rank"])
    assert all(len(r) == 1 for r in by_src.values())
    assert dist["distinct_attacking_sources"] == single["distinct_attacking_sources"]


def test_knn_pipeline(model_cfg, stream_csv, tmp_path):
    res = run_pipeline(SerialComm(), _cfg(model_cfg, tmp_path / "k.jsonl", classifier="knn",
                                          max_windows=2), str(stream_csv), True)
    assert res["classifier"] == "knn" and res["windows"] == 2


def test_cli_info_and_evaluate(model_cfg, stream_csv, capsys):
    assert cli_main(["info"]) == 0
    assert '"openmp"' in capsys.readouterr().out
    assert cli_main(["evaluate", "--data", str(stream_csv), "--model-path",
                     model_cfg.model_path]) == 0
    assert "False-positive rate" in capsys.readouterr().out

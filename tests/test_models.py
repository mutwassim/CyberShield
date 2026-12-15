import numpy as np
import pytest

from cybershield.analysis.metrics import compute_metrics, metrics_markdown
from cybershield.models import knn as knn_mod
from cybershield.models import mlp as mlp_mod
from cybershield.models.ids_model import IDSModel


def test_mlp_learns(model, features, stream_data):
    pred, conf = model.predict(features, "mlp", "numpy")
    m = compute_metrics(stream_data.y, pred)
    # small fixture model (12k rows): F1 ~0.93, FPR ~3.5 %. The full 300k-row model
    # reaches F1 0.989 / FPR 0.57 % (results/training_report.md).
    assert m["binary"]["f1"] > 0.90
    assert m["binary"]["fpr"] < 0.05
    assert ((conf > 0) & (conf <= 1.0 + 1e-6)).all()


def test_mlp_openmp_equals_numpy(model, features):
    p1, c1 = model.predict(features, "mlp", "numpy")
    p2, c2 = model.predict(features, "mlp", "omp")
    assert (p1 == p2).mean() > 0.999
    np.testing.assert_allclose(c1, c2, atol=1e-4)


def test_knn_openmp_matches_numpy(model, features):
    p1, c1 = model.predict(features, "knn", "numpy")
    p2, c2 = model.predict(features, "knn", "omp")
    assert (p1 == p2).mean() > 0.995                  # float rounding may swap near ties


def test_knn_against_bruteforce_reference(model, features):
    R, Ry, k = model.knn_X, model.knn_y, model.knn_k
    Q = features[:200].astype(np.float64)
    d = ((Q[:, None, :] - R[None, :, :].astype(np.float64)) ** 2).sum(-1)
    nn = np.argsort(d, axis=1, kind="stable")[:, :k]
    ref = np.array([np.bincount(Ry[row], minlength=8).argmax() for row in nn])
    pred, _ = knn_mod.predict_omp(R, Ry, features[:200], k, 8)
    assert (pred == ref).mean() > 0.99


def test_knn_detects_attacks(model, features, stream_data):
    pred, _ = model.predict(features, "knn", "omp")
    assert compute_metrics(stream_data.y, pred)["binary"]["f1"] > 0.85


def test_prototypes_are_stratified():
    y = np.array([0] * 9000 + [1] * 900 + [2] * 50 + [3] * 50)
    X = np.zeros((y.size, 2))
    _, Ry = knn_mod.select_prototypes(X, y, 1000, 8, seed=0, min_per_class=40)
    c = np.bincount(Ry, minlength=8)
    assert c[0] == 900 and c[1] == 90 and c[2] == 40 and c[3] == 40


def test_save_load_roundtrip(model, features, tmp_path):
    p = model.save(tmp_path / "m.npz")
    m2 = IDSModel.load(p)
    for clf in ("mlp", "knn"):
        np.testing.assert_array_equal(m2.predict(features, clf, "omp")[0],
                                      model.predict(features, clf, "omp")[0])
    assert m2.meta["feature_names"] == model.meta["feature_names"]


def test_training_loss_decreases():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 5)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    _, hist = mlp_mod.train_mlp(X, y, 2, (16, 8), epochs=8, batch=64, verbose=False)
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert hist[-1]["val_acc"] > 0.9


def test_empty_batch(model):
    p, c = model.predict(np.zeros((0, 28), np.float32), "mlp", "omp")
    assert p.size == 0 and c.size == 0


def test_cuda_backend_unavailable_is_reported():
    from cybershield.backend import cuda_info, resolve_backend
    if cuda_info()["available"]:
        pytest.skip("machine has a CUDA device")
    with pytest.raises(RuntimeError):
        resolve_backend("cuda")
    assert resolve_backend("auto") == "omp"


def test_metrics_known_case():
    y = np.array([0, 0, 0, 1, 2, 2])
    p = np.array([0, 1, 0, 1, 0, 2])
    m = compute_metrics(y, p)["binary"]
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["fpr"] == pytest.approx(1 / 3)
    assert "Confusion matrix" in metrics_markdown(compute_metrics(y, p))

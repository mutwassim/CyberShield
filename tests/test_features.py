import numba
import numpy as np
import pytest

from cybershield.features.extract import (
    FeatureExtractor,
    column_stats,
    count_attacks,
    count_attacks_serial,
    extract_features,
    extract_features_serial,
)


def test_parallel_features_equal_serial(model, stream_data):
    e = model.extractor
    a = extract_features(stream_data.Xraw, e.ratio_num, e.ratio_den, e.mean, e.std)
    b = extract_features_serial(stream_data.Xraw, e.ratio_num, e.ratio_den, e.mean, e.std)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (stream_data.n, 28) and a.dtype == np.float32


def test_non_finite_values_are_sanitised():
    X = np.array([[np.inf, np.nan, -np.inf, 3.0]])
    F = extract_features(X, np.array([3]), np.array([0]), np.zeros(0), np.zeros(0))
    assert np.isfinite(F).all()
    assert F[0, :3].tolist() == [0.0, 0.0, 0.0]
    assert F[0, 4] == pytest.approx(np.log1p(3.0))          # ratio 3 / (|0| + 1)


def test_signed_log_transform():
    X = np.array([[-99.0, 0.0, 99.0]])
    F = extract_features(X, np.zeros(0, np.int64), np.zeros(0, np.int64),
                         np.zeros(0), np.zeros(0))
    np.testing.assert_allclose(F[0], [-np.log1p(99), 0, np.log1p(99)], rtol=1e-6)


def test_scaler_matches_numpy():
    F = np.random.default_rng(0).normal(3, 2, (5000, 6))
    m, s = column_stats(F)
    np.testing.assert_allclose(m, F.mean(0), rtol=1e-10)
    np.testing.assert_allclose(s, F.std(0), rtol=1e-10)


def test_standardised_features_have_unit_scale(stream_data):
    ext = FeatureExtractor([2], [3]).fit(stream_data.Xraw)
    F = ext.transform(stream_data.Xraw)
    assert np.abs(F.mean(0)).max() < 1e-3
    assert np.all((F.std(0) > 0.99) | (F.std(0) < 1e-3))


@pytest.mark.parametrize("threads", [1, 2, 4, 8])
def test_count_attacks_reduction(threads):
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    pred = np.random.default_rng(threads).integers(0, 8, 100_003)
    total, counts = count_attacks(pred, 8)
    assert total == int((pred != 0).sum())
    np.testing.assert_array_equal(counts, np.bincount(pred, minlength=8))
    t2, c2 = count_attacks_serial(pred, 8)
    assert t2 == total and (c2 == counts).all()
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)


def test_count_attacks_small_and_empty():
    t, c = count_attacks(np.array([0, 3, 3], dtype=np.int64), 8)
    assert t == 2 and c.tolist() == [1, 0, 0, 2, 0, 0, 0, 0]
    t, c = count_attacks(np.zeros(0, dtype=np.int64), 8)
    assert t == 0 and c.sum() == 0

"""Haversine-smoothed softmax guesser, on small random data."""

import numpy as np
import pytest

from models.guesser.classifier import CellGuesser
from models.guesser.registry import load_model, save_model
from models.guesser.smoothed_softmax import SmoothedSoftmaxGuesser, smooth_labels
from tests.test_guesser import three_city_data

CENTROIDS = np.array([[0.0, 0.0], [0.0, 1.0], [40.0, 100.0]])


def test_smooth_labels_are_distributions_that_favour_near_cells():
    soft = smooth_labels(np.array([0.0]), np.array([0.1]), CENTROIDS, tau_km=100.0)
    assert soft.shape == (1, 3) and soft.sum() == pytest.approx(1, abs=1e-6)
    assert soft[0, 0] > soft[0, 1] > soft[0, 2]  # own cell, then its neighbour, then far away
    assert soft[0, 2] < 1e-6


def test_tau_zero_is_one_hot():
    soft = smooth_labels(np.array([0.0, 40.0]), np.array([0.1, 100.0]), CENTROIDS, tau_km=0)
    assert np.array_equal(soft, np.array([[1, 0, 0], [0, 0, 1]], np.float32))


@pytest.mark.parametrize("pooling", ["independent", "mean"])
def test_finds_the_right_city_with_one_and_eight_views(pooling):
    rng = np.random.default_rng(1)
    x, lat, lon, city = three_city_data(rng)
    g = SmoothedSoftmaxGuesser.fit(x, lat, lon, n_cells=3, epochs=200, lr=0.05, pooling=pooling)
    for n_views in (1, 8):
        idx = np.flatnonzero(city == "lima")[:n_views]
        p = g.cell_probs(x[idx])
        assert p.shape == (g.n_cells,) and p.sum() == pytest.approx(1)
        assert g.centroids[p.argmax(), 0] < 0  # southern hemisphere: Lima or Sydney, not Paris


def test_save_load_roundtrip_through_the_registry(tmp_path, monkeypatch):
    monkeypatch.setattr("models.guesser.registry.model_dir", lambda name: tmp_path / name)
    rng = np.random.default_rng(3)
    x, lat, lon, _ = three_city_data(rng)
    g = SmoothedSoftmaxGuesser.fit(x, lat, lon, n_cells=3, epochs=50, pooling="mean")
    save_model(g, name="t", dataset="d", author="me")
    loaded = load_model(tmp_path / "t")
    assert type(loaded) is SmoothedSoftmaxGuesser and loaded.pooling == "mean"
    assert np.allclose(loaded.cell_probs(x[:8]), g.cell_probs(x[:8]), atol=1e-6)
    assert loaded.guess(loaded.cell_probs(x[:8])) == g.guess(g.cell_probs(x[:8]))


def test_tau_zero_matches_the_baseline_head():
    """With one-hot targets it is the same objective as CellGuesser (same cells, same optimiser)."""
    rng = np.random.default_rng(4)
    x, lat, lon, _ = three_city_data(rng)
    base = CellGuesser.fit(x, lat, lon, n_cells=3, epochs=100, l2=0.01, lr=0.01)
    mine = SmoothedSoftmaxGuesser.fit(x, lat, lon, n_cells=3, tau_km=0, epochs=100, l2=0.01)
    assert np.allclose(mine.cell_probs(x[:8]), base.cell_probs(x[:8]), atol=1e-3)

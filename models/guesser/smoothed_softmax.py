"""Haversine-smoothed softmax guesser (PIGEON-style label smoothing). Owner: Aston Wiggin.

Same geocells and linear head on frozen StreetCLIP embeddings as the ``softmax`` baseline, but
trained on *soft* cell targets instead of one-hot labels. PIGEON (Haas et al., 2024, Sec. 4.2)
spreads each view's label over nearby cells by how far their centroids are from the true location:

    L_k  ∝  exp( -(d(x, c_k) - d(x, c_own)) / tau )

with d the haversine distance, c_own the true cell's centroid, and tau = 75 km in the paper. A
wrong-but-adjacent cell is then penalised far less than a wrong-and-distant one, which matches
the distance-based score we are judged on. ``tau_km = 0`` recovers the one-hot baseline.

Two ways to combine views (``pooling``, chosen at inference, no retraining needed):

* ``"independent"``: the inherited rule (sum of per-view log-probs minus (t-1) log prior).
* ``"mean"``: PIGEON's rule: average the view embeddings, re-normalise to unit length, classify
  once.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from core.scoring import haversine_km
from models.guesser.classifier import _GeocellGuesser, _softmax
from models.guesser.combine import combine_views
from models.guesser.geocells import fit_geocells
from models.guesser.registry import register

POOLINGS = ("independent", "mean")
_CHUNK = 4096  # locations per haversine block, keeps the (chunk, K) float64 temporaries small


def smooth_labels(
    lat: np.ndarray, lon: np.ndarray, centroids: np.ndarray, tau_km: float
) -> np.ndarray:
    """(n, K) float32 soft targets, each row summing to 1.

    L_k ∝ exp(-(d_k - d_own) / tau), where d_own is the distance to the closest centroid (the
    cell the point belongs to), so the true cell always has the largest weight. Distances are
    computed once per distinct location (the 8 views of a panorama share one).
    """
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    locs, inverse = np.unique(np.stack([lat, lon], axis=1), axis=0, return_inverse=True)
    soft = np.zeros((len(locs), len(centroids)), np.float32)
    clat, clon = centroids[None, :, 0], centroids[None, :, 1]
    for s in range(0, len(locs), _CHUNK):
        blk = locs[s : s + _CHUNK]
        d = haversine_km(blk[:, None, 0], blk[:, None, 1], clat, clon)
        if tau_km <= 0:  # one-hot on the closest cell: the plain softmax baseline
            soft[s : s + _CHUNK][np.arange(len(blk)), d.argmin(axis=1)] = 1.0
        else:
            w = np.exp(-(d - d.min(axis=1, keepdims=True)) / tau_km)
            soft[s : s + _CHUNK] = w / w.sum(axis=1, keepdims=True)
    return soft[inverse.ravel()]


def train_soft_softmax(
    x: np.ndarray,
    targets: np.ndarray,
    *,
    l2: float = 0.01,
    epochs: int = 300,
    lr: float = 0.01,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Softmax regression on soft targets: full-batch Adam, loss = mean cross-entropy against
    ``targets`` (n, K) + (l2 / 2) * ||W||^2. Returns (W (D, K), b (K,)). The bias starts at the
    log of the mean target distribution."""
    n, d = x.shape
    k = targets.shape[1]
    x = x.astype(np.float32)
    targets = targets.astype(np.float32)
    w = np.zeros((d, k), np.float32)
    b = np.log(targets.mean(0) + 1e-6).astype(np.float32)
    params = [w, b]
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for t in range(1, epochs + 1):
        p = _softmax(x @ w + b)
        g = (p - targets) / n
        grads = [x.T @ g + l2 * w, g.sum(0)]
        for param, grad, (m, v) in zip(params, grads, moments, strict=True):
            m *= beta1
            m += (1 - beta1) * grad
            v *= beta2
            v += (1 - beta2) * grad * grad
            param -= lr * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + eps)
        if log and (t == 1 or t % 100 == 0 or t == epochs):
            ce = -(targets * np.log(p + 1e-12)).sum(1).mean() + 0.5 * l2 * float((w * w).sum())
            log(f"    epoch {t}: loss {ce:.4f}")
    return w, b


@register("smoothed_softmax")
class SmoothedSoftmaxGuesser(_GeocellGuesser):
    """Linear softmax head over geocells trained with haversine-smoothed labels."""

    def __init__(
        self, centroids, prior, weights, bias, mean, scale, tau_km=75.0, pooling="independent"
    ):
        super().__init__(centroids, prior)
        self.weights = np.asarray(weights, np.float32)  # (D, K)
        self.bias = np.asarray(bias, np.float32)  # (K,)
        self.mean = np.asarray(mean, np.float32)  # (D,) training embedding mean
        self.scale = np.asarray(scale, np.float32)  # (D,) training embedding std
        self.tau_km = float(tau_km)  # recorded for provenance; only used in fit
        self.pooling = pooling

    @property
    def pooling(self) -> str:
        return self._pooling

    @pooling.setter
    def pooling(self, value: str) -> None:
        if value not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, got {value!r}")
        self._pooling = value

    def _per_view_probs(self, view_embs: np.ndarray) -> np.ndarray:
        """(t, 768) view embeddings -> (t, K) cell probabilities, each row summing to 1."""
        x = (np.atleast_2d(view_embs).astype(np.float32) - self.mean) / self.scale
        return _softmax(x @ self.weights + self.bias)

    def cell_probs(self, view_embs: np.ndarray) -> np.ndarray:
        if self.pooling == "mean":
            pooled = np.atleast_2d(view_embs).astype(np.float32).mean(axis=0, keepdims=True)
            pooled /= max(float(np.linalg.norm(pooled)), 1e-8)  # back to unit length
            return combine_views(self._per_view_probs(pooled), self.prior)  # t = 1: no prior term
        return super().cell_probs(view_embs)

    @classmethod
    def fit(
        cls,
        x,
        lat,
        lon,
        *,
        n_cells=256,
        tau_km=75.0,
        l2=0.01,
        epochs=300,
        lr=0.01,
        iters=50,
        seed=0,
        pooling="independent",
        log=None,
    ):
        """x: (n_views, 768) TRAIN-split view embeddings; lat, lon: (n_views,) their locations."""
        centroids, labels = fit_geocells(lat, lon, n_cells, iters, seed)
        x = x.astype(np.float32)
        mean, scale = x.mean(0), x.std(0) + 1e-6
        targets = smooth_labels(lat, lon, centroids, tau_km)
        w, b = train_soft_softmax((x - mean) / scale, targets, l2=l2, epochs=epochs, lr=lr, log=log)
        # The model's marginal over cells is the mean target, so that (not the hard-label
        # frequency) is the prior combine_views must divide out.
        prior = targets.mean(0) + 1e-6
        return cls(centroids, prior / prior.sum(), w, b, mean, scale, tau_km, pooling)

    def _arrays(self):
        """Everything needed to rebuild the model (saved to guesser.npz with the cells)."""
        return {
            "weights": self.weights,
            "bias": self.bias,
            "mean": self.mean,
            "scale": self.scale,
            "tau_km": np.float64(self.tau_km),
            "pooling": np.array(self.pooling),
        }

    @classmethod
    def _from_arrays(cls, a):
        return cls(
            a["centroids"],
            a["prior"],
            a["weights"],
            a["bias"],
            a["mean"],
            a["scale"],
            float(a["tau_km"]),
            str(a["pooling"]),
        )

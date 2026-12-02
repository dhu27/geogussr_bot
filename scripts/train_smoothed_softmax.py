"""Train the haversine-smoothed softmax guesser, tuning on val only.

    uv run python scripts/train_smoothed_softmax.py --name world_v1_sc
    uv run python scripts/evaluate.py --model smoothed_softmax_<yourname>_v1

Sweeps the smoothing temperature tau (km; 0 = the one-hot baseline) and the view pooling
(independent evidence vs PIGEON's mean embedding), keeps the setting with the best average of
the 1-view and 8-view mean scores on **val** (the game guesses after every view, so both have to
be good), and saves it. The test split is never read here.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from data.dataset import load_images, load_views
from data.hub import dataset_dir
from models.guesser.evaluation import predict, summarize, view_matrix
from models.guesser.registry import save_model
from models.guesser.smoothed_softmax import POOLINGS, SmoothedSoftmaxGuesser

N_CELLS = 256  # same as the softmax_k256 baseline, so the comparison isolates the new parts
FIT = {"l2": 0.01, "epochs": 300, "lr": 0.01, "iters": 50, "seed": 0}  # baseline's settings
TAUS_KM = [0.0, 75.0, 300.0, 1000.0]  # 75 km is PIGEON's; our 256 cells are far coarser


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="world_v1_sc", help="embedded dataset")
    ap.add_argument("--model-name", required=True, help="e.g. smoothed_softmax_<yourname>_v1")
    ap.add_argument("--taus", type=float, nargs="+", default=TAUS_KM)
    ap.add_argument("--quick", action="store_true", help="one setting, for smoke tests")
    args = ap.parse_args()

    root = dataset_dir(args.name)
    images = load_images(root, check_files=False)
    views, emb = load_views(root)
    train = images[(images["split"] == "train") & images["is_pano"]]
    x = view_matrix(views, emb, train["image_id"].tolist())  # (n_panoramas, 8, 768)
    n, h, d = x.shape
    x = x.reshape(n * h, d)  # one row per view
    lat = np.repeat(train["lat"].to_numpy(), h)
    lon = np.repeat(train["lon"].to_numpy(), h)
    print(f"{args.name}: {n} train panoramas ({n * h} views), D={d}")

    taus = args.taus[:1] if args.quick else args.taus
    best, best_score, best_cfg = None, -1.0, {}
    for tau in taus:  # pooling needs no retraining, so fit once per tau
        t0 = time.monotonic()
        model = SmoothedSoftmaxGuesser.fit(x, lat, lon, n_cells=N_CELLS, tau_km=tau, **FIT)
        print(f"tau={tau:g} km: trained in {time.monotonic() - t0:.0f}s")
        for pooling in POOLINGS[:1] if args.quick else POOLINGS:
            model.pooling = pooling
            m = summarize(predict(model, images, views, emb, "val"))  # val only
            one, eight = m["1_view"]["overall"], m["8_views"]["overall"]
            print(
                f"  {pooling:<11} val: 1 view {one['median_km']:5.0f} km / "
                f"{one['mean_score']:5.0f} pts | 8 views {eight['median_km']:5.0f} km / "
                f"{eight['mean_score']:5.0f} pts"
            )
            both = (one["mean_score"] + eight["mean_score"]) / 2
            if both > best_score:
                best_score, best_cfg = both, {"tau_km": tau, "pooling": pooling}
                best = SmoothedSoftmaxGuesser.__new__(SmoothedSoftmaxGuesser)
                best.__dict__ = dict(model.__dict__)  # freeze this pooling choice

    print(f"chosen on val: {best_cfg} (1/8-view average score {best_score:.0f})")
    out = save_model(
        best,
        name=args.model_name,
        dataset=args.name,
        description=(
            f"Haversine-smoothed softmax over {N_CELLS} geocells "
            f"(tau={best_cfg['tau_km']:g} km, {best_cfg['pooling']} pooling); PIGEON-style"
        ),
        config={"n_cells": N_CELLS, **FIT, **best_cfg},
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

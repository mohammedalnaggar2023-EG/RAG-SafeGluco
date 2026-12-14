#!/usr/bin/env python3
"""Baselines on HUPA-UCM with causal raw-sensor glucose, same 5 patient folds and test windows as context_v2.py.

  persistence   last reading carried forward
  linear_trend  least-squares slope of the last 30 min, extrapolated
  ridge_ctx     ridge regression on the 12 inputs + event features (IOB, COB, time since meal/bolus, steps, HR, time of day)
  gbdt_ctx      gradient-boosted trees (scikit-learn HistGradientBoosting, LightGBM-style) on the same features
  chronos_bolt  Chronos-Bolt-small zero-shot, 10 h of causal context (--chronos)

Writes per-fold test predictions (the two scored horizons) and accuracy rows in context_v2's format.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import context_v2 as C
from prep import interp_short


def features(T):
    X = T["X"]
    last = X[:, -1:]
    e = T["e"]
    ang = 2 * np.pi * T["tod"].astype(np.float32) / 1440
    slope = (X[:, -1] - X[:, -4]) / 3.0
    acc = (X[:, -1] - 2 * X[:, -4] + X[:, -7]) / 9.0
    ev = np.stack([np.log1p(np.maximum(e[:, 0], 0)), np.log1p(np.maximum(e[:, 1], 0)), np.minimum(e[:, 2], 360),
                   np.minimum(e[:, 3], 360), np.log1p(np.maximum(e[:, 4], 0)), e[:, 5], np.cos(ang), np.sin(ang)], 1)
    return np.concatenate([X - last, last, slope[:, None], acc[:, None], T["ctx"], ev], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hupa_dir", default="../data/hupa")
    ap.add_argument("--raw_glucose", required=True)
    ap.add_argument("--out", default="../results/context_causal/baselines")
    ap.add_argument("--chronos", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pats = C.load_hupa(a.hupa_dir, 28, a.raw_glucose)
    T = C.make_table(pats)
    Fx = features(T)
    ids = sorted(pats)
    rng = np.random.default_rng(2026)
    folds = [list(f) for f in np.array_split(rng.permutation(ids), 5)]
    pipe = None
    if a.chronos:
        import torch
        from chronos import BaseChronosPipeline
        torch.set_num_threads(1)
        pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu", dtype=torch.float32)
        GI = {p: interp_short(v[0]) for p, v in pats.items()}
    acc = []
    for fi, held in enumerate(folds):
        held = np.isin(T["pid"], held)
        tr = []
        for q in np.unique(T["pid"][~held]):
            w = np.where((T["pid"] == q) & ~np.isnan(T["Y"]).all(1))[0]
            w = w[np.argsort(T["t"][w])]
            tr.append(w[: int(0.85 * len(w))])
        tr = np.concatenate(tr)
        te = np.where(held & ~T["hist"])[0]
        last = T["X"][:, -1]
        preds = {"persistence": np.repeat(last[te, None], 2, 1)}
        xs = np.arange(-6, 1, dtype=np.float32)
        Xr = T["X"][te][:, -7:]
        sl = ((Xr - Xr.mean(1, keepdims=True)) * (xs - xs.mean())).sum(1) / ((xs - xs.mean()) ** 2).sum()
        preds["linear_trend"] = np.stack([last[te] + sl * 6, last[te] + sl * 12], 1)
        if not a.chronos:
            for name, mk in [("ridge_ctx", lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                             ("gbdt_ctx", lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                                              l2_regularization=1.0, early_stopping=True,
                                                                              validation_fraction=0.15, random_state=0))]:
                cols = []
                for h in (6, 12):
                    y = T["Y"][tr, h - 1] - last[tr]
                    ok = ~np.isnan(y)
                    m = mk().fit(Fx[tr][ok], y[ok])
                    cols.append(last[te] + m.predict(Fx[te]))
                preds[name] = np.stack(cols, 1)
        else:
            ctx_len = 120
            ctxs = []
            for i in te:
                g = GI[int(T["pid"][i])]
                t = int(T["t"][i])
                c = g[max(0, t - ctx_len + 1): t + 1]
                ctxs.append(torch.tensor(np.concatenate([np.full(ctx_len - len(c), np.nan), c]), dtype=torch.float32))
            out = []
            for s in range(0, len(ctxs), 512):
                q, _ = pipe.predict_quantiles(torch.stack(ctxs[s:s + 512]), prediction_length=12, quantile_levels=[0.5])
                out.append(q[..., 0].numpy()[:, [5, 11]])  # median forecast
            preds = {"chronos_bolt": np.concatenate(out)}
        for name, P in preds.items():
            np.save(os.path.join(a.out, f"hupa_f{fi}_{name}.npy"), P)
            for j, h in enumerate((6, 12)):
                y, yh = T["Y"][te, h - 1], P[:, j]
                for p in np.unique(T["pid"][te]):
                    m = (T["pid"][te] == p) & ~np.isnan(y)
                    lo = m & (y < 70)
                    acc.append(dict(pid=int(p), variant=name, seed=0, h=h * 5, n=int(m.sum()), n_low=int(lo.sum()),
                                    rmse=float(np.sqrt(np.mean((yh[m] - y[m]) ** 2))),
                                    rmse_low=float(np.sqrt(np.mean((yh[lo] - y[lo]) ** 2))) if lo.any() else np.nan))
        print(f"fold {fi + 1}/5 done", flush=True)
    tag = "chronos" if a.chronos else "classic"
    pd.DataFrame(acc).to_csv(os.path.join(a.out, f"hupa_accuracy_{tag}.csv"), index=False)
    json.dump({"folds": [list(map(int, f)) for f in folds]}, open(os.path.join(a.out, f"folds_{tag}.json"), "w"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Post-hoc optimization ideas (no retraining), tuned on development patients only.

err_corr   personal error retrieval: the backbone's forecast plus a shrunken average of its own past errors in
           the most similar earlier situations of the same patient (outcome known, >= 2 h old).
ensemble   average of the forecasters selected on the development patients' test blocks.
"""
import glob
import itertools
import os

import numpy as np

import rag_lib as R

RES = "../results"


def load_preds(v, key="P"):
    fs = sorted(glob.glob(f"{RES}/pred/{v}_s[0-9].npz"))
    return np.mean([np.load(f)[key] for f in fs], 0) if fs else None


def err_estimate(P, X, Y, pid, t, eligible_mem, k=16):
    """Similarity-weighted mean of past residuals (per horizon) of the same patient."""
    keys = R.keys(X)
    res = Y - P
    est = np.zeros_like(P)
    for p in np.unique(pid):
        q = np.where(pid == p)[0]
        mem = q[eligible_mem[q]]
        if len(mem) == 0:
            continue
        for hh in range(R.H):
            okm = mem[~np.isnan(res[mem, hh])]
            if len(okm) == 0:
                continue
            tm, tq = t[okm], t[q]
            I, D = R._topk(keys[q], keys[okm], k, mask_fn=lambda a, b: (tm[None, :] + max(hh + 1, R.GAP)) <= tq[a:b, None])
            ok = I >= 0
            w = np.exp(-D) * ok
            w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
            est[q, hh] = (w * res[okm[np.maximum(I, 0)], hh]).sum(1)
    return est


def dev_rmse(P, Y, pid, sel, h):
    out = []
    for p in np.unique(pid[sel]):
        m = sel & (pid == p) & ~np.isnan(Y[:, h])
        out.append(np.sqrt(np.mean((P[m, h] - Y[m, h]) ** 2)))
    return np.mean(out)


def main():
    z = dict(np.load(f"{RES}/feat_weinstock.npz", allow_pickle=True))
    zd = dict(np.load(f"{RES}/feat_d1namo.npz", allow_pickle=True))
    idx = np.load(f"{RES}/pred/index.npz")
    pr, d_idx = idx["pr"], np.concatenate([idx["dh"], idx["d1"]])
    dev = set(np.load("../data/weinstock.npz")["dev"].tolist())
    X, Y, pid, t, blk = (z[k][pr] for k in ["X", "Y", "pid", "t", "block"])
    Xd, Yd, pidd, td = (zd[k][d_idx] for k in ["X", "Y", "pid", "t"])
    isdev = np.isin(pid, list(dev))
    devtest = isdev & (blk == "test")

    # ---- error retrieval on the backbone
    P, Pd = load_preds("base"), load_preds("base", "Pd")
    est = err_estimate(P, X, Y, pid, t, np.ones(len(pid), bool))
    estd = err_estimate(Pd, Xd, Yd, pidd, td, np.ones(len(pidd), bool))
    best = {}
    for h in (5, 11):
        scores = [(dev_rmse(P + a * est, Y, pid, devtest, h), a) for a in np.linspace(0, 1, 11)]
        best[h] = min(scores)
        print(f"err_corr h={(h + 1) * 5}: dev RMSE {scores[0][0]:.2f} -> {best[h][0]:.2f} at shrink {best[h][1]:.1f}")
    a = np.interp(np.arange(R.H), [5, 11], [best[5][1], best[11][1]])
    np.savez_compressed(f"{RES}/pred/err_corr_s0.npz", P=(P + a * est).astype(np.float32), Pd=(Pd + a * estd).astype(np.float32))

    # ---- ensemble: choose members on development patients (30-min RMSE, then 60-min low-range as tie-break)
    cands = [os.path.basename(f)[:-7] for f in glob.glob(f"{RES}/pred/*_s0.npz")]
    cands = sorted(c for c in set(cands) if c not in ("err_corr", "ensemble", "base_mse"))
    preds = {c: load_preds(c) for c in cands}
    predsd = {c: load_preds(c, "Pd") for c in cands}
    lowm = devtest & (Y[:, 5] < 70)
    scored = []
    for r in range(1, min(4, len(cands)) + 1):
        for combo in itertools.combinations(cands, r):
            Pm = np.mean([preds[c] for c in combo], 0)
            scored.append((dev_rmse(Pm, Y, pid, devtest, 5) + dev_rmse(Pm, Y, pid, lowm, 5), combo))
    scored.sort()
    combo = scored[0][1]
    print("ensemble members chosen on development patients:", combo, f"(score {scored[0][0]:.2f})")
    np.savez_compressed(f"{RES}/pred/ensemble_s0.npz", P=np.mean([preds[c] for c in combo], 0).astype(np.float32),
                        Pd=np.mean([predsd[c] for c in combo], 0).astype(np.float32))
    open(f"{RES}/pred/ensemble_members.txt", "w").write(",".join(combo))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Optimization features (stage 1b).

(a) 3-h input: the last 36 readings (gaps forward/back-filled within the window) plus a missingness channel.
(b) Routine-aware personal retrieval: personal neighbours retrieved with a key that adds the 3-h shape
    (every 3rd reading) and the time of day, so that 'same situation at the same time of day' (meals,
    insulin routines) is found; population neighbours unchanged.
"""
import numpy as np
import pandas as pd
import torch

import rag_lib as R

N3 = 36


def long_inputs(pats, pid, t):
    X = np.full((len(t), N3), np.nan, np.float32)
    for p in np.unique(pid):
        m = pid == p
        gi = pats[int(p)]["gi"]
        pad = np.concatenate([np.full(N3, np.nan, np.float32), gi.astype(np.float32)])
        X[m] = pad[t[m][:, None] + 1 + np.arange(N3)[None, :]]
    miss = np.isnan(X).astype(np.float32)
    Xf = pd.DataFrame(X.T).ffill().bfill().values.T.astype(np.float32)
    return Xf, miss


def routine_keys(X3, X, tod):
    last = X[:, -1:]
    sh = (X3[:, ::3] - last) / 20.0
    ang = 2 * np.pi * tod.astype(np.float32) / 1440
    return np.concatenate([sh, 2 * (last - 120) / 40, 3 * np.stack([np.cos(ang), np.sin(ang)], 1)], 1).astype(np.float32)


def personal_routine(z, X3):
    k = routine_keys(X3, z["X"], z["tod"])
    okm = ~np.isnan(z["F"]).any(1)
    val = z["F"] - z["X"][:, -1:]
    V = z["V"].copy()
    D = z["D"].copy()
    M = z["M"].copy()
    kp = R.K_POP
    for p in np.unique(z["pid"]):
        q = np.where(z["pid"] == p)[0]
        own = q[okm[q]]
        tq, tm = z["t"][q], z["t"][own]
        I, Dd = R._topk(k[q], k[own], R.K_PER, mask_fn=lambda a, b: (tm[None, :] + R.GAP) <= tq[a:b, None])
        ok = I >= 0
        V[q[:, None], kp + np.arange(R.K_PER)[None, :]] = np.where(ok[..., None], val[own[np.maximum(I, 0)]], 0)
        D[q, kp:] = np.where(ok, Dd, 0)
        M[q, kp:] = ok
    return V, D, M


def main():
    torch.set_num_threads(2)
    for name, npz in [("weinstock", "../data/weinstock.npz"), ("d1namo", "../data/d1namo.npz")]:
        z = dict(np.load(f"../results/feat_{name}.npz", allow_pickle=True))
        pats, _ = R.load(npz)
        X3, miss = long_inputs(pats, z["pid"], z["t"])
        V, D, M = personal_routine(z, X3)
        np.savez_compressed(f"../results/feat_{name}_opt.npz", X3=X3, miss3=miss, Vr=V, Dr=D, Mr=M)
        print(name, "done", X3.shape, f"personal available {M[:, R.K_POP:].any(1).mean():.1%}")


if __name__ == "__main__":
    main()

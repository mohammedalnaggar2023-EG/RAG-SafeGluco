#!/usr/bin/env python3
"""External baseline: Chronos-Bolt-small, zero-shot, on exactly the same windows as the other forecasters.

History = the last 128 readings (10.7 h) of the interpolated series up to the issue time, longer gaps forward-filled
(the context length chosen on development patients in the SafeGluco study). Median forecast, 12 steps.
Writes pred/chronos_bolt_s0.npz with the same layout as run.py (P: Weinstock cal+test rows, Pd: D1NAMO rows).
"""
import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

import rag_lib as R

CTX = 128


def histories(pats, pid, t):
    out = np.full((len(t), CTX), np.nan, np.float32)
    for p in np.unique(pid):
        m = pid == p
        gi = pats[int(p)]["gi"].astype(np.float32)
        pad = np.concatenate([np.full(CTX, np.nan, np.float32), gi])
        out[m] = pad[t[m][:, None] + 1 + np.arange(CTX)[None, :]]
    return pd.DataFrame(out.T).ffill().values.T.astype(np.float32)  # leading NaN stay NaN (left padding)


def forecast(pipe, Hx, batch=512):
    P = np.empty((len(Hx), R.H), np.float32)
    for s in range(0, len(Hx), batch):
        q, _ = pipe.predict_quantiles(torch.from_numpy(Hx[s:s + batch]), prediction_length=R.H, quantile_levels=[0.5])
        P[s:s + batch] = q[..., 0].numpy()
        if (s // batch) % 50 == 0:
            print(f"  {s + len(Hx[s:s + batch])}/{len(Hx)}", flush=True)
    return P


def main():
    torch.set_num_threads(2)
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu", dtype=torch.float32)
    idx = np.load("../results/pred/index.npz")
    z = np.load("../results/feat_weinstock.npz", allow_pickle=True)
    pats, _ = R.load("../data/weinstock.npz")
    pr = idx["pr"]
    P = forecast(pipe, histories(pats, z["pid"][pr], z["t"][pr]))
    zd = np.load("../results/feat_d1namo.npz", allow_pickle=True)
    dp, _ = R.load("../data/d1namo.npz")
    di = np.concatenate([idx["dh"], idx["d1"]])
    Pd = forecast(pipe, histories(dp, zd["pid"][di], zd["t"][di]))
    np.savez_compressed("../results/pred/chronos_bolt_s0.npz", P=P, Pd=Pd)
    print("done")


if __name__ == "__main__":
    main()

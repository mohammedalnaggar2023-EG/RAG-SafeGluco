#!/usr/bin/env python3
"""Data preparation for the retrieval-augmented SafeGluco study (RAG-SafeGluco).

Weinstock (T1D Exchange, older adults) and D1NAMO CGM data as distributed by GlucoBench.
Rules (as in the SafeGluco real-data study, fixed before modelling):
  * 5-min grid, duplicates averaged; input gaps up to 30 min linearly interpolated, windows whose
    60-min input touches a longer gap discarded; targets are real readings only (missing -> NaN).
  * Weinstock: patients with >= 7 days and >= 1500 readings; last 4 days = test block, earlier days =
    training period split chronologically 70/15/15 (train / validation / calibration);
    patient-level split with seed 2026: 30 development patients, all others unseen.
  * D1NAMO: patients with >= 2 days of CGM; first 12 h used only as history (and personal memory), rest tested.
Outputs one compressed npz per dataset with per-patient arrays.
"""
import argparse
import numpy as np
import pandas as pd

L, H, MAXGAP = 12, 12, 6  # 60-min input, 60-min horizon, 30-min max interpolated gap
CTX = 36  # 3-h context window for descriptors


def grid_series(df, tcol="time", gcol="gl"):
    t = pd.to_datetime(df[tcol])
    t0 = t.min()
    k = np.round((t - t0).dt.total_seconds() / 300.0).astype(int)
    s = pd.Series(df[gcol].values, index=k).groupby(level=0).mean()
    n = int(k.max()) + 1
    g = np.full(n, np.nan)
    g[s.index.values] = s.values
    tod = ((t0.hour * 60 + t0.minute) + 5 * np.arange(n)) % 1440  # minute of day
    return g, tod


def interp_short(g, maxgap=MAXGAP):
    """Linear interpolation of interior gaps of at most `maxgap` steps; longer gaps stay NaN."""
    gi = g.copy()
    isn = np.isnan(g)
    if not isn.any():
        return gi
    idx = np.arange(len(g))
    # runs of NaN
    d = np.diff(np.concatenate([[0], isn.astype(int), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    for s, e in zip(starts, ends):
        if s == 0 or e == len(g) or (e - s) > maxgap:
            continue
        gi[s:e] = np.interp(idx[s:e], [s - 1, e], [g[s - 1], g[e]])
    return gi


def windows(g, gi, t_lo, t_hi):
    """Issue indices t in [t_lo, t_hi) with a complete (interpolated) 60-min input ending at t."""
    ok = ~np.isnan(gi)
    c = np.concatenate([[0], np.cumsum(ok)])
    ts = np.arange(max(t_lo, L - 1), min(t_hi, len(g)))
    full = (c[ts + 1] - c[ts + 1 - L]) == L
    ts = ts[full & ~np.isnan(g[ts])]  # last input reading must be real
    return ts


def build(g, tod, blocks):
    gi = interp_short(g)
    g = np.concatenate([g, np.full(H, np.nan)])  # pad so that t + h is always a valid index
    gi = np.concatenate([gi, np.full(H, np.nan)])
    tod = np.concatenate([tod, (tod[-1] + 5 * np.arange(1, H + 1)) % 1440])
    out = {"g": g.astype(np.float32), "gi": gi.astype(np.float32), "tod": tod.astype(np.int16)}
    for name, (lo, hi) in blocks.items():
        out["t_" + name] = windows(g, gi, lo, min(hi, len(g) - H)).astype(np.int32)
    return out


def weinstock(path, seed=2026, n_dev=30):
    df = pd.read_csv(path)
    base_cols = ["InsDeliveryMethod", "NumSHSinceT1DDiag", "T1DDiagAge", "UnitsInsTotal", "Gender"]
    pats, meta = {}, {}
    for pid, d in df.groupby("id"):
        d = d.sort_values("time")
        t = pd.to_datetime(d["time"])
        days = (t.max() - t.min()).total_seconds() / 86400
        if days < 7 or d["gl"].notna().sum() < 1500:
            continue
        g, tod = grid_series(d)
        n = len(g)
        test0 = n - 4 * 288
        tr_end = test0
        a, b = int(0.70 * tr_end), int(0.85 * tr_end)
        pats[int(pid)] = build(g, tod, {"train": (0, a), "val": (a, b), "cal": (b, tr_end), "test": (test0, n)})
        meta[int(pid)] = {c: d[c].iloc[0] for c in base_cols}
    ids = np.array(sorted(pats))
    perm = np.random.default_rng(seed).permutation(ids)
    dev = set(perm[:n_dev].tolist())
    return pats, meta, dev


def d1namo(path):
    df = pd.read_csv(path)
    pats = {}
    for pid, d in df.groupby("id"):
        d = d.sort_values("time").dropna(subset=["gl"])
        t = pd.to_datetime(d["time"])
        if (t.max() - t.min()).total_seconds() / 86400 < 2:
            continue
        g, tod = grid_series(d)
        n = len(g)
        h12 = 144
        pats[int(pid)] = build(g, tod, {"hist": (0, h12), "test": (h12, n)})
    return pats


def save(path, pats, meta=None, dev=None):
    arrs = {}
    for pid, d in pats.items():
        for k, v in d.items():
            arrs[f"{pid}/{k}"] = v
    arrs["ids"] = np.array(sorted(pats), dtype=np.int32)
    if dev is not None:
        arrs["dev"] = np.array(sorted(dev), dtype=np.int32)
    if meta is not None:
        m = pd.DataFrame.from_dict(meta, orient="index")
        m.index.name = "id"
        m.to_csv(path.replace(".npz", "_meta.csv"))
    np.savez_compressed(path, **arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="../data/raw_data")
    ap.add_argument("--out", default="../data")
    a = ap.parse_args()
    pats, meta, dev = weinstock(f"{a.raw}/weinstock.csv")
    save(f"{a.out}/weinstock.npz", pats, meta, dev)
    unseen = [p for p in pats if p not in dev]
    nte = sum(np.sum(~np.isnan(pats[p]["g"][pats[p]["t_test"] + 6])) for p in unseen)
    lows = sum(np.sum(pats[p]["g"][pats[p]["t_test"] + 6] < 70) for p in unseen)
    print(f"Weinstock: {len(pats)} included, {len(dev)} development, {len(unseen)} unseen; "
          f"unseen test windows with a 30-min target: {nte}, of which below 70: {lows}")
    dp = d1namo(f"{a.raw}/dubosson.csv")
    save(f"{a.out}/d1namo.npz", dp)
    print(f"D1NAMO: {len(dp)} patients; test windows: {sum(len(d['t_test']) for d in dp.values())}")


if __name__ == "__main__":
    main()

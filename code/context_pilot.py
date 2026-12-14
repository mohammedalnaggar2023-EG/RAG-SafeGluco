#!/usr/bin/env python3
"""Context pilot: does meal / insulin / activity context help, and does retrieval help once context exists?

Datasets with event records:
  d1namo  GlucoBench's processed D1NAMO (insulin, meal calories, activity, heart rate; already continuous)
  hupa    HUPA-UCM preprocessed CSVs (bolus/basal insulin, carbohydrate grams, steps, heart rate; sparse
          events converted to insulin- and carbohydrates-on-board) - run with --dataset hupa --hupa_dir DIR

Leave-one-patient-out: models are trained on all other patients (last 15% of each for early stopping) and
tested on the held-out patient after its first 12 h; personal memory = the held-out patient's own past.
Variants (same BiLSTM-TCN backbone and hypoglycemia-weighted loss):
  cgm        CGM only
  num        CGM + event channels (numeric)
  text       CGM + context sentence (glucose state + events) encoded by all-MiniLM-L6-v2
  rag        CGM + retrieval (population = training patients, personal = own past), event-aware keys
  rag_text   rag + context sentence
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

import rag_lib as R
from prep import grid_series, interp_short, windows

COV = ["insulin", "carbs", "activity", "hr"]


# --------------------------------------------------------------------------------------
def on_board(x, half_life_steps):
    """Exponentially decaying amount on board from sparse event amounts (5-min grid)."""
    k = np.log(2) / half_life_steps
    out = np.zeros_like(x)
    acc = 0.0
    for i, v in enumerate(np.nan_to_num(x)):
        acc = acc * np.exp(-k) + v
        out[i] = acc
    return out


def load_d1namo(raw):
    df = pd.read_csv(f"{raw}/dubosson.csv")
    pats = {}
    for pid, d in df.groupby("id"):
        d = d.sort_values("time")
        t = pd.to_datetime(d["time"])
        if (t.max() - t.min()).total_seconds() / 86400 < 2:
            continue
        g, tod = grid_series(d)
        k = np.round((t - t.min()).dt.total_seconds() / 300).astype(int).values
        cov = {}
        for c, src in zip(COV, ["fast_insulin", "calories", "Activity", "HR"]):
            s = pd.Series(d[src].values, index=k).groupby(level=0).mean()
            v = np.full(len(g), np.nan)
            v[s.index.values] = s.values
            cov[c] = pd.Series(v).ffill(limit=6).fillna(0).values
        pats[int(pid)] = (g, tod, cov)
    return pats


def load_hupa(dirname):
    pats = {}
    for f in sorted(glob.glob(os.path.join(dirname, "HUPA*.csv"))):
        d = pd.read_csv(f, sep=None, engine="python")
        d.columns = [c.strip().lower() for c in d.columns]
        tcol = [c for c in d.columns if "time" in c][0]
        d = d.rename(columns={tcol: "time", "glucose": "gl"}).sort_values("time")
        g, tod = grid_series(d)
        t = pd.to_datetime(d["time"])
        k = np.round((t - t.min()).dt.total_seconds() / 300).astype(int).values

        def col(name):
            s = pd.Series(d[name].values if name in d else np.zeros(len(d)), index=k).groupby(level=0).sum()
            v = np.zeros(len(g))
            v[s.index.values] = s.values
            return v
        bolus = col("bolus_volume_delivered")
        basal = col("basal_rate") / 12.0  # U/h -> U per 5 min
        cov = {"insulin": on_board(bolus + basal, 15), "carbs": on_board(col("carb_input"), 9),
               "activity": pd.Series(col("steps")).rolling(6, min_periods=1).sum().values,
               "hr": pd.Series(col("heart_rate")).replace(0, np.nan).ffill(limit=6).fillna(0).values}
        pid = int("".join(ch for ch in os.path.basename(f) if ch.isdigit()))
        pats[pid] = (g, tod, cov)
    return pats


# --------------------------------------------------------------------------------------
def make_table(pats, hist_steps=144):
    rows = {k: [] for k in ["pid", "t", "X", "Y", "F", "tod", "ctx", "C", "test"]}
    for p, (g, tod, cov) in pats.items():
        gi = interp_short(g)
        H = R.H
        g2 = np.concatenate([g, np.full(H, np.nan)])
        gi2 = np.concatenate([gi, np.full(H, np.nan)])
        ts = windows(g2, gi2, 0, len(g))
        d = {"g": g2, "gi": gi2, "tod": np.concatenate([tod, (tod[-1] + 5 * np.arange(1, H + 1)) % 1440])}
        X, Y, F, td, ctx = R.window_arrays(d, ts)
        C = np.stack([np.concatenate([cov[c], np.zeros(H)])[ts[:, None] + np.arange(-R.L + 1, 1)[None, :]]
                      for c in COV], -1).astype(np.float32)
        for k, v in zip(["pid", "t", "X", "Y", "F", "tod", "ctx", "C", "test"],
                        [np.full(len(ts), p), ts, X, Y, F, td, ctx, C, ts >= hist_steps]):
            rows[k].append(v)
    return {k: np.concatenate(v) for k, v in rows.items()}


def level(v, cuts, names):
    return names[int(np.digitize(v, cuts))]


def event_text(T, scales):
    out = []
    base = R.context_text(T["X"], T["tod"], T["ctx"], None)
    for s, c in zip(base, T["C"][:, -1, :]):
        ins = level(c[0] / scales[0], [0.05, 0.5, 1.5], ["no active insulin", "little active insulin",
                                                         "moderate active insulin", "a lot of active insulin"])
        meal = level(c[1] / scales[1], [0.05, 0.5, 1.5], ["no recent meal", "a light recent meal",
                                                          "a moderate recent meal", "a large recent meal"])
        act = level(c[2] / scales[2], [0.5, 1.0, 2.0], ["resting", "lightly active", "moderately active", "very active"])
        hr = "heart rate is unknown" if c[3] <= 0 else f"heart rate is about {int(round(c[3] / 10) * 10)} beats per minute"
        out.append(f"{s} There is {ins} and {meal}. The patient is {act} and {hr}.")
    return out


def event_keys(T, scales):
    k = R.keys(T["X"])
    c = T["C"][:, -1, :2] / scales[:2]
    return np.concatenate([k, 1.5 * np.log1p(c)], 1).astype(np.float32)


def retrieve(T, train_mask, test_pid, keys_all):
    """Population = training patients' windows with complete futures; personal = held-out patient's own past."""
    val = (T["F"] - T["X"][:, -1:]).astype(np.float32)
    okf = ~np.isnan(T["F"]).any(1)
    n, k = len(T["X"]), R.K_POP + R.K_PER
    V = np.zeros((n, k, R.H), np.float32)
    D = np.zeros((n, k), np.float32)
    S = np.zeros((n, k), np.float32)
    M = np.zeros((n, k), bool)
    for p in np.unique(T["pid"]):
        q = np.where(T["pid"] == p)[0]
        pool = np.where(train_mask & okf & (T["pid"] != p))[0]
        I, Dd = R._topk(keys_all[q], keys_all[pool], R.K_POP)
        ok = I >= 0
        V[q[:, None], np.arange(R.K_POP)[None, :]] = np.where(ok[..., None], val[pool[np.maximum(I, 0)]], 0)
        D[q, :R.K_POP], M[q, :R.K_POP] = np.where(ok, Dd, 0), ok
        own = q[okf[q]]
        tq, tm = T["t"][q], T["t"][own]
        I, Dd = R._topk(keys_all[q], keys_all[own], R.K_PER, mask_fn=lambda a, b: (tm[None, :] + R.GAP) <= tq[a:b, None])
        ok = I >= 0
        V[q[:, None], R.K_POP + np.arange(R.K_PER)[None, :]] = np.where(ok[..., None], val[own[np.maximum(I, 0)]], 0)
        D[q, R.K_POP:], S[q, R.K_POP:], M[q, R.K_POP:] = np.where(ok, Dd, 0), 1.0, ok
    return V, D, S, M


def tensors(T, idx, ymu, ysd, variant, extra, cs):
    X, Y = T["X"][idx], T["Y"][idx]
    last = X[:, -1]
    xn = ((X - 140.0) / 50.0)[..., None]
    if variant == "num":
        xn = np.concatenate([xn, np.log1p(T["C"][idx] / cs)], -1)
    out = {"xn": torch.from_numpy(xn.astype(np.float32)), "last": torch.from_numpy(last.astype(np.float32))}
    ys = (Y - last[:, None] - ymu) / ysd
    out["ys"] = torch.from_numpy(np.nan_to_num(ys).astype(np.float32))
    out["m"] = torch.from_numpy((~np.isnan(ys)).astype(np.float32))
    if variant.startswith("rag"):
        V, D, S, M = extra["nb"]
        out.update(V=torch.from_numpy(V[idx] / 50.0), D=torch.from_numpy(D[idx]), S=torch.from_numpy(S[idx]),
                   M=torch.from_numpy(M[idx]))
    if variant in ("text", "rag_text"):
        out["ctx"] = torch.from_numpy(extra["E"][idx])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="d1namo", choices=["d1namo", "hupa"])
    ap.add_argument("--raw", default="../data/raw_data")
    ap.add_argument("--hupa_dir", default="../data/hupa")
    ap.add_argument("--out", default="../results/context")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default="cgm,num,text,rag,rag_text")
    a = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs(a.out, exist_ok=True)
    pats = load_d1namo(a.raw) if a.dataset == "d1namo" else load_hupa(a.hupa_dir)
    T = make_table(pats)
    cs = np.array([np.percentile(T["C"][..., j][T["C"][..., j] > 0], 50) if (T["C"][..., j] > 0).any() else 1.0
                   for j in range(len(COV))], np.float32)
    texts = event_text(T, cs)
    E, nu = R.encode_texts(texts, os.path.join(a.out, "emb_cache"))
    keys_all = event_keys(T, cs)
    print(f"{a.dataset}: {len(pats)} patients, {len(T['X'])} windows, {nu} distinct context sentences")
    print("example:", texts[len(texts) // 2])
    rows = []
    for p in sorted(pats):
        trm = T["pid"] != p
        V, D, S, M = retrieve(T, trm, p, keys_all)
        extra = {"nb": (V, D, S, M), "E": E}
        # chronological 85/15 split of each training patient for early stopping
        tr, va = [], []
        for q in np.unique(T["pid"][trm]):
            w = np.where((T["pid"] == q) & ~np.isnan(T["Y"]).all(1))[0]
            w = w[np.argsort(T["t"][w])]
            c = int(0.85 * len(w))
            tr.append(w[:c]); va.append(w[c:])
        tr, va = np.concatenate(tr), np.concatenate(va)
        te = np.where((T["pid"] == p) & T["test"])[0]
        delta = T["Y"][tr] - T["X"][tr][:, -1:]
        ymu, ysd = np.nanmean(delta, 0).astype(np.float32), np.nanstd(delta, 0).astype(np.float32)
        for v in a.variants.split(","):
            for seed in map(int, a.seeds.split(",")):
                Ttr, Tva, Tte = (tensors(T, i, ymu, ysd, v, extra, cs) for i in (tr, va, te))
                ind = Ttr["xn"].shape[-1]
                cd = Ttr["ctx"].shape[1] if "ctx" in Ttr else 0
                torch.manual_seed(seed)
                model = R.RAG(ctx_dim=cd, in_dim=ind) if v.startswith("rag") else R.Base(ctx_dim=cd, in_dim=ind)
                model = R.train(model, Ttr, Tva, ymu, ysd, seed, epochs=40, patience=6, log=lambda *_: None)
                P = R.predict(model, Tte, ymu, ysd)
                Y = T["Y"][te]
                for h in (6, 12):
                    y, yh = Y[:, h - 1], P[:, h - 1]
                    ok = ~np.isnan(y)
                    lo = ok & (y < 70)
                    rows.append(dict(pid=p, variant=v, seed=seed, h=h * 5, n=int(ok.sum()), n_low=int(lo.sum()),
                                     rmse=float(np.sqrt(np.mean((yh[ok] - y[ok]) ** 2))),
                                     rmse_low=float(np.sqrt(np.mean((yh[lo] - y[lo]) ** 2))) if lo.any() else np.nan))
                np.save(os.path.join(a.out, f"{a.dataset}_{p}_{v}_s{seed}.npy"), P.astype(np.float32))
            print(f"patient {p} {v} done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{a.dataset}_lopo.csv"), index=False)
    df = pd.DataFrame(rows)
    pp = df.groupby(["variant", "h", "pid"])[["rmse", "rmse_low"]].mean().reset_index()
    print(pp.groupby(["variant", "h"])[["rmse", "rmse_low"]].mean().round(2))
    json.dump({"texts_example": texts[:5]}, open(os.path.join(a.out, f"{a.dataset}_examples.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

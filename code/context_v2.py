#!/usr/bin/env python3
"""Context-aware RAG with a safety guarantee, on event-rich CGM data (HUPA-UCM main, D1NAMO secondary).

Improvements over context_pilot.py:
  * event features with clinical meaning: insulin on board (IOB), carbohydrates on board (COB), minutes since the
    last meal and the last bolus, steps in the last 30 min, heart rate;
  * meal-anchored retrieval: past episodes are matched on glucose shape and level AND on meal, insulin, activity
    and time of day, so the model sees how glucose responded to similar meals before (personal and population);
  * context sentences that state the events in words, encoded by a frozen sentence encoder (or, with --emb, by
    embeddings of summaries written by a generative LLM, see notebooks/llm_context_gpu.ipynb);
  * transfer: the backbone is pretrained on 187 Weinstock patients (CGM only) and fine-tuned with context;
  * safety layer on every variant: offline CRC threshold from the training patients plus the held-out patient's
    history, online CRC on the test period (target miss rate 10%), Pooled-Mondrian intervals;
  * patient-level cross-validation: leave-one-patient-out for <= 10 patients, otherwise 5 folds.
Each held-out patient: first 25% of its record = history (personal memory and personal calibration), rest = test.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

import evaluate as E
import rag_lib as R
from prep import grid_series, interp_short, windows

HALF_IOB, HALF_COB = 12, 9  # half-lives in 5-min steps (60 and 45 min)
EV = ["iob", "cob", "since_meal", "since_bolus", "steps30", "hr"]
VARIANTS = {
    "cgm": dict(pre=False), "cgm_pt": dict(pre=True), "num_pt": dict(pre=True, num=True),
    "text_pt": dict(pre=True, text=True), "num_text_pt": dict(pre=True, num=True, text=True),
    "rag_pt": dict(pre=True, rag=True), "rag_text_pt": dict(pre=True, rag=True, text=True),
    # stronger low-glucose weighting in the loss (alpha 8 instead of 4)
    "cgm_pt_hw": dict(pre=True, alpha=8.0), "rag_text_pt_hw": dict(pre=True, rag=True, text=True, alpha=8.0),
    # personal episodic memory: all 16 retrieved episodes from the patient's own past (>= 2 h old), none from others
    "rag_per_text_pt": dict(pre=True, rag=True, text=True, mem="personal"),
    "rag_per_text_pt_hw": dict(pre=True, rag=True, text=True, mem="personal", alpha=8.0),
    # need --emb (summaries written by a generative LLM, notebooks/llm_context_gpu.ipynb)
    "llm_pt": dict(pre=True, text="llm"), "rag_llm_pt": dict(pre=True, rag=True, text="llm"),
}


# --------------------------------------------------------------------------------------- loading
def decay(x, half):
    k = np.exp(-np.log(2) / half)
    out, acc = np.zeros(len(x)), 0.0
    for i, v in enumerate(np.nan_to_num(x)):
        acc = acc * k + v
        out[i] = acc
    return out


def since(events, cap=72):
    out, last = np.full(len(events), cap, float), None
    for i, v in enumerate(np.nan_to_num(events)):
        if v > 0:
            last = i
        if last is not None:
            out[i] = min(i - last, cap)
    return out * 5.0  # minutes


def on_grid(d, k, n, col, how="sum"):
    if col not in d:
        return np.zeros(n)
    s = pd.Series(pd.to_numeric(d[col], errors="coerce").values, index=k)
    s = s.groupby(level=0).sum() if how == "sum" else s.groupby(level=0).mean()
    v = np.full(n, np.nan if how == "mean" else 0.0)
    v[s.index.values] = s.values
    return v


SOURCES = {}  # pid -> (raw CGM source, median abs. difference to the preprocessed series, readings used)


def load_hupa(dirname, max_days=28, raw_dir=""):
    """Each record is cut to its first `max_days` days, so that the three multi-month records (HUPA0026-28)
    do not dominate training and testing.
    raw_dir: glucose from the raw sensor readings (causal, see hupa_raw.py) instead of the preprocessed 5-min
    glucose, which is interpolated between 15-min readings and so leaks up to 15 min of the future into inputs."""
    import hupa_raw
    pats = {}
    for f in sorted(glob.glob(os.path.join(dirname, "HUPA*.csv"))):
        d = pd.read_csv(f, sep=None, engine="python")
        d.columns = [c.strip().lower() for c in d.columns]
        tcol = next(c for c in d.columns if "time" in c)
        gcol = next(c for c in d.columns if "glucose" in c)
        d = d.rename(columns={tcol: "time", gcol: "gl"})
        d["time"] = pd.to_datetime(d["time"])
        d = d.sort_values("time").reset_index(drop=True)
        d = d[d["time"] < d["time"].min() + pd.Timedelta(days=max_days)]
        dg = d.dropna(subset=["gl"])
        g, tod = grid_series(dg)
        n = len(g)
        if raw_dir:
            pid_ = int("".join(ch for ch in os.path.basename(f) if ch.isdigit()))
            t0 = dg["time"].min()
            srcs = hupa_raw.raw_cgm(raw_dir, pid_, t0 - pd.Timedelta(minutes=3), t0 + pd.Timedelta(minutes=5 * (n - 1) + 2))
            if not srcs:  # no CGM in the raw files (HUPA0009, HUPA0010): leave the patient out
                SOURCES[pid_] = ("none", np.nan, 0)
                continue
            src, mad = hupa_raw.choose_source(srcs, dg["time"], dg["gl"].values)
            s = srcs[src]
            kr = np.round((s["time"] - t0).dt.total_seconds().values / 300).astype(int)
            okr = (kr >= 0) & (kr < n)
            gs = pd.Series(s["gl"].values[okr], index=kr[okr]).groupby(level=0).mean()
            g = np.full(n, np.nan)
            g[gs.index.values] = gs.values
            SOURCES[pid_] = (src, mad, int(okr.sum()))
        k = np.round((d["time"] - dg["time"].min()).dt.total_seconds() / 300).astype(int).values
        keep = (k >= 0) & (k < n)
        d, k = d[keep], k[keep]
        bolus = on_grid(d, k, n, "bolus_volume_delivered")
        basal = on_grid(d, k, n, "basal_rate", "mean")
        basal = pd.Series(basal).ffill().fillna(0).values  # preprocessed files give units per 5-min interval
        carbs = on_grid(d, k, n, "carb_input")
        steps = on_grid(d, k, n, "steps")
        hr = pd.Series(on_grid(d, k, n, "heart_rate", "mean")).replace(0, np.nan).ffill(limit=6).fillna(0).values
        ev = {"iob": decay(bolus + basal, HALF_IOB), "cob": decay(carbs, HALF_COB), "since_meal": since(carbs),
              "since_bolus": since(bolus), "steps30": pd.Series(steps).rolling(6, min_periods=1).sum().values, "hr": hr}
        raw = {"carbs": carbs, "bolus": bolus}
        pid = int("".join(ch for ch in os.path.basename(f) if ch.isdigit()))
        pats[pid] = (g, tod, ev, raw)
    return pats


def load_d1namo(raw_dir):
    df = pd.read_csv(f"{raw_dir}/dubosson.csv")
    pats = {}
    for pid, d in df.groupby("id"):
        d = d.sort_values("time")
        t = pd.to_datetime(d["time"])
        if (t.max() - t.min()).total_seconds() / 86400 < 2:
            continue
        g, tod = grid_series(d)
        n = len(g)
        k = np.round((t - t.min()).dt.total_seconds() / 300).astype(int).values
        col = {c: pd.Series(on_grid(d, k, n, c, "mean")).ffill(limit=6).fillna(0).values
               for c in ["fast_insulin", "calories", "Activity", "HR"]}
        ev = {"iob": col["fast_insulin"], "cob": col["calories"], "since_meal": np.full(n, 360.0),
              "since_bolus": np.full(n, 360.0), "steps30": col["Activity"], "hr": col["HR"]}
        pats[int(pid)] = (g, tod, ev, {"carbs": np.zeros(n), "bolus": np.zeros(n)})
    return pats


# --------------------------------------------------------------------------------------- tables
def make_table(pats, hist_frac=0.25):
    rows = {k: [] for k in ["pid", "t", "X", "Y", "F", "tod", "ctx", "C", "e", "hist"]}
    for p, (g, tod, ev, raw) in pats.items():
        gi = interp_short(g)
        Hh = R.H
        g2, gi2 = np.concatenate([g, np.full(Hh, np.nan)]), np.concatenate([gi, np.full(Hh, np.nan)])
        ts = windows(g2, gi2, 0, len(g))
        d = {"g": g2, "gi": gi2, "tod": np.concatenate([tod, (tod[-1] + 5 * np.arange(1, Hh + 1)) % 1440])}
        X, Y, F, td, ctx = R.window_arrays(d, ts)
        evm = np.stack([np.concatenate([ev[c], np.zeros(Hh)]) for c in EV], -1).astype(np.float32)
        C = evm[ts[:, None] + np.arange(-R.L + 1, 1)[None, :]]
        cut = int(hist_frac * len(g))
        for kk, v in zip(rows, [np.full(len(ts), p), ts, X, Y, F, td, ctx, C, evm[ts], ts < cut]):
            rows[kk].append(v)
    return {k: np.concatenate(v) for k, v in rows.items()}


def scales(T):
    return np.array([max(np.percentile(T["e"][:, j][T["e"][:, j] > 0], 75), 1e-3) if (T["e"][:, j] > 0).any() else 1.0
                     for j in range(len(EV))], np.float32)


def sentences(T, sc):
    base = R.context_text(T["X"], T["tod"], T["ctx"], None)
    out = []
    for s, e in zip(base, T["e"]):
        iob, cob, sm, sb, st, hr = e
        if sm < 240 and cob >= 5:
            meal = f"A meal of about {int(round(cob / 10.0) * 10)} g of carbohydrate is still being absorbed; the last meal was {int(round(sm / 10.0) * 10)} minutes ago."
        else:
            meal = ("Meal energy on board is " + ("none" if cob <= 0 else "low" if cob < sc[1] / 2 else "moderate" if cob < sc[1] else "high") + ".")
        ins = (f"About {iob:.1f} units of insulin are active" + (f", the last bolus was {int(round(sb / 10.0) * 10)} minutes ago." if sb < 360 else "."))
        act = ("The patient is resting" if st <= 0 else f"The patient took about {int(round(st / 100.0) * 100)} steps in the last 30 minutes"
               if sc[4] > 50 else "The patient is " + ("lightly" if st < sc[4] else "very") + " active")
        act += f", heart rate about {int(round(hr / 10.0) * 10)} beats per minute." if hr > 0 else "."
        out.append(f"{s} {meal} {ins} {act}")
    return out


def event_keys(T, sc):
    k = R.keys(T["X"])
    e = T["e"]
    ang = 2 * np.pi * T["tod"].astype(np.float32) / 1440
    extra = np.stack([1.5 * np.log1p(e[:, 0] / sc[0]), 1.5 * np.log1p(e[:, 1] / sc[1]), np.minimum(e[:, 2], 360) / 120.0,
                      np.minimum(e[:, 3], 360) / 120.0, 0.5 * np.log1p(e[:, 4] / sc[4]), np.cos(ang), np.sin(ang)], 1)
    return np.concatenate([k, extra], 1).astype(np.float32)


def retrieve(T, pool_mask, keys_all):
    val = (T["F"] - T["X"][:, -1:]).astype(np.float32)
    okf = ~np.isnan(T["F"]).any(1)
    n, kk = len(T["X"]), R.K_POP + R.K_PER
    V, D, S, M = (np.zeros((n, kk, R.H), np.float32), np.zeros((n, kk), np.float32), np.zeros((n, kk), np.float32),
                  np.zeros((n, kk), bool))
    for p in np.unique(T["pid"]):
        q = np.where(T["pid"] == p)[0]
        pool = np.where(pool_mask & okf & (T["pid"] != p))[0]
        if len(pool):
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


def retrieve_personal(T, keys_all, k=16, gap=None):
    """Personal episodic memory: the k nearest windows of the same patient that ended >= `gap` steps before the query."""
    gap = R.GAP if gap is None else gap
    val = (T["F"] - T["X"][:, -1:]).astype(np.float32)
    okf = ~np.isnan(T["F"]).any(1)
    n = len(T["X"])
    V, D, S, M = np.zeros((n, k, R.H), np.float32), np.zeros((n, k), np.float32), np.ones((n, k), np.float32), np.zeros((n, k), bool)
    for p in np.unique(T["pid"]):
        q = np.where(T["pid"] == p)[0]
        own = q[okf[q]]
        tq, tm = T["t"][q], T["t"][own]
        I, Dd = R._topk(keys_all[q], keys_all[own], k, mask_fn=lambda a, b: (tm[None, :] + gap) <= tq[a:b, None])
        ok = I >= 0
        V[q] = np.where(ok[..., None], val[own[np.maximum(I, 0)]], 0)
        D[q], M[q] = np.where(ok, Dd, 0), ok
    return V, D, S, M


def tensors(T, idx, ymu, ysd, cfg, extra, sc):
    X, Y = T["X"][idx], T["Y"][idx]
    last = X[:, -1]
    xn = ((X - 140.0) / 50.0)[..., None]
    if cfg.get("num"):
        C = T["C"][idx].copy()
        C[..., 2:4] = np.minimum(C[..., 2:4], 360) / 360.0
        for j in (0, 1, 4, 5):
            C[..., j] = np.log1p(np.maximum(C[..., j], 0) / sc[j])
        xn = np.concatenate([xn, C], -1)
    out = {"xn": torch.from_numpy(xn.astype(np.float32)), "last": torch.from_numpy(last.astype(np.float32))}
    ys = (Y - last[:, None] - ymu) / ysd
    out["ys"] = torch.from_numpy(np.nan_to_num(ys).astype(np.float32))
    out["m"] = torch.from_numpy((~np.isnan(ys)).astype(np.float32))
    if cfg.get("rag"):
        V, D, S, M = extra["nb"]
        out.update(V=torch.from_numpy(V[idx] / 50.0), D=torch.from_numpy(D[idx]), S=torch.from_numpy(S[idx]),
                   M=torch.from_numpy(M[idx]))
    if cfg.get("text"):
        out["ctx"] = torch.from_numpy(extra["E_llm" if cfg["text"] == "llm" else "E"][idx])
    return out


def load_backbone(model, path):
    if not path or not os.path.exists(path):
        return model
    sd = torch.load(path, weights_only=False)["state"]
    own = model.state_dict()
    take = {k: v for k, v in sd.items() if k.startswith("bb.") and k in own and own[k].shape == v.shape}
    own.update(take)
    model.load_state_dict(own)
    return model


# --------------------------------------------------------------------------------------- safety layer
def safety(T, P, cal_idx, te_idx, pats, h):
    """Offline CRC threshold from calibration rows, online CRC on the held-out test rows (per patient)."""
    k = h - 1
    yc, pc = T["Y"][cal_idx, k], P[cal_idx, k]
    theta0 = E.crc_threshold(pc[~np.isnan(yc) & (yc < 70)])
    r_pool = {b: np.sort((yc - pc)[~np.isnan(yc) & (E.bins(pc) == b)]) for b in range(3)}
    rows = []
    for p in np.unique(T["pid"][te_idx]):
        m = te_idx[T["pid"][te_idx] == p]
        tt, yt, yht = T["t"][m], T["Y"][m, k], P[m, k]
        th = E.online_crc(tt, yht, yt, h, theta0)
        alarm = yht < th
        low = ~np.isnan(yt) & (yt < 70)
        g = interp_short(pats[p][0])  # episodes on the real readings, joined across the 15-min Libre spacing
        st = E.alarm_stats(tt, alarm, np.concatenate([g, np.full(R.H, np.nan)]), int(tt.min()), int(tt.max()) + 1, h)
        b = E.bins(yht)
        lo = np.array([yht[i] + E.q_level(r_pool[b[i]], E.ALPHA / 2) for i in range(len(yht))])
        hi = np.array([yht[i] + E.q_level(r_pool[b[i]], 1 - E.ALPHA / 2) for i in range(len(yht))])
        ok = ~np.isnan(yt)
        cov = ((yt[ok] >= lo[ok]) | ((yt[ok] <= 40) & (lo[ok] <= 40))) & (yt[ok] <= hi[ok])
        rows.append(dict(pid=p, h=h * 5, miss_n=int((low & ~alarm).sum()), low_n=int(low.sum()), ep=st["n_ep"],
                         early=st["early"], fa=st["fa"], days=st["days"], coverage=float(cov.mean())))
    return rows


# --------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hupa", choices=["hupa", "d1namo"])
    ap.add_argument("--hupa_dir", default="../data/hupa")
    ap.add_argument("--raw", default="../data/raw_data")
    ap.add_argument("--out", default="../results/context_v2")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--dump_prompts", default="", help="write the structured LLM prompts (one per window) to this .jsonl and stop")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--backbone", default="../models/backbone_weinstock.pt")
    ap.add_argument("--emb", default="", help="optional .npy of LLM-summary embeddings aligned with the windows")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--max_days", type=int, default=28)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--train_stride", type=int, default=1, help="use every k-th training window (test windows: all)")
    ap.add_argument("--raw_glucose", default="", help="HUPA raw-data folder: glucose from raw sensor readings (causal)")
    ap.add_argument("--save_models", action="store_true", help="also save model weights and calibration predictions")
    ap.add_argument("--k_per", type=int, default=16, help="episodes retrieved by the personal-memory variants")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("RAG_THREADS", "2")))
    os.makedirs(a.out, exist_ok=True)
    pats = load_hupa(a.hupa_dir, a.max_days, a.raw_glucose) if a.dataset == "hupa" else load_d1namo(a.raw)
    if SOURCES:
        pd.DataFrame([dict(pid=p, source=s, median_abs_diff_to_preprocessed=m, readings=n) for p, (s, m, n) in SOURCES.items()]
                     ).to_csv(os.path.join(a.out, f"{a.dataset}_glucose_sources.csv"), index=False)
    T = make_table(pats)
    sc = scales(T)
    texts = sentences(T, sc)
    E_, nu = R.encode_texts(texts, os.path.join(a.out, "emb_cache"))
    E_llm = np.load(a.emb).astype(np.float32) if a.emb else None
    if E_llm is not None and len(E_llm) != len(texts):
        raise SystemExit(f"--emb has {len(E_llm)} rows, expected {len(texts)} (one per window, same data)")
    if E_llm is None:
        a.variants = ",".join(v for v in a.variants.split(",") if VARIANTS[v].get("text") != "llm")
    if a.dump_prompts:
        with open(a.dump_prompts, "w") as fh:
            for s_, e, x in zip(texts, T["e"], T["X"]):
                fh.write(json.dumps({"situation": s_, "glucose_last_hour": [int(v) for v in x[::2]]}) + "\n")
        print(f"wrote {len(texts)} prompts to {a.dump_prompts}")
        return
    keys_all = event_keys(T, sc)
    ids = sorted(pats)
    rng = np.random.default_rng(2026)
    folds = [[p] for p in ids] if len(ids) <= 10 else [list(f) for f in np.array_split(rng.permutation(ids), 5)]
    print(f"{a.dataset}: {len(ids)} patients, {len(T['X'])} windows, {len(folds)} folds, {nu} distinct sentences", flush=True)
    json.dump({"examples": texts[:: max(1, len(texts) // 8)][:8], "scales": sc.tolist(), "folds": [list(map(int, f)) for f in folds]},
              open(os.path.join(a.out, f"{a.dataset}_setup.json"), "w"), indent=1)
    acc, saf = [], []
    NBp = None  # personal memory does not depend on the fold
    for fi, held in enumerate(folds):
        held = np.isin(T["pid"], held)
        V, D, S, M = retrieve(T, ~held, keys_all)
        extra = {"nb": (V, D, S, M), "E": E_, "E_llm": E_llm}
        tr, va = [], []
        for q in np.unique(T["pid"][~held]):
            w = np.where((T["pid"] == q) & ~np.isnan(T["Y"]).all(1))[0]
            w = w[np.argsort(T["t"][w])]
            c = int(0.85 * len(w))
            tr.append(w[:c][::a.train_stride]); va.append(w[c:][::a.train_stride])
        tr, va = np.concatenate(tr), np.concatenate(va)
        te = np.where(held & ~T["hist"])[0]
        cal = np.concatenate([va, np.where(held & T["hist"])[0]])
        delta = T["Y"][tr] - T["X"][tr][:, -1:]
        ymu, ysd = np.nanmean(delta, 0).astype(np.float32), np.nanstd(delta, 0).astype(np.float32)
        for v in a.variants.split(","):
            cfg = VARIANTS[v]
            if cfg.get("mem") == "personal":
                if NBp is None:
                    NBp = retrieve_personal(T, keys_all, a.k_per)
                extra_v = dict(extra, nb=NBp)
            else:
                extra_v = extra
            for seed in map(int, a.seeds.split(",")):
                f = os.path.join(a.out, f"{a.dataset}_f{fi}_{v}_s{seed}.npy")
                done = f.replace(".npy", ".json")
                if os.path.exists(done):  # finished in an earlier launch: reuse its rows (resume after a restart)
                    r = json.load(open(done))
                    acc += r["acc"]; saf += r["saf"]
                    continue
                n_acc, n_saf = len(acc), len(saf)
                Ttr, Tva = tensors(T, tr, ymu, ysd, cfg, extra_v, sc), tensors(T, va, ymu, ysd, cfg, extra_v, sc)
                ind, cd = Ttr["xn"].shape[-1], (Ttr["ctx"].shape[1] if "ctx" in Ttr else 0)
                torch.manual_seed(seed)
                model = R.RAG(ctx_dim=cd, in_dim=ind) if cfg.get("rag") else R.Base(ctx_dim=cd, in_dim=ind)
                if cfg.get("pre"):
                    model = load_backbone(model, a.backbone)
                lr = 5e-4 if cfg.get("pre") else 1e-3
                R.HW_ALPHA = cfg.get("alpha", 4.0)
                model = R.train(model, Ttr, Tva, ymu, ysd, seed, epochs=a.epochs, patience=a.patience, lr=lr, log=lambda *_: None)
                both = np.concatenate([cal, te])
                Pb = R.predict(model, tensors(T, both, ymu, ysd, cfg, extra_v, sc), ymu, ysd)
                P = np.full((len(T["X"]), R.H), np.nan, np.float32)
                P[both] = Pb
                np.save(f, P[te])
                if a.save_models:
                    np.save(f.replace(".npy", "_cal.npy"), P[cal])
                    torch.save(model.state_dict(), f.replace(".npy", ".pt"))
                    if not os.path.exists(os.path.join(a.out, f"{a.dataset}_f{fi}_idx.npz")):
                        np.savez(os.path.join(a.out, f"{a.dataset}_f{fi}_idx.npz"), te=te, cal=cal, tr=tr, va=va,
                                 ymu=ymu, ysd=ysd)
                for h in (6, 12):
                    y, yh = T["Y"][te, h - 1], P[te, h - 1]
                    for p in np.unique(T["pid"][te]):
                        m = (T["pid"][te] == p) & ~np.isnan(y)
                        lo = m & (y < 70)
                        acc.append(dict(pid=int(p), variant=v, seed=seed, h=h * 5, n=int(m.sum()), n_low=int(lo.sum()),
                                        rmse=float(np.sqrt(np.mean((yh[m] - y[m]) ** 2))),
                                        rmse_low=float(np.sqrt(np.mean((yh[lo] - y[lo]) ** 2))) if lo.any() else np.nan))
                    for r in safety(T, P, cal, te, pats, h):
                        r.update(variant=v, seed=seed)
                        saf.append(r)
                conv = lambda rows: [{k: (v_.item() if hasattr(v_, "item") else v_) for k, v_ in x.items()} for x in rows]
                json.dump({"acc": conv(acc[n_acc:]), "saf": conv(saf[n_saf:])}, open(done, "w"))
            print(f"fold {fi + 1}/{len(folds)} {v} done", flush=True)
            pd.DataFrame(acc).to_csv(os.path.join(a.out, f"{a.dataset}_accuracy.csv"), index=False)
            pd.DataFrame(saf).to_csv(os.path.join(a.out, f"{a.dataset}_safety.csv"), index=False)
    summarize(a.out, a.dataset)


def summarize(out, ds):
    from scipy.stats import wilcoxon
    acc = pd.read_csv(os.path.join(out, f"{ds}_accuracy.csv"))
    saf = pd.read_csv(os.path.join(out, f"{ds}_safety.csv"))
    pp = acc.groupby(["variant", "h", "pid"])[["rmse", "rmse_low"]].mean().reset_index()
    tab = pp.groupby(["variant", "h"])[["rmse", "rmse_low"]].mean().unstack("h")
    s = saf.groupby(["variant", "h"]).agg(miss_n=("miss_n", "sum"), low_n=("low_n", "sum"), ep=("ep", "sum"),
                                          early=("early", "sum"), fa=("fa", "sum"), days=("days", "sum"), cov=("coverage", "mean"))
    s["miss_pct"] = 100 * s.miss_n / s.low_n
    s["early_pct"] = 100 * s.early / s.ep.clip(lower=1)
    s["fa_day"] = s.fa / s.days
    rows = []
    ref = "cgm_pt" if "cgm_pt" in pp.variant.unique() else "cgm"
    for v in pp.variant.unique():
        if v == ref:
            continue
        for h in (30, 60):
            for mtr in ("rmse", "rmse_low"):
                A = pp[(pp.variant == ref) & (pp.h == h)].set_index("pid")[mtr]
                B = pp[(pp.variant == v) & (pp.h == h)].set_index("pid")[mtr]
                d = (B - A).dropna()
                rows.append(dict(ref=ref, new=v, h=h, metric=mtr, mean_diff=d.mean(), n=len(d), n_lower=int((d < 0).sum()),
                                 p=wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(out, f"{ds}_paired.csv"), index=False)
    tab.to_csv(os.path.join(out, f"{ds}_summary_accuracy.csv"))
    s[["miss_pct", "early_pct", "fa_day", "cov"]].to_csv(os.path.join(out, f"{ds}_summary_safety.csv"))
    print(tab.round(2)); print(s[["miss_pct", "early_pct", "fa_day", "cov"]].round(2)); print(pd.DataFrame(rows).round(3))


if __name__ == "__main__":
    main()

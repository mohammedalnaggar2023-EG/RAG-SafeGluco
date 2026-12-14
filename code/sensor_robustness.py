"""Robustness of the trained models to sensor problems in the input window (HUPA-UCM, causal glucose).

For each test window the 1-h CGM input is perturbed; the targets stay clean. For RAG + sentence the query key and the
context sentence are rebuilt from the perturbed input, while the stored memory stays as recorded. Perturbations:
  gaps30    30% of the input readings lost at random, filled by linear interpolation (last value held)
  stale30   the last 30 min lost: the reading from 30 min before is carried forward
  noise10   Gaussian sensor noise, SD 10 mg/dL, on every input reading
  bias+10 / bias-10   calibration error of +10% / -10% over the whole window
Saved models from context_v2.py --save_models are reloaded; no model is retrained.

python sensor_robustness.py --raw_glucose <Raw_Data> --out ../results/context_causal --seeds 0,1,2
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import context_v2 as C
import rag_lib as R

ap = argparse.ArgumentParser()
ap.add_argument("--raw_glucose", required=True)
ap.add_argument("--out", default="../results/context_causal")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--models", default="cgm_pt,rag_text_pt")
ap.add_argument("--kinds", default="clean,gaps30,stale30,noise10,bias+10,bias-10")
ap.add_argument("--smooth_key", action="store_true", help="build the retrieval key and the sentence from a causal 3-point moving average of the input (model input unchanged)")
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("RAG_THREADS", "2")))

pats = C.load_hupa("../data/hupa", 28, a.raw_glucose)
T = C.make_table(pats)
sc = C.scales(T)
keys_clean = C.event_keys(T, sc)
import json
FOLDS = json.load(open(os.path.join(a.out, "hupa_setup.json")))["folds"]


def perturb(X, kind, rng):
    X = X.copy()
    n, L = X.shape
    if kind == "gaps30":
        for i in range(n):
            keep = rng.random(L) >= 0.3
            keep[0] = True
            idx = np.arange(L)
            X[i] = np.interp(idx, idx[keep], X[i, keep])  # np.interp holds the last kept value past the end
    elif kind == "stale30":
        X[:, -6:] = X[:, [-7]]
    elif kind == "noise10":
        X = X + rng.normal(0, 10, X.shape)
    elif kind == "bias+10":
        X = X * 1.10
    elif kind == "bias-10":
        X = X * 0.90
    return np.clip(X, 40, 400).astype(np.float32)


def retrieve_q(T, pool_mask, kq, kb, rows):
    """C.retrieve for the query rows only, with query keys kq and memory keys kb (memory as recorded)."""
    val = (T["F"] - T["X"][:, -1:]).astype(np.float32)
    okf = ~np.isnan(T["F"]).any(1)
    n, kk = len(T["X"]), R.K_POP + R.K_PER
    V, D, S, M = (np.zeros((n, kk, R.H), np.float32), np.zeros((n, kk), np.float32), np.zeros((n, kk), np.float32),
                  np.zeros((n, kk), bool))
    for p in np.unique(T["pid"][rows]):
        q = rows[T["pid"][rows] == p]
        pool = np.where(pool_mask & okf & (T["pid"] != p))[0]
        I, Dd = R._topk(kq[q], kb[pool], R.K_POP)
        ok = I >= 0
        V[q[:, None], np.arange(R.K_POP)[None, :]] = np.where(ok[..., None], val[pool[np.maximum(I, 0)]], 0)
        D[q, :R.K_POP], M[q, :R.K_POP] = np.where(ok, Dd, 0), ok
        own = np.where((T["pid"] == p) & okf)[0]
        tq, tm = T["t"][q], T["t"][own]
        I, Dd = R._topk(kq[q], kb[own], R.K_PER, mask_fn=lambda s, e: (tm[None, :] + R.GAP) <= tq[s:e, None])
        ok = I >= 0
        V[q[:, None], R.K_POP + np.arange(R.K_PER)[None, :]] = np.where(ok[..., None], val[own[np.maximum(I, 0)]], 0)
        D[q, R.K_POP:], S[q, R.K_POP:], M[q, R.K_POP:] = np.where(ok, Dd, 0), 1.0, ok
    return V, D, S, M


rows_out = []
KINDS = a.kinds.split(",")
for kind in KINDS:
    rng = np.random.default_rng(7)
    Tp = dict(T)
    Tp["X"] = T["X"] if kind == "clean" else perturb(T["X"], kind, rng)
    Tk = Tp
    if a.smooth_key:
        Xs = Tp["X"].copy()
        Xs[:, 2:] = (Tp["X"][:, 2:] + Tp["X"][:, 1:-1] + Tp["X"][:, :-2]) / 3.0
        Xs[:, 1] = (Tp["X"][:, 1] + Tp["X"][:, 0]) / 2.0
        Tk = dict(Tp, X=Xs.astype(np.float32))
    kq = C.event_keys(Tk, sc)
    E_, _ = R.encode_texts(C.sentences(Tk, sc), os.path.join(a.out, "emb_cache"))
    for fi, held_ids in enumerate(FOLDS):
        z = np.load(os.path.join(a.out, f"hupa_f{fi}_idx.npz"))
        te, ymu, ysd = z["te"], z["ymu"], z["ysd"]
        held = np.isin(T["pid"], held_ids)
        nb = retrieve_q(T, ~held, kq, keys_clean, te)
        extra = {"nb": nb, "E": E_, "E_llm": None}
        for v in a.models.split(","):
            cfg = C.VARIANTS[v]
            for s in map(int, a.seeds.split(",")):
                Tt = C.tensors(Tp, te, ymu, ysd, cfg, extra, sc)
                cd = Tt["ctx"].shape[1] if "ctx" in Tt else 0
                model = R.RAG(ctx_dim=cd, in_dim=Tt["xn"].shape[-1]) if cfg.get("rag") else R.Base(ctx_dim=cd, in_dim=Tt["xn"].shape[-1])
                model.load_state_dict(torch.load(os.path.join(a.out, f"hupa_f{fi}_{v}_s{s}.pt"), weights_only=False))
                P = R.predict(model, Tt, ymu, ysd)
                for j, h in ((5, 30), (11, 60)):
                    y = T["Y"][te, j]
                    for p in np.unique(T["pid"][te]):
                        m = (T["pid"][te] == p) & ~np.isnan(y)
                        lo = m & (y < 70)
                        rows_out.append(dict(kind=kind + a.tag, variant=v, seed=s, pid=int(p), h=h,
                                             rmse=float(np.sqrt(np.mean((P[m, j] - y[m]) ** 2))),
                                             rmse_low=float(np.sqrt(np.mean((P[lo, j] - y[lo]) ** 2))) if lo.any() else np.nan))
    print(kind, "done", flush=True)
    pd.DataFrame(rows_out).to_csv(os.path.join(a.out, "..", f"sensor_robustness_runs{a.tag}.csv"), index=False)
print("done")

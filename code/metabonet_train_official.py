"""Memory on top of a forecaster trained on MetaboNet's official train split (README step 11c).

Models start from the Weinstock-pretrained backbone and are trained, with the same loss as on HUPA-UCM, on the eligible
people of MetaboNet's train split (pats_train28.pkl: first 28 days, HUPA-UCM and people split across train and test
left out). Each training person contributes every --stride-th window (first 85% in time for training, last 15% for
validation); population memory is every --pool_stride-th window of the training people, and a training person's own
memory comes from their own windows, every --table_stride-th. They are tested on all eligible test people
(pats_test28.pkl), none of whom is in training; as on HUPA-UCM, the first 25% of each test record is history (memory
only) and the rest is test. Variants: cgm (backbone only), rag (8 personal episodes >= 2 h old + 8 population
episodes, no sentence), per (16 personal episodes, no sentence).

python metabonet_train_official.py --train_pats ../data/metabonet/pats_train28.pkl --pats ../data/metabonet/pats_test28.pkl \
    --out ../results/metabonet_official
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

import context_v2 as C
import rag_lib as R
from prep import interp_short, windows

ap = argparse.ArgumentParser()
ap.add_argument("--pats", default="../data/metabonet/pats_test28.pkl")
ap.add_argument("--train_pats", default="../data/metabonet/pats_train28.pkl")
ap.add_argument("--out", default="../results/metabonet_official")
ap.add_argument("--stride", type=int, default=18, help="training windows: every k-th window")
ap.add_argument("--pool_stride", type=int, default=54, help="population memory: every k-th window")
ap.add_argument("--table_stride", type=int, default=6, help="windows kept per training person (own memory)")
ap.add_argument("--test_stride", type=int, default=3)
ap.add_argument("--variants", default="cgm,rag,per")
ap.add_argument("--seeds", default="0")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--backbone", default="../models/backbone_weinstock.pt")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("RAG_THREADS", "2")))
os.makedirs(a.out, exist_ok=True)
CFG = {"cgm": dict(pre=True), "rag": dict(pre=True, rag=True), "per": dict(pre=True, rag=True, mem="personal")}

pats, META = pickle.load(open(a.pats, "rb"))
tr_pats, TR_META = pickle.load(open(a.train_pats, "rb"))
assert not set(pats) & set(tr_pats) and not set(META.sid) & set(TR_META.sid), "train and test people overlap"
test_ids = sorted(pats)
train_ids = sorted(tr_pats)
pats.update(tr_pats)
del tr_pats
TR_META.to_csv(os.path.join(a.out, "train_people.csv"), index=False)
is_train_person = set(train_ids)
assert a.pool_stride % a.table_stride == 0 and a.stride % a.table_stride == 0


def table(ids):
    """make_table without the per-step event arrays (not used by these variants), to save memory."""
    rows = {k: [] for k in ["pid", "t", "X", "Y", "F", "tod", "ctx", "e", "hist"]}
    for p in ids:
        g, tod, ev, _ = pats[p]
        gi = interp_short(g)
        Hh = R.H
        g2, gi2 = np.concatenate([g, np.full(Hh, np.nan)]), np.concatenate([gi, np.full(Hh, np.nan)])
        ts = windows(g2, gi2, 0, len(g))
        if p in is_train_person:
            ts = ts[ts % a.table_stride == 0]
        d = {"g": g2, "gi": gi2, "tod": np.concatenate([tod, (tod[-1] + 5 * np.arange(1, Hh + 1)) % 1440])}
        X, Y, F, td, ctx = R.window_arrays(d, ts)
        evm = np.stack([np.concatenate([ev[c], np.zeros(Hh)]) for c in C.EV], -1).astype(np.float32)
        cut = int(0.25 * len(g))
        for kk, v in zip(rows, [np.full(len(ts), p), ts, X, Y, F, td, ctx, evm[ts], ts < cut]):
            rows[kk].append(v)
    return {k: np.concatenate(v) for k, v in rows.items()}


t0 = time.time()
T = table(test_ids + train_ids)
sc = C.scales({"e": T["e"][np.isin(T["pid"], train_ids)]})
K = C.event_keys(T, sc)
val = (T["F"] - T["X"][:, -1:]).astype(np.float32)
okf = ~np.isnan(T["F"]).any(1)
hasY = ~np.isnan(T["Y"]).all(1)
is_tr = np.isin(T["pid"], train_ids)
pool = np.where(is_tr & okf & (T["t"] % a.pool_stride == 0))[0]
print(f"{len(T['X'])} windows, {len(train_ids)} training and {len(test_ids)} test people, pool {len(pool)}, {time.time() - t0:.0f} s", flush=True)

# rows used: training/validation rows of the training people, test rows of the test people
tr, va = [], []
for p in train_ids:
    w = np.where((T["pid"] == p) & hasY & (T["t"] % a.stride == 0))[0]
    w = w[np.argsort(T["t"][w])]
    c = int(0.85 * len(w))
    tr.append(w[:c]); va.append(w[c:])
tr, va = np.concatenate(tr), np.concatenate(va)
q_te = np.where(~is_tr & hasY & (T["t"] % a.test_stride == 0))[0]  # history rows too, for the alarm's per-person start
Q = np.concatenate([tr, va, q_te])

# retrieval for the query rows
nb_file = os.path.join(a.out, "retrieval_cache.npz")
kq = R.K_POP + R.K_PER
if os.path.exists(nb_file) and len(np.load(nb_file)["Q"]) == len(Q) and (np.load(nb_file)["Q"] == Q).all():
    z_nb = np.load(nb_file)
    NB = {k: [z_nb[f"{k}{i}"] for i in range(4)] for k in ("rag", "per")}
    del z_nb
else:
    NB = {"rag": [np.zeros((len(Q), kq, R.H), np.float32), np.zeros((len(Q), kq), np.float32), np.zeros((len(Q), kq), np.float32),
                  np.zeros((len(Q), kq), bool)],
          "per": [np.zeros((len(Q), 16, R.H), np.float32), np.zeros((len(Q), 16), np.float32), np.ones((len(Q), 16), np.float32),
                  np.zeros((len(Q), 16), bool)]}
    pos = {}
    for p in np.unique(T["pid"][Q]):
        qi = np.where(T["pid"][Q] == p)[0]
        q = Q[qi]
        pl = pool[T["pid"][pool] != p]
        I, Dd = R._topk(K[q], K[pl], R.K_POP, chunk=256)
        ok = I >= 0
        NB["rag"][0][qi, :R.K_POP] = np.where(ok[..., None], val[pl[np.maximum(I, 0)]], 0)
        NB["rag"][1][qi, :R.K_POP], NB["rag"][3][qi, :R.K_POP] = np.where(ok, Dd, 0), ok
        own = np.where((T["pid"] == p) & okf)[0]
        tq, tm = T["t"][q], T["t"][own]
        I, Dd = R._topk(K[q], K[own], 16, mask_fn=lambda s, e: (tm[None, :] + R.GAP) <= tq[s:e, None], chunk=512)
        ok = I >= 0
        V16, D16 = np.where(ok[..., None], val[own[np.maximum(I, 0)]], 0), np.where(ok, Dd, 0)
        NB["per"][0][qi], NB["per"][1][qi], NB["per"][3][qi] = V16, D16, ok
        NB["rag"][0][qi, R.K_POP:], NB["rag"][1][qi, R.K_POP:], NB["rag"][3][qi, R.K_POP:] = V16[:, :R.K_PER], D16[:, :R.K_PER], ok[:, :R.K_PER]
        NB["rag"][2][qi, R.K_POP:] = 1.0
    np.savez(nb_file, Q=Q, **{f"{k}{i}": NB[k][i] for k in ("rag", "per") for i in range(4)})
print(f"retrieval done, {time.time() - t0:.0f} s", flush=True)
del K, val

TQ = {k: v[Q] for k, v in T.items()}
del T
import gc
gc.collect()
i_tr, i_va, i_te = np.arange(len(tr)), len(tr) + np.arange(len(va)), len(tr) + len(va) + np.arange(len(q_te))
delta = TQ["Y"][i_tr] - TQ["X"][i_tr][:, -1:]
ymu, ysd = np.nanmean(delta, 0).astype(np.float32), np.nanstd(delta, 0).astype(np.float32)
out = {"pid": TQ["pid"][i_te], "t": TQ["t"][i_te], "hist": TQ["hist"][i_te], "Y": TQ["Y"][i_te]}
for v in a.variants.split(","):
    cfg = CFG[v]
    extra = {"nb": tuple(NB["per" if cfg.get("mem") else "rag"]), "E": None, "E_llm": None}
    for s in map(int, a.seeds.split(",")):
        f = os.path.join(a.out, f"official_{v}_s{s}.npy")
        if os.path.exists(f):
            out[f"{v}_s{s}"] = np.load(f)
            continue
        t1 = time.time()
        Ttr, Tva = C.tensors(TQ, i_tr, ymu, ysd, cfg, extra, sc), C.tensors(TQ, i_va, ymu, ysd, cfg, extra, sc)
        torch.manual_seed(s)
        model = R.RAG(ctx_dim=0) if cfg.get("rag") else R.Base(ctx_dim=0)
        model = C.load_backbone(model, a.backbone)
        R.HW_ALPHA = 4.0
        model = R.train(model, Ttr, Tva, ymu, ysd, s, epochs=a.epochs, patience=a.patience, lr=5e-4,
                        log=lambda m: print(m, flush=True))
        del Ttr, Tva
        gc.collect()
        P = np.concatenate([R.predict(model, C.tensors(TQ, i_te[c:c + 200_000], ymu, ysd, cfg, extra, sc), ymu, ysd)
                            for c in range(0, len(i_te), 200_000)]).astype(np.float32)
        np.save(f, P)
        torch.save(model.state_dict(), f.replace(".npy", ".pt"))
        out[f"{v}_s{s}"] = P
        print(f"{v} seed {s}: trained on {len(tr)} windows in {time.time() - t1:.0f} s", flush=True)
np.savez_compressed(os.path.join(a.out, "official_test_rows.npz"), **{k: v for k, v in out.items() if not k.endswith(tuple(f"_s{s}" for s in range(10)))})
print("done", flush=True)

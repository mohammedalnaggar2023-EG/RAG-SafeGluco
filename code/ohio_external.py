"""OhioT1DM (as distributed within MetaboNet): HUPA-UCM-trained models applied with no retraining (README step 20).

As metabonet_external.py, except: all 12 OhioT1DM people are used, and history = everything but the last 10 days of
each record (test = the last 10 days, as in the OhioT1DM test files). Original description:


Subjects: MetaboNet test.parquet, HUPA-UCM subjects removed (they overlap with training); each subject's first 28 days
from the first CGM reading, kept if the record spans >= 7 days with >= 60% CGM coverage (built by the cell that wrote
pats_test28.pkl, see README step 11). Up to --per_cohort subjects per source cohort are drawn at random (seed 0).

Per subject: windows as in context_v2.make_table (first 25% of the record = history), query windows every 15 min
(t % 3 == 0, the HUPA Libre spacing) in both history and test periods. Personal memory = the subject's own windows
>= 2 h old (stride 1); population memory = the HUPA-UCM training patients of each fold. Scales for the event keys and
sentences are the HUPA ones. Every fold x seed model of cgm_pt, rag_text_pt and rag_per_text_pt is applied; the
predictions are saved per subject (float16) under <out>/subjects/.

HF_HUB_OFFLINE=1 python metabonet_external.py --pats ../data/metabonet/pats_test28.pkl --out ../results/metabonet
"""
import argparse
import glob
import json
import os
import pickle
import time

import numpy as np
import torch

import context_v2 as C
import rag_lib as R

ap = argparse.ArgumentParser()
ap.add_argument("--pats", default="../data/metabonet/pats_ohio.pkl")
ap.add_argument("--raw_glucose", default="../data/hupa_raw/HUPA-UCM Diabetes Dataset/Raw_Data")
ap.add_argument("--models_dir", default="../results/context_causal")
ap.add_argument("--out", default="../results/ohio")
ap.add_argument("--test_days", type=float, default=10)
ap.add_argument("--per_cohort", type=int, default=100)
ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--variants", default="cgm_pt,rag_text_pt,rag_per_text_pt")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("RAG_THREADS", "2")))
os.makedirs(os.path.join(a.out, "subjects"), exist_ok=True)

pats_m, META = pickle.load(open(a.pats, "rb"))
rng = np.random.default_rng(0)
sel = []
for src, g in META.groupby("source"):
    ids = g.pid.values
    sel += list(ids if len(ids) <= a.per_cohort else rng.choice(ids, a.per_cohort, replace=False))
META[META.pid.isin(sel)].to_csv(os.path.join(a.out, "subjects_used.csv"), index=False)

# HUPA: scales, keys and futures of the population memory
pats_h = C.load_hupa("../data/hupa", 28, a.raw_glucose)
TH = C.make_table(pats_h)
sc = C.scales(TH)
keysH = C.event_keys(TH, sc)
valH = (TH["F"] - TH["X"][:, -1:]).astype(np.float32)
okfH = ~np.isnan(TH["F"]).any(1)
setup = json.load(open(os.path.join(a.models_dir, "hupa_setup.json")))
FOLDS = setup["folds"]
POOL = [np.where(okfH & ~np.isin(TH["pid"], held))[0] for held in FOLDS]

MODELS = []  # (variant, fold, seed, model, ymu, ysd)
for v in a.variants.split(","):
    cfg = C.VARIANTS[v]
    for fi in range(len(FOLDS)):
        z = np.load(os.path.join(a.models_dir, f"hupa_f{fi}_idx.npz"))
        for f in sorted(glob.glob(os.path.join(a.models_dir, f"hupa_f{fi}_{v}_s*.pt"))):
            s = int(f.rsplit("_s", 1)[1][:-3])
            cd = 384 if cfg.get("text") else 0
            m = R.RAG(ctx_dim=cd) if cfg.get("rag") else R.Base(ctx_dim=cd)
            m.load_state_dict(torch.load(f, weights_only=False))
            m.eval()
            MODELS.append((v, fi, s, m, z["ymu"], z["ysd"]))
print(len(MODELS), "models", flush=True)

for k, pid in enumerate(sel):
    f_out = os.path.join(a.out, "subjects", f"{pid}.npz")
    if os.path.exists(f_out):
        continue
    t0 = time.time()
    n_pid = len(pats_m[pid][0])
    Tp = C.make_table({pid: pats_m[pid]}, hist_frac=1 - a.test_days * 288 / n_pid)
    q = np.where((Tp["t"] % a.stride == 0) & ~np.isnan(Tp["Y"]).all(1))[0]
    keys_p = C.event_keys(Tp, sc)
    Vp, Dp, Sp, Mp = C.retrieve_personal(Tp, keys_p, 16)  # sorted by distance: the first 8 = the RAG model's 8
    Tq = {kk: v[q] for kk, v in Tp.items()}
    E_, nu = R.encode_texts(C.sentences(Tq, sc), os.path.join(a.out, "emb_cache"))
    nbp = []
    for fi in range(len(FOLDS)):
        I, Dd = R._topk(keys_p[q], keysH[POOL[fi]], R.K_POP)
        ok = I >= 0
        V = np.concatenate([np.where(ok[..., None], valH[POOL[fi][np.maximum(I, 0)]], 0), Vp[q, :R.K_PER]], 1)
        D = np.concatenate([np.where(ok, Dd, 0), Dp[q, :R.K_PER]], 1)
        S = np.concatenate([np.zeros_like(Dd), np.ones((len(q), R.K_PER), np.float32)], 1)
        M = np.concatenate([ok, Mp[q, :R.K_PER]], 1)
        nbp.append((V, D, S, M))
    per = (Vp[q], Dp[q], Sp[q], Mp[q])
    idx = np.arange(len(q))
    out = {"t": Tq["t"], "hist": Tq["hist"], "Y": Tq["Y"], "last": Tq["X"][:, -1]}
    for v in a.variants.split(","):
        cfg = C.VARIANTS[v]
        Ps, tags = [], []
        for (vv, fi, s, m, ymu, ysd) in MODELS:
            if vv != v:
                continue
            extra = {"nb": per if cfg.get("mem") == "personal" else nbp[fi], "E": E_, "E_llm": None}
            Ps.append(R.predict(m, C.tensors(Tq, idx, ymu, ysd, cfg, extra, sc), ymu, ysd).astype(np.float16))
            tags.append(f"f{fi}s{s}")
        out[v] = np.stack(Ps)
        out[v + "_tags"] = np.array(tags)
    # retrieval diagnostics: distance of the nearest personal and population neighbour
    out["d_per"] = Dp[q, 0]
    out["d_pop"] = nbp[0][1][:, 0]
    np.savez_compressed(f_out, **out)
    print(f"{k + 1}/{len(sel)} pid {pid}: {len(q)} windows, {nu} sentences, {time.time() - t0:.0f} s", flush=True)
print("done")

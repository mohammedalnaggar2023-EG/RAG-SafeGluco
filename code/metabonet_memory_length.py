"""Does the gain grow with the amount of personal memory? MetaboNet people with at least 120 days of CGM.

Test period: days 91-120 of each record (forecasts every 15 min). Personal memory is frozen to the N days before day 91
(N = 0, 1, 3, 7, 14, 30, 60, 90; episodes must have ended >= 2 h before day 91), plus the standard online protocol
(all own episodes >= 2 h old, growing during the test period) for reference. Population memory: the HUPA-UCM training
patients of each fold. Models: HUPA-UCM-trained CGM only and RAG + sentence, all folds (seed 0 by default), applied unchanged.

python metabonet_prepare.py --min_days 120 --max_days 120 --out ../data/metabonet/pats_test120.pkl
HF_HUB_OFFLINE=1 python metabonet_memory_length.py --pats ../data/metabonet/pats_test120.pkl --out ../results/metabonet_memory
"""
import argparse
import glob
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

import context_v2 as C
import rag_lib as R

ap = argparse.ArgumentParser()
ap.add_argument("--pats", default="../data/metabonet/pats_test120.pkl")
ap.add_argument("--raw_glucose", default="../data/hupa_raw/HUPA-UCM Diabetes Dataset/Raw_Data")
ap.add_argument("--models_dir", default="../results/context_causal")
ap.add_argument("--out", default="../results/metabonet_memory")
ap.add_argument("--per_cohort", type=int, default=6)
ap.add_argument("--days", default="0,1,3,7,14,30,60,90")
ap.add_argument("--seeds", default="0")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("RAG_THREADS", "2")))
os.makedirs(os.path.join(a.out, "subjects"), exist_ok=True)
DAYS = [int(x) for x in a.days.split(",")]
T0 = 90 * 288  # first step of the test period

pats_m, META = pickle.load(open(a.pats, "rb"))
rng = np.random.default_rng(0)
sel = []
for src, g in META.groupby("source"):
    ids = g.pid.values
    sel += list(ids if len(ids) <= a.per_cohort else rng.choice(ids, a.per_cohort, replace=False))
META[META.pid.isin(sel)].to_csv(os.path.join(a.out, "subjects_used.csv"), index=False)

TH = C.make_table(C.load_hupa("../data/hupa", 28, a.raw_glucose))
sc = C.scales(TH)
keysH = C.event_keys(TH, sc)
valH = (TH["F"] - TH["X"][:, -1:]).astype(np.float32)
okfH = ~np.isnan(TH["F"]).any(1)
FOLDS = json.load(open(os.path.join(a.models_dir, "hupa_setup.json")))["folds"]
POOL = [np.where(okfH & ~np.isin(TH["pid"], held))[0] for held in FOLDS]
MODELS = []
for v in ("cgm_pt", "rag_text_pt"):
    cfg = C.VARIANTS[v]
    for fi in range(len(FOLDS)):
        z = np.load(os.path.join(a.models_dir, f"hupa_f{fi}_idx.npz"))
        for s_ in a.seeds.split(","):
            f = os.path.join(a.models_dir, f"hupa_f{fi}_{v}_s{s_}.pt")
            m = R.RAG(ctx_dim=384) if cfg.get("rag") else R.Base(ctx_dim=0)
            m.load_state_dict(torch.load(f, weights_only=False))
            m.eval()
            MODELS.append((v, fi, m, z["ymu"], z["ysd"]))

for k, pid in enumerate(sel):
    f_out = os.path.join(a.out, "subjects", f"{pid}.npz")
    if os.path.exists(f_out):
        continue
    t0 = time.time()
    Tp = C.make_table({pid: pats_m[pid]}, hist_frac=0.75)  # hist = first 90 days
    okf = ~np.isnan(Tp["F"]).any(1)
    q = np.where((Tp["t"] >= T0) & (Tp["t"] % 3 == 0) & ~np.isnan(Tp["Y"]).all(1))[0]
    Kp = C.event_keys(Tp, sc)
    val = (Tp["F"] - Tp["X"][:, -1:]).astype(np.float32)
    Tq = {kk: v[q] for kk, v in Tp.items()}
    E_, nu = R.encode_texts(C.sentences(Tq, sc), os.path.join(a.out, "emb_cache"))
    pop = []
    for fi in range(len(FOLDS)):
        I, Dd = R._topk(Kp[q], keysH[POOL[fi]], R.K_POP)
        ok = I >= 0
        pop.append((np.where(ok[..., None], valH[POOL[fi][np.maximum(I, 0)]], 0), np.where(ok, Dd, 0), ok))
    conds = {}
    tq = Tp["t"][q]
    for N in DAYS + ["online"]:
        if N == "online":
            own = np.where(okf)[0]
            tm = Tp["t"][own]
            mask = lambda s, e: (tm[None, :] + R.GAP) <= tq[s:e, None]
        else:
            own = np.where(okf & (Tp["t"] >= T0 - N * 288) & (Tp["t"] <= T0 - R.GAP))[0]
            mask = None
        if len(own):
            I, Dd = R._topk(Kp[q], Kp[own], R.K_PER, mask_fn=mask)
            ok = I >= 0
            conds[N] = (np.where(ok[..., None], val[own[np.maximum(I, 0)]], 0), np.where(ok, Dd, 0), ok)
        else:
            conds[N] = (np.zeros((len(q), R.K_PER, R.H), np.float32), np.zeros((len(q), R.K_PER), np.float32),
                        np.zeros((len(q), R.K_PER), bool))
    out = {"t": tq, "Y": Tq["Y"]}
    idx = np.arange(len(q))
    S = np.concatenate([np.zeros((len(q), R.K_POP), np.float32), np.ones((len(q), R.K_PER), np.float32)], 1)
    for (v, fi, m, ymu, ysd) in MODELS:
        cfg = C.VARIANTS[v]
        if v == "cgm_pt":
            P = R.predict(m, C.tensors(Tq, idx, ymu, ysd, cfg, {"E": E_}, sc), ymu, ysd)
            out.setdefault("cgm", []).append(P.astype(np.float16))
            continue
        for N, (Vp, Dp, Mp) in conds.items():
            nb = (np.concatenate([pop[fi][0], Vp], 1), np.concatenate([pop[fi][1], Dp], 1), S, np.concatenate([pop[fi][2], Mp], 1))
            P = R.predict(m, C.tensors(Tq, idx, ymu, ysd, cfg, {"nb": nb, "E": E_, "E_llm": None}, sc), ymu, ysd)
            out.setdefault(f"rag_{N}", []).append(P.astype(np.float16))
    np.savez_compressed(f_out, **{kk: (np.stack(v) if isinstance(v, list) else v) for kk, v in out.items()})
    print(f"{k + 1}/{len(sel)} pid {pid}: {len(q)} windows, {nu} sentences, {time.time() - t0:.0f} s", flush=True)

# summary
rows = []
for pid in sel:
    z = np.load(os.path.join(a.out, "subjects", f"{pid}.npz"))
    for j, h in ((5, 30), (11, 60)):
        y = z["Y"][:, j]
        ok = ~np.isnan(y)
        rm = lambda P: float(np.mean([np.sqrt(np.mean((p[ok, j].astype(np.float32) - y[ok]) ** 2)) for p in P]))
        base = rm(z["cgm"])
        for key in z.files:
            if key.startswith("rag_"):
                rows.append(dict(pid=pid, source=META.set_index("pid").loc[pid, "source"], h=h, memory=key[4:], cgm=base,
                                 rag=rm(z[key])))
D = pd.DataFrame(rows)
D["diff"] = D.rag - D.cgm
D.to_csv(os.path.join(a.out, "memory_length_per_patient.csv"), index=False)
print(D.groupby(["h", "memory"]).agg(n=("pid", "size"), diff=("diff", "mean"), improved=("diff", lambda d: int((d < 0).sum()))).round(3))

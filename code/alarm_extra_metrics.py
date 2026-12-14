"""Extra alarm metrics for the RAG + sentence alarm (10% target), HUPA-UCM and MetaboNet (README step 13).

For every alarm onset (first alarm after >= 30 min without one, as in evaluate.alarm_stats):
  true  = a low episode (>= 3 consecutive readings < 70 mg/dL) starts within the horizon + 30 min;
  PPV   = true onsets / all onsets;
  nadir = lowest reading in the horizon + 30 min after a false onset (near miss: < 100 mg/dL; < 80 mg/dL).
Level 2 episodes: >= 3 consecutive readings < 54 mg/dL (merged when < 30 min apart); detected when an alarm fell in
the horizon + 30 min before the first reading < 54; lead time = minutes from that first alarm to the first reading < 54.

HUPA-UCM: 5 folds x 3 seeds of the main run (per-patient start shrunk to the patient's calibration history), test
windows. MetaboNet: the same HUPA-UCM models applied without retraining, start from the other half of the MetaboNet
people (cross-fitted, halves of metabonet_train.py), test period after the first 25% of each record.

PYTHONPATH=. python alarm_extra_metrics.py <hupa Raw_Data> <results dir>
"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

import context_v2 as C
import evaluate as E
import rag_lib as R
from prep import interp_short

RAWDIR, RES = sys.argv[1], sys.argv[2]
OUT = "../results/context_causal"
EXT = "../results/metabonet"


def episodes_below(g, t0, t1, thr):
    seg = g[t0:t1]
    low = (seg < thr) & ~np.isnan(seg)
    d = np.diff(np.concatenate([[0], low.astype(int), [0]]))
    on, off = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    keep = (off - on + 1) >= 3
    eps = []
    for a, b in zip(on[keep], off[keep]):
        if eps and a - eps[-1][1] < 6:
            eps[-1][1] = b
        else:
            eps.append([a, b])
    return [(a + t0, b + t0) for a, b in eps]


def score(tt, alarm, g, t0, t1, h):
    """Alarm onsets (true or false, nadir after false ones) and level-2 episodes (detected, lead time)."""
    eps70 = E.episodes(g, t0, t1)
    ats = np.sort(tt[alarm])
    onsets, prev = [], -10 ** 9
    for t in ats:
        if t - prev > 6:
            onsets.append(t)
        prev = t
    ons = []
    for s0 in onsets:
        true = any((on <= s0 + h + 6) and (off >= s0) for on, off in eps70)
        win = g[s0: s0 + h + 7]
        ons.append(dict(true=true, nadir=np.nanmin(win) if np.isfinite(win).any() else np.nan))
    l2 = []
    for on, off in episodes_below(g, t0, t1, 54):
        w = ats[(ats >= on - h - 6) & (ats <= on)]
        l2.append(dict(det=len(w) > 0, lead=5.0 * (on - w[0]) if len(w) else np.nan))
    return ons, l2


ONS, L2 = [], []
# ---------------------------------------------------------------- HUPA-UCM
pats = C.load_hupa("../data/hupa", 28, RAWDIR)
T = C.make_table(pats)
GI = {p: interp_short(pats[p][0]) for p in pats}
for s in (0, 1, 2):
    for fi in range(5):
        z = np.load(f"{OUT}/hupa_f{fi}_idx.npz")
        te, cal = z["te"], z["cal"]
        P, Pc = np.load(f"{OUT}/hupa_f{fi}_rag_text_pt_s{s}.npy"), np.load(f"{OUT}/hupa_f{fi}_rag_text_pt_s{s}_cal.npy")
        for j in (5, 11):
            h = j + 1
            yc = T["Y"][cal, j]
            lowc = ~np.isnan(yc) & (yc < 70)
            th_pool = E.crc_threshold(Pc[lowc, j])
            for p in np.unique(T["pid"][te]):
                own = (T["pid"][cal] == p) & lowc
                n = own.sum()
                th0 = th_pool if n == 0 else (n / (n + 20)) * E.crc_threshold(Pc[own, j]) + (20 / (n + 20)) * th_pool
                mi = np.where(T["pid"][te] == p)[0]
                m = te[mi]
                tt, yt, s_ = T["t"][m], T["Y"][m, j], P[mi, j]
                alarm = s_ < E.online_crc(tt, s_, yt, h, th0)
                g = np.concatenate([GI[p], np.full(R.H + 20, np.nan)])
                ons, l2 = score(tt, alarm, g[:len(GI[p]) + R.H], int(tt.min()), int(tt.max()) + 1, h)
                for x in ons:
                    ONS.append(dict(x, cohort="HUPA-UCM", pid=p, h=5 * h, model=f"f{fi}s{s}"))
                for x in l2:
                    L2.append(dict(x, cohort="HUPA-UCM", pid=p, h=5 * h, model=f"f{fi}s{s}"))
print("HUPA-UCM done", flush=True)

# ---------------------------------------------------------------- MetaboNet (cross-fitted MetaboNet start)
pats_m, META = pickle.load(open("../data/metabonet/pats_test28.pkl", "rb"))
half = pd.read_csv("../results/metabonet_trained/halves.csv").set_index("pid")["half"].to_dict()
files = sorted(glob.glob(os.path.join(EXT, "subjects", "*.npz")))
pid_of = lambda f: int(os.path.basename(f)[:-4])
lowp = {}
for f in files:
    z = np.load(f)
    P = z["rag_text_pt"].astype(np.float32)
    for m, tag in enumerate(z["rag_text_pt_tags"]):
        for j in (5, 11):
            y = z["Y"][:, j]
            lowp.setdefault((half[pid_of(f)], tag, j), []).append(P[m][:, j][~np.isnan(y) & (y < 70)])
other = {"A": "B", "B": "A"}
TH = {(other[hf], tag, j): E.crc_threshold(np.concatenate(v)) for (hf, tag, j), v in lowp.items()}
for f in files:
    z = np.load(f)
    pid = pid_of(f)
    te, hi = ~z["hist"], z["hist"]
    o = np.argsort(z["t"][te])
    tt, Yt, Yh = z["t"][te][o], z["Y"][te][o], z["Y"][hi]
    g = interp_short(pats_m[pid][0])
    gpad = np.concatenate([g, np.full(R.H + 20, np.nan)])
    P = z["rag_text_pt"].astype(np.float32)
    for m, tag in enumerate(z["rag_text_pt_tags"]):
        Pt, Ph = P[m][te][o], P[m][hi]
        for j in (5, 11):
            h = j + 1
            y, p = Yt[:, j], Pt[:, j]
            own = ~np.isnan(Yh[:, j]) & (Yh[:, j] < 70)
            n = int(own.sum())
            thp = TH[half[pid], tag, j]
            th0 = thp if n == 0 else (n / (n + 20)) * E.crc_threshold(Ph[own, j]) + (20 / (n + 20)) * thp
            alarm = p < E.online_crc(tt, p, y, h, th0)
            ons, l2 = score(tt, alarm, gpad, int(tt.min()), int(tt.max()) + 1, h)
            for x in ons:
                ONS.append(dict(x, cohort="MetaboNet", pid=pid, h=5 * h, model=tag))
            for x in l2:
                L2.append(dict(x, cohort="MetaboNet", pid=pid, h=5 * h, model=tag))
print("MetaboNet done", flush=True)

ONS, L2 = pd.DataFrame(ONS), pd.DataFrame(L2)
rows = []
for (c, h), x in ONS.groupby(["cohort", "h"]):
    fa = x[~x.true]
    y = L2[(L2.cohort == c) & (L2.h == h)]
    rows.append(dict(cohort=c, h=h, onsets=len(x), ppv=100 * x.true.mean(), false_onsets=len(fa),
                     fa_near100=100 * (fa.nadir < 100).mean(), fa_near80=100 * (fa.nadir < 80).mean(),
                     l2_episodes_per_model=len(y) / y.model.nunique() if len(y) else 0, l2_detected=100 * y.det.mean(),
                     l2_lead_median=y.lead.median(), l2_early15=100 * (y.lead >= 15).mean(), n_models=x.model.nunique()))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(RES, "alarm_extra_metrics.csv"), index=False)
print(S.round(1).to_string())

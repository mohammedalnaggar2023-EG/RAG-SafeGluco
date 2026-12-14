"""Models trained on MetaboNet's official train split, tested on all eligible test people (README step 11c).

Reads metabonet_train_official.py's outputs. For each test person (history rows excluded from scoring): RMSE at 30 and
60 min, all windows and windows < 70 mg/dL, for the official-split CGM-only (cgm), memory (rag: 8 personal + 8
population episodes) and personal-memory (per: 16 personal) models; for comparison, the cross-fitted models
(metabonet_train.py, each person scored by the half it was not trained on) and the HUPA-UCM-trained models on the same
windows. Alarm: online conformal risk control at 10% missed lows, started from a threshold shrunk toward the person's
history (n / (n + 20)), with the population threshold from the other half of the test people (cross-fitted, the
halves of metabonet_train.py).

python metabonet_official_eval.py --official ../results/metabonet_official --trained ../results/metabonet_trained \
    --ext ../results/metabonet --res ../results
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats

import evaluate as Ev
import posthoc as PH
import rag_lib as R
from prep import interp_short

ap = argparse.ArgumentParser()
ap.add_argument("--official", default="../results/metabonet_official")
ap.add_argument("--trained", default="../results/metabonet_trained")
ap.add_argument("--ext", default="../results/metabonet")
ap.add_argument("--pats", default="../data/metabonet/pats_test28.pkl")
ap.add_argument("--res", default="../results")
ap.add_argument("--seeds", default="0")
a = ap.parse_args()
VARS = ("cgm", "rag", "per")


def boot_ci(d, B=5000, seed=0):
    r = np.random.default_rng(seed)
    return np.percentile(r.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


def align(src_pid, src_t, src_P, pid, t):
    """Rows of src (pid, t) matched to (pid, t); NaN where missing."""
    out = np.full((len(pid),) + src_P.shape[1:], np.nan, np.float32)
    key = pd.Series(np.arange(len(src_pid)), index=pd.MultiIndex.from_arrays([src_pid, src_t]))
    idx = key.reindex(pd.MultiIndex.from_arrays([pid, t])).values
    ok = ~np.isnan(idx)
    out[ok] = src_P[idx[ok].astype(int)]
    return out


z = np.load(os.path.join(a.official, "official_test_rows.npz"))
pid, t, Y, hist = z["pid"], z["t"], z["Y"], z["hist"].astype(bool)
SEEDS = a.seeds.split(",")
# official-split models: one array per seed; metrics are computed per seed and then averaged (as for HUPA-UCM)
PS = {v: [np.load(os.path.join(a.official, f"official_{v}_s{s}.npy")) for s in SEEDS] for v in VARS}
P = {v: PS[v][0] for v in VARS}

# cross-fitted models: each person from the half it was not trained on
for v in VARS:
    parts = []
    for half in ("A", "B"):
        zz = np.load(os.path.join(a.trained, f"train{half}_test_rows.npz"))
        parts.append((zz["pid"], zz["t"], np.load(os.path.join(a.trained, f"train{half}_{v}_s0.npy"))))
    cp, ct, cP = (np.concatenate([q[i] for q in parts]) for i in range(3))
    P["xfit_" + v] = align(cp, ct, cP, pid, t)
# HUPA-UCM-trained models (mean over folds and seeds)
for k, v in (("hupa_cgm", "cgm_pt"), ("hupa_rag", "rag_text_pt")):
    P[k] = np.full(Y.shape, np.nan, np.float32)
for p in np.unique(pid):
    s = np.load(os.path.join(a.ext, "subjects", f"{p}.npz"))
    r = np.where(pid == p)[0]
    for k, v in (("hupa_cgm", "cgm_pt"), ("hupa_rag", "rag_text_pt")):
        P[k][r] = align(np.full(len(s["t"]), p), s["t"], s[v].astype(np.float32).mean(0), pid[r], t[r])

INFO = pd.read_csv(os.path.join(a.ext, "subject_info.csv")).set_index("sid")
pats_m, META = pickle.load(open(a.pats, "rb"))
META["age"] = META.sid.map(lambda s_: INFO.loc[s_, "age"])
META["age_group"] = np.where(META.age < 18, "under 18", "18 or older")
halves = pd.read_csv(os.path.join(a.trained, "halves.csv")).set_index("pid")["half"]
M = META.set_index("pid")

# accuracy per person (test rows only)
rows = []
for p in np.unique(pid):
    m = (pid == p) & ~hist
    for j, h in ((5, 30), (11, 60)):
        y = Y[m, j]
        ok = ~np.isnan(y)
        lo = ok & (y < 70)
        r = dict(pid=int(p), source=M.loc[p, "source"], age_group=M.loc[p, "age_group"], h=h, n=int(ok.sum()), n_low=int(lo.sum()))
        for k, v in P.items():
            arrs = PS[k] if k in PS else [v]
            es = [w[m, j] - y for w in arrs]
            r[k] = float(np.mean([np.sqrt(np.nanmean(e[ok] ** 2)) for e in es]))
            r[k + "_low"] = float(np.mean([np.sqrt(np.nanmean(e[lo] ** 2)) for e in es])) if lo.sum() else np.nan
        rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(a.res, "metabonet_official_per_patient.csv"), index=False)

out = []
PAIRS = (("cgm", "rag"), ("cgm", "per"), ("xfit_cgm", "cgm"), ("hupa_cgm", "cgm"), ("hupa_rag", "rag"), ("xfit_rag", "rag"))
for grp, sel in (("all", slice(None)), ("under 18", "under 18"), ("18 or older", "18 or older")):
    for h in (30, 60):
        x = D[D.h == h] if grp == "all" else D[(D.h == h) & (D.age_group == sel)]
        for ref, new in PAIRS:
            for suf in ("", "_low"):
                d = (x[new + suf] - x[ref + suf]).dropna()
                if len(d) < 5:
                    continue
                lo_, hi_ = boot_ci(d.values)
                out.append(dict(group=grp, h=h, ref=ref + suf, new=new + suf, n=len(d), ref_mean=x.loc[d.index, ref + suf].mean(),
                                new_mean=x.loc[d.index, new + suf].mean(), diff=d.mean(), lo=lo_, hi=hi_,
                                better=int((d < 0).sum()), p=stats.wilcoxon(d).pvalue))
O = pd.DataFrame(out)
O.to_csv(os.path.join(a.res, "metabonet_official_paired.csv"), index=False)
coh = (D.assign(d_rag=D.rag - D.cgm).groupby(["h", "source"])
       .agg(n=("pid", "size"), cgm=("cgm", "mean"), rag=("rag", "mean"), d_rag=("d_rag", "mean"),
            better=("d_rag", lambda s_: int((s_ < 0).sum()))).reset_index())
coh.to_csv(os.path.join(a.res, "metabonet_official_cohorts.csv"), index=False)

# alarm, cross-fitted population start
th_pool = {}
for v in ("cgm", "rag"):
    for si in range(len(SEEDS)):
        for j in (5, 11):
            for hf in ("A", "B"):
                m = np.isin(pid, halves[halves == hf].index.values)
                y, pp = Y[m, j], PS[v][si][m, j]
                th_pool[v, si, j, "B" if hf == "A" else "A"] = Ev.crc_threshold(pp[~np.isnan(y) & (y < 70)])
ALM = []
for p in np.unique(pid):
    hf = halves[p]
    te, hi = (pid == p) & ~hist, (pid == p) & hist
    o = np.argsort(t[te])
    tt, Yt = t[te][o], Y[te][o]
    g = interp_short(pats_m[p][0])
    gpad = np.concatenate([g, np.full(R.H + 20, np.nan)])
    for v, si in [(v, si) for v in ("cgm", "rag") for si in range(len(SEEDS))]:
        Pt, Ph, Yh = PS[v][si][te][o], PS[v][si][hi], Y[hi]
        for j, hmin in ((5, 30), (11, 60)):
            y, pp = Yt[:, j], Pt[:, j]
            low = ~np.isnan(y) & (y < 70)
            own = ~np.isnan(Yh[:, j]) & (Yh[:, j] < 70)
            n = int(own.sum())
            thp = th_pool[v, si, j, hf]
            th0 = thp if n == 0 else (n / (n + 20)) * Ev.crc_threshold(Ph[own, j]) + (20 / (n + 20)) * thp
            al = pp < Ev.online_crc(tt, pp, y, j + 1, th0)
            t0, t1 = int(tt.min()), int(tt.max()) + 1
            st = Ev.alarm_stats(tt, al, gpad, t0, t1, j + 1)
            ALM.append(dict(pid=int(p), variant=v, seed=SEEDS[si], h=hmin, miss=int((low & ~al).sum()), low=int(low.sum()), ep=st["n_ep"],
                            det=st["det"], early=st["early"], fa=st["fa"], days=st["days"]))
A = pd.DataFrame(ALM)
A.to_csv(os.path.join(a.res, "metabonet_official_alarm_per_patient.csv"), index=False)
S = A.groupby(["variant", "h"]).apply(lambda x: pd.Series(dict(
    miss_pooled=100 * x.miss.sum() / x.low.sum(), miss_median=100 * (x.miss / x.low.where(x.low > 0)).median(),
    fa_per_day=x.fa.sum() / x.days.sum(), det=100 * x.det.sum() / max(x.ep.sum(), 1)))).reset_index()
S.to_csv(os.path.join(a.res, "metabonet_official_alarm_summary.csv"), index=False)
print(O.round(3).to_string())
print(S.round(2).to_string())

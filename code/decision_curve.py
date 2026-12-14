"""Decision curve analysis for a hypoglycemia warning at 30 and 60 min.

Each score (current reading, linear projection of the last 15 min, CGM-only forecaster, RAG + sentence forecaster)
is turned into a probability of glucose < 70 mg/dL at the horizon by a logistic fit on calibration data only:
HUPA-UCM, each fold's calibration windows (other patients' history periods and the fold's training patients' windows
held out for calibration); MetaboNet, the history periods of the other half of the people (HUPA-UCM models applied
without retraining). Net benefit = TP/N - FP/N * pt / (1 - pt) over test windows with a real target, against
"warn always" and "never warn". Forecasters: seed 0.

Run from code/:  PYTHONPATH=. python decision_curve.py "<HUPA-UCM Raw_Data folder>" <output folder>
"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import context_v2 as C
import rag_lib as R

RAWDIR, RES = sys.argv[1], sys.argv[2]
OUT, EXT = "../results/context_causal", "../results/metabonet"
PT = np.round(np.arange(0.02, 0.51, 0.01), 2)


def causal_projection(g, ts, minutes):
    cur = g[ts]
    slope = np.zeros(len(ts))
    for i, t in enumerate(ts):
        k = np.arange(max(t - 3, 0), t + 1)
        v = g[k]
        ok = ~np.isnan(v)
        if ok.sum() >= 2:
            slope[i] = np.polyfit(5.0 * k[ok], v[ok], 1)[0]
    return cur, cur + slope * minutes


def fit_prob(s_cal, y_cal, s_te):
    ok = np.isfinite(s_cal) & ~np.isnan(y_cal)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(s_cal[ok, None] / 100.0, (y_cal[ok] < 70).astype(int))
    out = np.full(len(s_te), np.nan)
    f = np.isfinite(s_te)
    out[f] = m.predict_proba(s_te[f, None] / 100.0)[:, 1]
    return out


def net_benefit(p, low):
    n = len(low)
    rows = []
    for pt in PT:
        w = pt / (1 - pt)
        a = p >= pt
        rows.append(dict(pt=pt, nb=(np.sum(a & low) - w * np.sum(a & ~low)) / n,
                         nb_all=(np.sum(low) - w * np.sum(~low)) / n, warn_pct=100 * a.mean()))
    return rows


RECS = []  # per window: cohort, h, unit, arm, p, low
# ---------------------------------------------------------------- HUPA-UCM
pats = C.load_hupa("../data/hupa", 28, RAWDIR)
T = C.make_table(pats)
RAW = {p: np.concatenate([pats[p][0], np.full(R.H + 20, np.nan)]) for p in pats}
for fi in range(5):
    z = np.load(f"{OUT}/hupa_f{fi}_idx.npz")
    te, cal = z["te"], z["cal"]
    for j in (5, 11):
        h = j + 1
        sc = {}
        for name, idx in (("te", te), ("cal", cal)):
            cur, lin = np.empty(len(idx)), np.empty(len(idx))
            for p in np.unique(T["pid"][idx]):
                m = np.where(T["pid"][idx] == p)[0]
                cur[m], lin[m] = causal_projection(RAW[p], T["t"][idx][m], 5 * h)
            sc[("current", name)], sc[("linear", name)] = cur, lin
        for arm, v in (("cgm", "cgm_pt"), ("memory", "rag_text_pt")):
            sc[(arm, "te")] = np.load(f"{OUT}/hupa_f{fi}_{v}_s0.npy")[:, j]
            sc[(arm, "cal")] = np.load(f"{OUT}/hupa_f{fi}_{v}_s0_cal.npy")[:, j]
        yt, yc = T["Y"][te, j], T["Y"][cal, j]
        ok = ~np.isnan(yt)
        for arm in ("current", "linear", "cgm", "memory"):
            p = fit_prob(sc[(arm, "cal")], yc, sc[(arm, "te")])
            RECS.append(pd.DataFrame(dict(cohort="HUPA-UCM", h=5 * h, arm=arm, pid=T["pid"][te][ok], p=p[ok],
                                          low=yt[ok] < 70)))
print("HUPA-UCM done", flush=True)

# ---------------------------------------------------------------- MetaboNet
pats_m, META = pickle.load(open("../data/metabonet/pats_test28.pkl", "rb"))
half = pd.read_csv("../results/metabonet_trained/halves.csv").set_index("pid")["half"].to_dict()
files = sorted(glob.glob(os.path.join(EXT, "subjects", "*.npz")))
pid_of = lambda f: int(os.path.basename(f)[:-4])
S = {}  # (pid, arm, j) -> (score, Y, hist)
for f in files:
    zz = np.load(f)
    pid = pid_of(f)
    raw = np.concatenate([pats_m[pid][0], np.full(R.H + 20, np.nan)])
    tags = [str(t) for t in zz["rag_text_pt_tags"]]
    for j in (5, 11):
        h = j + 1
        cur, lin = causal_projection(raw, zz["t"], 5 * h)
        arms = dict(current=cur, linear=lin)
        for arm, v in (("cgm", "cgm_pt"), ("memory", "rag_text_pt")):
            t_v = [str(t) for t in zz[f"{v}_tags"]]
            arms[arm] = np.mean([zz[v][k][:, j] for k, t in enumerate(t_v) if t.endswith("s0")], 0)
        for arm, s in arms.items():
            S[(pid, arm, j)] = (s, zz["Y"][:, j], zz["hist"])
for j in (5, 11):
    for arm in ("current", "linear", "cgm", "memory"):
        for hf in ("A", "B"):
            ins = [k for k in S if k[1] == arm and k[2] == j and half[k[0]] == hf]
            outs = [k for k in S if k[1] == arm and k[2] == j and half[k[0]] != hf]
            s_cal = np.concatenate([S[k][0][S[k][2]] for k in outs])
            y_cal = np.concatenate([S[k][1][S[k][2]] for k in outs])
            for k in ins:
                s, y, hi = S[k]
                te = ~hi & ~np.isnan(y)
                p = fit_prob(s_cal, y_cal, s[te])
                RECS.append(pd.DataFrame(dict(cohort="MetaboNet", h=5 * (j + 1), arm=arm, pid=k[0], p=p, low=y[te] < 70)))
print("MetaboNet done", flush=True)

A = pd.concat(RECS, ignore_index=True)
rows = []
for (c, h, arm), x in A.groupby(["cohort", "h", "arm"]):
    x = x[np.isfinite(x.p)]
    for r in net_benefit(x.p.values, x.low.values):
        rows.append(dict(r, cohort=c, h=h, arm=arm, n=len(x), prevalence=x.low.mean()))
NB = pd.DataFrame(rows)
NB.to_csv(os.path.join(RES, "decision_curve.csv"), index=False)

# patient-level bootstrap of the net-benefit difference, memory minus each other score, mean over pt 0.05-0.30
rng = np.random.default_rng(0)
grid = PT[(PT >= 0.05) & (PT <= 0.30)]
W = grid / (1 - grid)
summ = []
for (c, h), x in A.groupby(["cohort", "h"]):
    x = x[np.isfinite(x.p)]
    pids = np.sort(x.pid.unique())
    cnt = {}
    for arm, xa in x.groupby("arm"):
        tp = np.zeros((len(pids), len(grid))); fp = np.zeros_like(tp); n = np.zeros(len(pids))
        pos = {p: i for i, p in enumerate(pids)}
        for p, g in xa.groupby("pid"):
            a = g.p.values[:, None] >= grid[None, :]
            lw = g.low.values[:, None]
            tp[pos[p]], fp[pos[p]], n[pos[p]] = (a & lw).sum(0), (a & ~lw).sum(0), len(g)
        cnt[arm] = (tp, fp, n)
    nb = lambda arm, idx: np.mean((cnt[arm][0][idx].sum(0) - W * cnt[arm][1][idx].sum(0)) / cnt[arm][2][idx].sum())
    allidx = np.arange(len(pids))
    est = {arm: nb(arm, allidx) for arm in cnt}
    B = [rng.integers(0, len(pids), len(pids)) for _ in range(2000)]
    for b in ("current", "linear", "cgm"):
        v = [nb("memory", ix) - nb(b, ix) for ix in B]
        summ.append(dict(cohort=c, h=h, vs=b, nb_memory=est["memory"], nb_other=est[b], diff=est["memory"] - est[b],
                         lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
SU = pd.DataFrame(summ)
SU.to_csv(os.path.join(RES, "decision_curve_summary.csv"), index=False)
print(SU.round(5).to_string())

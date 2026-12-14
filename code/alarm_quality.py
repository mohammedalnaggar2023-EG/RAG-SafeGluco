"""Round-5: what the alarm's false alarms are, warnings for lows that start from normal glucose, and two dedicated
risk scores (logistic with a memory vote; gradient-boosted trees), all with the same per-patient online CRC alarm.

python alarm_quality.py <hupa Raw_Data> <results dir>
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import context_v2 as C
import evaluate as E
import rag_lib as R
from prep import interp_short

RAWDIR, RES = sys.argv[1], sys.argv[2]
OUT = "../results/context_causal"
pats = C.load_hupa("../data/hupa", 28, RAWDIR)
T = C.make_table(pats)
sc = C.scales(T)
V, D, S, M = C.retrieve_personal(T, C.event_keys(T, sc), 16)
last = T["X"][:, -1]
slope = (T["X"][:, -1] - T["X"][:, -4]) / 15.0
paths = last[:, None, None] + V
nval = np.maximum(M.sum(1), 1)[:, None]
frac_low = np.where(M[..., None], paths < 70, False).sum(1) / nval
frac_low_path = np.where(M[..., None], np.minimum.accumulate(paths, axis=2) < 70, False).sum(1) / nval
GI = {p: interp_short(pats[p][0]) for p in pats}


def fold_idx(fi):
    z = np.load(f"{OUT}/hupa_f{fi}_idx.npz")
    return z["te"], z["cal"]


def load_pred(fi, v, s, cal=False):
    return np.load(f'{OUT}/hupa_f{fi}_{v}_s{s}{"_cal" if cal else ""}.npy')


def boot_ci(d, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    return np.percentile(rng.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


def to_score(p):  # probability of a low -> glucose-like score (lower = riskier) inside the alarm's [40, 250] range
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 120 - 20 * np.log(p / (1 - p))


def run_alarm(St, Sc, te, cal, j):
    """Per-patient start (shrunk to the patient's own history) + online CRC; returns per-patient counts and alarm details."""
    h = j + 1
    yc = T["Y"][cal, j]
    lowc = ~np.isnan(yc) & (yc < 70)
    th_pool = E.crc_threshold(Sc[lowc])
    rows, alarms, eps_rows = [], [], []
    for p in np.unique(T["pid"][te]):
        own = (T["pid"][cal] == p) & lowc
        n = own.sum()
        th0 = th_pool if n == 0 else (n / (n + 20)) * E.crc_threshold(Sc[own]) + (20 / (n + 20)) * th_pool
        mi = np.where(T["pid"][te] == p)[0]
        m = te[mi]
        tt, yt, s_ = T["t"][m], T["Y"][m, j], St[mi]
        alarm = s_ < E.online_crc(tt, s_, yt, h, th0)
        low = ~np.isnan(yt) & (yt < 70)
        g = np.concatenate([GI[p], np.full(R.H + 20, np.nan)])
        t0, t1 = int(tt.min()), int(tt.max()) + 1
        eps = E.episodes(g[:len(GI[p]) + R.H], t0, t1)
        ats = np.sort(tt[alarm])
        sm = np.asarray(pats[p][2]["since_meal"])
        onsets, prev = [], -10 ** 9
        for t in ats:
            if t - prev > 6:
                onsets.append(t)
            prev = t
        fa = nuis = 0
        for s0 in onsets:
            true = any((on <= s0 + h + 6) and (off >= s0) for on, off in eps)
            win = g[s0: s0 + h + 7]
            nad = np.nanmin(win) if np.isfinite(win).any() else np.nan
            ate = bool(np.any(sm[s0 + 1: min(s0 + 7, len(sm))] <= 5))
            alarms.append(dict(pid=p, true=true, nadir=nad, ate=ate))
            if not true:
                fa += 1
                nuis += int(np.isfinite(nad) and nad >= 100)
        det = early = 0
        for on, off in eps:
            w = ats[(ats >= on - h - 6) & (ats <= on)]
            det += len(w) > 0
            early += int(len(w) > 0 and w[0] <= on - 3)
            pre = g[on - 6] if on >= 6 else np.nan
            eps_rows.append(dict(pid=p, from_normal=bool(pre >= 100), det=len(w) > 0, early=bool(len(w) and w[0] <= on - 3)))
        rows.append(dict(pid=p, miss=int((low & ~alarm).sum()), low=int(low.sum()), fa=fa, nuis=nuis, ep=len(eps), det=det, early=early,
                         days=(t1 - t0) / 288))
    return rows, alarms, eps_rows


PER, ALM, EPS = [], [], []
for base in ("cgm_pt", "rag_text_pt"):
    for s in (0, 1, 2):
        for fi in range(5):
            te, cal = fold_idx(fi)
            for j in (5, 11):
                r, a, e = run_alarm(load_pred(fi, base, s)[:, j], load_pred(fi, base, s, True)[:, j], te, cal, j)
                for lst, src in ((PER, r), (ALM, a), (EPS, e)):
                    for x in src:
                        x.update(base=base, seed=s, h=5 * (j + 1))
                        lst.append(x)
PER, ALM, EPS = pd.DataFrame(PER), pd.DataFrame(ALM), pd.DataFrame(EPS)
fa = ALM[~ALM.true].copy()
fa["cat"] = np.select([fa.nadir < 80, fa.ate, fa.nadir < 100], ["near miss (<80)", "meal eaten within 30 min", "reached 80-99"],
                      "nuisance (stayed >=100)")
fa.groupby(["base", "h"]).cat.value_counts(normalize=True).rename("share").reset_index().to_csv(
    os.path.join(RES, "hupa_causal_false_alarm_types.csv"), index=False)
g = PER.groupby(["base", "h", "pid"])[["fa", "nuis", "days"]].sum()
g["fa_day"], g["nuis_day"], g["near_day"] = g.fa / g.days, g.nuis / g.days, (g.fa - g.nuis) / g.days
res = []
for h in (30, 60):
    A, B = g.loc[("cgm_pt", h)], g.loc[("rag_text_pt", h)]
    for mt in ("fa_day", "nuis_day", "near_day"):
        d = B[mt] - A[mt]
        lo, hi = boot_ci(d.values)
        res.append(dict(h=h, metric=mt, cgm=A[mt].mean(), rag=B[mt].mean(), diff=d.mean(), lo=lo, hi=hi,
                        n_better=int((d < 0).sum()), n_worse=int((d > 0).sum()), p=stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0))
pd.DataFrame(res).to_csv(os.path.join(RES, "hupa_causal_false_alarm_types_paired.csv"), index=False)
EPS.groupby(["base", "h", "from_normal"])[["det", "early"]].mean().reset_index().to_csv(
    os.path.join(RES, "hupa_causal_episode_onset_detection.csv"), index=False)

# dedicated risk scores on top of the RAG + sentence forecast (fitted on calibration windows only)
e = T["e"]


def feats(P, j, kind):
    base = [P[:, j], last, slope, e[:, 0], e[:, 1]]
    if kind == "logit_memvote":
        base += [frac_low[:, j], frac_low_path[:, j]]
    if kind == "hgb":
        base += [e[:, 2], e[:, 3], e[:, 4], e[:, 5], frac_low[:, j], frac_low_path[:, j]]
    return np.column_stack(base)


ev, al = [], []
for s in (0, 1, 2):
    for fi in range(5):
        te, cal = fold_idx(fi)
        Pall = np.full((len(T["X"]), R.H), np.nan, np.float32)
        Pall[te], Pall[cal] = load_pred(fi, "rag_text_pt", s), load_pred(fi, "rag_text_pt", s, True)
        for j in (5, 11):
            yc = T["Y"][cal, j]
            okc = ~np.isnan(yc)
            for kind in ("forecast", "logit_risk", "logit_memvote", "hgb"):
                if kind == "forecast":
                    St, Sc = Pall[te, j], Pall[cal, j]
                else:
                    Xf = feats(Pall, j, kind)
                    clf = (HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                                          l2_regularization=1.0, random_state=s) if kind == "hgb"
                           else make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
                    clf.fit(Xf[cal][okc], (yc[okc] < 70).astype(int))
                    St, Sc = to_score(clf.predict_proba(Xf[te])[:, 1]), to_score(clf.predict_proba(Xf[cal])[:, 1])
                r, _, _ = run_alarm(St, Sc, te, cal, j)
                for x in r:
                    x.update(score=kind, seed=s, h=5 * (j + 1))
                    al.append(x)
                yt, pid = T["Y"][te, j], T["pid"][te]
                for scope in ("all", "onset"):
                    for p in np.unique(pid):
                        m = (pid == p) & ~np.isnan(yt) & ((last[te] >= 70) if scope == "onset" else True)
                        lab = (yt[m] < 70).astype(int)
                        if lab.sum() >= 3 and (1 - lab).sum() >= 3:
                            ev.append(dict(score=kind, seed=s, pid=p, h=5 * (j + 1), scope=scope,
                                           auroc=roc_auc_score(lab, -St[m]), auprc=average_precision_score(lab, -St[m])))
pd.DataFrame(ev).to_csv(os.path.join(RES, "hupa_causal_risk_scores_events.csv"), index=False)
pd.DataFrame(al).to_csv(os.path.join(RES, "hupa_causal_risk_scores_alarm.csv"), index=False)
print("done")

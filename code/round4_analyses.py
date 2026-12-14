"""Round-4 analyses: leave-one-patient-out influence, hypoglycemia event discrimination, D1NAMO replication of the
personalisation baselines and adaptive intervals, sensor stress-test summary, and the memory example (Figure 5).

Needs the saved runs of context_v2.py (--save_models), personalisation_baselines.py (hupa and d1namo) and
sensor_robustness.py (plain and --smooth_key --tag _smoothkey).
python round4_analyses.py <hupa Raw_Data> <results dir with hupa_causal_per_patient_metrics.csv>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

import context_v2 as C
import evaluate as Ev
import rag_lib as R

RAWDIR, RES = sys.argv[1], sys.argv[2]
OUT = "../results/context_causal"
OD = "../results/context_d1namo_final"
pats = C.load_hupa("../data/hupa", 28, RAWDIR)
T = C.make_table(pats)
PP = pd.read_csv(os.path.join(RES, "hupa_causal_per_patient_metrics.csv"))


def fold_idx(fi, out=OUT, ds="hupa"):
    z = np.load(f"{out}/{ds}_f{fi}_idx.npz")
    return z["te"], z["cal"]


def load_pred(fi, v, s, cal=False, out=OUT, ds="hupa"):
    return np.load(f'{out}/{ds}_f{fi}_{v}_s{s}{"_cal" if cal else ""}.npy')


def boot_ci(d, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    return np.percentile(rng.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


# 1. leave-one-patient-out influence on the primary endpoint
rows = []
for h in (30, 60):
    w = PP[PP.h == h].pivot(index="pid", columns="variant", values="rmse")
    d = (w["rag_text_pt"] - w["cgm_pt"]).dropna()
    for p in d.index:
        dd = d.drop(p)
        lo, hi = boot_ci(dd.values)
        rows.append(dict(h=h, dropped=p, diff=dd.mean(), lo=lo, hi=hi, n_lower=int((dd < 0).sum()), n=len(dd), p=stats.wilcoxon(dd).pvalue))
pd.DataFrame(rows).to_csv(os.path.join(RES, "hupa_causal_leave_one_patient_out.csv"), index=False)


# 2. event discrimination for glucose < 70 mg/dL (score = -forecast), all windows and new lows (current >= 70)
def ev_rows(v, seeds):
    out = []
    for s in seeds:
        for fi in range(5):
            te, _ = fold_idx(fi)
            P = load_pred(fi, v, s)
            for j, h in ((5, 30), (11, 60)):
                y, last, pid = T["Y"][te, j], T["X"][te, -1], T["pid"][te]
                for scope in ("all", "onset"):
                    for p in np.unique(pid):
                        m = (pid == p) & ~np.isnan(y) & ((last >= 70) if scope == "onset" else True)
                        lab = (y[m] < 70).astype(int)
                        if lab.sum() >= 3 and (1 - lab).sum() >= 3:
                            out.append(dict(variant=v, s=s, pid=p, h=h, scope=scope, auroc=roc_auc_score(lab, -P[m, j]),
                                            auprc=average_precision_score(lab, -P[m, j])))
    return pd.DataFrame(out).groupby(["variant", "pid", "h", "scope"]).mean(numeric_only=True).reset_index()


EVd = pd.concat([ev_rows("cgm_pt", (0, 1, 2)), ev_rows("rag_text_pt", (0, 1, 2)), ev_rows("rag_per_text_pt", (0, 1)),
                 ev_rows("cgm_pt_hw", (0, 1)), ev_rows("rag_text_pt_hw", (0, 1))])
res = []
for ref, new in (("cgm_pt", "rag_text_pt"), ("cgm_pt", "rag_per_text_pt"), ("cgm_pt", "rag_text_pt_hw"), ("cgm_pt_hw", "rag_text_pt_hw")):
    for h in (30, 60):
        for scope in ("all", "onset"):
            for mt in ("auroc", "auprc"):
                A = EVd[(EVd.variant == ref) & (EVd.h == h) & (EVd.scope == scope)].set_index("pid")[mt]
                B = EVd[(EVd.variant == new) & (EVd.h == h) & (EVd.scope == scope)].set_index("pid")[mt]
                d = (B - A).dropna()
                lo, hi = boot_ci(d.values)
                res.append(dict(ref=ref, new=new, h=h, scope=scope, metric=mt, ref_mean=A.mean(), new_mean=B.mean(), diff=d.mean(),
                                lo=lo, hi=hi, n=len(d), n_better=int((d > 0).sum()), p=stats.wilcoxon(d).pvalue))
EVd.to_csv(os.path.join(RES, "hupa_causal_hypo_event_per_patient.csv"), index=False)
pd.DataFrame(res).to_csv(os.path.join(RES, "hupa_causal_hypo_event_paired.csv"), index=False)

# 3. D1NAMO replication: personalisation baselines and per-patient adaptive intervals
patsD = C.load_d1namo("../data/raw_data")
TD = C.make_table(patsD)
FD = json.load(open(f"{OD}/d1namo_setup.json"))["folds"]
PBD = OD + "/personal_baselines"


def ppD(getP, seeds, name):
    rows = []
    for s in seeds:
        for fi in range(len(FD)):
            te, _ = fold_idx(fi, OD, "d1namo")
            P = getP(fi, s)
            for j, h in ((5, 30), (11, 60)):
                yt, pid = TD["Y"][te, j], TD["pid"][te]
                for p in np.unique(pid):
                    mm = (pid == p) & ~np.isnan(yt)
                    lo = mm & (yt < 70)
                    rows.append(dict(s=s, pid=p, h=h, rmse=np.sqrt(np.mean((P[mm, j] - yt[mm]) ** 2)),
                                     rmse_low=np.sqrt(np.mean((P[lo, j] - yt[lo]) ** 2)) if lo.any() else np.nan))
    d = pd.DataFrame(rows).groupby(["pid", "h"]).mean(numeric_only=True).reset_index().drop(columns="s")
    d["variant"] = name
    return d


DD = pd.concat([ppD(lambda fi, s, v=v: load_pred(fi, v, s, False, OD, "d1namo"), (0, 1, 2), v) for v in ("cgm_pt", "rag_text_pt", "rag_per_text_pt")] +
               [ppD(lambda fi, s, v=v: np.load(f"{PBD}/d1namo_f{fi}_{v}_s{s}.npy"), (0, 1, 2), v) for v in ("cgm_pt_ft", "rag_text_pt_ft", "cgm_knn_blend")] +
               [ppD(lambda fi, s: np.load(f"{PBD}/d1namo_f{fi}_knn_per.npy"), (0,), "knn_per")])
DD.to_csv(os.path.join(RES, "d1namo_personalisation_per_patient.csv"), index=False)


def aci(T_, out, ds, nfold, s, fi, h, v="rag_text_pt", gamma=0.01, alpha=0.10):
    te, cal = fold_idx(fi, out, ds)
    k = h - 1
    Pt, Pc = load_pred(fi, v, s, False, out, ds), load_pred(fi, v, s, True, out, ds)
    yc, pc = T_["Y"][cal, k], Pc[:, k]
    r_pool = {b: np.sort((yc - pc)[~np.isnan(yc) & (Ev.bins(pc) == b)]) for b in range(3)}
    res = []
    for p in np.unique(T_["pid"][te]):
        sel = np.where(T_["pid"][te] == p)[0]
        o = sel[np.argsort(T_["t"][te][sel])]
        tt, yt, yh = T_["t"][te][o], T_["Y"][te][o, k], Pt[o, k]
        b = Ev.bins(yh)
        a_t, pend, hs, hf = alpha, [], [], []
        for i in range(len(o)):
            while pend and pend[0][0] + h <= tt[i]:
                a_t += gamma * (alpha - pend.pop(0)[1])
            aa = min(max(a_t, 0.001), 0.999)
            lo, hi = Ev.q_level(r_pool[b[i]], aa / 2), Ev.q_level(r_pool[b[i]], 1 - aa / 2)
            lo0, hi0 = Ev.q_level(r_pool[b[i]], alpha / 2), Ev.q_level(r_pool[b[i]], 1 - alpha / 2)
            if not np.isnan(yt[i]):
                c = (yh[i] + lo <= yt[i] or (yt[i] <= 40 and yh[i] + lo <= 40)) and yt[i] <= yh[i] + hi
                c0 = (yh[i] + lo0 <= yt[i] or (yt[i] <= 40 and yh[i] + lo0 <= 40)) and yt[i] <= yh[i] + hi0
                hf.append(c); hs.append(c0); pend.append((tt[i], 0.0 if c else 1.0))
        res.append(dict(pid=p, h=5 * h, cov_static=np.mean(hs), cov_aci=np.mean(hf)))
    return res


AD = pd.DataFrame([r for s in (0, 1, 2) for fi in range(len(FD)) for h in (6, 12) for r in aci(TD, OD, "d1namo", len(FD), s, fi, h)])
AD.groupby(["pid", "h"]).mean().reset_index().to_csv(os.path.join(RES, "d1namo_interval_coverage_aci.csv"), index=False)


# 4. sensor stress-test summary
def summary(path, smooth=False):
    SR = pd.read_csv(path).groupby(["kind", "variant", "pid", "h"])[["rmse", "rmse_low"]].mean().reset_index()
    return SR


SR = summary("../results/sensor_robustness_runs.csv")
rows = []
for kind in SR.kind.unique():
    for h in (30, 60):
        g = SR[(SR.kind == kind) & (SR.h == h)].pivot(index="pid", columns="variant", values="rmse")
        gl = SR[(SR.kind == kind) & (SR.h == h)].pivot(index="pid", columns="variant", values="rmse_low")
        d = g["rag_text_pt"] - g["cgm_pt"]
        dl = (gl["rag_text_pt"] - gl["cgm_pt"]).dropna()
        lo, hi = boot_ci(d.values)
        llo, lhi = boot_ci(dl.values)
        rows.append(dict(kind=kind, h=h, cgm=g["cgm_pt"].mean(), rag=g["rag_text_pt"].mean(), diff=d.mean(), lo=lo, hi=hi,
                         n_lower=int((d < 0).sum()), p=stats.wilcoxon(d).pvalue, diff_low=dl.mean(), lo_low=llo, hi_low=lhi))
pd.DataFrame(rows).to_csv(os.path.join(RES, "hupa_causal_sensor_robustness.csv"), index=False)
print("done")

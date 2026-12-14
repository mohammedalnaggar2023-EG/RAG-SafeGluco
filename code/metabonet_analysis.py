"""Summaries of the MetaboNet external test (run metabonet_external.py first).

Per subject and model (fold x seed): RMSE at 30 and 60 min on the test period (all windows and windows whose reference
is < 70 mg/dL), averaged over models; paired differences vs CGM only (bootstrap 95% CI over subjects, Wilcoxon); per
cohort. Alarm: the same per-patient start (own history shrunk to the HUPA calibration threshold, w = n/(n+20)) and
online CRC as on HUPA, episodes on the subject's own readings. Intervals: HUPA pooled-Mondrian residuals, static and
per-patient ACI (gamma 0.01, delayed feedback), rag_text_pt, seed 0.

python metabonet_analysis.py --out ../results/metabonet --res ../results
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats

import context_v2 as C
import evaluate as Ev
import rag_lib as R
from prep import interp_short

ap = argparse.ArgumentParser()
ap.add_argument("--pats", default="../data/metabonet/pats_test28.pkl")
ap.add_argument("--raw_glucose", default="../data/hupa_raw/HUPA-UCM Diabetes Dataset/Raw_Data")
ap.add_argument("--models_dir", default="../results/context_causal")
ap.add_argument("--out", default="../results/metabonet")
ap.add_argument("--res", default="../results")
a = ap.parse_args()

pats_m, META = pickle.load(open(a.pats, "rb"))
META = META.set_index("pid")
TH = C.make_table(C.load_hupa("../data/hupa", 28, a.raw_glucose))
NF = len(json.load(open(os.path.join(a.models_dir, "hupa_setup.json")))["folds"])
CAL = {fi: np.load(os.path.join(a.models_dir, f"hupa_f{fi}_idx.npz"))["cal"] for fi in range(NF)}
VARS = ["cgm_pt", "rag_text_pt", "rag_per_text_pt"]


def boot_ci(d, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    return np.percentile(rng.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


def rmse(e):
    e = e[~np.isnan(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


TH_POOL, R_POOL = {}, {}
for v in VARS:
    for f in glob.glob(os.path.join(a.models_dir, f"hupa_f*_{v}_s*_cal.npy")):
        fi, s = int(os.path.basename(f).split("_")[1][1:]), int(f.rsplit("_s", 1)[1].split("_")[0])
        Pc = np.load(f)
        for j in (5, 11):
            yc = TH["Y"][CAL[fi], j]
            TH_POOL[v, fi, s, j] = Ev.crc_threshold(Pc[~np.isnan(yc) & (yc < 70), j])
            R_POOL[v, fi, s, j] = {b: np.sort((yc - Pc[:, j])[~np.isnan(yc) & (Ev.bins(Pc[:, j]) == b)]) for b in range(3)}


def alarm(tt, yt, s_, sh, yh, g, v, fi, s, j):
    h = j + 1
    own = ~np.isnan(yh) & (yh < 70)
    n = int(own.sum())
    thp = TH_POOL[v, fi, s, j]
    th0 = thp if n == 0 else (n / (n + 20)) * Ev.crc_threshold(sh[own]) + (20 / (n + 20)) * thp
    al = s_ < Ev.online_crc(tt, s_, yt, h, th0)
    low = ~np.isnan(yt) & (yt < 70)
    st = Ev.alarm_stats(tt, al, np.concatenate([g, np.full(R.H + 20, np.nan)]), int(tt.min()), int(tt.max()) + 1, h)
    return dict(miss=int((low & ~al).sum()), low=int(low.sum()), ep=st["n_ep"], det=st["det"], early=st["early"], fa=st["fa"],
                days=st["days"])


def aci(tt, yt, yh, rp, h, gamma=0.01, alpha=0.10):
    b = Ev.bins(yh)
    a_t, pend, hs, hf = alpha, [], [], []
    for i in range(len(tt)):
        while pend and pend[0][0] + h <= tt[i]:
            a_t += gamma * (alpha - pend.pop(0)[1])
        aa = min(max(a_t, 0.001), 0.999)
        lo, hi = Ev.q_level(rp[b[i]], aa / 2), Ev.q_level(rp[b[i]], 1 - aa / 2)
        lo0, hi0 = Ev.q_level(rp[b[i]], alpha / 2), Ev.q_level(rp[b[i]], 1 - alpha / 2)
        if not np.isnan(yt[i]):
            c = (yh[i] + lo <= yt[i] or (yt[i] <= 40 and yh[i] + lo <= 40)) and yt[i] <= yh[i] + hi
            c0 = (yh[i] + lo0 <= yt[i] or (yt[i] <= 40 and yh[i] + lo0 <= 40)) and yt[i] <= yh[i] + hi0
            hf.append(c); hs.append(c0); pend.append((tt[i], 0.0 if c else 1.0))
    return float(np.mean(hs)), float(np.mean(hf))


ACC, ALM, COV = [], [], []
files = sorted(glob.glob(os.path.join(a.out, "subjects", "*.npz")))
for f in files:
    z = np.load(f)
    pid = int(os.path.basename(f)[:-4])
    src = META.loc[pid, "source"]
    te, hi = ~z["hist"], z["hist"]
    o = np.argsort(z["t"][te])
    tt, Yt = z["t"][te][o], z["Y"][te][o]
    Yh = z["Y"][hi]
    g = interp_short(pats_m[pid][0])
    for v in VARS:
        P, tags = z[v].astype(np.float32), z[v + "_tags"]
        for m, tag in enumerate(tags):
            fi, s = int(tag[1:].split("s")[0]), int(tag.split("s")[1])
            Pt, Ph = P[m][te][o], P[m][hi]
            for j, hmin in ((5, 30), (11, 60)):
                e = Pt[:, j] - Yt[:, j]
                low = Yt[:, j] < 70
                ACC.append(dict(pid=pid, source=src, variant=v, fold=fi, seed=s, h=hmin, rmse=rmse(e), rmse_low=rmse(e[low]),
                                mae=float(np.nanmean(np.abs(e))), n=int((~np.isnan(e)).sum()), n_low=int(low.sum())))
                if v != "rag_per_text_pt":
                    r = alarm(tt, Yt[:, j], Pt[:, j], Ph[:, j], Yh[:, j], g, v, fi, s, j)
                    ALM.append(dict(pid=pid, source=src, variant=v, fold=fi, seed=s, h=hmin, **r))
                if v == "rag_text_pt" and s == 0:
                    c0, c1 = aci(tt, Yt[:, j], Pt[:, j], R_POOL[v, fi, s, j], j + 1)
                    COV.append(dict(pid=pid, source=src, fold=fi, h=hmin, cov_static=c0, cov_aci=c1))
    print(os.path.basename(f), flush=True)

ACC, ALM, COV = pd.DataFrame(ACC), pd.DataFrame(ALM), pd.DataFrame(COV)
acc = ACC.groupby(["pid", "source", "variant", "h"])[["rmse", "rmse_low", "mae", "n", "n_low"]].mean().reset_index()
acc.to_csv(os.path.join(a.res, "metabonet_per_patient_metrics.csv"), index=False)
alm = ALM.groupby(["pid", "source", "variant", "h"])[["miss", "low", "ep", "det", "early", "fa", "days"]].mean().reset_index()
alm["miss_rate"] = alm.miss / alm.low.replace(0, np.nan)
alm["fa_day"] = alm.fa / alm.days
alm["early_rate"] = alm.early / alm.ep.replace(0, np.nan)
alm.to_csv(os.path.join(a.res, "metabonet_alarm_per_patient.csv"), index=False)
cov = COV.groupby(["pid", "source", "h"])[["cov_static", "cov_aci"]].mean().reset_index()
cov.to_csv(os.path.join(a.res, "metabonet_interval_coverage_aci.csv"), index=False)

rows = []
for new in ("rag_text_pt", "rag_per_text_pt"):
    for h in (30, 60):
        for mt in ("rmse", "rmse_low"):
            for grp, sub in [("all", acc)] + list(acc.groupby("source")):
                A = sub[(sub.variant == "cgm_pt") & (sub.h == h)].set_index("pid")[mt]
                B = sub[(sub.variant == new) & (sub.h == h)].set_index("pid")[mt]
                d = (B - A).dropna()
                if len(d) == 0:
                    continue
                lo, hi_ = boot_ci(d.values) if len(d) > 1 else (np.nan, np.nan)
                p = stats.wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan
                rows.append(dict(new=new, h=h, metric=mt, cohort=grp, n=len(d), cgm_only=A[d.index].mean(), new_mean=B[d.index].mean(),
                                 diff=d.mean(), lo=lo, hi=hi_, p=p, improved=int((d < 0).sum())))
pd.DataFrame(rows).to_csv(os.path.join(a.res, "metabonet_paired.csv"), index=False)

rows = []
for h in (30, 60):
    for mt in ("miss_rate", "fa_day", "early_rate"):
        A = alm[(alm.variant == "cgm_pt") & (alm.h == h)].set_index("pid")[mt]
        B = alm[(alm.variant == "rag_text_pt") & (alm.h == h)].set_index("pid")[mt]
        d = (B - A).dropna()
        lo, hi_ = boot_ci(d.values)
        rows.append(dict(h=h, metric=mt, n=len(d), cgm_only=A[d.index].mean(), rag=B[d.index].mean(), diff=d.mean(), lo=lo, hi=hi_,
                         p=stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0))
pd.DataFrame(rows).to_csv(os.path.join(a.res, "metabonet_alarm_paired.csv"), index=False)

# alarm miss rate by number of low windows, and threshold drift over the test period (RAG + sentence)
a_ = alm[alm.variant == "rag_text_pt"].assign(lowbin=lambda d: pd.cut(d.low, [0, 10, 30, 60, 10 ** 6], labels=["<=10", "11-30", "31-60", ">60"]))
a_.groupby(["h", "lowbin"], observed=True).agg(people=("pid", "size"), miss=("miss", "sum"), low=("low", "sum")).assign(
    pooled_miss=lambda d: d.miss / d.low).reset_index().to_csv(os.path.join(a.res, "metabonet_alarm_by_lows.csv"), index=False)
rows = []
for f in files:
    z = np.load(f)
    te = ~z["hist"]
    o = np.argsort(z["t"][te])
    tt, Yt, Yh = z["t"][te][o], z["Y"][te][o], z["Y"][z["hist"]]
    P, tags = z["rag_text_pt"].astype(np.float32), z["rag_text_pt_tags"]
    for m, tag in enumerate(tags):
        fi, s = int(tag[1:].split("s")[0]), int(tag.split("s")[1])
        for j in (5, 11):
            own = ~np.isnan(Yh[:, j]) & (Yh[:, j] < 70)
            n, thp = int(own.sum()), TH_POOL["rag_text_pt", fi, s, j]
            th0 = thp if n == 0 else (n / (n + 20)) * Ev.crc_threshold(P[m][z["hist"]][own, j]) + (20 / (n + 20)) * thp
            th = Ev.online_crc(tt, P[m][te][o][:, j], Yt[:, j], j + 1, th0)
            al = P[m][te][o][:, j] < th
            low, half = ~np.isnan(Yt[:, j]) & (Yt[:, j] < 70), tt >= np.median(tt)
            rows.append(dict(pid=os.path.basename(f)[:-4], h=5 * (j + 1), n_hist_low=n, th_pool=thp, th0=th0, th_end=th[-1],
                             miss1=(low & ~al & ~half).sum(), low1=(low & ~half).sum(), miss2=(low & ~al & half).sum(), low2=(low & half).sum()))
Dr = pd.DataFrame(rows).groupby(["pid", "h"]).mean().reset_index()
Dr.to_csv(os.path.join(a.res, "metabonet_alarm_threshold_drift.csv"), index=False)
for h in (30, 60):
    x = Dr[Dr.h == h]
    print(h, "min: miss first/second half", round(x.miss1.sum() / x.low1.sum(), 3), round(x.miss2.sum() / x.low2.sum(), 3),
          "threshold pool/start/end", round(x.th_pool.mean(), 1), round(x.th0.mean(), 1), round(x.th_end.mean(), 1))
print("done", len(files), "subjects")

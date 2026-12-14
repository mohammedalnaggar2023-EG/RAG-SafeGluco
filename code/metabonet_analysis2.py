"""MetaboNet external test on all eligible people: subgroups, clinical metrics, and an alarm started from MetaboNet people.

Needs metabonet_external.py run with --per_cohort 1000 (all 332 eligible people) and subject_info.csv (therapy, age;
written by the cell in README step 11b). Outputs (in --res):
  metabonet332_per_patient.csv       accuracy and clinical metrics per person and model (mean over folds and seeds)
  metabonet332_paired.csv            paired changes vs CGM only: all, primary sample of 110, the other 222, therapy, age, cohort
  metabonet332_alarm_per_patient.csv alarm per person, for two starting thresholds:
        hupa      = the fold's HUPA-UCM calibration threshold shrunk toward the person's history (as in the main analysis)
        metabonet = the same, but the population threshold comes from the other half of the MetaboNet people
                    (cross-fitted: halves stratified by cohort, seed 1; no person calibrates its own threshold)
  metabonet332_alarm_summary.csv     pooled and per-person miss rates, detection, early warnings, false alarms, lead times
  metabonet332_intervals.csv         static pooled intervals from HUPA-UCM or from the other half, and per-patient ACI

python metabonet_analysis2.py --out ../results/metabonet --res ../results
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
import posthoc as PH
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
INFO = pd.read_csv(os.path.join(a.out, "subject_info.csv")).set_index("sid")
META["therapy"] = META.sid.map(lambda s: "AID" if INFO.loc[s, "mod"] == "AID" else "non-AID")
META["age"] = META.sid.map(lambda s: INFO.loc[s, "age"])
META["age_group"] = np.where(META.age < 18, "under 18", "18 or older")
primary = set(pd.read_csv(os.path.join(a.out, "subjects_primary110.csv")).pid)
META["sample"] = np.where(META.pid.isin(primary), "primary 110", "other 222")
rng = np.random.default_rng(1)  # the same halves as metabonet_train.py
half = {}
for src, g in META.groupby("source"):
    for i, p in enumerate(rng.permutation(g.pid.values)):
        half[int(p)] = "A" if i % 2 == 0 else "B"
META["half"] = META.pid.map(half)
M = META.set_index("pid")

TH = C.make_table(C.load_hupa("../data/hupa", 28, a.raw_glucose))
NF = len(json.load(open(os.path.join(a.models_dir, "hupa_setup.json")))["folds"])
CAL = {fi: np.load(os.path.join(a.models_dir, f"hupa_f{fi}_idx.npz"))["cal"] for fi in range(NF)}
TH_POOL, R_POOL = {}, {}
for v in ("cgm_pt", "rag_text_pt"):
    for f in glob.glob(os.path.join(a.models_dir, f"hupa_f*_{v}_s*_cal.npy")):
        fi, s = int(os.path.basename(f).split("_")[1][1:]), int(f.rsplit("_s", 1)[1].split("_")[0])
        Pc = np.load(f)
        for j in (5, 11):
            yc = TH["Y"][CAL[fi], j]
            TH_POOL["hupa", v, f"f{fi}s{s}", j] = Ev.crc_threshold(Pc[~np.isnan(yc) & (yc < 70), j])
            R_POOL["hupa", v, f"f{fi}s{s}", j] = {b: np.sort((yc - Pc[:, j])[~np.isnan(yc) & (Ev.bins(Pc[:, j]) == b)]) for b in range(3)}

files = sorted(glob.glob(os.path.join(a.out, "subjects", "*.npz")))
pid_of = lambda f: int(os.path.basename(f)[:-4])

# pass 1: per-half pools of low-window forecasts and residuals (all windows of each person) for the cross-fitted start
lowp, resid = {}, {}
for f in files:
    z = np.load(f)
    hf = half[pid_of(f)]
    for v in ("cgm_pt", "rag_text_pt"):
        P = z[v].astype(np.float32)
        for m, tag in enumerate(z[v + "_tags"]):
            for j in (5, 11):
                y, p = z["Y"][:, j], P[m][:, j]
                ok = ~np.isnan(y)
                lowp.setdefault((hf, v, tag, j), []).append(p[ok & (y < 70)])
                resid.setdefault((hf, v, tag, j), []).append(np.stack([p[ok], y[ok] - p[ok]], 1))
other = {"A": "B", "B": "A"}
for (hf, v, tag, j), L in lowp.items():
    TH_POOL["metabonet", v, tag, j, other[hf]] = Ev.crc_threshold(np.concatenate(L))
    rr = np.concatenate(resid[hf, v, tag, j])
    R_POOL["metabonet", v, tag, j, other[hf]] = {b: np.sort(rr[Ev.bins(rr[:, 0]) == b, 1]) for b in range(3)}


def rmse(e):
    e = e[~np.isnan(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


def aci(tt, yt, yh, rp, h, gamma=0.01, alpha=0.10):
    b = Ev.bins(yh)
    a_t, pend, hs, hf_ = alpha, [], [], []
    for i in range(len(tt)):
        while pend and pend[0][0] + h <= tt[i]:
            a_t += gamma * (alpha - pend.pop(0)[1])
        aa = min(max(a_t, 0.001), 0.999)
        lo, hi = Ev.q_level(rp[b[i]], aa / 2), Ev.q_level(rp[b[i]], 1 - aa / 2)
        lo0, hi0 = Ev.q_level(rp[b[i]], alpha / 2), Ev.q_level(rp[b[i]], 1 - alpha / 2)
        if not np.isnan(yt[i]):
            c = (yh[i] + lo <= yt[i] or (yt[i] <= 40 and yh[i] + lo <= 40)) and yt[i] <= yh[i] + hi
            c0 = (yh[i] + lo0 <= yt[i] or (yt[i] <= 40 and yh[i] + lo0 <= 40)) and yt[i] <= yh[i] + hi0
            hf_.append(c); hs.append(c0); pend.append((tt[i], 0.0 if c else 1.0))
    return float(np.mean(hs)), float(np.mean(hf_))


ACC, ALM, COV = [], [], []
for f in files:
    z = np.load(f)
    pid = pid_of(f)
    hf = half[pid]
    te, hi = ~z["hist"], z["hist"]
    o = np.argsort(z["t"][te])
    tt, Yt, Yh = z["t"][te][o], z["Y"][te][o], z["Y"][hi]
    g = interp_short(pats_m[pid][0])
    gpad = np.concatenate([g, np.full(R.H + 20, np.nan)])
    for v in ("cgm_pt", "rag_text_pt", "rag_per_text_pt"):
        P = z[v].astype(np.float32)
        for m, tag in enumerate(z[v + "_tags"]):
            Pt, Ph = P[m][te][o], P[m][hi]
            for j, hmin in ((5, 30), (11, 60)):
                y, p = Yt[:, j], Pt[:, j]
                ok = ~np.isnan(y)
                low = ok & (y < 70)
                pk = PH.parkes_zones_t1(y[ok], p[ok])
                ck = PH.clarke_zones(y[ok], p[ok])
                ACC.append(dict(pid=pid, variant=v, model=tag, h=hmin, rmse=rmse(p - y), rmse_low=rmse((p - y)[low]),
                                mard=float(np.mean(np.abs(p[ok] - y[ok]) / y[ok]) * 100), parkes_a=float(np.mean(pk == 0) * 100),
                                clarke_a=float(np.mean(ck == 0) * 100), clarke_ab=float(np.mean(ck <= 1) * 100)))
                if v == "rag_per_text_pt":
                    continue
                own = ~np.isnan(Yh[:, j]) & (Yh[:, j] < 70)
                n = int(own.sum())
                for start in ("hupa", "metabonet"):
                    key = ("hupa", v, tag, j) if start == "hupa" else ("metabonet", v, tag, j, hf)
                    thp = TH_POOL[key]
                    th0 = thp if n == 0 else (n / (n + 20)) * Ev.crc_threshold(Ph[own, j]) + (20 / (n + 20)) * thp
                    al = p < Ev.online_crc(tt, p, y, j + 1, th0)
                    t0, t1 = int(tt.min()), int(tt.max()) + 1
                    st = Ev.alarm_stats(tt, al, gpad, t0, t1, j + 1)
                    lead = PH.alarm_lead_times(tt, al, gpad, t0, t1, j + 1)
                    ALM.append(dict(pid=pid, variant=v, model=tag, h=hmin, start=start, miss=int((low & ~al).sum()), low=int(low.sum()),
                                    ep=st["n_ep"], det=st["det"], early=st["early"], fa=st["fa"], days=st["days"],
                                    lead_med=float(np.median(lead)) if lead else np.nan, th0=th0))
                if v == "rag_text_pt" and tag.endswith("s0"):
                    for start in ("hupa", "metabonet"):
                        rp = R_POOL[("hupa", v, tag, j) if start == "hupa" else ("metabonet", v, tag, j, hf)]
                        c0, c1 = aci(tt, y, p, rp, j + 1)
                        COV.append(dict(pid=pid, h=hmin, start=start, cov_static=c0, cov_aci=c1))
    print(os.path.basename(f), flush=True)

acc = pd.DataFrame(ACC).groupby(["pid", "variant", "h"]).mean(numeric_only=True).reset_index()
acc = acc.join(M[["source", "therapy", "age_group", "sample", "half"]], on="pid")
acc.to_csv(os.path.join(a.res, "metabonet332_per_patient.csv"), index=False)


def boot_ci(d, B=5000, seed=0):
    r = np.random.default_rng(seed)
    d = np.asarray(d)
    return np.percentile(r.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


rows = []
groups = [("all", acc)] + [(f"{c}: {k}", g) for c in ("sample", "therapy", "age_group", "source") for k, g in acc.groupby(c)]
for new in ("rag_text_pt", "rag_per_text_pt"):
    for h in (30, 60):
        for mt in ("rmse", "rmse_low", "mard", "parkes_a", "clarke_a", "clarke_ab"):
            for name, sub in groups:
                A_ = sub[(sub.variant == "cgm_pt") & (sub.h == h)].set_index("pid")[mt]
                B_ = sub[(sub.variant == new) & (sub.h == h)].set_index("pid")[mt]
                d = (B_ - A_).dropna()
                if len(d) == 0:
                    continue
                lo, hi_ = boot_ci(d.values) if len(d) > 1 else (np.nan, np.nan)
                rows.append(dict(new=new, h=h, metric=mt, group=name, n=len(d), cgm_only=A_[d.index].mean(), new_mean=B_[d.index].mean(),
                                 diff=d.mean(), lo=lo, hi=hi_, p=stats.wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan,
                                 better=int((d < 0).sum() if mt in ("rmse", "rmse_low", "mard") else (d > 0).sum())))
pd.DataFrame(rows).to_csv(os.path.join(a.res, "metabonet332_paired.csv"), index=False)

alm = pd.DataFrame(ALM)
alm.groupby(["pid", "variant", "h", "start"]).mean(numeric_only=True).reset_index().to_csv(
    os.path.join(a.res, "metabonet332_alarm_per_patient.csv"), index=False)
pp = alm.groupby(["pid", "variant", "h", "start"]).mean(numeric_only=True).reset_index()
pp["miss_rate"] = pp.miss / pp.low.replace(0, np.nan)
summ = []
for (v, h, start), g in pp.groupby(["variant", "h", "start"]):
    summ.append(dict(variant=v, h=h, start=start, people=len(g), pooled_miss=g.miss.sum() / g.low.sum(),
                     mean_person_miss=g.miss_rate.mean(), median_person_miss=g.miss_rate.median(),
                     detected=g.det.sum() / g.ep.sum(), early=g.early.sum() / g.ep.sum(), episodes=g.ep.sum(),
                     fa_day=g.fa.sum() / g.days.sum(), lead_median=g.lead_med.median(), th0_mean=g.th0.mean()))
    for lo_, hi_, lab in ((0, 10, "<=10"), (10, 30, "11-30"), (30, 60, "31-60"), (60, 10 ** 6, ">60")):
        q = g[(g.low > lo_) & (g.low <= hi_)]
        summ[-1][f"pooled_miss_lows{lab}"] = q.miss.sum() / max(q.low.sum(), 1)
pd.DataFrame(summ).to_csv(os.path.join(a.res, "metabonet332_alarm_summary.csv"), index=False)
cov = pd.DataFrame(COV).groupby(["pid", "h", "start"]).mean().reset_index()
cov.to_csv(os.path.join(a.res, "metabonet332_intervals.csv"), index=False)
print(pd.DataFrame(summ).round(3).to_string())
print(cov.groupby(["h", "start"])[["cov_static", "cov_aci"]].agg(["min", "mean", "max"]).round(3))
print("done", len(files))

"""False alarms of the 60-minute alarm on MetaboNet, and a confirmation rule that lowers them (README step 21).

HUPA-UCM-trained RAG + sentence models (every fold x seed), the 332 MetaboNet people, the cross-fitted start of
metabonet_analysis2.py (population threshold from the other half of the MetaboNet people, shrunk toward the person's
history, w = n/(n + 20)) and online conformal risk control. Arms, each at its own miss target:
  base      : alarm when the forecast is below the threshold (the paper's alarm); targets 10% and 20%
  confirm2  : alarm only when the forecast is below the threshold at 2 consecutive forecasts (15 min apart)
  confirm3  : the same at 3 consecutive forecasts (30 min)
For the confirmed arms the online update counts a low as missed when the confirmed alarm was off, so the miss target
still applies to the alarm the user would see. Metrics as in the paper: missed low windows, episodes detected and
warned >= 15 min ahead, median lead time, false alarms per day (onsets after >= 30 min without an alarm not followed by
an episode within h + 30 min), and the share of false alarms that came near a low (glucose < 100 mg/dL within h + 30 min).

python alarm_fatigue.py --out ../results/metabonet --res ../results/alarm_fatigue
"""
import argparse
import glob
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
ap.add_argument("--pats", default="../data/metabonet/pats_test28.pkl")
ap.add_argument("--out", default="../results/metabonet")
ap.add_argument("--res", default="../results/alarm_fatigue")
a = ap.parse_args()
os.makedirs(a.res, exist_ok=True)
V = "rag_text_pt"
pats_m, META = pickle.load(open(a.pats, "rb"))
rng = np.random.default_rng(1)  # the halves of metabonet_analysis2.py / metabonet_train.py
half = {}
for src, g in META.groupby("source"):
    for i, p in enumerate(rng.permutation(g.pid.values)):
        half[int(p)] = "A" if i % 2 == 0 else "B"
files = sorted(glob.glob(os.path.join(a.out, "subjects", "*.npz")))
pid_of = lambda f: int(os.path.basename(f)[:-4])

lowp = {}
for f in files:
    z = np.load(f)
    for m, tag in enumerate(z[V + "_tags"]):
        for j in (5, 11):
            y, p = z["Y"][:, j], z[V][m][:, j].astype(np.float32)
            ok = ~np.isnan(y)
            lowp.setdefault((half[pid_of(f)], tag, j), []).append(p[ok & (y < 70)])
other = {"A": "B", "B": "A"}
TH_POOL = {}
for eps in (0.10, 0.20):
    for (hf, tag, j), L in lowp.items():
        TH_POOL[other[hf], tag, j, eps] = Ev.crc_threshold(np.concatenate(L), eps=eps)


def crc_alarm(tt, p, y, h, th0, eps, k):
    """Online CRC (eta as in the paper); alarm = forecast below the threshold at k consecutive forecasts <= 15 min apart."""
    theta, th = th0, np.empty(len(tt))
    raw = np.zeros(len(tt), bool)
    al = np.zeros(len(tt), bool)
    pend, jj = [], 0
    for i, t in enumerate(tt):
        while jj < len(pend) and pend[jj][0] <= t:
            _, q = pend[jj]
            if y[q] < 70:
                theta = float(np.clip(theta + Ev.ETA * (float(not al[q]) - eps), 40, 250))
            jj += 1
        th[i] = theta
        raw[i] = p[i] < theta
        run = raw[i]
        for b in range(1, k):
            run = run and i - b >= 0 and raw[i - b] and tt[i - b + 1] - tt[i - b] <= 3
        al[i] = run
        if not np.isnan(y[i]):
            pend.append((t + h, i))
    return al


ARMS = [("base", 0.10, 1), ("base", 0.20, 1), ("confirm2", 0.10, 2), ("confirm3", 0.10, 3)]
ROWS = []
for f in files:
    z = np.load(f)
    pid = pid_of(f)
    te, hi = ~z["hist"], z["hist"]
    o = np.argsort(z["t"][te])
    tt, Yt, Yh = z["t"][te][o], z["Y"][te][o], z["Y"][hi]
    g = interp_short(pats_m[pid][0])
    gpad = np.concatenate([g, np.full(R.H + 20, np.nan)])
    t0, t1 = int(tt.min()), int(tt.max()) + 1
    eps70 = Ev.episodes(gpad, t0, t1)
    for m, tag in enumerate(z[V + "_tags"]):
        P = z[V][m].astype(np.float32)
        Pt, Ph = P[te][o], P[hi]
        for j, hmin in ((5, 30), (11, 60)):
            y, p = Yt[:, j], Pt[:, j]
            low = ~np.isnan(y) & (y < 70)
            own = ~np.isnan(Yh[:, j]) & (Yh[:, j] < 70)
            n = int(own.sum())
            for arm, eps, k in ARMS:
                thp = TH_POOL[half[pid], tag, j, eps]
                th0 = thp if n == 0 else (n / (n + 20)) * Ev.crc_threshold(Ph[own, j], eps=eps) + (20 / (n + 20)) * thp
                al = crc_alarm(tt, p, y, j + 1, th0, eps, k)
                st = Ev.alarm_stats(tt, al, gpad, t0, t1, j + 1)
                lead = PH.alarm_lead_times(tt, al, gpad, t0, t1, j + 1)
                ats = np.sort(tt[al])
                ons, prev = [], -10 ** 9
                for t_ in ats:
                    if t_ - prev > 6:
                        ons.append(t_)
                    prev = t_
                false = [s for s in ons if not any((on <= s + j + 1 + 6) and (off >= s) for on, off in eps70)]
                near = sum(np.nanmin(gpad[s: s + j + 1 + 7]) < 100 for s in false) if false else 0
                ROWS.append(dict(pid=pid, model=tag, h=hmin, arm=f"{arm} {int(eps * 100)}%", miss=int((low & ~al).sum()),
                                 low=int(low.sum()), ep=st["n_ep"], det=st["det"], early=st["early"], fa=st["fa"],
                                 near=near, days=st["days"], on=float(al.mean()),
                                 lead_med=float(np.median(lead)) if lead else np.nan))
    print(os.path.basename(f), flush=True)

D = pd.DataFrame(ROWS).groupby(["pid", "h", "arm"]).mean(numeric_only=True).reset_index()
D.to_csv(os.path.join(a.res, "alarm_fatigue_per_patient.csv"), index=False)
S = []
for (h, arm), g in D.groupby(["h", "arm"]):
    S.append(dict(h=h, arm=arm, people=len(g), missed=g.miss.sum() / g.low.sum() * 100,
                  median_person_missed=(g.miss / g.low.replace(0, np.nan)).median() * 100,
                  detected=g.det.sum() / g.ep.sum() * 100, early=g.early.sum() / g.ep.sum() * 100,
                  lead_median=g.lead_med.median(), fa_day=g.fa.sum() / g.days.sum(),
                  near_share=g.near.sum() / max(g.fa.sum(), 1e-9) * 100, time_on=g.on.mean() * 100))
S = pd.DataFrame(S)
S.to_csv(os.path.join(a.res, "alarm_fatigue_summary.csv"), index=False)
P_ = []
for h in (30, 60):
    x = D[D.h == h].assign(fad=lambda q: q.fa / q.days).pivot(index="pid", columns="arm", values="fad")
    for arm in x.columns:
        if arm == "base 10%":
            continue
        d = (x[arm] - x["base 10%"]).dropna()
        r = np.random.default_rng(0)
        lo, hi_ = np.percentile(r.choice(d.values, (5000, len(d))).mean(1), [2.5, 97.5])
        P_.append(dict(h=h, arm=arm, metric="false alarms per day", diff=d.mean(), lo=lo, hi=hi_, fewer=int((d < 0).sum()),
                       n=len(d), p=stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0))
pd.DataFrame(P_).to_csv(os.path.join(a.res, "alarm_fatigue_paired.csv"), index=False)
pd.set_option("display.width", 200)
print(S.round(2).to_string())
print(pd.DataFrame(P_).round(3).to_string())

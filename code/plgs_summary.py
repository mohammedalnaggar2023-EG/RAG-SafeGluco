"""Summary of the in-silico low-glucose suspend runs (plgs_sim.py).

Per virtual patient and arm, on the noise-free blood glucose of the test days: time below 70 and 54 mg/dL, time above
180 and 250 mg/dL, mean glucose, hypoglycemia episodes (>= 15 min below 70 mg/dL, merged when < 30 min apart) per
week, hours of suspended basal per day and suspensions started per day. Paired differences between arms, with a
patient-level bootstrap 95% CI and the Wilcoxon signed-rank test.

Run from code/:  python plgs_summary.py ../results/plgs_sim
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

D = sys.argv[1]
files = sorted(glob.glob(os.path.join(D, "plgs_[0-9][0-9].csv")))
A = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
A["group"] = A["name"].str.extract(r"^([a-z]+)#")[0]


def episodes(bg):
    low = bg < 70
    d = np.diff(np.concatenate([[0], low.astype(int), [0]]))
    on, off = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    keep = (off - on + 1) >= 3
    eps = []
    for a, b in zip(on[keep], off[keep]):
        if eps and a - eps[-1][1] < 6:
            eps[-1][1] = b
        else:
            eps.append([a, b])
    return len(eps)


rows = []
for (p, name, grp, arm), x in A.groupby(["patient", "name", "group", "arm"]):
    x = x.sort_values("k")
    bg, days = x.bg.values, len(x) / 288.0
    s = x.susp.values.astype(bool)
    starts = int(np.sum(s[1:] & ~s[:-1]) + s[0])
    rows.append(dict(patient=p, name=name, group=grp, arm=arm, days=days, tbr70=100 * np.mean(bg < 70),
                     tbr54=100 * np.mean(bg < 54), tar180=100 * np.mean(bg > 180), tar250=100 * np.mean(bg > 250),
                     tir=100 * np.mean((bg >= 70) & (bg <= 180)), mean_bg=bg.mean(),
                     episodes_per_week=7 * episodes(bg) / days, susp_h_per_day=24 * s.mean(), susp_per_day=starts / days))
P = pd.DataFrame(rows)
P.to_csv(os.path.join(D, "plgs_per_patient.csv"), index=False)
# runs the simulator stopped (blood glucose below 10 mg/dL) are reported as an outcome; arms are compared only on
# virtual patients whose test days ran to the end in every arm
steps = A.groupby(["patient", "name", "arm"]).k.size().unstack("arm")
n_full = int(steps.max().max())
stopped = (steps < n_full)
stopped.to_csv(os.path.join(D, "plgs_stopped.csv"))
print("runs stopped early (glucose < 10 mg/dL), by arm:", stopped.sum().to_dict())
print(stopped[stopped.any(axis=1)].astype(int).to_string())
ok = steps.index[(steps == n_full).all(axis=1)].get_level_values("patient")
P = P[P.patient.isin(ok)]
print(f"{P.patient.nunique()} virtual patients with complete test days in every arm:", P.groupby("group").patient.nunique().to_dict())
M = ["tbr70", "tbr54", "episodes_per_week", "tar180", "tar250", "mean_bg", "tir", "susp_h_per_day", "susp_per_day"]
S = P.groupby("arm")[M].mean().reindex(["none", "uls_fixed", "linear", "cgm", "memory"])
S.to_csv(os.path.join(D, "plgs_summary.csv"))
print(S.round(2).to_string())

rng = np.random.default_rng(0)
pr = []
for a, b in [("memory", "none"), ("cgm", "none"), ("linear", "none"), ("uls_fixed", "none"),
             ("memory", "uls_fixed"), ("memory", "linear"), ("memory", "cgm")]:
    pa, pb = P[P.arm == a].set_index("patient"), P[P.arm == b].set_index("patient")
    for m in M:
        d = (pa[m] - pb[m]).dropna().values
        bt = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        pr.append(dict(a=a, b=b, metric=m, n=len(d), diff=d.mean(), lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5),
                       lower=int((d < 0).sum()), p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0))
PR = pd.DataFrame(pr)
PR.to_csv(os.path.join(D, "plgs_paired.csv"), index=False)
pd.set_option("display.width", 200)
print(PR.round(3).to_string())

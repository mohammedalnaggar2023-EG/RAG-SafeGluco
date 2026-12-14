"""Low-range gate with its threshold chosen without the people it is tested on (README step 22).

Models trained on MetaboNet's official split (3 seeds). The gate uses the CGM-only forecast whenever it is below T mg/dL
and the memory forecast otherwise. Two ways to set T, neither of which looks at the tested person's test period:
  cross-fitted : T chosen on the other half of the MetaboNet test people (halves of metabonet_train.py), as the value
                 maximizing the smaller of the relative gains over CGM only in overall and < 70 mg/dL RMSE (grid 70-140
                 mg/dL, or either model alone; mean over seeds), then applied to this half
  own history  : T chosen in the same way on the person's own history windows (first 25% of the record)
Per person and seed: RMSE (all, < 70 mg/dL) on the test windows; mean over seeds; paired with CGM only and memory.

python gate_crossfit.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

OFF, RES = "../results/metabonet_official", "../results/weakness"
GRID = [0, 70, 80, 90, 100, 110, 120, 130, 140, 10 ** 6]
z = np.load(os.path.join(OFF, "official_test_rows.npz"))
pid, Y, hist = z["pid"], z["Y"], z["hist"].astype(bool)
PS = {v: [np.load(os.path.join(OFF, f"official_{v}_s{s}.npy")) for s in (0, 1, 2)] for v in ("cgm", "rag")}
halves = pd.read_csv("../results/metabonet_trained/halves.csv").set_index("pid")["half"]


def rm(e):
    e = e[~np.isnan(e)]
    return np.sqrt(np.mean(e ** 2)) if len(e) else np.nan


def objective(mask, j, Tg):
    vals = []
    for s in range(3):
        y, pc, pm = Y[mask, j], PS["cgm"][s][mask, j], PS["rag"][s][mask, j]
        pg = np.where(pc < Tg, pc, pm)
        lo = ~np.isnan(y) & (y < 70)
        if lo.sum() < 3:
            return np.nan
        a_, b_ = rm(pc - y), rm(pg - y)
        al, bl = rm((pc - y)[lo]), rm((pg - y)[lo])
        vals.append(min((a_ - b_) / a_, (al - bl) / al))
    return np.mean(vals)


TX = {}
for hf in ("A", "B"):
    m = np.isin(pid, halves[halves != hf].index.values)  # the other half, all its windows
    for j in (5, 11):
        TX[hf, j] = GRID[int(np.nanargmax([objective(m, j, Tg) for Tg in GRID]))]
print("cross-fitted T:", TX, flush=True)
rows = []
for p in np.unique(pid):
    te, hi = (pid == p) & ~hist, (pid == p) & hist
    for j, h in ((5, 30), (11, 60)):
        ob = [objective(hi, j, Tg) for Tg in GRID]
        Town = GRID[int(np.nanargmax(ob))] if np.isfinite(ob).any() else 0  # no lows in history: memory model alone
        r = dict(pid=int(p), h=h, T_xfit=TX[halves[p], j], T_own=Town)
        for name, Tg in (("cgm", 10 ** 6), ("rag", 0), ("xfit", TX[halves[p], j]), ("own", Town)):
            e_all, e_low = [], []
            for s in range(3):
                y, pc, pm = Y[te, j], PS["cgm"][s][te, j], PS["rag"][s][te, j]
                pg = np.where(pc < Tg, pc, pm)
                lo = ~np.isnan(y) & (y < 70)
                e_all.append(rm(pg - y)); e_low.append(rm((pg - y)[lo]) if lo.any() else np.nan)
            r[name], r[name + "_low"] = np.mean(e_all), np.mean(e_low)
        rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(RES, "gate_crossfit_per_patient.csv"), index=False)
out = []
for h in (30, 60):
    x = D[D.h == h]
    for new in ("xfit", "own"):
        for ref in ("cgm", "rag"):
            for suf in ("", "_low"):
                d = (x[new + suf] - x[ref + suf]).dropna()
                r_ = np.random.default_rng(0)
                lo, hi_ = np.percentile(r_.choice(d.values, (5000, len(d))).mean(1), [2.5, 97.5])
                out.append(dict(h=h, new=new, ref=ref, metric="rmse" + suf, n=len(d), diff=d.mean(), lo=lo, hi=hi_,
                                better=int((d < 0).sum()), p=stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0))
O = pd.DataFrame(out)
O.to_csv(os.path.join(RES, "gate_crossfit_paired.csv"), index=False)
pd.set_option("display.width", 200)
print(O.round(3).to_string())
print(D.groupby("h")[["T_own"]].describe())

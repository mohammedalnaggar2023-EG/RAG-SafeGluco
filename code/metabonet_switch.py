"""Operating point on MetaboNet: switch between the standard and the low-weighted RAG + sentence model (HUPA-UCM-trained).

y = (1 - s) y_std + s y_low, s = sigmoid((theta - y_std) / 5), as on HUPA-UCM. theta is either fixed at 100 mg/dL (inside the
80-120 mg/dL range that beat CGM only on both errors on HUPA-UCM) or chosen, cross-fitted, on the other half of the MetaboNet
people: the theta with the lowest overall RMSE among those whose mean low-range change against CGM only is <= 0,
chosen over all people (swx) or within age group, under 18 or 18 and older (swa).
Models: folds x seeds 0 and 1 (the seeds of the low-weighted model). Needs metabonet_external.py run with
--variants rag_text_pt_hw --out ../results/metabonet_hw.

python metabonet_switch.py --res ../results
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--pats", default="../data/metabonet/pats_test28.pkl")
ap.add_argument("--std", default="../results/metabonet/subjects")
ap.add_argument("--hw", default="../results/metabonet_hw/subjects")
ap.add_argument("--info", default="../results/metabonet/subject_info.csv")
ap.add_argument("--res", default="../results")
a = ap.parse_args()
THETAS = list(range(60, 150, 10))

_, META = pickle.load(open(a.pats, "rb"))
INFO = pd.read_csv(a.info).set_index("sid")
rng = np.random.default_rng(1)  # same halves as metabonet_train.py / metabonet_analysis2.py
half = {}
for src, g in META.groupby("source"):
    for i, p in enumerate(rng.permutation(g.pid.values)):
        half[int(p)] = "A" if i % 2 == 0 else "B"
age = {int(r.pid): INFO.loc[r.sid, "age"] for r in META.itertuples()}


def rmse(e):
    e = e[~np.isnan(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


rows = []
for pid in META.pid:
    zs, zh = np.load(os.path.join(a.std, f"{pid}.npz")), np.load(os.path.join(a.hw, f"{pid}.npz"))
    te = ~zs["hist"]
    Y = zs["Y"][te]
    ts, th = list(zs["rag_text_pt_tags"]), list(zh["rag_text_pt_hw_tags"])
    tc = list(zs["cgm_pt_tags"])
    for j, h in ((5, 30), (11, 60)):
        y = Y[:, j]
        low = ~np.isnan(y) & (y < 70)
        acc = {}
        for tag in th:
            pc = zs["cgm_pt"][tc.index(tag)][te][:, j].astype(np.float32)
            ps = zs["rag_text_pt"][ts.index(tag)][te][:, j].astype(np.float32)
            pl = zh["rag_text_pt_hw"][th.index(tag)][te][:, j].astype(np.float32)
            preds = {"cgm": pc, "std": ps, "low": pl}
            for t in THETAS:
                s = 1 / (1 + np.exp(-(t - ps) / 5))
                preds[f"sw{t}"] = (1 - s) * ps + s * pl
            for k, p in preds.items():
                acc.setdefault(k, []).append((rmse(p - y), rmse((p - y)[low])))
        r = dict(pid=int(pid), h=h, half=half[int(pid)], age=age[int(pid)], source=META.set_index("pid").loc[pid, "source"])
        for k, v in acc.items():
            v = np.array(v, float)
            r[k], r[k + "_low"] = float(np.mean(v[:, 0])), float(np.nanmean(v[:, 1])) if np.isfinite(v[:, 1]).any() else np.nan
        rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(a.res, "metabonet_switch_per_patient.csv"), index=False)

# cross-fitted choice of theta on the other half
choice = {}
for h in (30, 60):
    for hf in ("A", "B"):
        o = D[(D.h == h) & (D.half != hf)]
        ok = [t for t in THETAS if (o[f"sw{t}_low"] - o["cgm_low"]).mean() <= 0]
        choice[h, hf] = min(ok, key=lambda t: o[f"sw{t}"].mean()) if ok else min(THETAS, key=lambda t: (o[f"sw{t}_low"] - o["cgm_low"]).mean())
D["swx"] = [getattr(r, f"sw{choice[r.h, r.half]}") for r in D.itertuples()]
D["swx_low"] = [getattr(r, f"sw{choice[r.h, r.half]}_low") for r in D.itertuples()]
print("theta chosen (h, half):", choice)
# the same, chosen within age group (under 18 / 18 or older) on the other half of the people
D["kid"] = D.age < 18
choice_age = {}
for h in (30, 60):
    for hf in ("A", "B"):
        for kid in (True, False):
            o = D[(D.h == h) & (D.half != hf) & (D.kid == kid)]
            ok = [t for t in THETAS if (o[f"sw{t}_low"] - o["cgm_low"]).mean() <= 0]
            choice_age[h, hf, kid] = min(ok, key=lambda t: o[f"sw{t}"].mean()) if ok else max(THETAS)
D["swa"] = [getattr(r, f"sw{choice_age[r.h, r.half, r.kid]}") for r in D.itertuples()]
D["swa_low"] = [getattr(r, f"sw{choice_age[r.h, r.half, r.kid]}_low") for r in D.itertuples()]
print("theta chosen by age group (h, half, under 18):", choice_age)


def boot(d, B=5000):
    r = np.random.default_rng(0)
    return np.percentile(r.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


out = []
for h in (30, 60):
    for grp, sub in (("all", D), ("under 18", D[D.age < 18]), ("18 or older", D[D.age >= 18])):
        x = sub[sub.h == h]
        for k in ("std", "low", "sw100", "swx", "swa"):
            for suf in ("", "_low"):
                d = (x[k + suf] - x["cgm" + suf]).dropna().values
                lo, hi = boot(d)
                out.append(dict(h=h, group=grp, model=k, metric="rmse" + suf, n=len(d), cgm=x["cgm" + suf].mean(), diff=d.mean(),
                                lo=lo, hi=hi, better=int((d < 0).sum()), p=stats.wilcoxon(d).pvalue))
O = pd.DataFrame(out)
O.to_csv(os.path.join(a.res, "metabonet_switch_paired.csv"), index=False)
print(O.round(3).to_string())

"""Per-person comparison for the models trained on MetaboNet (metabonet_train.py, both halves).

For every test person: RMSE (all windows and windows < 70 mg/dL) at 30 and 60 min of the MetaboNet-trained CGM-only,
memory (rag: 8 personal + 8 population episodes) and personal-memory (per: 16 personal) models, and of the
HUPA-UCM-trained CGM-only and RAG + sentence models on the same windows (mean over their folds and seeds).

python metabonet_train_eval.py --trained ../results/metabonet_trained --ext ../results/metabonet --res ../results
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--trained", default="../results/metabonet_trained")
ap.add_argument("--ext", default="../results/metabonet")
ap.add_argument("--res", default="../results")
ap.add_argument("--seeds", default="0")
a = ap.parse_args()


def boot_ci(d, B=5000, seed=0):
    r = np.random.default_rng(seed)
    return np.percentile(r.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


rows = []
for half in ("A", "B"):
    f = os.path.join(a.trained, f"train{half}_test_rows.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f)
    pid, t, Y = z["pid"], z["t"], z["Y"]
    P = {v: np.mean([np.load(os.path.join(a.trained, f"train{half}_{v}_s{s}.npy")) for s in a.seeds.split(",")], 0)
         for v in ("cgm", "rag", "per")}
    for k in ("hupa_cgm", "hupa_rag"):
        P[k] = np.full(Y.shape, np.nan, np.float32)
    for p in np.unique(pid):
        s = np.load(os.path.join(a.ext, "subjects", f"{p}.npz"))
        mp = {tt: i for i, tt in enumerate(s["t"])}
        r = np.where(pid == p)[0]
        idx = np.array([mp.get(tt, -1) for tt in t[r]])
        ok = idx >= 0
        P["hupa_cgm"][r[ok]] = s["cgm_pt"].astype(np.float32).mean(0)[idx[ok]]
        P["hupa_rag"][r[ok]] = s["rag_text_pt"].astype(np.float32).mean(0)[idx[ok]]
    for p in np.unique(pid):
        m = pid == p
        for j, h in ((5, 30), (11, 60)):
            y = Y[m, j]
            ok = ~np.isnan(y)
            lo = ok & (y < 70)
            r = dict(pid=int(p), trained_on=half, h=h, n=int(ok.sum()), n_low=int(lo.sum()))
            for k, v in P.items():
                e = v[m, j] - y
                r[k] = float(np.sqrt(np.nanmean(e[ok] ** 2)))
                r[k + "_low"] = float(np.sqrt(np.nanmean(e[lo] ** 2))) if lo.sum() else np.nan
            rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(a.res, "metabonet_trained_per_patient.csv"), index=False)
out = []
for h in (30, 60):
    x = D[D.h == h]
    for ref, new in (("cgm", "rag"), ("cgm", "per"), ("hupa_cgm", "cgm"), ("hupa_rag", "rag")):
        for suf in ("", "_low"):
            d = (x[new + suf] - x[ref + suf]).dropna()
            lo_, hi_ = boot_ci(d.values)
            out.append(dict(h=h, ref=ref + suf, new=new + suf, n=len(d), ref_mean=x.loc[d.index, ref + suf].mean(),
                            new_mean=x.loc[d.index, new + suf].mean(), diff=d.mean(), lo=lo_, hi=hi_, better=int((d < 0).sum()),
                            p=stats.wilcoxon(d).pvalue))
O = pd.DataFrame(out)
O.to_csv(os.path.join(a.res, "metabonet_trained_paired.csv"), index=False)
print(O.round(3).to_string())

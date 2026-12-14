"""Reviewer-facing analyses on the saved per-window forecasts (no retraining).

1. Clinical meaning of the accuracy gain: per person, share of forecasts with a large error (|error| > max(15 mg/dL,
   15% of the reading)), share of readings < 70 mg/dL forecast < 70 (sensitivity), and share of forecasts < 70 that
   were < 70 (precision); memory + context model (RAG) against CGM only, HUPA-UCM (5-fold, 3 seeds; metrics per seed,
   then averaged) and MetaboNet (HUPA-trained models without retraining; models trained on MetaboNet's official
   split, 3 seeds).
2. Low-range safety gate: use the CGM-only forecast whenever it is below T mg/dL, otherwise the memory forecast.
   T is chosen per HUPA-UCM fold and horizon on calibration windows (grid 70-140 mg/dL, or either model alone) as the
   value that maximizes the smaller of the two relative gains over CGM only (overall and < 70 mg/dL RMSE), the rule
   used for the paper's switch. The median of the five fold choices per horizon is then applied unchanged to MetaboNet.
3. Sensor and cohort: memory minus CGM-only RMSE per MetaboNet cohort and per CGM device, with patient bootstrap CIs.

PYTHONPATH=. python weakness_analyses.py <hupa Raw_Data>
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import stats

import context_v2 as C

RAW = sys.argv[1]
OUT, OFF, EXT, RES = "../results/context_causal", "../results/metabonet_official", "../results/metabonet", "../results/weakness"
os.makedirs(RES, exist_ok=True)
GRID = [0, 70, 80, 90, 100, 110, 120, 130, 140, 10 ** 6]  # 0: memory model alone; 1e6: CGM-only alone
HJ = ((5, 30), (11, 60))


def boot_ci(d, B=5000, seed=0):
    r = np.random.default_rng(seed)
    d = np.asarray(d, float)
    return np.percentile(r.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


def metrics(y, p):
    ok = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[ok], p[ok]
    e = p - y
    lo = y < 70
    plo = p < 70
    return dict(n=len(y), n_low=int(lo.sum()), rmse=np.sqrt(np.mean(e ** 2)),
                rmse_low=np.sqrt(np.mean(e[lo] ** 2)) if lo.any() else np.nan,
                big=np.mean(np.abs(e) > np.maximum(15.0, 0.15 * y)) * 100,
                big_low=np.mean(np.abs(e[lo]) > 15.0) * 100 if lo.any() else np.nan,
                sens70=np.mean(plo[lo]) * 100 if lo.any() else np.nan,
                ppv70=np.mean(lo[plo]) * 100 if plo.any() else np.nan)


def gate(pc, pm, T):
    return np.where(pc < T, pc, pm)


def paired(D, ref, new, keys, label):
    out = []
    for h in (30, 60):
        x = D[D.h == h]
        for k in keys:
            a_, b_ = x[f"{ref}_{k}"], x[f"{new}_{k}"]
            d = (b_ - a_).dropna()
            if len(d) < 5:
                continue
            lo_, hi_ = boot_ci(d.values)
            out.append(dict(data=label, h=h, metric=k, ref=ref, new=new, n=len(d), ref_mean=a_[d.index].mean(),
                            new_mean=b_[d.index].mean(), diff=d.mean(), lo=lo_, hi=hi_, new_lower=int((d < 0).sum()),
                            p=stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0))
    return out


KEYS = ["rmse", "rmse_low", "big", "big_low", "sens70", "ppv70"]

# ------------------------------------------------------------------ HUPA-UCM
pats = C.load_hupa("../data/hupa", 28, RAW)
T = C.make_table(pats)
rows, choice = [], []
for fi in range(5):
    z = np.load(f"{OUT}/hupa_f{fi}_idx.npz")
    te, cal = z["te"], z["cal"]
    PR = {v: [(np.load(f"{OUT}/hupa_f{fi}_{v}_s{s}.npy"), np.load(f"{OUT}/hupa_f{fi}_{v}_s{s}_cal.npy")) for s in (0, 1, 2)]
          for v in ("cgm_pt", "rag_text_pt")}
    for j, h in HJ:
        yc = T["Y"][cal, j]
        # choose T on calibration windows (mean objective over seeds)
        obj = []
        for Tg in GRID:
            vals = []
            for s in range(3):
                pc, pm = PR["cgm_pt"][s][1][:, j], PR["rag_text_pt"][s][1][:, j]
                mc, mg = metrics(yc, pc), metrics(yc, gate(pc, pm, Tg))
                vals.append(min((mc["rmse"] - mg["rmse"]) / mc["rmse"], (mc["rmse_low"] - mg["rmse_low"]) / mc["rmse_low"]))
            obj.append(np.mean(vals))
        Tsel = GRID[int(np.argmax(obj))]
        choice.append(dict(fold=fi, h=h, T=Tsel, objective=max(obj)))
        yt = T["Y"][te, j]
        for p in np.unique(T["pid"][te]):
            m = T["pid"][te] == p
            r = dict(pid=str(p), fold=fi, h=h)
            for s in range(3):
                pc, pm = PR["cgm_pt"][s][0][m, j], PR["rag_text_pt"][s][0][m, j]
                for name, pp in (("cgm", pc), ("rag", pm), ("gate", gate(pc, pm, Tsel)),
                                 *[(f"gate{Tg}", gate(pc, pm, Tg)) for Tg in GRID[1:-1]]):
                    for k, v in metrics(yt[m], pp).items():
                        if k in ("n", "n_low"):
                            r[k] = v
                        else:
                            r.setdefault(f"{name}_{k}", []).append(v)
            rows.append({k: (np.nanmean(v) if isinstance(v, list) else v) for k, v in r.items()})
H = pd.DataFrame(rows)
H.to_csv(f"{RES}/hupa_per_patient.csv", index=False)
CH = pd.DataFrame(choice)
CH.to_csv(f"{RES}/gate_threshold_choice.csv", index=False)
T_FIX = {h: int(np.median(CH[CH.h == h]["T"])) for h in (30, 60)}  # median of the five fold choices
print("gate thresholds chosen per fold:\n", CH, "\nfixed for MetaboNet:", T_FIX, flush=True)

PAIR = []
PAIR += paired(H, "cgm", "rag", KEYS, "HUPA-UCM")
PAIR += paired(H, "cgm", "gate", ["rmse", "rmse_low", "big", "sens70", "ppv70"], "HUPA-UCM")
PAIR += paired(H, "rag", "gate", ["rmse", "rmse_low"], "HUPA-UCM")

# ------------------------------------------------------------------ MetaboNet
z = np.load(os.path.join(OFF, "official_test_rows.npz"))
pid, t, Y, hist = z["pid"], z["t"], z["Y"], z["hist"].astype(bool)
PS = {v: [np.load(os.path.join(OFF, f"official_{v}_s{s}.npy")) for s in (0, 1, 2)] for v in ("cgm", "rag")}


def align(src_pid, src_t, src_P, pid_, t_):
    out = np.full((len(pid_),) + src_P.shape[1:], np.nan, np.float32)
    key = pd.Series(np.arange(len(src_pid)), index=pd.MultiIndex.from_arrays([src_pid, src_t]))
    idx = key.reindex(pd.MultiIndex.from_arrays([pid_, t_])).values
    ok = ~np.isnan(idx)
    out[ok] = src_P[idx[ok].astype(int)]
    return out


HP = {k: np.full(Y.shape, np.nan, np.float32) for k in ("hupa_cgm", "hupa_rag")}
for p in np.unique(pid):
    s = np.load(os.path.join(EXT, "subjects", f"{p}.npz"))
    r_ = np.where(pid == p)[0]
    for k, v in (("hupa_cgm", "cgm_pt"), ("hupa_rag", "rag_text_pt")):
        HP[k][r_] = align(np.full(len(s["t"]), p), s["t"], s[v].astype(np.float32).mean(0), pid[r_], t[r_])
_, META = pickle.load(open("../data/metabonet/pats_test28.pkl", "rb"))
M = META.set_index("pid")
rows = []
for p in np.unique(pid):
    m = (pid == p) & ~hist
    for j, h in HJ:
        y = Y[m, j]
        r = dict(pid=int(p), source=M.loc[p, "source"], device=M.loc[p, "device"], h=h)
        # official split: per seed, then mean
        for s in range(3):
            pc, pm = PS["cgm"][s][m, j], PS["rag"][s][m, j]
            for name, pp in (("off_cgm", pc), ("off_rag", pm), ("off_gate", gate(pc, pm, T_FIX[h])),
                             *[(f"off_gate{Tg}", gate(pc, pm, Tg)) for Tg in GRID[1:-1]]):
                for k, v in metrics(y, pp).items():
                    if k in ("n", "n_low"):
                        r[k] = v
                    else:
                        r.setdefault(f"{name}_{k}", []).append(v)
        pc, pm = HP["hupa_cgm"][m, j], HP["hupa_rag"][m, j]
        for name, pp in (("ext_cgm", pc), ("ext_rag", pm), ("ext_gate", gate(pc, pm, T_FIX[h]))):
            for k, v in metrics(y, pp).items():
                if k not in ("n", "n_low"):
                    r[f"{name}_{k}"] = [v]
        rows.append({k: (np.nanmean(v) if isinstance(v, list) else v) for k, v in r.items()})
Mt = pd.DataFrame(rows)
Mt.to_csv(f"{RES}/metabonet_per_patient.csv", index=False)
PAIR += paired(Mt, "ext_cgm", "ext_rag", KEYS, "MetaboNet, HUPA-trained")
PAIR += paired(Mt, "ext_cgm", "ext_gate", ["rmse", "rmse_low"], "MetaboNet, HUPA-trained")
PAIR += paired(Mt, "off_cgm", "off_rag", KEYS, "MetaboNet, official split")
PAIR += paired(Mt, "off_cgm", "off_gate", ["rmse", "rmse_low", "big", "sens70", "ppv70"], "MetaboNet, official split")
PAIR += paired(Mt, "off_rag", "off_gate", ["rmse", "rmse_low"], "MetaboNet, official split")
PP = pd.DataFrame(PAIR)
PP.to_csv(f"{RES}/paired.csv", index=False)

# gate grid (sensitivity): mean over people, both data sets
grid = []
for label, D, ref, pre in (("HUPA-UCM", H, "cgm", "gate"), ("MetaboNet, official split", Mt, "off_cgm", "off_gate")):
    for h in (30, 60):
        x = D[D.h == h]
        for Tg in GRID[1:-1]:
            for k in ("rmse", "rmse_low"):
                d = (x[f"{pre}{Tg}_{k}"] - x[f"{ref}_{k}"]).dropna()
                lo_, hi_ = boot_ci(d.values)
                grid.append(dict(data=label, h=h, T=Tg, metric=k, diff=d.mean(), lo=lo_, hi=hi_, n=len(d)))
pd.DataFrame(grid).to_csv(f"{RES}/gate_grid.csv", index=False)

# cohorts and devices: memory minus CGM-only RMSE, both model sets
grp = []
for col in ("source", "device"):
    for label, ref, new in (("HUPA-trained", "ext_cgm", "ext_rag"), ("official split", "off_cgm", "off_rag")):
        for h in (30, 60):
            x = Mt[Mt.h == h]
            for g, xx in x.groupby(col):
                d = (xx[f"{new}_rmse"] - xx[f"{ref}_rmse"]).dropna()
                lo_, hi_ = boot_ci(d.values) if len(d) >= 2 else (np.nan, np.nan)
                grp.append(dict(by=col, group=g, models=label, h=h, n=len(d), diff=d.mean(), lo=lo_, hi=hi_,
                                better=int((d < 0).sum())))
pd.DataFrame(grp).to_csv(f"{RES}/by_cohort_device.csv", index=False)

pd.set_option("display.width", 200)
print(PP[["data", "h", "metric", "ref", "new", "n", "ref_mean", "new_mean", "diff", "lo", "hi", "new_lower", "p"]].round(3).to_string())
print(M.device.value_counts())

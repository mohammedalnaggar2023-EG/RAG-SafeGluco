"""Round-3 analyses for RAG-SafeGluco (HUPA-UCM, causal glucose).

1. Operating point: switch between the standard (alpha 4) and low-weighted (alpha 8) RAG + sentence models,
   s = sigmoid((theta - yhat_std) / 5), yhat = (1 - s) * yhat_std + s * yhat_low.
   - trade-off curve over theta (history and test windows)
   - one operating point per fold and horizon chosen on the held-out patients' history windows only,
     maximising min(relative gain over CGM only in overall RMSE, in RMSE below 70 mg/dL)
2. Subgroups: RAG + sentence vs CGM only after a meal/bolus (2 h) or not, fast (>1 mg/dL/min) or stable glucose,
   night (00-06) or day; patients with >= 20 windows in the subgroup.
3. Pooled HUPA-UCM + D1NAMO per-patient relative change; non-inferiority below 70 at 5-15% margins.
4. Alarm per patient at the same miss target; 5. per-patient adaptive conformal intervals;
6. gain by day of use; 7. patient characteristics vs gain.

Run from this folder after the main runs (context_v2.py --raw_glucose ... --save_models) have written their
predictions:  python extra_analyses.py <raw_dir> <results_dir>
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import context_v2 as C
import posthoc as PH

RAWDIR, RES = sys.argv[1], sys.argv[2]
OUT = os.path.join(RES, "context_causal")
pats = C.load_hupa("../data/hupa", 28, RAWDIR)
T = C.make_table(pats)
PP = pd.read_csv(os.path.join(RES, "hupa_causal_per_patient_metrics.csv"))


def fold_idx(fi):
    z = np.load(f"{OUT}/hupa_f{fi}_idx.npz")
    return z["te"], z["cal"]


def load_pred(fi, v, s, cal=False):
    return np.load(f'{OUT}/hupa_f{fi}_{v}_s{s}{"_cal" if cal else ""}.npy')


def boot_ci(d, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    return np.percentile(rng.choice(d, (B, len(d))).mean(1), [2.5, 97.5])


def mix(ps, pl, th, tau=5.0):
    if th == -1:   # standard model only
        return ps
    if th == 999:  # low-weighted model only
        return pl
    s = 1 / (1 + np.exp(-(th - ps) / tau))
    return (1 - s) * ps + s * pl


def rm(p, y, low=False):
    m = ~np.isnan(y) & ((y < 70) if low else True)
    return np.sqrt(np.mean((p[m] - y[m]) ** 2))


def paired(A, B, mt, h):
    a = A[A.h == h].set_index("pid")[mt]
    b = B[B.h == h].set_index("pid")[mt]
    d = (b - a).dropna()
    lo, hi = boot_ci(d.values)
    return dict(h=h, metric=mt, diff=d.mean(), lo=lo, hi=hi, n_lower=int((d < 0).sum()), n=len(d), p=stats.wilcoxon(d).pvalue)


GRID = [-1, 60, 70, 80, 90, 100, 110, 120, 140, 999]
SEEDS = (0, 1)

# 1a. trade-off curve
cur = []
for split in ("cal", "test"):
    for th in GRID:
        rr = []
        for s in SEEDS:
            for fi in range(5):
                te, cal = fold_idx(fi)
                idx, c = (cal, True) if split == "cal" else (te, False)
                for j, h in ((5, 30), (11, 60)):
                    P = mix(load_pred(fi, "rag_text_pt", s, c)[:, j], load_pred(fi, "rag_text_pt_hw", s, c)[:, j], th)
                    yt, pid = T["Y"][idx, j], T["pid"][idx]
                    for p in np.unique(pid):
                        mm = (pid == p) & ~np.isnan(yt)
                        lo = mm & (yt < 70)
                        rr.append(dict(s=s, pid=p, h=h, rmse=np.sqrt(np.mean((P[mm] - yt[mm]) ** 2)),
                                       rmse_low=np.sqrt(np.mean((P[lo] - yt[lo]) ** 2)) if lo.sum() >= 3 else np.nan))
        d = pd.DataFrame(rr).groupby(["pid", "h"]).mean().reset_index().groupby("h")[["rmse", "rmse_low"]].mean()
        for h in (30, 60):
            cur.append(dict(split=split, theta=th, h=h, rmse=d.loc[h, "rmse"], rmse_low=d.loc[h, "rmse_low"]))
pd.DataFrame(cur).to_csv(os.path.join(RES, "hupa_causal_switch_curve.csv"), index=False)

# 1b. history-tuned operating point
choice, rows = [], []
for s in SEEDS:
    for fi in range(5):
        te, cal = fold_idx(fi)
        for j, h in ((5, 30), (11, 60)):
            yc = T["Y"][cal, j]
            rc = load_pred(fi, "cgm_pt", s, True)[:, j]
            ro, rl = rm(rc, yc), rm(rc, yc, True)
            ps_c, pl_c = load_pred(fi, "rag_text_pt", s, True)[:, j], load_pred(fi, "rag_text_pt_hw", s, True)[:, j]
            score = {th: min((ro - rm(mix(ps_c, pl_c, th), yc)) / ro, (rl - rm(mix(ps_c, pl_c, th), yc, True)) / rl) for th in GRID}
            th = max(score, key=score.get)
            choice.append(dict(seed=s, fold=fi, h=h, theta=th))
            P = mix(load_pred(fi, "rag_text_pt", s)[:, j], load_pred(fi, "rag_text_pt_hw", s)[:, j], th)
            yt, pid = T["Y"][te, j], T["pid"][te]
            for p in np.unique(pid):
                mm = (pid == p) & ~np.isnan(yt)
                lo = mm & (yt < 70)
                rows.append(dict(seed=s, pid=p, h=h, rmse=np.sqrt(np.mean((P[mm] - yt[mm]) ** 2)),
                                 mard=100 * np.mean(np.abs(P[mm] - yt[mm]) / yt[mm]),
                                 rmse_low=np.sqrt(np.mean((P[lo] - yt[lo]) ** 2)) if lo.any() else np.nan,
                                 parkes_A=100 * np.mean(PH.parkes_zones_t1(yt[mm], P[mm]) == 0)))
pd.DataFrame(choice).to_csv(os.path.join(RES, "hupa_causal_switch_choice.csv"), index=False)
SW = pd.DataFrame(rows).groupby(["pid", "h"]).mean(numeric_only=True).reset_index().drop(columns="seed")
SW["variant"] = "rag_text_pt_switch"
res = []
for ref in ("cgm_pt", "rag_text_pt", "cgm_pt_hw"):
    for h in (30, 60):
        for mt in ("rmse", "rmse_low", "mard", "parkes_A"):
            r = paired(PP[PP.variant == ref], SW, mt, h)
            r["ref"] = ref
            res.append(r)
pd.DataFrame(res).to_csv(os.path.join(RES, "hupa_causal_switch_paired.csv"), index=False)

# 2. subgroups
e, X = T["e"], T["X"]
roc = (X[:, -1] - X[:, -4]) / 15.0
groups = {"meal or bolus in last 2 h": (e[:, 2] < 120) | (e[:, 3] < 120),
          "no meal or bolus in last 2 h": ~((e[:, 2] < 120) | (e[:, 3] < 120)),
          "glucose changing fast (>1 mg/dL/min)": np.abs(roc) > 1,
          "glucose stable (<=1 mg/dL/min)": np.abs(roc) <= 1,
          "night (00-06)": T["tod"] < 360, "day (06-24)": T["tod"] >= 360}


def sub_pp(v, seeds, mask, j):
    out = []
    for s in seeds:
        for fi in range(5):
            te, _ = fold_idx(fi)
            P, yt, pid, mk = load_pred(fi, v, s)[:, j], T["Y"][te, j], T["pid"][te], mask[te]
            for p in np.unique(pid):
                mm = (pid == p) & ~np.isnan(yt) & mk
                if mm.sum() >= 20:
                    out.append(dict(s=s, pid=p, rmse=np.sqrt(np.mean((P[mm] - yt[mm]) ** 2))))
    return pd.DataFrame(out).groupby("pid").mean()


rows = []
for g, mk in groups.items():
    for j, h in ((5, 30), (11, 60)):
        a, b = sub_pp("cgm_pt", [0, 1, 2], mk, j), sub_pp("rag_text_pt", [0, 1, 2], mk, j)
        d = (b.rmse - a.rmse).dropna()
        lo, hi = boot_ci(d.values)
        rows.append(dict(subgroup=g, h=h, share_test=100 * mk[~T["hist"]].mean(), n_pat=len(d), rmse_ref=a.rmse.mean(), diff=d.mean(),
                         lo=lo, hi=hi, rel_pct=100 * d.mean() / a.rmse.mean(), n_lower=int((d < 0).sum()), p=stats.wilcoxon(d).pvalue))
pd.DataFrame(rows).to_csv(os.path.join(RES, "hupa_causal_subgroups.csv"), index=False)

# 3. pooled HUPA-UCM + D1NAMO, and non-inferiority margins
DA = pd.read_csv(os.path.join(RES, "final_d1namo_accuracy.csv"))
dpp = DA.groupby(["variant", "pid", "h"])[["rmse", "rmse_low"]].mean().reset_index()
rows = []
for v in ("rag_text_pt", "rag_per_text_pt"):
    for h in (30, 60):
        for mt in ("rmse", "rmse_low"):
            parts = []
            for coh, D in (("HUPA", PP), ("D1NAMO", dpp)):
                a = D[(D.variant == "cgm_pt") & (D.h == h)].set_index("pid")[mt]
                b = D[(D.variant == v) & (D.h == h)].set_index("pid")[mt]
                parts.append((100 * (b - a) / a).dropna().rename(lambda i, c=coh: f"{c}{i}"))
            d = pd.concat(parts)
            lo, hi = boot_ci(d.values)
            rows.append(dict(model=v, h=h, metric=mt, n=len(d), rel_change_pct=d.mean(), lo=lo, hi=hi,
                             n_lower=int((d < 0).sum()), p=stats.wilcoxon(d).pvalue))
pd.DataFrame(rows).to_csv(os.path.join(RES, "pooled_hupa_d1namo.csv"), index=False)
ni = []
for v in ("rag_text_pt", "rag_per_text_pt"):
    for h in (30, 60):
        a = PP[(PP.variant == "cgm_pt") & (PP.h == h)].set_index("pid").rmse_low
        b = PP[(PP.variant == v) & (PP.h == h)].set_index("pid").rmse_low
        d = (b - a).dropna()
        lo, hi = boot_ci(d.values)
        ni.append(dict(model=v, h=h, diff=d.mean(), upper95=hi, ref=a.mean(), upper_pct_of_ref=100 * hi / a.mean(),
                       **{f"NI_{m}%": bool(hi < m / 100 * a.mean()) for m in (5, 7.5, 10, 15)}))
pd.DataFrame(ni).to_csv(os.path.join(RES, "hupa_causal_noninferiority_margins.csv"), index=False)

# 4. alarm: paired per-patient comparison at the same miss target (per-patient start), from the safety table
import evaluate as Ev
SP = pd.read_csv(os.path.join(RES, "hupa_causal_safety_per_patient.csv"))
sp = SP[SP["mode"] == "per-patient"]
agg = sp.groupby(["variant", "pid", "h"]).agg(miss=("miss_n", "sum"), low=("low_n", "sum"), ep=("ep", "sum"), early=("early", "sum"),
                                               det=("det", "sum"), fa=("fa", "sum"), days=("days", "sum"), lead=("lead_med", "mean")).reset_index()
agg["miss_pct"] = 100 * agg.miss / agg.low.where(agg.low > 0)
agg["fa_day"] = agg.fa / agg.days
agg["early_pct"] = 100 * agg.early / agg.ep.where(agg.ep > 0)
agg["det_pct"] = 100 * agg.det / agg.ep.where(agg.ep > 0)
rows = []
for ref, new in (("cgm_pt", "rag_text_pt"), ("cgm_pt", "rag_pt"), ("cgm_pt_hw", "rag_text_pt_hw"), ("cgm_pt", "rag_text_pt_hw")):
    for h in (30, 60):
        for mt in ("miss_pct", "fa_day", "early_pct", "det_pct", "lead"):
            A = agg[(agg.variant == ref) & (agg.h == h)].set_index("pid")[mt]
            B = agg[(agg.variant == new) & (agg.h == h)].set_index("pid")[mt]
            d = (B - A).dropna()
            lo, hi = boot_ci(d.values)
            rows.append(dict(ref=ref, new=new, h=h, metric=mt, ref_mean=A.mean(), new_mean=B.mean(), diff=d.mean(), lo=lo, hi=hi, n=len(d),
                             p=stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0))
pd.DataFrame(rows).to_csv(os.path.join(RES, "hupa_causal_alarm_paired.csv"), index=False)


# 5. per-patient adaptive conformal intervals (gamma 0.01, delayed feedback) vs static pooled-Mondrian intervals
def aci(v, s, fi, h, gamma=0.01, alpha=0.10):
    te, cal = fold_idx(fi)
    k = h - 1
    Pt, Pc = load_pred(fi, v, s), load_pred(fi, v, s, True)
    yc, pc = T["Y"][cal, k], Pc[:, k]
    r_pool = {b: np.sort((yc - pc)[~np.isnan(yc) & (Ev.bins(pc) == b)]) for b in range(3)}
    out = []
    for p in np.unique(T["pid"][te]):
        sel = np.where(T["pid"][te] == p)[0]
        o = sel[np.argsort(T["t"][te][sel])]
        tt, yt, yh = T["t"][te][o], T["Y"][te][o, k], Pt[o, k]
        b = Ev.bins(yh)
        a_t, pend, hs, hf, ws, w0 = alpha, [], [], [], [], []
        for i in range(len(o)):
            while pend and pend[0][0] + h <= tt[i]:
                a_t += gamma * (alpha - pend.pop(0)[1])
            aa = min(max(a_t, 0.001), 0.999)
            lo, hi = Ev.q_level(r_pool[b[i]], aa / 2), Ev.q_level(r_pool[b[i]], 1 - aa / 2)
            lo0, hi0 = Ev.q_level(r_pool[b[i]], alpha / 2), Ev.q_level(r_pool[b[i]], 1 - alpha / 2)
            ws.append(hi - lo); w0.append(hi0 - lo0)
            if not np.isnan(yt[i]):
                c = (yh[i] + lo <= yt[i] or (yt[i] <= 40 and yh[i] + lo <= 40)) and yt[i] <= yh[i] + hi
                c0 = (yh[i] + lo0 <= yt[i] or (yt[i] <= 40 and yh[i] + lo0 <= 40)) and yt[i] <= yh[i] + hi0
                hf.append(c); hs.append(c0); pend.append((tt[i], 0.0 if c else 1.0))
        out.append(dict(pid=p, h=5 * h, cov_static=np.mean(hs), cov_aci=np.mean(hf), w_static=np.mean(w0), w_aci=np.mean(ws)))
    return out


ACI = pd.DataFrame([r for s in (0, 1, 2) for fi in range(5) for h in (6, 12) for r in aci("rag_text_pt", s, fi, h)])
ACI.groupby(["pid", "h"]).mean().reset_index().to_csv(os.path.join(RES, "hupa_causal_interval_coverage_aci.csv"), index=False)

# 6. gain by day of the test period
rows = []
for s in (0, 1, 2):
    for fi in range(5):
        te, _ = fold_idx(fi)
        for v in ("cgm_pt", "rag_text_pt", "rag_per_text_pt"):
            if s == 2 and v == "rag_per_text_pt":
                continue
            P = load_pred(fi, v, s)
            for j, h in ((5, 30), (11, 60)):
                yt, pid, t = T["Y"][te, j], T["pid"][te], T["t"][te]
                for p in np.unique(pid):
                    m = pid == p
                    day = (t[m] - t[m].min()) / 288.0
                    for lo_d, hi_d, lab in ((0, 3, "days 1-3"), (3, 7, "days 4-7"), (7, 14, "days 8-14"), (14, 99, "day 15+")):
                        mm = (day >= lo_d) & (day < hi_d) & ~np.isnan(yt[m])
                        if mm.sum() >= 20:
                            rows.append(dict(v=v, s=s, pid=p, h=h, period=lab, rmse=np.sqrt(np.mean((P[m][mm, j] - yt[m][mm]) ** 2))))
LC = pd.DataFrame(rows).groupby(["v", "pid", "h", "period"]).rmse.mean().unstack("v").reset_index()
res = []
for (h, per), g in LC.groupby(["h", "period"]):
    for v in ("rag_text_pt", "rag_per_text_pt"):
        d = (g[v] - g["cgm_pt"]).dropna()
        lo, hi = boot_ci(d.values)
        res.append(dict(h=h, period=per, model=v, n=len(d), diff=d.mean(), lo=lo, hi=hi, n_lower=int((d < 0).sum()), p=stats.wilcoxon(d).pvalue))
pd.DataFrame(res).to_csv(os.path.join(RES, "hupa_causal_gain_by_day.csv"), index=False)

# 7. who gains least: per-patient characteristics vs gain (Spearman)
ch = []
for p in np.unique(T["pid"]):
    g, ev = pats[p][0], pats[p][2]
    gv, days = g[~np.isnan(g)], len(g) / 288
    sm, sb = np.asarray(ev["since_meal"]), np.asarray(ev["since_bolus"])
    ch.append(dict(pid=p, meals_per_day=((sm[1:] < sm[:-1]) & (sm[1:] <= 1)).sum() / days,
                   boluses_per_day=((sb[1:] < sb[:-1]) & (sb[1:] <= 1)).sum() / days,
                   cv_pct=100 * gv.std() / gv.mean(), mean_glucose=gv.mean(), tbr_pct=100 * (gv < 70).mean(),
                   hist_windows=int(((T["pid"] == p) & T["hist"]).sum())))
CH = pd.DataFrame(ch)
for h in (30, 60):
    w = PP[PP.h == h].pivot(index="pid", columns="variant", values="rmse")
    CH[f"gain{h}"] = (w["rag_text_pt"] - w["cgm_pt"]).reindex(CH.pid).values
CH.to_csv(os.path.join(RES, "hupa_causal_patient_characteristics_gain.csv"), index=False)
pd.DataFrame([dict(feature=c, gain=gc, rho=stats.spearmanr(CH[c], CH[gc])[0], p=stats.spearmanr(CH[c], CH[gc])[1])
              for c in ["meals_per_day", "boluses_per_day", "cv_pct", "mean_glucose", "tbr_pct", "hist_windows"]
              for gc in ("gain30", "gain60")]).to_csv(os.path.join(RES, "hupa_causal_gain_correlates.csv"), index=False)
print("done")

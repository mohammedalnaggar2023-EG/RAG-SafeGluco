"""Hypoglycemia alarm: forecaster-based alarms against simple CGM rules, at the same 10% miss target.

Arms (all but the fixed rule use the same conformal risk control start, shrunk per patient toward the patient's own
history, and the same online update as the paper's alarm; evaluate.crc_threshold, evaluate.online_crc):
  current   : score = the current reading (alarm when glucose is below a calibrated threshold)
  linear    : score = linear projection of the readings of the last 15 min to the horizon (least squares on the
              real readings at t-15..t min; slope 0 when fewer than 2)
  cgm       : CGM-only forecaster (cgm_pt), all folds x seeds
  memory    : memory + context forecaster (rag_text_pt), all folds x seeds
  uls_fixed : fixed rule in the style of commercial "urgent low soon" alerts: alarm when the 20-min linear
              projection is <= 55 mg/dL or the current reading is < 55 mg/dL (no calibration)
Metrics as in the paper (evaluate.alarm_stats; alarm_extra_metrics.py): missed low windows (pooled), episodes
detected and warned >= 15 min ahead, median lead time, false alarms per day (onsets after >= 30 min without an alarm
not followed by an episode within h + 30 min), share of onsets followed by an episode (PPV), level 2 (< 54 mg/dL)
episodes detected.

PYTHONPATH=. python alarm_baselines.py <hupa Raw_Data> <results dir> [--metabonet_tags all|s0]
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

import context_v2 as C
import evaluate as E
import rag_lib as R
from prep import interp_short

ap = argparse.ArgumentParser()
ap.add_argument("raw")
ap.add_argument("res")
ap.add_argument("--metabonet_tags", default="all")
ap.add_argument("--skip_metabonet", action="store_true")
a = ap.parse_args()
OUT, EXT = "../results/context_causal", "../results/metabonet"


def episodes_below(g, t0, t1, thr):
    seg = g[t0:t1]
    low = (seg < thr) & ~np.isnan(seg)
    d = np.diff(np.concatenate([[0], low.astype(int), [0]]))
    on, off = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    keep = (off - on + 1) >= 3
    eps = []
    for x, y in zip(on[keep], off[keep]):
        if eps and x - eps[-1][1] < 6:
            eps[-1][1] = y
        else:
            eps.append([x, y])
    return [(x + t0, y + t0) for x, y in eps]


def causal_projection(g, ts, minutes):
    """Current reading and least-squares slope of the real readings at t-15..t min, projected `minutes` ahead."""
    cur = g[ts]
    slope = np.zeros(len(ts))
    for i, t in enumerate(ts):
        k = np.arange(max(t - 3, 0), t + 1)
        v = g[k]
        ok = ~np.isnan(v)
        if ok.sum() >= 2:
            slope[i] = np.polyfit(5.0 * k[ok], v[ok], 1)[0]
    return cur, cur + slope * minutes


def score(tt, alarm, y, g, t0, t1, h, theta=np.nan):
    """Paper metrics for one patient, one arm, one horizon (h in 5-min steps)."""
    low = ~np.isnan(y) & (y < 70)
    st = E.alarm_stats(tt, alarm, g, t0, t1, h)
    eps70 = E.episodes(g, t0, t1)
    ats = np.sort(tt[alarm])
    leads = []
    for on, off in eps70:
        w = ats[(ats >= on - h - 6) & (ats <= on)]
        if len(w):
            leads.append(5.0 * (on - w[0]))
    onsets, prev = [], -10 ** 9
    for t in ats:
        if t - prev > 6:
            onsets.append(t)
        prev = t
    true = sum(any((on <= s0 + h + 6) and (off >= s0) for on, off in eps70) for s0 in onsets)
    l2 = episodes_below(g, t0, t1, 54)
    l2w = [ats[(ats >= on - h - 6) & (ats <= on)] for on, _ in l2]
    l2det = sum(len(w) > 0 for w in l2w)
    l2early = sum(len(w) > 0 and w[0] <= on - 3 for w, (on, _) in zip(l2w, l2))
    return dict(alarm_on=int(alarm.sum()), n_fc=len(alarm), theta=theta, l2early=l2early, miss_n=int((low & ~alarm).sum()), low_n=int(low.sum()), n_ep=st["n_ep"], det=st["det"],
                early=st["early"], fa=st["fa"], days=st["days"], onsets=len(onsets), true_onsets=true,
                leads=leads, l2=len(l2), l2det=l2det)


def crc_start(cal_scores_own, th_pool):
    n = len(cal_scores_own)
    return th_pool if n == 0 else (n / (n + 20)) * E.crc_threshold(cal_scores_own) + (20 / (n + 20)) * th_pool


ROWS = []
# ---------------------------------------------------------------- HUPA-UCM
pats = C.load_hupa("../data/hupa", 28, a.raw)
T = C.make_table(pats)
RAW = {p: np.concatenate([pats[p][0], np.full(R.H + 20, np.nan)]) for p in pats}
GI = {p: np.concatenate([interp_short(pats[p][0]), np.full(R.H + 20, np.nan)]) for p in pats}
BASE = {}
for j in (5, 11):
    h = j + 1
    cur = np.empty(len(T["t"]))
    lin = np.empty(len(T["t"]))
    uls = np.empty(len(T["t"]))
    for p in np.unique(T["pid"]):
        m = np.where(T["pid"] == p)[0]
        c, l = causal_projection(RAW[p], T["t"][m], 5 * h)
        _, l20 = causal_projection(RAW[p], T["t"][m], 20)
        cur[m], lin[m], uls[m] = c, l, np.minimum(l20, np.where(c < 55, -1e9, 1e9))
    BASE[j] = dict(current=cur, linear=lin, uls=uls)
print("HUPA baselines built", flush=True)

for fi in range(5):
    z = np.load(f"{OUT}/hupa_f{fi}_idx.npz")
    te, cal = z["te"], z["cal"]
    arms = {"current": [(None, None)], "linear": [(None, None)], "uls_fixed": [(None, None)]}
    for name, v in (("cgm", "cgm_pt"), ("memory", "rag_text_pt")):
        arms[name] = [(np.load(f"{OUT}/hupa_f{fi}_{v}_s{s}.npy"), np.load(f"{OUT}/hupa_f{fi}_{v}_s{s}_cal.npy"))
                      for s in (0, 1, 2)]
    for j in (5, 11):
        h = j + 1
        yc = T["Y"][cal, j]
        lowc = ~np.isnan(yc) & (yc < 70)
        for arm, runs in arms.items():
            for r, (P, Pc) in enumerate(runs):
                if arm in ("current", "linear"):
                    sc_te, sc_cal = BASE[j][arm][te], BASE[j][arm][cal]
                elif arm == "uls_fixed":
                    sc_te, sc_cal = BASE[j]["uls"][te], None
                else:
                    sc_te, sc_cal = P[:, j], Pc[:, j]
                th_pool = E.crc_threshold(sc_cal[lowc]) if sc_cal is not None else None
                for p in np.unique(T["pid"][te]):
                    mi = np.where(T["pid"][te] == p)[0]
                    m = te[mi]
                    tt, yt, s_ = T["t"][m], T["Y"][m, j], sc_te[mi]
                    if arm == "uls_fixed":
                        alarm = s_ <= 55
                    else:
                        own = (T["pid"][cal] == p) & lowc
                        th = E.online_crc(tt, s_, yt, h, crc_start(sc_cal[own], th_pool))
                        alarm = s_ < th
                    g = GI[p]
                    thm = np.nan if arm == "uls_fixed" else float(np.median(th))
                    ROWS.append(dict(score(tt, alarm, yt, g, int(tt.min()), int(tt.max()) + 1, h, thm), cohort="HUPA-UCM",
                                     pid=p, h=5 * h, arm=arm, run=f"f{fi}r{r}"))
print("HUPA-UCM done", flush=True)

# ---------------------------------------------------------------- MetaboNet (cross-fitted MetaboNet start)
if not a.skip_metabonet:
    pats_m, META = pickle.load(open("../data/metabonet/pats_test28.pkl", "rb"))
    half = pd.read_csv("../results/metabonet_trained/halves.csv").set_index("pid")["half"].to_dict()
    files = sorted(glob.glob(os.path.join(EXT, "subjects", "*.npz")))
    pid_of = lambda f: int(os.path.basename(f)[:-4])
    other = {"A": "B", "B": "A"}
    keep_tag = (lambda t: True) if a.metabonet_tags == "all" else (lambda t: str(t).endswith("s0"))

    def arm_scores(z, pid):
        out = {}
        raw = np.concatenate([pats_m[pid][0], np.full(R.H + 20, np.nan)])
        for j in (5, 11):
            h = j + 1
            c, l = causal_projection(raw, z["t"], 5 * h)
            _, l20 = causal_projection(raw, z["t"], 20)
            out[("current", "-", j)] = c
            out[("linear", "-", j)] = l
            out[("uls_fixed", "-", j)] = np.minimum(l20, np.where(c < 55, -1e9, 1e9))
            for name, v in (("cgm", "cgm_pt"), ("memory", "rag_text_pt")):
                for m, tag in enumerate(z[f"{v}_tags"]):
                    if keep_tag(tag):
                        out[(name, str(tag), j)] = z[v][m][:, j].astype(np.float32)
        return out

    lowp = {}
    for f in files:
        z = np.load(f)
        pid = pid_of(f)
        y_all = z["Y"]
        for (arm, tag, j), s in arm_scores(z, pid).items():
            if arm != "uls_fixed":
                y = y_all[:, j]
                lowp.setdefault((half[pid], arm, tag, j), []).append(s[~np.isnan(y) & (y < 70)])
    TH = {(other[hf], arm, tag, j): E.crc_threshold(np.concatenate(v)) for (hf, arm, tag, j), v in lowp.items()}
    print("MetaboNet thresholds built", flush=True)
    for k, f in enumerate(files):
        z = np.load(f)
        pid = pid_of(f)
        te, hi = ~z["hist"], z["hist"]
        o = np.argsort(z["t"][te])
        tt, Yt, Yh = z["t"][te][o], z["Y"][te][o], z["Y"][hi]
        gpad = np.concatenate([interp_short(pats_m[pid][0]), np.full(R.H + 20, np.nan)])
        for (arm, tag, j), s in arm_scores(z, pid).items():
            h = j + 1
            st, sh = s[te][o], s[hi]
            y = Yt[:, j]
            if arm == "uls_fixed":
                alarm = st <= 55
            else:
                own = ~np.isnan(Yh[:, j]) & (Yh[:, j] < 70)
                th = E.online_crc(tt, st, y, h, crc_start(sh[own], TH[half[pid], arm, tag, j]))
                alarm = st < th
            thm = np.nan if arm == "uls_fixed" else float(np.median(th))
            ROWS.append(dict(score(tt, alarm, y, gpad, int(tt.min()), int(tt.max()) + 1, h, thm), cohort="MetaboNet",
                             pid=pid, h=5 * h, arm=arm, run=tag))
        if k % 50 == 0:
            print("MetaboNet", k, flush=True)
    print("MetaboNet done", flush=True)

D = pd.DataFrame(ROWS)
D.drop(columns="leads").to_csv(os.path.join(a.res, "alarm_baselines_per_patient.csv"), index=False)
out = []
for (c, h, arm), x in D.groupby(["cohort", "h", "arm"], sort=False):
    leads = np.concatenate([np.asarray(v, float) for v in x.leads]) if len(x) else np.array([])
    pp = x.groupby("pid")[["fa", "days"]].sum()
    out.append(dict(cohort=c, h=h, arm=arm, runs=x.run.nunique(),
                    missed_pct=100 * x.miss_n.sum() / max(x.low_n.sum(), 1),
                    detected_pct=100 * x.det.sum() / max(x.n_ep.sum(), 1),
                    early15_pct=100 * x.early.sum() / max(x.n_ep.sum(), 1),
                    lead_median_min=float(np.median(leads)) if len(leads) else np.nan,
                    false_alarms_per_day=x.fa.sum() / x.days.sum(),
                    ppv_pct=100 * x.true_onsets.sum() / max(x.onsets.sum(), 1),
                    l2_detected_pct=100 * x.l2det.sum() / max(x.l2.sum(), 1),
                    l2_early15_pct=100 * x.l2early.sum() / max(x.l2.sum(), 1),
                    alarm_time_pct=100 * x.alarm_on.sum() / x.n_fc.sum(),
                    threshold_median=float(x.theta.median()),
                    n_people=x.pid.nunique()))
S = pd.DataFrame(out)
S.to_csv(os.path.join(a.res, "alarm_baselines.csv"), index=False)
print(S.round(2).to_string())

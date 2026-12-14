#!/usr/bin/env python3
"""Stage 3: accuracy, calibrated intervals and risk-controlled alarms for every forecaster.

Same definitions as SafeGluco: Pooled-Mondrian conformal intervals (bins <90, 90-180, >180 mg/dL on the forecast,
m = 100, population pool of all calibration blocks) with delayed ACI (gamma = 0.005); offline CRC threshold from
the pooled hypoglycemic calibration points and online CRC per patient (eta = 5 mg/dL, delayed feedback,
clipped to 40-250 mg/dL); episodes = >= 3 consecutive readings < 70 mg/dL, merged when < 30 min apart; detected
if an alarm fires in [onset - h - 30 min, onset], early if >= 15 min before onset; alarm onsets with a 30-min
refractory period not followed by an episode within h + 30 min are false alarms.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ALPHA, EPS, ETA, GAMMA, MBIN = 0.10, 0.10, 5.0, 0.005, 100
EDGES = (90.0, 180.0)


# --------------------------------------------------------------------------------------
def q_level(r, a):
    n = len(r)
    if n == 0:
        return np.nan
    k = min(max(int(np.ceil((n + 1) * a)) - 1, 0), n - 1)
    return r[k]  # r is sorted


def bins(yhat):
    return np.digitize(yhat, EDGES)


def crc_threshold(yhat_low, eps=EPS):
    """Smallest theta with n/(n+1) * FNR(theta) + 1/(n+1) <= eps, FNR = mean(yhat >= theta)."""
    n = len(yhat_low)
    s = np.sort(yhat_low)
    allowed = int(np.floor(eps * (n + 1) - 1))  # number of misses allowed
    allowed = max(min(allowed, n), 0)
    # misses = #(yhat >= theta); choose theta just above the (n - allowed)-th smallest forecast
    k = n - allowed
    return float(s[k - 1] + 1e-6) if k >= 1 else 40.0


def episodes(g, t0, t1):
    """Episodes in raw readings g[t0:t1]: >= 3 consecutive readings < 70, merged when < 6 steps apart."""
    seg = g[t0:t1]
    low = (seg < 70) & ~np.isnan(seg)
    d = np.diff(np.concatenate([[0], low.astype(int), [0]]))
    on, off = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    keep = (off - on + 1) >= 3
    on, off = on[keep], off[keep]
    eps = []
    for a, b in zip(on, off):
        if eps and a - eps[-1][1] < 6:
            eps[-1][1] = b
        else:
            eps.append([a, b])
    return [(a + t0, b + t0) for a, b in eps]


def online_crc(ts, yhat, y, h, theta0, eta=ETA):
    """Threshold in force at each issue time; updates arrive when the outcome (issue + h) is observed."""
    order = np.argsort(ts)
    ts, yhat, y = ts[order], yhat[order], y[order]
    theta = theta0
    th = np.empty(len(ts))
    pending = []  # (time outcome known, idx)
    j = 0
    for i, t in enumerate(ts):
        while j < len(pending) and pending[j][0] <= t:
            _, k = pending[j]
            if y[k] < 70:
                theta = float(np.clip(theta + eta * (float(yhat[k] >= th[k]) - EPS), 40, 250))
            j += 1
        th[i] = theta
        if not np.isnan(y[i]):
            pending.append((t + h, i))
    out = np.empty(len(ts))
    out[order] = th
    return out


def alarm_stats(ts, alarm, g, t0, t1, h):
    eps = episodes(g, t0, t1)
    ats = np.sort(ts[alarm])
    det = early = 0
    for on, off in eps:
        w = ats[(ats >= on - h - 6) & (ats <= on)]
        if len(w):
            det += 1
            early += int(w[0] <= on - 3)
    # alarm onsets with a 30-min refractory period
    onsets2, prev = [], -10 ** 9
    for t in ats:  # onset = first alarm after >= 30 min without alarms
        if t - prev > 6:
            onsets2.append(t)
        prev = t
    fa = 0
    for s in onsets2:
        if not any((on <= s + h + 6) and (off >= s) for on, off in eps):
            fa += 1
    days = (t1 - t0) / 288.0
    return dict(n_ep=len(eps), det=det, early=early, fa=fa, days=days, alarm_frac=float(alarm.mean()) if len(alarm) else 0)


# --------------------------------------------------------------------------------------
def evaluate_variant(P, z, pr, test_mask_global, series, pids_eval, horizons=(6, 12)):
    """P: predictions for z rows `pr` (cal + test). Returns per-patient metric rows."""
    rows = []
    blk = z["block"][pr]
    pid = z["pid"][pr]
    ts = z["t"][pr]
    Y = z["Y"][pr]
    for h in horizons:
        k = h - 1
        yh, y = P[:, k], Y[:, k]
        cal = (blk == "cal") & ~np.isnan(y)
        # population pool for intervals and CRC
        r_pool = {b: np.sort((y - yh)[cal & (bins(yh) == b)]) for b in range(3)}
        theta0 = crc_threshold(yh[cal & (y < 70)])
        for p in pids_eval:
            mp = pid == p
            cm = mp & cal
            te = mp & (blk == "test")
            if te.sum() == 0:
                continue
            g, t0, t1 = series[p]
            tt, yt, yht = ts[te], y[te], yh[te]
            obs = ~np.isnan(yt)
            # point accuracy
            e = yht[obs] - yt[obs]
            yo = yt[obs]
            row = dict(pid=p, h=h, n=int(obs.sum()), n_low=int((yo < 70).sum()),
                       rmse=np.sqrt(np.mean(e ** 2)), mae=np.mean(np.abs(e)),
                       rmse_low=np.sqrt(np.mean(e[yo < 70] ** 2)) if (yo < 70).any() else np.nan,
                       rmse_in=np.sqrt(np.mean(e[(yo >= 70) & (yo <= 180)] ** 2)),
                       rmse_high=np.sqrt(np.mean(e[yo > 180] ** 2)) if (yo > 180).any() else np.nan,
                       bias_low=np.mean(e[yo < 70]) if (yo < 70).any() else np.nan)
            # Pooled-Mondrian + delayed ACI
            rp = {b: np.sort((y - yh)[cm & (bins(yh) == b)]) for b in range(3)}
            order = np.argsort(tt)
            a_b = np.full(3, ALPHA)
            lo, hi = np.empty(len(tt)), np.empty(len(tt))
            pending, j = [], 0
            for i in order:
                t = tt[i]
                while j < len(pending) and pending[j][0] <= t:
                    _, kk, b, err = pending[j]
                    a_b[b] = np.clip(a_b[b] + GAMMA * (ALPHA - err), 0.001, 0.5)
                    j += 1
                b = int(bins(np.array([yht[i]]))[0])
                r = rp[b] if len(rp[b]) >= MBIN else r_pool[b]
                lo[i] = np.clip(yht[i] + q_level(r, a_b[b] / 2), 40, 400)
                hi[i] = np.clip(yht[i] + q_level(r, 1 - a_b[b] / 2), 40, 400)
                if obs[i]:
                    cov = (yt[i] >= lo[i] or (yt[i] <= 40 and lo[i] <= 40)) and yt[i] <= hi[i]
                    pending.append((t + h, i, b, 0.0 if cov else 1.0))
            covered = ((yo >= lo[obs]) | ((yo <= 40) & (lo[obs] <= 40))) & (yo <= hi[obs])
            row.update(coverage=covered.mean(), width=np.mean(hi - lo),
                       coverage_low=covered[yo < 70].mean() if (yo < 70).any() else np.nan)
            # alarms: offline and online CRC
            for mode in ("offline", "online"):
                th = np.full(len(tt), theta0) if mode == "offline" else online_crc(tt, yht, yt, h, theta0)
                alarm = yht < th
                low = obs & (yt < 70)
                st = alarm_stats(tt, alarm, g, t0, t1, h)
                row.update({f"{mode}_miss_n": int((low & ~alarm).sum()), f"{mode}_low_n": int(low.sum()),
                            f"{mode}_ep": st["n_ep"], f"{mode}_det": st["det"], f"{mode}_early": st["early"],
                            f"{mode}_fa": st["fa"], f"{mode}_days": st["days"], f"{mode}_alarm_frac": st["alarm_frac"]})
            row["theta0"] = theta0
            rows.append(row)
    return rows


def summarize(df, name):
    out = {"model": name}
    for h, d in df.groupby("h"):
        sfx = f"_{h * 5}"
        for c in ["rmse", "rmse_low", "rmse_in", "rmse_high", "mae", "bias_low", "coverage", "coverage_low", "width"]:
            out[c + sfx] = d[c].mean()
        for mode in ("offline", "online"):
            out[f"{mode}_miss{sfx}"] = 100 * d[f"{mode}_miss_n"].sum() / max(d[f"{mode}_low_n"].sum(), 1)
            out[f"{mode}_early{sfx}"] = 100 * d[f"{mode}_early"].sum() / max(d[f"{mode}_ep"].sum(), 1)
            out[f"{mode}_fa_day{sfx}"] = d[f"{mode}_fa"].sum() / d[f"{mode}_days"].sum()
            pm = d[f"{mode}_low_n"] > 0
            r = 100 * d.loc[pm, f"{mode}_miss_n"] / d.loc[pm, f"{mode}_low_n"]
            out[f"{mode}_within5{sfx}"] = int((np.abs(r - 100 * EPS) <= 5).sum())
            out[f"{mode}_npat_low{sfx}"] = int(pm.sum())
    return out


def per_patient_seedavg(rows):
    df = pd.DataFrame(rows)
    num = df.select_dtypes("number").columns.difference(["pid", "h", "seed"])
    return df.groupby(["pid", "h"], as_index=False)[list(num)].mean()


def paired(a, b, col, h, n_boot=2000, seed=0):
    """b - a per patient (b = new model). Returns mean difference, bootstrap CI, # improved, p (Wilcoxon)."""
    da = a[a.h == h].set_index("pid")[col]
    db = b[b.h == h].set_index("pid")[col]
    d = (db - da).dropna()
    rng = np.random.default_rng(seed)
    bs = [d.values[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    p = wilcoxon(d.values).pvalue if (d != 0).any() else 1.0
    return dict(metric=col, h=h * 5, mean_diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                n=len(d), n_lower=int((d < 0).sum()), p=p)


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="../results")
    a = ap.parse_args()
    z = dict(np.load(f"{a.res}/feat_weinstock.npz", allow_pickle=True))
    idx = np.load(f"{a.res}/pred/index.npz")
    pr = idx["pr"]
    W = np.load("../data/weinstock.npz")
    dev = set(W["dev"].tolist())
    unseen = [int(p) for p in W["ids"] if int(p) not in dev]
    series = {}
    for p in W["ids"]:
        g = W[f"{int(p)}/g"]
        tt = W[f"{int(p)}/t_test"]
        series[int(p)] = (g, int(tt.min()) if len(tt) else 0, len(g) - 12)
    # D1NAMO
    zd = dict(np.load(f"{a.res}/feat_d1namo.npz", allow_pickle=True))
    Dn = np.load("../data/d1namo.npz")
    dser = {int(p): (Dn[f"{int(p)}/g"], int(Dn[f"{int(p)}/t_test"].min()), len(Dn[f"{int(p)}/g"]) - 12) for p in Dn["ids"]}
    d_idx = np.concatenate([idx["dh"], idx["d1"]])

    preds = {}
    for f in sorted(glob.glob(f"{a.res}/pred/*_s[0-9].npz")):
        v, s = os.path.basename(f)[:-4].rsplit("_s", 1)
        preds.setdefault(v, {})[int(s)] = np.load(f)
    # reference forecasters without training
    X = z["X"][pr]
    last = X[:, -1]
    slope = (X[:, -1] - X[:, -4]) / 3.0
    refs = {"persistence": np.repeat(last[:, None], 12, 1),
            "linear_trend": last[:, None] + slope[:, None] * np.arange(1, 13)[None, :]}
    Xd = zd["X"][d_idx]
    refs_d = {"persistence": np.repeat(Xd[:, -1:], 12, 1),
              "linear_trend": Xd[:, -1:] + ((Xd[:, -1] - Xd[:, -4]) / 3.0)[:, None] * np.arange(1, 13)[None, :]}

    # D1NAMO: calibration (pool and CRC) from the Weinstock calibration blocks; personal bins from 'hist'
    zc = {k: zd[k][d_idx] for k in ["block", "pid", "t", "Y"]}
    zc["block"] = np.where(zc["block"] == "hist", "hist", "test")

    perpat, perpat_d, summ, summ_d = {}, {}, [], []
    allv = {**{k: {0: {"P": v}} for k, v in refs.items()}, **preds}
    for v, seeds in allv.items():
        rows, rows_d = [], []
        for s, dct in seeds.items():
            P = dct["P"]
            r = evaluate_variant(P, z, pr, None, series, unseen)
            for x in r:
                x["seed"] = s
            rows += r
            # D1NAMO: append Weinstock calibration rows so that pooled residuals / theta come from Weinstock
            Pd = refs_d[v] if v in refs_d else dct["Pd"]
            cal_rows = np.where(z["block"][pr] == "cal")[0]
            zz = {"block": np.concatenate([z["block"][pr][cal_rows], zc["block"]]),
                  "pid": np.concatenate([z["pid"][pr][cal_rows], zc["pid"] + 10 ** 6]),
                  "t": np.concatenate([z["t"][pr][cal_rows], zc["t"]]),
                  "Y": np.concatenate([z["Y"][pr][cal_rows], zc["Y"]])}
            PP = np.concatenate([P[cal_rows], Pd])
            ser = {p + 10 ** 6: dser[p] for p in dser}
            rd = evaluate_variant(PP, zz, np.arange(len(PP)), None, ser, [p + 10 ** 6 for p in dser])
            for x in rd:
                x["seed"] = s
            rows_d += rd
        perpat[v] = per_patient_seedavg(rows)
        perpat_d[v] = per_patient_seedavg(rows_d)
        summ.append(summarize(perpat[v], v))
        summ_d.append(summarize(perpat_d[v], v))
        print(f"evaluated {v} ({len(seeds)} seeds)", flush=True)
    os.makedirs(f"{a.res}/eval", exist_ok=True)
    pd.DataFrame(summ).to_csv(f"{a.res}/eval/summary_weinstock.csv", index=False)
    pd.DataFrame(summ_d).to_csv(f"{a.res}/eval/summary_d1namo.csv", index=False)
    for v in perpat:
        perpat[v].to_csv(f"{a.res}/eval/perpatient_{v}.csv", index=False)
        perpat_d[v].to_csv(f"{a.res}/eval/perpatient_d1namo_{v}.csv", index=False)
    # paired comparisons on the unseen patients
    comps = [("base", v) for v in ["rag", "rag_pop", "rag_text", "rag_struct", "base_text", "base_long", "rag_long",
                                   "rag_tod", "rag_long_tod", "err_corr", "ensemble"]]
    comps += [("base_mse", "base"), ("rag_struct", "rag_text"), ("persistence", "base"), ("base", "chronos_bolt")]
    out = []
    for A, B in comps:
        if A not in perpat or B not in perpat:
            continue
        tab = [paired(perpat[A], perpat[B], c, h) for h in (6, 12) for c in ["rmse", "rmse_low", "rmse_in", "rmse_high", "mae"]]
        adj = holm([t["p"] for t in tab])
        for t, q in zip(tab, adj):
            t.update(ref=A, new=B, p_holm=q)
        # alarm burden (online CRC), per patient-day
        for h in (6, 12):
            for pp in (perpat[A], perpat[B]):
                pp["online_fa_day"] = pp["online_fa"] / pp["online_days"]
                pp["online_miss_pct"] = 100 * pp["online_miss_n"] / pp["online_low_n"].replace(0, np.nan)
            for c in ["online_fa_day", "online_alarm_frac"]:
                t = paired(perpat[A], perpat[B], c, h)
                t.update(ref=A, new=B, p_holm=np.nan)
                tab.append(t)
        out += tab
    pd.DataFrame(out).to_csv(f"{a.res}/eval/paired_unseen.csv", index=False)
    print(pd.DataFrame(summ)[["model", "rmse_30", "rmse_low_30", "rmse_60", "rmse_low_60", "coverage_30",
                              "online_miss_30", "online_early_30", "online_fa_day_30"]].round(2).to_string())


if __name__ == "__main__":
    main()

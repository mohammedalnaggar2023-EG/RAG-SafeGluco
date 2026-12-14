"""Second, independent simulator: the Hovorka (Cambridge) glucose-insulin model.

Used to check that the interventional findings do not depend on the UVA/Padova (simglucose) model.
Model equations and population parameters follow Hovorka et al. (Physiol Meas 2004) and Wilinska et al.
(J Diabetes Sci Technol 2010); inter-subject variability is log-normal around the published means.
Simulation is 1-min Euler. CGM = interstitial glucose (first-order lag) + Gaussian sensor noise, written
every 5 min in HUPA-UCM CSV format so the main pipeline (protocol sub15) can read it.

Two cohorts:
  observational: meal boluses by carbohydrate ratio, corrections when high, rescue carbohydrate when low
  randomized:    as above plus glucose-independent probes (snacks and standalone boluses)

Paired counterfactuals: at test origins the state is copied and the next 120 min are re-simulated with an
extra 40 g carbohydrate or 3 U bolus at the next 5-min step; the true effect is the difference in noise-free
interstitial glucose.

  python -m hypotsfm.hovorka make  --out data/hov_obs  --n 20 --days 14 --seed 1
  python -m hypotsfm.hovorka make  --out data/hov_rand --n 20 --days 14 --seed 2 --randomized
  python -m hypotsfm.hovorka audit --obs data/hov_obs --rand data/hov_rand --out results/hovorka_audit.csv
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import pandas as pd

MGDL = 18.0  # mg/dL per mmol/L

MEAN = dict(ka1=0.006, ka2=0.06, ka3=0.03, SIT=51.2e-4, SID=8.2e-4, SIE=520e-4, k12=0.066, VG=0.16, VI=0.12,
            ke=0.138, tmaxI=55.0, F01=0.0097, EGP0=0.0161, AG=0.8, tmaxG=40.0, BW=70.0, tau_isf=10.0)
CV = dict(SIT=0.3, SID=0.3, SIE=0.3, EGP0=0.15, F01=0.15, tmaxI=0.15, tmaxG=0.15, ke=0.15, BW=0.15)


class Patient:
    def __init__(self, rng):
        self.p = {k: v * float(np.exp(rng.normal(0, CV[k]) - CV[k] ** 2 / 2)) if k in CV else v
                  for k, v in MEAN.items()}
        self.basal = self._basal_for(6.5)  # U/h giving a fasting steady state of 6.5 mmol/L
        self.x = self._steady(self.basal)
        # model-consistent therapy settings (as a clinician would titrate them): carbohydrate ratio that
        # brings a 50 g meal back to the pre-meal level after 5 h; insulin sensitivity from a 1 U bolus
        self.cr = self._calibrate_cr() * float(np.exp(rng.normal(0, 0.1)))
        self.isf = max(self._drop_per_unit(), 0.3)

    def _run(self, minutes, bolus=0.0, carbs=0.0):
        x = self.x.copy()
        for t in range(minutes):
            x = self.step(x, self.basal, bolus if t == 0 else 0.0, carbs if t == 0 else 0.0)
        return x[10]

    def _calibrate_cr(self):
        g0, lo, hi = self.x[10], 3.0, 80.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if self._run(300, 50.0 / mid, 50.0) > g0 else (mid, hi)
        return 0.5 * (lo + hi)

    def _drop_per_unit(self):
        return float(self.x[10] - self._run(300, 1.0, 0.0))

    # ----------------------------------------------------------------- dynamics
    def deriv(self, x, u_mU_min, carb_mmol_min):
        p = self.p
        S1, S2, I, x1, x2, x3, Q1, Q2, D1, D2, C = x
        BW = p["BW"]
        UI = S2 / p["tmaxI"]
        G = Q1 / (p["VG"] * BW)
        F01c = p["F01"] * BW * (1.0 if G >= 4.5 else max(G, 0) / 4.5)
        FR = 0.003 * (G - 9) * p["VG"] * BW if G >= 9 else 0.0
        UG = D2 / p["tmaxG"]
        EGP = max(p["EGP0"] * BW * (1 - x3), 0.0)
        return np.array([
            u_mU_min - S1 / p["tmaxI"],
            S1 / p["tmaxI"] - UI,
            UI / (p["VI"] * BW) - p["ke"] * I,
            -p["ka1"] * x1 + p["ka1"] * p["SIT"] * I,
            -p["ka2"] * x2 + p["ka2"] * p["SID"] * I,
            -p["ka3"] * x3 + p["ka3"] * p["SIE"] * I,
            -F01c - x1 * Q1 + p["k12"] * Q2 - FR + UG + EGP,
            x1 * Q1 - (p["k12"] + x2) * Q2,
            p["AG"] * carb_mmol_min - D1 / p["tmaxG"],
            D1 / p["tmaxG"] - UG,
            (G - C) / p["tau_isf"],
        ])

    def step(self, x, basal_U_h, bolus_U=0.0, carbs_g=0.0):
        """One minute; a bolus or meal is delivered within that minute."""
        u = basal_U_h * 1000 / 60 + bolus_U * 1000
        cm = carbs_g * 1000 / 180
        x = x + self.deriv(x, u, cm)
        x[:6] = np.maximum(x[:6], 0.0)  # insulin compartments and actions >= 0
        x[8:10] = np.maximum(x[8:10], 0.0)  # gut compartments >= 0
        x[6] = max(x[6], 0.5)  # glucose mass floor (numerical safety)
        return x

    def _steady(self, basal, minutes=3000):
        x = np.array([0, 0, 0, 0, 0, 0, 6.5 * self.p["VG"] * self.p["BW"], 0, 0, 0, 6.5], float)
        for _ in range(minutes):
            x = self.step(x, basal)
        return x

    def _basal_for(self, target):
        lo, hi = 0.05, 5.0
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            g = self._steady(mid, 2000)[6] / (self.p["VG"] * self.p["BW"])
            lo, hi = (mid, hi) if g > target else (lo, mid)
        return 0.5 * (lo + hi)

    def glucose(self, x):
        return x[10] * MGDL  # interstitial glucose, mg/dL


# ----------------------------------------------------------------- behaviour
def plan_day(rng, randomized):
    """Events as (minute_of_day, kind, amount). Meals are bolused; probes are glucose-independent."""
    ev = []
    for base, (lo, hi) in ((7 * 60, (30, 60)), (13 * 60, (50, 90)), (19 * 60, (50, 90))):
        if rng.random() < 0.95:
            ev.append((int(base + rng.integers(-45, 46)), "meal", float(rng.uniform(lo, hi))))
    if rng.random() < 0.5:
        ev.append((int(rng.integers(15 * 60, 17 * 60)), "meal", float(rng.uniform(10, 30))))
    if randomized:
        for _ in range(rng.poisson(3)):
            m = int(rng.integers(0, 1440))
            if rng.random() < 0.5:
                ev.append((m, "probe_carb", float(rng.uniform(10, 40))))
            else:
                ev.append((m, "probe_bolus", float(rng.uniform(0.3, 1.5))))
    return sorted(ev)


BEHAVIOUR = dict(miss_p=0.0, carb_err=0.2)  # missed meal-bolus probability, SD of log carb-estimation error


def simulate(pat: Patient, days: int, rng, randomized: bool, noise_sd=6.0):
    """Returns 5-min rows (time, cgm, basal_rate, bolus_volume_delivered, carb_input), states every 5 min,
    and the per-minute action log used for counterfactual replays."""
    x = pat.x.copy()
    n_min = days * 1440
    bolus = np.zeros(n_min)
    carbs = np.zeros(n_min)
    for d in range(days):
        for m, kind, amt in plan_day(rng, randomized):
            t = d * 1440 + m
            if kind in ("meal", "probe_carb"):
                carbs[t] += amt
                if kind == "meal" and rng.random() >= BEHAVIOUR["miss_p"]:  # meal bolus: estimation error, timing jitter
                    tb = int(np.clip(t + rng.integers(-15, 16), 0, n_min - 1))
                    bolus[tb] += amt * float(np.exp(rng.normal(0, BEHAVIOUR["carb_err"]))) / pat.cr
            else:
                bolus[t] += amt
    last_corr, last_rescue = -10 ** 6, -10 ** 6
    rows, states = [], []
    noise = rng.normal(0, noise_sd, n_min // 5 + 1)
    for t in range(n_min):
        g = pat.glucose(x)
        if g > 250 and t - last_corr > 180:  # correction bolus (reactive, glucose-dependent)
            bolus[t] += (g / MGDL - 7.0) / pat.isf * 0.5
            last_corr = t
        if g < 70 and t - last_rescue > 30:  # rescue carbohydrate (reactive)
            carbs[t] += 15.0
            last_rescue = t
        if t % 5 == 0:
            states.append(x.copy())
        x = pat.step(x, pat.basal, bolus[t], carbs[t])
        if t % 5 == 4:
            k = t // 5
            s = slice(t - 4, t + 1)
            rows.append((k * 5, g + noise[k], pat.basal, bolus[s].sum(), carbs[s].sum()))
    df = pd.DataFrame(rows, columns=["min", "glucose", "basal_rate", "bolus_volume_delivered", "carb_input"])
    df["glucose"] = df["glucose"].clip(40, 400)
    return df, np.array(states), bolus, carbs


def to_hupa(df, start="2026-01-01"):
    t0 = pd.Timestamp(start)
    out = pd.DataFrame({"time": [t0 + pd.Timedelta(minutes=int(m)) for m in df["min"]],
                        "glucose": df["glucose"].round(1), "calories": 0.0, "heart_rate": np.nan, "steps": 0.0,
                        "basal_rate": df["basal_rate"] / 12, "bolus_volume_delivered": df["bolus_volume_delivered"],
                        "carb_input": df["carb_input"] / 10.0})  # 10-g servings, as in HUPA-UCM
    out["time"] = out["time"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return out


def make(a):
    # optional population variant (sensitivity analysis): lower insulin sensitivity, higher endogenous glucose
    # production and wider between-patient variability than the published mean parameters
    for k in ("SIT", "SID", "SIE"):
        MEAN[k] *= a.si_scale
    MEAN["EGP0"] *= a.egp_scale
    for k in CV:
        CV[k] *= a.cv_scale
    BEHAVIOUR.update(miss_p=a.miss_p, carb_err=a.carb_err)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    meta = []
    for i in range(a.n):
        pat = Patient(rng)
        df, states, bolus, carbs = simulate(pat, a.days, rng, a.randomized)
        pid = f"HOV{i + 1:04d}P"
        to_hupa(df).to_csv(os.path.join(a.out, pid + ".csv"), sep=";", index=False)
        np.savez_compressed(os.path.join(a.out, pid + ".npz"), states=states, bolus=bolus, carbs=carbs,
                            params=json.dumps(pat.p), basal=pat.basal, cr=pat.cr)
        g = df["glucose"]
        meta.append(dict(pid=pid, basal_U_h=round(pat.basal, 3), cr=round(pat.cr, 1), mean_g=round(g.mean(), 1),
                         tir=round(((g >= 70) & (g <= 180)).mean(), 3), tbr=round((g < 70).mean(), 3)))
        print(meta[-1], flush=True)
    pd.DataFrame(meta).to_csv(a.out.rstrip("/") + "_cohort.csv", index=False)  # outside the data folder


def true_effect(pid_dir, pid, origin_5min, kind, amount, minutes=120):
    """Noise-free interstitial glucose difference after an extra input at the next 5-min step."""
    z = np.load(os.path.join(pid_dir, pid + ".npz"))
    pat = Patient.__new__(Patient)
    pat.p = json.loads(str(z["params"]))
    pat.basal, pat.isf = float(z["basal"]), 1.0
    bolus, carbs = z["bolus"], z["carbs"]
    t0 = (origin_5min + 1) * 5  # start of the next 5-min step
    x0 = z["states"][origin_5min + 1].copy()
    out = {}
    for arm in ("fact", "cf"):
        x = x0.copy()
        g = []
        for t in range(t0, t0 + minutes):
            b = bolus[t] + (amount if (arm == "cf" and kind == "bolus" and t == t0) else 0.0)
            c = carbs[t] + (amount if (arm == "cf" and kind == "carbs" and t == t0) else 0.0)
            x = pat.step(x, pat.basal, b, c)
            g.append(pat.glucose(x))
        out[arm] = np.array(g)
    d = out["cf"] - out["fact"]
    # effect at 30/60/120 min after the forecast origin (origin = end of 5-min step origin_5min)
    # the origin reading is taken at minute 5*origin+4; d[j] is glucose at minute t0 + j + 1
    return {h: float(d[h - 2]) for h in (30, 60, 120)}


def audit(a):
    from .data import build_series, day_split, load_dir
    from .models import QS, Chronos2, LGBMQuantile, valid_origins
    from .physio import _perturbed
    med = int(np.argmin(np.abs(QS - 0.5)))
    obs = {p: build_series(p, d, "sub15") for p, d in load_dir(a.obs).items()}
    rand = {"R" + p: build_series("R" + p, d, "sub15") for p, d in load_dir(a.rand).items()}
    pids = sorted(obs)
    H, scen = 8, a.scenario
    split = {p: day_split(len(obs[p].y), 15, 3, 3, 30) for p in pids}
    rsplit = {p: day_split(len(rand[p].y), 15, 3, 3, 30) for p in rand}
    fold = {p: i % a.folds for i, p in enumerate(pids)}
    fm = Chronos2(ctx=192)
    rows = []
    for k in range(a.folds):
        test = [p for p in pids if fold[p] == k]
        tr_obs = [(obs[q], split[q][0]) for q in pids if fold[q] != k]
        tr_rand = [(rand["R" + q], rsplit["R" + q][0]) for q in pids if fold[q] != k]
        models = {
            "chronos2_zeroshot": fm,
            "lgbm_obs": LGBMQuantile(tune=True).fit(tr_obs, H, scen),
            "lgbm_rand": LGBMQuantile(tune=True).fit(tr_obs + tr_rand, H, scen),
            "lgbm_mono_obs": LGBMQuantile(tune=True, monotone=True).fit(tr_obs, H, scen),
            "lgbm_mono_rand": LGBMQuantile(tune=True, monotone=True).fit(tr_obs + tr_rand, H, scen),
        }
        for p in test:
            ps = obs[p]
            o = valid_origins(ps, split[p][2], 192, H, 1)
            o = o[np.linspace(0, len(o) - 1, min(a.n_origins, len(o))).astype(int)]
            # 15-min index -> 5-min row index of the origin reading
            o5 = [int((ps.t[i] - pd.Timestamp("2026-01-01")).total_seconds() // 300) for i in o]
            t_eff = {(kind, j): true_effect(a.obs, p, o5[j], kind, amt) for kind, amt in (("carbs", 40.0), ("bolus", 3.0))
                     for j in range(len(o))}
            for name, m in models.items():
                base = m.predict(ps, o, H, scen)[..., med]
                for kind, amt in (("carbs", 40.0), ("bolus", 3.0)):
                    eff = m.predict(_perturbed(ps, o, kind, amt), o, H, scen)[..., med] - base
                    for j in range(len(o)):
                        for hm, hi in ((30, 2), (60, 4), (120, 8)):
                            rows.append(dict(patient=p, model=name, input=kind, horizon_min=hm,
                                             predicted=float(eff[j, hi - 1]), true=t_eff[(kind, j)][hm]))
        print("fold", k, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    df["abs_err"] = (df.predicted - df.true).abs()
    df["sign_ok"] = np.sign(df.predicted) == np.sign(df.true)
    print(df.groupby(["model", "input", "horizon_min"]).agg(true=("true", "mean"), pred=("predicted", "mean"),
          mae=("abs_err", "mean"), sign_ok=("sign_ok", "mean")).round(2).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "audit"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--randomized", action="store_true")
    ap.add_argument("--obs", default="data/hov_obs")
    ap.add_argument("--rand", default="data/hov_rand")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--n_origins", type=int, default=12)
    ap.add_argument("--scenario", default="C4_announced")
    ap.add_argument("--si_scale", type=float, default=1.0)
    ap.add_argument("--egp_scale", type=float, default=1.0)
    ap.add_argument("--cv_scale", type=float, default=1.0)
    ap.add_argument("--miss_p", type=float, default=0.0)
    ap.add_argument("--carb_err", type=float, default=0.2)
    a = ap.parse_args(argv)
    {"make": make, "audit": audit}[a.cmd](a)


if __name__ == "__main__":
    main()

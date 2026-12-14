"""In-silico experiments with the UVA/Padova-type simulator (simglucose, Xie 2018).

1. simulate_cohort : virtual T1D patients under a basal-bolus regimen with imperfect carb counting,
   written in the HUPA-UCM CSV format (5-min CGM, GuardianRT sensor model) plus the noise-free
   blood glucose. Ground truth is available at every 5-min step, which HUPA-UCM lacks.
2. leakage_decomposition : on simulated data, separates the two ways 15->5-min linear interpolation
   inflates accuracy: (a) target leakage (scoring against interpolated values) and (b) context leakage
   (the input window already contains the next real reading).
3. interventional_pairs : paired factual / counterfactual simulations from the same physiological
   state (extra carbs or extra bolus), giving the TRUE glucose response that a covariate-aware
   forecaster should reproduce. Unlike perturbing observational data, this is not confounded.
"""
from __future__ import annotations

import copy
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

SAMPLE_MIN = 5


class MinuteScenario:
    """Meals keyed by integer minute from start. simglucose's CustomScenario only serves a meal when the
    clock equals the meal time exactly, so fractional-hour times are silently skipped; this avoids that.
    `extra` holds counterfactual meals added to one branch of a paired simulation."""

    def __init__(self, start_time, meals_min: dict):
        self.start_time = start_time
        self.meals = dict(meals_min)
        self.extra = {}

    def get_action(self, t):
        from simglucose.simulation.scenario import Action
        m = int(round((t - self.start_time).total_seconds() / 60))
        return Action(meal=self.meals.get(m, 0.0) + self.extra.get(m, 0.0))

    def reset(self):
        pass


def _make_env(name, seed, meals):
    from simglucose.actuator.pump import InsulinPump
    from simglucose.patient.t1dpatient import T1DPatient
    from simglucose.sensor.cgm import CGMSensor
    from simglucose.simulation.env import T1DSimEnv
    start = datetime(2024, 1, 1, 0, 0, 0)
    patient = T1DPatient.withName(name, seed=seed)
    sensor = CGMSensor.withName("GuardianRT", seed=seed)
    pump = InsulinPump.withName("Insulet")
    meals_min = {}
    for h, g in meals:  # meal start snapped to the 5-min grid
        m = int(round(h * 60 / SAMPLE_MIN)) * SAMPLE_MIN
        meals_min[m] = meals_min.get(m, 0.0) + g
    scen = MinuteScenario(start, meals_min)
    env = T1DSimEnv(patient, sensor, pump, scen)
    return env, start


def _patient_params(name):
    import simglucose
    d = os.path.dirname(simglucose.__file__)
    q = pd.read_csv(os.path.join(d, "params", "Quest.csv")).set_index("Name")
    v = pd.read_csv(os.path.join(d, "params", "vpatient_params.csv")).set_index("Name")
    basal = v.loc[name, "u2ss"] * v.loc[name, "BW"] / 6000.0  # U/min
    return float(q.loc[name, "CR"]), float(q.loc[name, "CF"]), basal


def meal_plan(days, rng):
    meals = []  # (hours from start, grams)
    for d in range(days):
        for hh, lo, hi in ((7.5, 30, 70), (13.5, 50, 100), (20.0, 40, 90)):
            meals.append((d * 24 + hh + rng.normal(0, 0.6), float(rng.uniform(lo, hi))))
        if rng.random() < 0.5:
            meals.append((d * 24 + rng.uniform(15.5, 17.5), float(rng.uniform(10, 30))))
    return sorted(meals)


class BasalBolus:
    """Open-loop therapy with realistic errors: carb-count error, dose error, sometimes missed or late boluses."""

    def __init__(self, cr, cf, basal, rng, target=120.0):
        self.cr, self.cf, self.basal, self.rng, self.target = cr, cf, basal, rng, target

    def bolus_for(self, carbs, bg):
        if carbs <= 0:
            return 0.0
        if self.rng.random() < 0.08:  # missed bolus
            return 0.0
        est = carbs * self.rng.lognormal(0, 0.25)
        corr = max(0.0, (bg - 150) / self.cf) if bg > 150 else 0.0
        return max(0.0, (est / self.cr + corr) * self.rng.lognormal(0, 0.15))


def probe_plan(days, rng, rate_per_day=3.0):
    """Randomized 'probe' inputs drawn independently of the glucose state (interventional training data):
    unbolused snacks and standalone boluses at random times. Returns {step: (carbs_g, bolus_U)}."""
    n = int(days * 1440 / SAMPLE_MIN)
    probes = {}
    for k in np.flatnonzero(rng.random(n) < rate_per_day / (1440 / SAMPLE_MIN)):
        if rng.random() < 0.5:
            probes[int(k)] = (float(rng.uniform(10, 40)), 0.0)
        else:
            probes[int(k)] = (0.0, float(rng.uniform(0.3, 1.5)))
    return probes


def simulate_patient(name, days=14, seed=0, randomized=False):
    rng = np.random.default_rng(seed)
    meals = meal_plan(days, rng)
    probes = probe_plan(days, rng) if randomized else {}
    for k, (cg, _) in probes.items():  # probe snacks enter the meal scenario
        if cg > 0:
            meals.append((k * SAMPLE_MIN / 60.0, cg))
    env, start = _make_env(name, seed, meals)
    cr, cf, basal = _patient_params(name)
    ctl = BasalBolus(cr, cf, basal * rng.lognormal(0, 0.1), rng)
    from simglucose.controller.base import Action
    obs, _, _, info = env.reset()
    n = int(days * 1440 / SAMPLE_MIN)
    meal_steps = {int(round(h * 60 / SAMPLE_MIN)): g for h, g in meals}
    rows = []
    probe_bolus = {k: b for k, (c, b) in probes.items() if b > 0}
    probe_carb_steps = {k for k, (c, b) in probes.items() if c > 0}
    for k in range(n):
        carbs = meal_steps.get(k, 0.0)
        bg = info.get("bg", obs.CGM) if isinstance(info, dict) else obs.CGM
        meal_part = carbs - (probes[k][0] if k in probe_carb_steps else 0.0)
        bolus = ctl.bolus_for(meal_part, obs.CGM) if meal_part > 0 else 0.0
        if randomized and bolus > 0:  # random bolus timing error (-20..+30 min) breaks meal/bolus collinearity
            shift = int(rng.integers(-4, 7))
            if shift != 0:
                probe_bolus[k + shift] = probe_bolus.get(k + shift, 0.0) + bolus
                bolus = 0.0
        bolus += probe_bolus.get(k, 0.0)
        act = Action(basal=ctl.basal, bolus=bolus / SAMPLE_MIN)
        rows.append(dict(time=start + timedelta(minutes=k * SAMPLE_MIN), glucose=float(obs.CGM),
                         true_bg=float(env.patient.observation.Gsub), basal_rate=ctl.basal * SAMPLE_MIN,
                         bolus_volume_delivered=bolus, carb_input=carbs / 10.0))
        obs, _, done, info = env.step(act)
        if done:  # simulator terminates on extreme BG: stop the record there
            break
    df = pd.DataFrame(rows)
    df["calories"], df["heart_rate"], df["steps"] = 0.0, 70.0, 0.0
    return df, env


def simulate_cohort(out_dir, names=None, days=14, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    if names is None:
        names = [f"adult#{i:03d}" for i in range(1, 11)] + [f"adolescent#{i:03d}" for i in range(1, 11)]
    for j, nm in enumerate(names):
        df, _ = simulate_patient(nm, days, seed + j)
        pid = f"SIM{j + 1:04d}P"
        out = df.copy()
        out["time"] = out["time"].dt.strftime("%Y-%m-%dT%H:%M:%S")
        cols = ["time", "glucose", "calories", "heart_rate", "steps", "basal_rate", "bolus_volume_delivered", "carb_input"]
        out[cols].to_csv(os.path.join(out_dir, pid + ".csv"), sep=";", index=False)
        out[["time", "true_bg"]].to_csv(os.path.join(out_dir, pid + ".truth"), sep=";", index=False)
    return names


def interpolate_like_hupa(g5: np.ndarray, phase: int = 0) -> np.ndarray:
    """Keep every 3rd 5-min reading and linearly interpolate the rest (HUPA-UCM preprocessing)."""
    idx = np.arange(len(g5))
    knots = idx[(idx - phase) % 3 == 0]
    return np.interp(idx, knots, g5[knots])

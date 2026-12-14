"""In-silico predictive low-glucose suspend (PLGS) replicated in a second simulator: the Hovorka (Cambridge) model.

Same design as plgs_sim.py (arms, alarm, conformal start and online update, suspension rules, run-in, outcomes),
with the UVA/Padova environment replaced by the Hovorka model of the TSFM repository (hovorka.py, copied from the TSFM repository: 1-min
Euler, log-normal inter-subject variability, model-consistent carbohydrate ratio and correction factor). 30 virtual
adults; CGM = interstitial glucose + Gaussian noise (SD 6 mg/dL) every 5 min, clipped to 40-400 mg/dL. Meals and
basal-bolus therapy with errors follow uva_sim.py (meal_plan, BasalBolus, copied below). No reactive rescue
carbohydrate, as in the UVA/Padova study. Outcomes on noise-free interstitial glucose.

PYTHONPATH=. python plgs_hovorka.py <hupa Raw_Data> <out dir> [--patients 0-29]
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

import context_v2 as C
import evaluate as E
import rag_lib as R
from prep import interp_short

ap = argparse.ArgumentParser()
ap.add_argument("raw")
ap.add_argument("out")
ap.add_argument("--patients", default="0-29")
ap.add_argument("--hist_days", type=float, default=3)
ap.add_argument("--test_days", type=float, default=5)
ap.add_argument("--fold", type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(1)
from types import SimpleNamespace  # noqa: E402
from collections import namedtuple  # noqa: E402
import hovorka as HOV  # noqa: E402

Action = namedtuple("Action", ["basal", "bolus"])  # basal and bolus in U/min over one 5-min step


class SIM:  # the parts of hypotsfm/sim.py used here
    SAMPLE_MIN = 5

    @staticmethod
    def meal_plan(days, rng):
        meals = []  # (hours from start, grams)
        for d in range(days):
            for hh, lo, hi in ((7.5, 30, 70), (13.5, 50, 100), (20.0, 40, 90)):
                meals.append((d * 24 + hh + rng.normal(0, 0.6), float(rng.uniform(lo, hi))))
            if rng.random() < 0.5:
                meals.append((d * 24 + rng.uniform(15.5, 17.5), float(rng.uniform(10, 30))))
        return sorted(meals)


class BasalBolus:
    """Open-loop therapy with realistic errors (uva_sim.py): carb-count error, dose error, missed boluses."""

    def __init__(self, cr, cf, basal, rng, target=120.0):
        self.cr, self.cf, self.basal, self.rng, self.target = cr, cf, basal, rng, target

    def bolus_for(self, carbs, bg):
        if carbs <= 0:
            return 0.0
        if self.rng.random() < 0.08:
            return 0.0
        est = carbs * self.rng.lognormal(0, 0.25)
        corr = max(0.0, (bg - 150) / self.cf) if bg > 150 else 0.0
        return max(0.0, (est / self.cr + corr) * self.rng.lognormal(0, 0.15))


class HovEnv:
    """Hovorka patient behind the interface run() uses (CGM_hist, patient.observation.Gsub, step(Action))."""

    def __init__(self, pat, meal_steps, seed, noise_sd=6.0):
        self.pat, self.x, self.k, self.meals = pat, pat.x.copy(), 0, meal_steps
        self.rng, self.noise_sd = np.random.default_rng(seed), noise_sd
        self.patient = SimpleNamespace(observation=SimpleNamespace(Gsub=pat.glucose(self.x)))

    def _cgm(self):
        return float(np.clip(self.pat.glucose(self.x) + self.rng.normal(0, self.noise_sd), 40, 400))

    def reset(self):
        return SimpleNamespace(CGM=self._cgm()), 0, False, {}

    def step(self, action):
        carbs = self.meals.get(self.k, 0.0)
        for m in range(SIM.SAMPLE_MIN):  # basal U/min -> U/h; bolus delivered in the first minute
            self.x = self.pat.step(self.x, action.basal * 60.0, action.bolus * SIM.SAMPLE_MIN if m == 0 else 0.0,
                                   carbs if m == 0 else 0.0)
        self.k += 1
        g = self.pat.glucose(self.x)
        self.patient.observation.Gsub = g
        return SimpleNamespace(CGM=self._cgm()), 0, (g < 10 or g > 600), {}

os.makedirs(a.out, exist_ok=True)
OUT = "../results/context_causal"
NAMES = [f"hovorka#{i:03d}" for i in range(30)]
lo_, hi_ = map(int, a.patients.split("-"))
J = 5  # 30-min horizon index
HSTEP = J + 1
ARMS = ["none", "uls_fixed", "linear", "cgm", "memory"]

# ---------------------------------------------------------------- HUPA-UCM side: scales, pool, models, thresholds
pats = C.load_hupa("../data/hupa", 28, a.raw)
T = C.make_table(pats)
sc = C.scales(T)
keys_all = C.event_keys(T, sc)
z = np.load(f"{OUT}/hupa_f{a.fold}_idx.npz")
cal, tr, ymu, ysd = z["cal"], z["tr"], z["ymu"], z["ysd"]
held = np.isin(T["pid"], np.unique(T["pid"][z["te"]]))
okf = ~np.isnan(T["F"]).any(1)
pool = np.where(~held & okf)[0]
POOL_K = torch.from_numpy(keys_all[pool])
POOL_V = (T["F"][pool] - T["X"][pool][:, -1:]).astype(np.float32)
m_cgm = R.Base(ctx_dim=0, in_dim=1)
m_cgm.load_state_dict(torch.load(f"{OUT}/hupa_f{a.fold}_cgm_pt_s0.pt", weights_only=False))
m_mem = R.RAG(ctx_dim=384, in_dim=1)
m_mem.load_state_dict(torch.load(f"{OUT}/hupa_f{a.fold}_rag_text_pt_s0.pt", weights_only=False))
m_cgm.eval(), m_mem.eval()
from sentence_transformers import SentenceTransformer  # noqa: E402
ENC = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
EMB = {}


def proj(g_hist, minutes):
    """Current reading and least-squares slope of the readings at t-15..t min, projected ahead (causal)."""
    k = np.arange(len(g_hist))
    ok = ~np.isnan(g_hist)
    cur = g_hist[-1]
    slope = np.polyfit(5.0 * k[ok], g_hist[ok], 1)[0] if ok.sum() >= 2 else 0.0
    return cur, cur + slope * minutes


# pooled starting thresholds from the HUPA-UCM fold calibration windows (low outcomes at 30 min)
yc = T["Y"][cal, J]
lowc = ~np.isnan(yc) & (yc < 70)
GI = {p: interp_short(pats[p][0]) for p in pats}
cal_lin = np.array([proj(pats[p][0][max(t - 3, 0): t + 1], 30)[1] for p, t in zip(T["pid"][cal], T["t"][cal])])
TH_POOL = {"linear": E.crc_threshold(cal_lin[lowc]),
           "cgm": E.crc_threshold(np.load(f"{OUT}/hupa_f{a.fold}_cgm_pt_s0_cal.npy")[lowc, J]),
           "memory": E.crc_threshold(np.load(f"{OUT}/hupa_f{a.fold}_rag_text_pt_s0_cal.npy")[lowc, J])}
print("pooled thresholds", {k: round(v, 1) for k, v in TH_POOL.items()}, flush=True)


# ---------------------------------------------------------------- online state of one simulated patient
class State:
    """Glucose and event series built online; feature rows and personal memory as in context_v2."""

    def __init__(self):
        self.g, self.bolus, self.basal, self.carbs = [], [], [], []
        self.iob = self.cob = 0.0
        self.last_meal = self.last_bolus = None
        self.ev = []
        self.mem_t, self.mem_k, self.mem_v = [], [], []
        self.next_mem = R.L - 1
        self.kH, self.kC = np.exp(-np.log(2) / C.HALF_IOB), np.exp(-np.log(2) / C.HALF_COB)

    def add(self, g, bolus, basal, carbs):
        k = len(self.g)
        self.g.append(g); self.bolus.append(bolus); self.basal.append(basal); self.carbs.append(carbs)
        self.iob = self.iob * self.kH + bolus + basal
        self.cob = self.cob * self.kC + carbs
        if carbs > 0:
            self.last_meal = k
        if bolus > 0:
            self.last_bolus = k
        sm = 360.0 if self.last_meal is None else min(k - self.last_meal, 72) * 5.0
        sb = 360.0 if self.last_bolus is None else min(k - self.last_bolus, 72) * 5.0
        self.ev.append([self.iob, self.cob, sm, sb, 0.0, 70.0])

    def snapshot(self):
        return (len(self.g), self.iob, self.cob, self.last_meal, self.last_bolus)

    def restore(self, snap):
        n, self.iob, self.cob, self.last_meal, self.last_bolus = snap
        for lst in (self.g, self.bolus, self.basal, self.carbs, self.ev):
            del lst[n:]

    def row(self, k):
        g = np.asarray(self.g, np.float32)
        X = g[k - R.L + 1: k + 1][None, :]
        w = g[max(k - 35, 0): k + 1]
        ctx = np.array([[w.min(), w.max(), w.std()]], np.float32)
        tod = np.array([(5 * k) % 1440], np.int16)
        return {"X": X, "tod": tod, "ctx": ctx, "e": np.asarray([self.ev[k]], np.float32)}

    def grow_memory(self, now):
        """Add windows whose 60-min future is known and that ended >= 2 h before `now` (t + GAP <= now)."""
        g = np.asarray(self.g, np.float32)
        while self.next_mem + R.GAP <= now:
            t = self.next_mem
            Tr = self.row(t)
            self.mem_t.append(t)
            self.mem_k.append(C.event_keys(Tr, sc)[0])
            self.mem_v.append(g[t + 1: t + R.H + 1] - g[t])
            self.next_mem += 1


def forecasts(st, k):
    """30-min forecasts of the CGM-only and memory + context models at step k."""
    Tr = st.row(k)
    last = Tr["X"][:, -1]
    xn = torch.from_numpy(((Tr["X"] - 140.0) / 50.0)[..., None].astype(np.float32))
    with torch.no_grad():
        pc = m_cgm(xn).numpy()[0] * ysd + ymu + last[0]
        q = torch.from_numpy(C.event_keys(Tr, sc))
        d = ((q ** 2).sum(1, keepdim=True) + (POOL_K ** 2).sum(1)[None, :] - 2 * q @ POOL_K.T)[0]
        v, i = torch.topk(d, R.K_POP, largest=False)
        V = np.zeros((1, R.K_POP + R.K_PER, R.H), np.float32)
        D = np.zeros((1, R.K_POP + R.K_PER), np.float32)
        S = np.zeros((1, R.K_POP + R.K_PER), np.float32)
        M = np.zeros((1, R.K_POP + R.K_PER), bool)
        V[0, :R.K_POP], D[0, :R.K_POP], M[0, :R.K_POP] = POOL_V[i.numpy()], v.clamp_min(0).numpy(), True
        if st.mem_k:
            bank = torch.from_numpy(np.asarray(st.mem_k, np.float32))
            dd = ((q ** 2).sum(1, keepdim=True) + (bank ** 2).sum(1)[None, :] - 2 * q @ bank.T)[0]
            kk = min(R.K_PER, len(dd))
            v2, i2 = torch.topk(dd, kk, largest=False)
            mv = np.asarray(st.mem_v, np.float32)
            V[0, R.K_POP:R.K_POP + kk], D[0, R.K_POP:R.K_POP + kk] = mv[i2.numpy()], v2.clamp_min(0).numpy()
            S[0, R.K_POP:], M[0, R.K_POP:R.K_POP + kk] = 1.0, True
        s = C.sentences(Tr, sc)[0]
        if s not in EMB:
            EMB[s] = ENC.encode([s], normalize_embeddings=True)[0].astype(np.float32)
        nb = tuple(torch.from_numpy(x) for x in (V / 50.0, D, S, M))
        pm = m_mem(xn, nb, torch.from_numpy(EMB[s][None, :])).numpy()[0] * ysd + ymu + last[0]
    return float(pc[J]), float(pm[J])


def step_scores(st, k):
    g = np.asarray(st.g, np.float32)
    cur, lin30 = proj(g[k - 3: k + 1], 30)
    _, lin20 = proj(g[k - 3: k + 1], 20)
    pc, pm = forecasts(st, k)
    return {"uls_fixed": -1e9 if cur < 55 else lin20, "linear": lin30, "cgm": pc, "memory": pm}


# ---------------------------------------------------------------- simulation
def run(env, ctl, meal_steps, st, k0, n, arm, theta=None, hist=None, rows=None):
    """Advance `n` steps from step k0. Run-in (arm None): no suspension, scores recorded for calibration."""
    susp_count, rest = 0, 0
    pend = []  # (step outcome known, step issued, score, threshold)
    for k in range(k0, k0 + n):
        cgm = float(env.CGM_hist[-1])
        carbs = meal_steps.get(k, 0.0)
        bolus = ctl.bolus_for(carbs, cgm) if carbs > 0 else 0.0
        basal = ctl.basal
        sc_k = None
        if k >= R.L + 3 and arm != "none":
            snap = st.snapshot()
            st.add(cgm, bolus, basal * SIM.SAMPLE_MIN, carbs / 10.0)  # reading and planned insulin at step k
            st.grow_memory(k)
            sc_k = step_scores(st, k)
            st.restore(snap)
        alarm = False
        if arm not in (None, "none") and sc_k is not None:
            while pend and pend[0][0] <= k:  # online update for outcomes known at step k (CGM reading)
                _, ki, s_i, th_i = pend.pop(0)
                y_i = st.g[ki + HSTEP] if ki + HSTEP < len(st.g) else cgm
                if y_i < 70:
                    theta = float(np.clip(theta + E.ETA * (float(s_i >= th_i) - E.EPS), 40, 250))
            s = sc_k[arm]
            alarm = (s <= 55) if arm == "uls_fixed" else (s < theta)
            if arm != "uls_fixed":
                pend.append((k + HSTEP, k, s, theta))
        # suspension: at least 30 min, at most 2 h, then at least 30 min of basal
        if rest > 0:
            rest -= 1
            susp = False
        elif alarm or 0 < susp_count < 6:
            susp = True
            susp_count += 1
            if susp_count >= 24:
                susp_count, rest = 0, 6
        else:
            susp, susp_count = False, 0
        act_basal = 0.0 if susp else basal
        st.add(cgm, bolus, act_basal * SIM.SAMPLE_MIN, carbs / 10.0)
        bg = float(env.patient.observation.Gsub)
        if hist is not None:
            hist.append(dict(k=k, reading=cgm, bg=bg, **(sc_k or {})))
        if rows is not None:
            rows.append(dict(arm=arm, k=k, cgm=cgm, bg=bg, susp=susp, alarm=alarm, theta=theta))
        obs, _, done, info = env.step(Action(basal=act_basal, bolus=bolus / SIM.SAMPLE_MIN))
        env.CGM_hist.append(obs.CGM)
        if done:
            return False, theta
    return True, theta


def start_threshold(arm, hist_df, st):
    """Shrink the pooled start toward the patient's own run-in lows (30-min outcomes on the CGM readings)."""
    if arm == "uls_fixed":
        return None
    g = np.asarray(st.g)
    ks = hist_df.k.values
    ok = ks + HSTEP < len(g)
    y = g[ks[ok] + HSTEP]
    own = hist_df[arm].values[ok][y < 70]
    n = len(own)
    return TH_POOL[arm] if n == 0 else (n / (n + 20)) * E.crc_threshold(own) + (20 / (n + 20)) * TH_POOL[arm]


OUTC = []
for j in range(lo_, hi_ + 1):
    name, seed = NAMES[j], 2000 + j
    f_done = os.path.join(a.out, f"plgs_{j:02d}.csv")
    if os.path.exists(f_done):
        continue
    t0 = time.time()
    rng = np.random.default_rng(seed)
    days = a.hist_days + a.test_days
    meals = SIM.meal_plan(int(np.ceil(days)), rng)
    pat = HOV.Patient(np.random.default_rng(seed))
    meal_steps = {int(round(h * 60 / SIM.SAMPLE_MIN)): g for h, g in meals}
    env = HovEnv(pat, meal_steps, seed + 7)
    ctl = BasalBolus(pat.cr, pat.isf * HOV.MGDL, pat.basal / 60.0 * rng.lognormal(0, 0.1), rng)
    obs, _, _, info = env.reset()
    env.CGM_hist = [obs.CGM]
    st = State()
    nh, nt = int(a.hist_days * 288), int(a.test_days * 288)
    hist = []
    ok, _ = run(env, ctl, meal_steps, st, 0, nh, None, hist=hist)
    if not ok:
        print(name, "terminated in run-in", flush=True)
        continue
    hist_df = pd.DataFrame(hist).dropna(subset=["memory"])
    hist_df["name"], hist_df["patient"] = name, j
    hist_df.to_csv(os.path.join(a.out, f"runin_{j:02d}.csv"), index=False)
    rows = []
    for arm in ARMS:
        env_a, ctl_a, st_a = copy.deepcopy(env), copy.deepcopy(ctl), copy.deepcopy(st)
        th0 = start_threshold(arm, hist_df, st_a) if arm != "none" else None
        ok, _ = run(env_a, ctl_a, meal_steps, st_a, nh, nt, arm, theta=th0, rows=rows)
        if not ok:
            print(name, arm, "terminated", flush=True)
    R_ = pd.DataFrame(rows)
    R_["patient"], R_["name"] = j, name
    R_.to_csv(f_done, index=False)
    print(f"{name}: {time.time() - t0:.0f} s", flush=True)

"""Post-hoc analyses for the causal HUPA run: clinical metrics, per-patient safety, gated blending, history length.

Error grids
  Clarke (Clarke et al., Diabetes Care 1987) and Parkes consensus grid, type 1 (Parkes et al., Diabetes Care 2000);
  zone rules and boundary points as implemented in the methcomp package (methcomp.glucose, mg/dL).
"""
import numpy as np
from matplotlib.path import Path

import evaluate as E

# ---------------------------------------------------------------------------------------------- error grids
def clarke_zones(ref, pred):
    ref, pred = np.asarray(ref, float), np.asarray(pred, float)
    z = np.full(len(ref), 1)  # B
    zone_e = ((ref <= 70) & (pred >= 180)) | ((ref >= 180) & (pred <= 70))
    test_d = (pred >= 70) & (pred < 180)
    zone_d = ((ref < 70) & test_d) | ((ref > 240) & test_d)
    eq1 = (7 / 5) * (ref - 130)
    eq2 = ref + 110
    zone_c = ((ref >= 130) & (ref <= 180) & (pred < eq1)) | ((ref > 70) & (pred > 180) & (pred > eq2))
    are = np.abs(pred - ref) / np.maximum(ref, 1e-6) * 100
    zone_a = (are <= 20) | ((ref < 70) & (pred < 70))
    z[zone_e] = 4
    z[zone_d] = 3
    z[zone_c] = 2
    z[zone_a] = 0
    return z  # 0..4 = A..E


def _coef(x1, y1, x2, y2):
    return (y2 - y1) / (x2 - x1)


def _endx(x, y, maxy, c):
    return x + (maxy - y) / c


def _endy(x, y, maxx, c):
    return y + (maxx - x) * c


def parkes_zones_t1(ref, pred, mx=1000.0):
    ref, pred = np.asarray(ref, float), np.asarray(pred, float)
    ce, cdu, cdl = _coef(35, 155, 50, 550), _coef(80, 215, 125, 550), _coef(250, 40, 550, 150)
    ccu, ccl = _coef(70, 110, 260, 550), _coef(260, 130, 550, 250)
    cbu, cbl = _coef(280, 380, 430, 550), _coef(385, 300, 550, 450)
    polys = [
        (1, [0, 30, 140, 280, _endx(280, 380, mx, cbu), 0, 0], [50, 50, 170, 380, mx, mx, 50]),
        (1, [50, 50, 170, 385, mx, mx, 50], [0, 30, 145, 300, _endy(385, 300, mx, cbl), 0, 0]),
        (2, [0, 30, 50, 70, _endx(70, 110, mx, ccu), 0, 0], [60, 60, 80, 110, mx, mx, 60]),
        (2, [120, 120, 260, mx, mx, 120], [0, 30, 130, _endy(260, 130, mx, ccl), 0, 0]),
        (3, [0, 25, 50, 80, _endx(80, 215, mx, cdu), 0, 0], [100, 100, 125, 215, mx, mx, 100]),
        (3, [250, 250, mx, mx, 250], [0, 40, _endy(250, 40, mx, cdl), 0, 0]),
        (4, [0, 35, _endx(35, 155, mx, ce), 0, 0], [150, 155, mx, mx, 150]),
    ]
    z = np.zeros(len(ref), int)
    pts = np.stack([ref, pred], 1)
    for zone, xs, ys in polys:  # later polygons overwrite earlier ones, as in methcomp
        inside = Path(np.stack([xs, ys], 1)).contains_points(pts)
        z[inside] = zone
    return z


# ---------------------------------------------------------------------------------------------- clinical metrics
def time_lag(t, yhat, gi, h, max_shift=None):
    """Delay (min) at which the forecast trace best matches the observed series: the forecast issued at t for t+h is
    compared with the observed value at t+h-s, s = 0..h steps; lag = s* in minutes (0 = no lag, h = pure persistence)."""
    max_shift = h if max_shift is None else max_shift
    tgt = t + h
    best, bs = np.inf, 0
    for s in range(0, max_shift + 1):
        idx = tgt - s
        ok = (idx >= 0) & (idx < len(gi))
        obs = np.where(ok, gi[np.clip(idx, 0, len(gi) - 1)], np.nan)
        m = ~np.isnan(obs) & ~np.isnan(yhat)
        if m.sum() < 20:
            continue
        r = np.sqrt(np.mean((yhat[m] - obs[m]) ** 2))
        if r < best:
            best, bs = r, s
    return 5.0 * bs if np.isfinite(best) else np.nan


def alarm_lead_times(ts, alarm, gi, t0, t1, h):
    """Minutes from the first alarm (within the h + 30 min before onset) to the onset of each detected episode."""
    eps = E.episodes(gi, t0, t1)
    ats = np.sort(ts[alarm])
    out = []
    for on, off in eps:
        w = ats[(ats >= on - h - 6) & (ats <= on)]
        if len(w):
            out.append(5.0 * (on - w[0]))
    return out


# ---------------------------------------------------------------------------------------------- per-patient safety
def theta_per_patient(pc_pool_low, pc_own_low, k=20):
    """Offline CRC threshold shrunk toward the patient's own history: weight n_own / (n_own + k)."""
    th_pool = E.crc_threshold(pc_pool_low)
    if len(pc_own_low) == 0:
        return th_pool
    th_own = E.crc_threshold(pc_own_low)
    w = len(pc_own_low) / (len(pc_own_low) + k)
    return float(w * th_own + (1 - w) * th_pool)

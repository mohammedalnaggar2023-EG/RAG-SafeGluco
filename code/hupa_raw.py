"""HUPA-UCM glucose from the raw sensor files (causal), with events from the preprocessed files.

Why: the preprocessed HUPA-UCM files put glucose on a 5-min grid by linear interpolation between FreeStyle Libre
readings taken every 15 min. Each interpolated value mixes the previous reading with the NEXT one, so an input window
ending at an interpolated point already contains information from up to 15 min in the future. Here glucose comes only
from the raw sensor readings, placed on the same 5-min grid (empty slots stay NaN); an input window may end only at a
real reading, so its interior interpolation uses past readings only, and targets are real readings.

Patients without a CGM record (HUPA0009, HUPA0010: their preprocessed glucose interpolates sparse fingerstick values
over hours) are left out.
"""
import glob
import io
import os

import numpy as np
import pandas as pd

DT_FORMATS = ("%Y/%m/%d %H:%M", "%d/%m/%y %H:%M", "%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S")


def _parse_dt(s):
    s = s.astype(str).str.strip()
    best = None
    for fmt in DT_FORMATS:
        t = pd.to_datetime(s, format=fmt, errors="coerce")
        if best is None or t.notna().sum() > best.notna().sum():
            best = t
    return best


def read_libre(f):
    """FreeStyle Libre export: the 15-min 'historic' glucose readings (scans are left out)."""
    txt = open(f, encoding="utf-8-sig", errors="ignore").read().splitlines()
    hi = next((i for i, line in enumerate(txt[:6]) if "Hist" in line), None)
    if hi is None:
        return None
    sep = max([";", "\t", ","], key=txt[hi].count)
    d = pd.read_csv(io.StringIO("\n".join(txt[hi:])), sep=sep, on_bad_lines="skip", dtype=str, engine="python")
    d.columns = [c.strip().strip('"') for c in d.columns]
    hc = next(c for c in d.columns if "Hist" in c)
    tc = next(c for c in d.columns if c == "Hora" or "Sello de tiempo" in c)
    v = pd.to_numeric(d[hc].astype(str).str.replace(",", "."), errors="coerce")
    t = _parse_dt(d[tc])
    ok = v.notna() & t.notna()
    return pd.DataFrame({"time": t[ok].values, "gl": v[ok].values})


def read_medtronic(f):
    """Medtronic CareLink export: the 'Sensor Glucose (mg/dL)' column (5-min CGM)."""
    txt = open(f, encoding="utf-8", errors="ignore").read().splitlines()
    heads = [i for i, line in enumerate(txt) if line.startswith("Index;Date;Time")]
    out = []
    for j, hi in enumerate(heads):
        end = heads[j + 1] if j + 1 < len(heads) else len(txt)
        d = pd.read_csv(io.StringIO("\n".join(txt[hi:end])), sep=";", on_bad_lines="skip", dtype=str)
        sc = [c for c in d.columns if c.startswith("Sensor Glucose")]
        if not sc:
            continue
        v = pd.to_numeric(d[sc[0]].str.replace(",", "."), errors="coerce")
        t = pd.to_datetime(d["Date"] + " " + d["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
        ok = v.notna() & t.notna()
        out.append(pd.DataFrame({"time": t[ok].values, "gl": v[ok].values}))
    return pd.concat(out) if out else None


def raw_cgm(raw_dir, pid, t_lo, t_hi):
    """All CGM sources of one patient within [t_lo, t_hi]; returns {source: DataFrame(time, gl)}."""
    base = os.path.join(raw_dir, f"HUPA{pid:04d}P")
    src = {}
    lib = [read_libre(f) for f in glob.glob(base + "/free_style_sensor/*.csv")]
    lib = [x for x in lib if x is not None and len(x)]
    if lib:
        src["libre"] = pd.concat(lib)
    for f in glob.glob(base + "/medtronic_insulin_pump/*.csv"):
        x = read_medtronic(f)
        if x is not None and len(x):
            src["medtronic"] = x
    out = {}
    for k, s in src.items():
        s = s.drop_duplicates("time").sort_values("time")
        s = s[(s.time >= t_lo) & (s.time <= t_hi)]
        if len(s) >= 50:
            out[k] = s.reset_index(drop=True)
    return out


def choose_source(srcs, pre_time, pre_gl):
    """Source closest to the preprocessed series (median absolute difference at the raw reading times)."""
    best = None
    tg = (pre_time - pre_time.min()).dt.total_seconds().values
    for k, s in srcs.items():
        tt = (s.time - pre_time.min()).dt.total_seconds().values
        mad = float(np.median(np.abs(np.interp(tt, tg, pre_gl) - s.gl.values)))
        if best is None or mad < best[1]:
            best = (k, mad)
    return best

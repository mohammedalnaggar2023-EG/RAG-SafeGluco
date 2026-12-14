#!/usr/bin/env python3
"""Check HUPA-UCM (or any 5-min CGM table) for glucose that was interpolated between sparser real readings.

Usage:
  python check_hupa_leakage.py --preprocessed <folder with HUPA*P.csv> [--raw <Raw_Data folder>] [--out report.csv]

For each patient it reports
  frac_interpolated   share of points that lie exactly on the straight line between their two neighbours
                      (real CGM with integer mg/dL values rarely does this; linear interpolation always does)
  raw_cgm_source      the CGM file found in the raw data (libre = 15-min FreeStyle Libre history, medtronic = 5-min
                      sensor), or none when the record holds no CGM at all
  raw_step_min        median minutes between raw CGM readings
A 5-min series built from 15-min readings carries, at every interpolated point, part of the NEXT real reading:
an input window ending there contains up to 15 min of future glucose. Forecasts should be issued only at real
readings and scored only against real readings (see hupa_raw.py and context_v2.py --raw_glucose).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def frac_interpolated(g, tol=1e-3):
    g = np.asarray(g, float)
    d2 = np.abs(g[2:] - 2 * g[1:-1] + g[:-2])
    d2 = d2[~np.isnan(d2)]
    return float(np.mean(d2 < tol)) if len(d2) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preprocessed", required=True)
    ap.add_argument("--raw", default="")
    ap.add_argument("--out", default="hupa_leakage_report.csv")
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.preprocessed, "HUPA*P.csv"))):
        d = pd.read_csv(f, sep=None, engine="python")
        d.columns = [c.strip().lower() for c in d.columns]
        gcol = next(c for c in d.columns if "glucose" in c)
        tcol = next(c for c in d.columns if "time" in c)
        pid = int("".join(ch for ch in os.path.basename(f) if ch.isdigit()))
        r = dict(patient=f"HUPA{pid:04d}P", points=len(d), frac_interpolated=round(frac_interpolated(d[gcol].values), 3))
        if a.raw:
            import hupa_raw
            t = pd.to_datetime(d[tcol])
            srcs = hupa_raw.raw_cgm(a.raw, pid, t.min() - pd.Timedelta(minutes=20), t.max() + pd.Timedelta(minutes=20))
            if srcs:
                name, mad = hupa_raw.choose_source(srcs, t, d[gcol].values)
                s = srcs[name]
                r.update(raw_cgm_source=name, raw_readings=len(s), raw_step_min=float(s.time.diff().dt.total_seconds().median() / 60),
                         median_abs_diff_mgdl=round(mad, 2))
            else:
                r.update(raw_cgm_source="none", raw_readings=0, raw_step_min=np.nan, median_abs_diff_mgdl=np.nan)
        rows.append(r)
    rep = pd.DataFrame(rows)
    rep.to_csv(a.out, index=False)
    print(rep.to_string(index=False))
    print(f"\n{(rep.frac_interpolated > 0.5).sum()} of {len(rep)} records have more than half of their points interpolated.")
    if "raw_cgm_source" in rep:
        print(f"{(rep.raw_cgm_source == 'none').sum()} records have no CGM in the raw files.")


if __name__ == "__main__":
    main()

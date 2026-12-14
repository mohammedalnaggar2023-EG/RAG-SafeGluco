"""Builds the OhioT1DM records as distributed within MetaboNet (training split), for ohio_external.py (README step 20).

OhioT1DM participants (12; source_file "OhioT1DM") are not in the HUPA-UCM training data, so the HUPA-UCM models can be
applied to them unchanged. The whole record is kept (no 28-day cap); everything but the last 10 days is history.

Original description of the MetaboNet builder:

Reads MetaboNet test.parquet, removes the HUPA-UCM records, keeps each subject's first 28 days from the first CGM
reading if the record spans >= 7 days with >= 60% CGM coverage, and builds the same event channels as context_v2.py
(insulin on board from all delivered insulin, carbohydrates on board, time since the last meal and bolus, 30-min steps,
heart rate). Writes (pats, META) to a pickle for metabonet_external.py.

python metabonet_prepare.py --parquet ../data/metabonet/test.parquet --out ../data/metabonet/pats_test28.pkl
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import context_v2 as C
from prep import grid_series

ap = argparse.ArgumentParser()
ap.add_argument("--parquet_glob", default="../data/metabonet_train/train_part*.parquet")
ap.add_argument("--out", default="../data/metabonet/pats_ohio.pkl")
ap.add_argument("--max_days", type=int, default=400)
ap.add_argument("--min_days", type=int, default=7, help="keep records whose window spans at least this many days")
a = ap.parse_args()

cols = ["id", "source_file", "date", "CGM", "insulin", "bolus", "carbs", "steps", "heartrate", "cgm_device"]
import glob
import pyarrow as pa
import pyarrow.compute as pc
parts = []
for f in sorted(glob.glob(a.parquet_glob)):
    pf = pq.ParquetFile(f)
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols)
        t = t.filter(pc.equal(pc.cast(t.column("source_file"), pa.string()), "OhioT1DM"))
        if t.num_rows:
            parts.append(t)
t = pa.concat_tables(parts)
d = pd.DataFrame({c: (t.column(c).cast("float32").to_pandas() if c in ("CGM", "insulin", "bolus", "carbs", "steps", "heartrate")
                      else t.column(c).cast(pa.string()).to_pandas() if c in ("id", "source_file", "cgm_device")
                      else t.column(c).to_pandas()) for c in cols})
del t
d["sid"] = d.source_file.astype(str) + ":" + d["id"].astype(str)
pats, meta = {}, []
for sid, x in d.groupby("sid", sort=True, observed=True):
    x = x.sort_values("date")
    xg = x.dropna(subset=["CGM"])
    if len(xg) < 288 * min(a.min_days, 7):
        continue
    start = xg.date.min()
    x = x[(x.date >= start) & (x.date < start + pd.Timedelta(days=a.max_days))]
    xg = x.dropna(subset=["CGM"]).rename(columns={"date": "time", "CGM": "gl"})
    g, tod = grid_series(xg)
    n = len(g)
    cov = np.isfinite(g).mean()
    if cov < 0.6 or n < 288 * a.min_days:
        continue
    kk = np.round((x.date - start).dt.total_seconds().values / 300).astype(int)
    keep = (kk >= 0) & (kk < n)
    xx, kk = x[keep], kk[keep]
    ins, bol, carbs = C.on_grid(xx, kk, n, "insulin"), C.on_grid(xx, kk, n, "bolus"), C.on_grid(xx, kk, n, "carbs")
    steps = C.on_grid(xx, kk, n, "steps")
    hr = pd.Series(C.on_grid(xx, kk, n, "heartrate", "mean")).replace(0, np.nan).ffill(limit=6).fillna(0).values
    ev = {"iob": C.decay(ins, C.HALF_IOB), "cob": C.decay(carbs, C.HALF_COB), "since_meal": C.since(carbs),
          "since_bolus": C.since(bol), "steps30": pd.Series(steps).rolling(6, min_periods=1).sum().values, "hr": hr}
    pid = 900000 + len(pats)
    pats[pid] = (g, tod, ev, {"carbs": carbs, "bolus": bol})
    meta.append(dict(pid=pid, sid=sid, source=sid.split(":")[0], days=n / 288, cgm_cov=cov,
                     carbs_per_day=(carbs > 0).sum() / (n / 288), bolus_per_day=(bol > 0).sum() / (n / 288),
                     device=str(x.cgm_device.dropna().iloc[0]) if x.cgm_device.notna().any() else ""))
META = pd.DataFrame(meta)
print(len(pats), "subjects")
print(META.groupby("source").size().to_string())
pickle.dump((pats, META), open(a.out, "wb"))

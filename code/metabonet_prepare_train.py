"""Builds MetaboNet training records from the official train split (README step 11c).

Same rules as metabonet_prepare.py (first 28 days from the first CGM reading, records spanning >= 7 days with >= 60%
CGM coverage, the same event channels), applied to train.parquet. Records from HUPA-UCM (our development cohort) and
from the people whose records MetaboNet splits across train and test (subject_split_across_traintest) are left out, so
that no test person is seen in training. The train file is read in parts (column subsets written by
split_metabonet_train.py) to fit in memory.

python metabonet_prepare_train.py --parts "../data/metabonet_train/train_part*.parquet" --test ../data/metabonet/test.parquet \
    --out ../data/metabonet/pats_train28.pkl
"""
import argparse
import glob
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import context_v2 as C
from prep import grid_series

ap = argparse.ArgumentParser()
ap.add_argument("--parts", default="../data/metabonet_train/train_part*.parquet")
ap.add_argument("--test", default="../data/metabonet/test.parquet")
ap.add_argument("--out", default="../data/metabonet/pats_train28.pkl")
ap.add_argument("--max_days", type=int, default=28)
ap.add_argument("--min_days", type=int, default=7)
a = ap.parse_args()
parts = sorted(glob.glob(a.parts))
NUM = ("CGM", "insulin", "bolus", "carbs", "steps", "heartrate")

# test people (cohort:id), to be kept out of training
tt = pq.read_table(a.test, columns=["id", "source_file"], read_dictionary=["id", "source_file"])
test_sids = set((tt["source_file"].to_pandas().astype(str) + ":" + tt["id"].to_pandas().astype(str)).unique())
del tt

# pass 1: first CGM reading and split flag of every train person


def sid_codes(t):
    """Integer code per row and the cohort:id name of each code, without building a string per row."""
    src, pid = t["source_file"].combine_chunks(), t["id"].combine_chunks()
    sc, ic = src.indices.to_numpy(zero_copy_only=False), pid.indices.to_numpy(zero_copy_only=False)
    code = sc.astype(np.int64) * (len(pid.dictionary) + 1) + ic
    u = np.unique(code)
    sd, idd = src.dictionary.to_pylist(), pid.dictionary.to_pylist()
    names = {int(c): f"{sd[c // (len(idd) + 1)]}:{idd[c % (len(idd) + 1)]}" for c in u}
    return code, names


first, split = {}, set()
for f in parts:
    t = pq.read_table(f, columns=["id", "source_file", "date", "CGM", "subject_split_across_traintest"],
                      read_dictionary=["id", "source_file"])
    code, names = sid_codes(t)
    d = pd.DataFrame({"code": code, "date": t["date"].to_pandas(), "cgm": t["CGM"].to_pandas(),
                      "split": t["subject_split_across_traintest"].to_pandas()})
    del t
    split |= {names[c] for c in np.unique(d.loc[d.split.fillna(False).astype(bool), "code"])}
    s = d.dropna(subset=["cgm"]).groupby("code").date.min()
    for c, v in s.items():
        k = names[c]
        first[k] = min(first.get(k, v), v)
    del d
keep = {k: v for k, v in first.items() if not k.startswith("HUPA-UCM:") and k not in split and k not in test_sids}
print(f"{len(first)} train people with CGM; {len(split)} split across train/test; "
      f"{sum(k.startswith('HUPA-UCM:') for k in first)} HUPA-UCM; {len(keep)} kept before eligibility", flush=True)

# pass 2: rows inside each kept person's first max_days
cols = ["id", "source_file", "date", "CGM", "insulin", "bolus", "carbs", "steps", "heartrate", "cgm_device"]
chunks = []
start = pd.Series(keep)
for f in parts:
    kept = 0
    for b in pq.ParquetFile(f, read_dictionary=["id", "source_file"]).iter_batches(batch_size=1_000_000, columns=cols):
        t = pa.Table.from_batches([b])
        code, names = sid_codes(t)
        want = np.array([c for c, k in names.items() if k in start.index], np.int64)
        m = np.isin(code, want)
        if not m.any():
            continue
        t = t.filter(pa.array(m))
        code = code[m]
        d = pd.DataFrame({c: (t.column(c).cast("float32").to_pandas() if c in NUM else t.column(c).to_pandas())
                          for c in cols if c not in ("id", "source_file", "cgm_device")})
        d["cgm_device"] = t.column("cgm_device").cast(pa.string()).to_pandas().astype("category")
        del t
        d["sid"] = pd.Categorical([names[c] for c in code], categories=start.index)
        s0 = d.sid.map(start).astype("datetime64[ns]")
        d = d[(d.date >= s0.values) & (d.date < (s0 + pd.Timedelta(days=a.max_days)).values)]
        chunks.append(d)
        kept += len(d)
    print(f"{f.split('/')[-1]}: {kept} rows kept", flush=True)
d = pd.concat(chunks, ignore_index=True)
del chunks

pats, meta = {}, []
for sid, x in d.groupby("sid", sort=True, observed=True):
    x = x.sort_values("date")
    xg = x.dropna(subset=["CGM"]).rename(columns={"date": "time", "CGM": "gl"})
    if len(xg) < 288 * min(a.min_days, 7):
        continue
    g, tod = grid_series(xg)
    n = len(g)
    cov = np.isfinite(g).mean()
    if cov < 0.6 or n < 288 * a.min_days:
        continue
    st = xg.time.min()
    kk = np.round((x.date - st).dt.total_seconds().values / 300).astype(int)
    ok = (kk >= 0) & (kk < n)
    xx, kk = x[ok], kk[ok]
    ins, bol, carbs = C.on_grid(xx, kk, n, "insulin"), C.on_grid(xx, kk, n, "bolus"), C.on_grid(xx, kk, n, "carbs")
    steps = C.on_grid(xx, kk, n, "steps")
    hr = pd.Series(C.on_grid(xx, kk, n, "heartrate", "mean")).replace(0, np.nan).ffill(limit=6).fillna(0).values
    ev = {"iob": C.decay(ins, C.HALF_IOB), "cob": C.decay(carbs, C.HALF_COB), "since_meal": C.since(carbs),
          "since_bolus": C.since(bol), "steps30": pd.Series(steps).rolling(6, min_periods=1).sum().values, "hr": hr}
    pid = 200000 + len(pats)
    pats[pid] = (g.astype(np.float32), tod, {k: np.asarray(v, np.float32) for k, v in ev.items()},
                 {"carbs": carbs.astype(np.float32), "bolus": bol.astype(np.float32)})
    meta.append(dict(pid=pid, sid=sid, source=sid.split(":")[0], days=n / 288, cgm_cov=cov,
                     carbs_per_day=(carbs > 0).sum() / (n / 288), bolus_per_day=(bol > 0).sum() / (n / 288),
                     device=str(x.cgm_device.dropna().iloc[0]) if x.cgm_device.notna().any() else ""))
META = pd.DataFrame(meta)
assert not set(META.sid) & test_sids, "a test person is in the training records"
print(len(pats), "eligible train people")
print(META.groupby("source").size().to_string())
pickle.dump((pats, META), open(a.out, "wb"))

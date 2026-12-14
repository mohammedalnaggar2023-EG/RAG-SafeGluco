#!/usr/bin/env python3
"""Stage 1: windows, retrieved episodes, and context features for every query window.

Weinstock: queries are all windows (train/val/cal/test) of all patients. Population memory = development
patients' training-period windows (train/val/cal), used leave-patient-out. Personal memory = the query
patient's own windows of any block whose future is complete and which end at least 2 h before the query.
D1NAMO: population memory = the same Weinstock development memory; personal memory = the patient's own past.
"""
import argparse
import time

import numpy as np
import pandas as pd

import rag_lib as R


def sh_bucket(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 3
    return 0 if v == 0 else 1 if v <= 2 else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    a = ap.parse_args()
    pats, dev = R.load(f"{a.data}/weinstock.npz")
    meta = pd.read_csv(f"{a.data}/weinstock_meta.csv").set_index("id")
    devp = {p: pats[p] for p in dev}
    pop = R.memory_from(R.patient_table(devp, ["train", "val", "cal"]))
    print(f"population memory: {len(pop['X'])} episodes from {len(dev)} development patients")
    print("Weinstock")
    # own memory: every block of every patient (causality enforced in retrieval); pop rows are
    # de-duplicated by excluding development patients' train/val/cal from the 'own' part
    others = {p: pats[p] for p in pats}
    own_blocks = ["train", "val", "cal", "test"]
    T = R.patient_table(others, own_blocks)
    own = R.memory_from(T)
    dup = np.isin(own["pid"], list(dev)) & np.isin(own["block"], ["train", "val", "cal"])
    own = {k: v[~dup] for k, v in own.items()}
    memory_pop_plus = {k: np.concatenate([pop[k], own[k]]) for k in pop}
    t0 = time.time()
    V, D, S, M = R.retrieve(T, memory_pop_plus, pop_ids=set(dev))
    print(f"  retrieval for {len(T['X'])} windows: {time.time() - t0:.0f} s; "
          f"personal neighbours available for {M[:, R.K_POP:].any(1).mean():.1%} of windows")
    _context_and_save(T, V, D, S, M, meta, f"{a.out}/feat_weinstock.npz", f"{a.out}/emb_cache")
    print("D1NAMO")
    dp, _ = R.load(f"{a.data}/d1namo.npz")
    T = R.patient_table(dp, ["hist", "test"])
    own = R.memory_from(T)
    memory = {k: np.concatenate([pop[k], own[k]]) for k in pop}
    V, D, S, M = R.retrieve(T, memory, pop_ids=set(dev))
    _context_and_save(T, V, D, S, M, None, f"{a.out}/feat_d1namo.npz", f"{a.out}/emb_cache")


def _context_and_save(T, V, D, S, M, meta, out, cache):
    sent, n = {}, len(T["X"])
    shb, pump = np.full(n, 3), np.full(n, 2)
    for p in np.unique(T["pid"]):
        row = meta.loc[p].to_dict() if meta is not None and p in meta.index else None
        sent[p] = R.patient_sentence(row)
        m = T["pid"] == p
        if row is not None:
            shb[m] = sh_bucket(row.get("NumSHSinceT1DDiag"))
            pump[m] = 0 if str(row.get("InsDeliveryMethod", "")).lower().startswith("pump") else 1
    texts = np.empty(n, dtype=object)
    for p in np.unique(T["pid"]):
        m = np.where(T["pid"] == p)[0]
        texts[m] = R.context_text(T["X"][m], T["tod"][m], T["ctx"][m], sent[p])
    t0 = time.time()
    E, nu = R.encode_texts(list(texts), cache)
    print(f"  context text: {nu} distinct sentences encoded in {time.time() - t0:.0f} s")
    Sx = R.structured_context(T["X"], T["tod"], T["ctx"], shb, pump)
    np.savez_compressed(out, **T, V=V, D=D, S=S, M=M, E=E, Sx=Sx, example_text=np.array(list(texts[:3000:300])))


if __name__ == "__main__":
    main()

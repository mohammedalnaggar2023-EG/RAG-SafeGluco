#!/usr/bin/env python3
"""Pretrain the BiLSTM-TCN backbone on the large CGM-only cohort (all 187 Weinstock patients' training blocks),
to be fine-tuned with context on the event-rich datasets (HUPA-UCM, D1NAMO). No HUPA/D1NAMO data are used here.
Saves models/backbone_weinstock.pt (state dict of rag_lib.Base) and the target scaling it was trained with.
"""
import os

import numpy as np
import torch

import rag_lib as R
from run import tensors

CFG = dict(model="base", ctx=None)


def main():
    torch.set_num_threads(2)
    z = dict(np.load("../results/feat_weinstock.npz", allow_pickle=True))
    ok = ~np.isnan(z["Y"]).all(1)
    tr = np.where((z["block"] == "train") & ok)[0]
    va = np.where((z["block"] == "val") & ok)[0]
    delta = z["Y"][tr] - z["X"][tr][:, -1:]
    ymu, ysd = np.nanmean(delta, 0).astype(np.float32), np.nanstd(delta, 0).astype(np.float32)
    Ttr, Tva = tensors(z, tr, ymu, ysd, CFG), tensors(z, va, ymu, ysd, CFG)
    print(f"pretraining on {len(tr)} windows from {len(np.unique(z['pid'][tr]))} patients", flush=True)
    model = R.Base()
    model = R.train(model, Ttr, Tva, ymu, ysd, seed=0, epochs=25, patience=4, log=lambda s: print(s, flush=True))
    os.makedirs("../models", exist_ok=True)
    torch.save({"state": model.state_dict(), "ymu": ymu, "ysd": ysd}, "../models/backbone_weinstock.pt")
    print("saved")


if __name__ == "__main__":
    main()

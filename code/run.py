#!/usr/bin/env python3
"""Stage 2: train the forecasters on the development patients and predict every window.

Variants (all BiLSTM-TCN backbone, hypoglycemia-weighted loss unless noted):
  base_mse   backbone, plain MSE                      (reference loss)
  base       backbone                                  (SafeGluco forecaster)
  base_text  backbone + context text (language encoder)
  rag_pop    retrieval, population memory only
  rag        retrieval, population + personal memory   (RAG-SafeGluco)
  rag_text   rag + context text (language encoder)
  rag_struct rag + the same context as one-hot features (no language encoder)
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import rag_lib as R

VARIANTS = {
    "base_mse": dict(model="base", ctx=None, plain=True),
    "base": dict(model="base", ctx=None),
    "base_text": dict(model="base", ctx="E"),
    "rag_pop": dict(model="rag", ctx=None, personal=False),
    "rag": dict(model="rag", ctx=None),
    "rag_text": dict(model="rag", ctx="E"),
    "rag_struct": dict(model="rag", ctx="Sx"),
    # optimization ideas
    "base_long": dict(model="base", ctx=None, long=True),
    "rag_long": dict(model="rag", ctx=None, long=True),
    "rag_tod": dict(model="rag", ctx=None, routine=True),
    "rag_long_tod": dict(model="rag", ctx=None, long=True, routine=True),
}


def tensors(z, idx, ymu, ysd, cfg):
    X, Y = z["X"][idx], z["Y"][idx]
    last = X[:, -1]
    if cfg.get("long"):
        xn = np.stack([(z["X3"][idx] - 140.0) / 50.0, z["miss3"][idx]], -1)
    else:
        xn = ((X - 140.0) / 50.0)[..., None]
    T = {"xn": torch.from_numpy(xn.astype(np.float32)),
         "last": torch.from_numpy(last.astype(np.float32))}
    ys = (Y - last[:, None] - ymu) / ysd
    m = ~np.isnan(ys)
    T["ys"] = torch.from_numpy(np.nan_to_num(ys).astype(np.float32))
    T["m"] = torch.from_numpy(m.astype(np.float32))
    if cfg["model"] == "rag":
        r = "r" if cfg.get("routine") else ""
        M = z["M" + r][idx].copy()
        if cfg.get("personal", True) is False:
            M[:, R.K_POP:] = False
        T["V"] = torch.from_numpy((z["V" + r][idx] / 50.0).astype(np.float32))
        T["D"] = torch.from_numpy(z["D" + r][idx].astype(np.float32))
        T["S"] = torch.from_numpy(z["S"][idx].astype(np.float32))
        T["M"] = torch.from_numpy(M)
    if cfg["ctx"]:
        T["ctx"] = torch.from_numpy(z[cfg["ctx"]][idx].astype(np.float32))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="../results")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    z = dict(np.load(f"{a.res}/feat_weinstock.npz", allow_pickle=True))
    zd = dict(np.load(f"{a.res}/feat_d1namo.npz", allow_pickle=True))
    if any(VARIANTS[v].get("long") or VARIANTS[v].get("routine") for v in a.variants.split(",")):
        z.update(dict(np.load(f"{a.res}/feat_weinstock_opt.npz")))
        zd.update(dict(np.load(f"{a.res}/feat_d1namo_opt.npz")))
    dev = set(np.load("../data/weinstock.npz")["dev"].tolist())
    isdev = np.isin(z["pid"], list(dev))
    tr = np.where(isdev & (z["block"] == "train") & ~np.isnan(z["Y"]).all(1))[0]
    va = np.where(isdev & (z["block"] == "val") & ~np.isnan(z["Y"]).all(1))[0]
    pr = np.where(np.isin(z["block"], ["cal", "test"]))[0]  # predictions needed for calibration and test
    d1 = np.where(zd["block"] == "test")[0]
    dh = np.where(zd["block"] == "hist")[0]
    delta = z["Y"][tr] - z["X"][tr][:, -1:]
    ymu, ysd = np.nanmean(delta, 0).astype(np.float32), np.nanstd(delta, 0).astype(np.float32)
    os.makedirs(f"{a.res}/pred", exist_ok=True)
    np.savez(f"{a.res}/pred/index.npz", pr=pr, d1=d1, dh=dh)
    print(f"train {len(tr)} windows, validation {len(va)}, predicted {len(pr)} (+ D1NAMO {len(d1)})")
    for v in a.variants.split(","):
        cfg = VARIANTS[v]
        for seed in map(int, a.seeds.split(",")):
            f = f"{a.res}/pred/{v}_s{seed}.npz"
            if os.path.exists(f):
                continue
            t0 = time.time()
            Ttr, Tva = tensors(z, tr, ymu, ysd, cfg), tensors(z, va, ymu, ysd, cfg)
            cdim = Ttr["ctx"].shape[1] if "ctx" in Ttr else 0
            torch.manual_seed(seed)
            ind = Ttr["xn"].shape[-1]
            model = R.RAG(ctx_dim=cdim, in_dim=ind) if cfg["model"] == "rag" else R.Base(ctx_dim=cdim, in_dim=ind)
            logs = []
            model = R.train(model, Ttr, Tva, ymu, ysd, seed, epochs=a.epochs, plain=cfg.get("plain", False),
                            log=logs.append)
            P = R.predict(model, tensors(z, pr, ymu, ysd, cfg), ymu, ysd)
            Pd = R.predict(model, tensors(zd, np.concatenate([dh, d1]), ymu, ysd, cfg), ymu, ysd)
            np.savez_compressed(f, P=P.astype(np.float32), Pd=Pd.astype(np.float32))
            nparam = sum(p.numel() for p in model.parameters())
            info = {"variant": v, "seed": seed, "epochs": len(logs), "minutes": (time.time() - t0) / 60,
                    "params": nparam, "log": logs}
            json.dump(info, open(f.replace(".npz", ".json"), "w"), indent=1)
            print(f"{v} seed {seed}: {len(logs)} epochs, {info['minutes']:.1f} min, {nparam} parameters", flush=True)


if __name__ == "__main__":
    main()

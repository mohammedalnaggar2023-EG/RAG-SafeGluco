#!/usr/bin/env python3
"""Deep baselines on HUPA-UCM with causal raw-sensor glucose, same folds, windows and train/validation split as
context_v2.py. Each is trained with its usual loss (MSE; quantile loss for Chronos), not our hypoglycemia-weighted loss.

  transformer   PatchTST-style encoder: 4 patches of 15 min over glucose + 6 event channels + time of day
  tcn           GluNet-style dilated causal convolutions (dilations 1, 2, 4, 8) over the same channels
  *_hw          the same networks trained with our hypoglycemia-weighted loss (alpha 4), to separate loss from model
  chronos_ft    Chronos-Bolt-small fine-tuned on the training patients (glucose only, 10 h context)

Writes per-fold test predictions for all 12 horizons and accuracy rows in context_v2's format.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import context_v2 as C
import rag_lib as R
from prep import interp_short

H = R.H


def inputs(T, sc):
    X = ((T["X"] - 140.0) / 50.0)[..., None]
    Cc = T["C"].copy()
    Cc[..., 2:4] = np.minimum(Cc[..., 2:4], 360) / 360.0
    for j in (0, 1, 4, 5):
        Cc[..., j] = np.log1p(np.maximum(Cc[..., j], 0) / sc[j])
    tod = T["tod"].astype(np.float32)[:, None] - 5 * np.arange(R.L - 1, -1, -1)[None, :]
    ang = 2 * np.pi * tod / 1440
    return np.concatenate([X, Cc, np.cos(ang)[..., None], np.sin(ang)[..., None]], -1).astype(np.float32)


class PatchTransformer(nn.Module):
    def __init__(self, c_in, patch=3, d=64, layers=2, heads=4):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(c_in * patch, d)
        self.pos = nn.Parameter(torch.zeros(1, R.L // patch, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d * (R.L // patch), H)

    def forward(self, x):
        b = x.shape[0]
        z = x.reshape(b, R.L // self.patch, -1)
        z = self.enc(self.proj(z) + self.pos)
        return self.head(z.reshape(b, -1))


class DilatedTCN(nn.Module):
    def __init__(self, c_in, ch=32, dil=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(c_in, ch, 1)
        self.blocks = nn.ModuleList([nn.Conv1d(ch, 2 * ch, 2, dilation=d) for d in dil])
        self.dil = dil
        self.head = nn.Sequential(nn.Linear(ch, 64), nn.ReLU(), nn.Linear(64, H))

    def forward(self, x):
        h = self.inp(x.transpose(1, 2))
        for conv, d in zip(self.blocks, self.dil):
            y = conv(nn.functional.pad(h, (d, 0)))
            a, g = y.chunk(2, 1)
            h = h + torch.tanh(a) * torch.sigmoid(g)  # gated residual unit, as in WaveNet/GluNet
        return self.head(h[:, :, -1])


def fit(model, Xtr, Ytr, Xva, Yva, seed, epochs=40, patience=5, lr=1e-3, batch=256, hypo=None):
    """hypo = (last_tr, last_va, ymu, ysd): train with the same hypoglycemia-weighted loss as our models (alpha 4)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, Ytr, Xva, Yva = map(torch.from_numpy, (Xtr, Ytr, Xva, Yva))
    mtr, mva = ~torch.isnan(Ytr), ~torch.isnan(Yva)
    Ytr, Yva = torch.nan_to_num(Ytr), torch.nan_to_num(Yva)
    if hypo is not None:
        ltr, lva, ymu_t, ysd_t = [torch.from_numpy(np.asarray(v, np.float32)) for v in hypo]
        lossf = lambda out, y, m, last: R.hypo_weighted(out, y, last, ymu_t, ysd_t, m.float())
    else:
        lossf = lambda out, y, m, last: (((out - y) ** 2) * m).sum() / m.sum().clamp_min(1)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Xtr)))
        for s in range(0, len(Xtr), batch):
            i = perm[s:s + batch]
            loss = lossf(model(Xtr[i]), Ytr[i], mtr[i], ltr[i] if hypo is not None else None)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(lossf(model(Xva), Yva, mva, lva if hypo is not None else None))
        if vl < best - 1e-5:
            best, state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hupa_dir", default="../data/hupa")
    ap.add_argument("--raw_glucose", required=True)
    ap.add_argument("--out", default="../results/context_causal/baselines")
    ap.add_argument("--models", default="transformer,tcn")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--ft_steps", type=int, default=600)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    pats = C.load_hupa(a.hupa_dir, 28, a.raw_glucose)
    T = C.make_table(pats)
    sc = C.scales(T)
    Xall = inputs(T, sc)
    ids = sorted(pats)
    rng = np.random.default_rng(2026)
    folds = [list(f) for f in np.array_split(rng.permutation(ids), 5)]
    last = T["X"][:, -1]
    acc = []
    for fi, held in enumerate(folds):
        held = np.isin(T["pid"], held)
        tr, va = [], []
        for q in np.unique(T["pid"][~held]):
            w = np.where((T["pid"] == q) & ~np.isnan(T["Y"]).all(1))[0]
            w = w[np.argsort(T["t"][w])]
            c = int(0.85 * len(w))
            tr.append(w[:c]); va.append(w[c:])
        tr, va = np.concatenate(tr), np.concatenate(va)
        te = np.where(held & ~T["hist"])[0]
        delta = T["Y"][tr] - last[tr, None]
        ymu, ysd = np.nanmean(delta, 0).astype(np.float32), np.nanstd(delta, 0).astype(np.float32)
        Yn = ((T["Y"] - last[:, None] - ymu) / ysd).astype(np.float32)
        for name in a.models.split(","):
            for seed in map(int, a.seeds.split(",")):
                f = os.path.join(a.out, f"hupa_f{fi}_{name}_s{seed}.npy")
                if os.path.exists(f):
                    P = np.load(f)
                else:
                    t0 = time.time()
                    if name in ("transformer", "tcn", "transformer_hw", "tcn_hw"):
                        torch.manual_seed(seed)
                        m = PatchTransformer(Xall.shape[-1]) if name.startswith("transformer") else DilatedTCN(Xall.shape[-1])
                        hypo = (last[tr], last[va], ymu, ysd) if name.endswith("_hw") else None
                        m = fit(m, Xall[tr], Yn[tr], Xall[va], Yn[va], seed, hypo=hypo)
                        with torch.no_grad():
                            P = m(torch.from_numpy(Xall[te])).numpy() * ysd + ymu + last[te, None]
                    else:
                        P = chronos_ft(T, pats, tr, te, seed, a.ft_steps)
                    np.save(f, P.astype(np.float32))
                    print(f"fold {fi + 1}/5 {name} s{seed}: {time.time() - t0:.0f} s", flush=True)
                for h in (6, 12):
                    y, yh = T["Y"][te, h - 1], P[:, h - 1]
                    for p in np.unique(T["pid"][te]):
                        mm = (T["pid"][te] == p) & ~np.isnan(y)
                        lo = mm & (y < 70)
                        acc.append(dict(pid=int(p), variant=name, seed=seed, h=h * 5, n=int(mm.sum()), n_low=int(lo.sum()),
                                        rmse=float(np.sqrt(np.mean((yh[mm] - y[mm]) ** 2))),
                                        rmse_low=float(np.sqrt(np.mean((yh[lo] - y[lo]) ** 2))) if lo.any() else np.nan))
    tag = "_".join(a.models.split(","))
    pd.DataFrame(acc).to_csv(os.path.join(a.out, f"hupa_accuracy_{tag}.csv"), index=False)


def chronos_ft(T, pats, tr, te, seed, steps, ctx_len=120, batch=32, lr=1e-4):
    """Fine-tune Chronos-Bolt-small on training windows (median forecast for the test windows)."""
    from chronos import BaseChronosPipeline
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu", dtype=torch.float32)
    model = pipe.model
    GI = {p: interp_short(v[0]) for p, v in pats.items()}

    def ctx(i):
        g = GI[int(T["pid"][i])]
        t = int(T["t"][i])
        c = g[max(0, t - ctx_len + 1): t + 1]
        return np.concatenate([np.full(ctx_len - len(c), np.nan), c]).astype(np.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for s in range(steps):
        i = rng.choice(tr, batch)
        x = torch.from_numpy(np.stack([ctx(j) for j in i]))
        y = torch.from_numpy(T["Y"][i].astype(np.float32))
        loss = model(context=x, target=y).loss
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(te), 512):
            x = torch.from_numpy(np.stack([ctx(j) for j in te[s:s + 512]]))
            q, _ = pipe.predict_quantiles(x, prediction_length=H, quantile_levels=[0.5])
            out.append(q[..., 0].numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    main()

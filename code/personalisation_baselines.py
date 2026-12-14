"""Personalisation baselines on causal HUPA-UCM, using the saved fold splits and models of context_v2.py --save_models.

1. Fine-tuning: each held-out patient's own history windows (first 25% of the record) fine-tune the trained model
   (CGM only, or RAG + sentence), with the last 20% of the history (in time) as validation for early stopping.
2. kNN analog forecasts (no network): mean future path of the k nearest episodes, from the patient's own past
   (>= 2 h old), from other patients, or both, weighted by a Gaussian kernel on the key distance.
3. Backbone + kNN without attention: P = P_cgm + w * (P_knn - P_cgm), w in [0, 1] chosen per fold and horizon on the
   held-out patients' history windows.
Predictions are saved under <out>/personal_baselines/ with the same row order as the test predictions of the main run.

python personalisation_baselines.py --raw_glucose <Raw_Data> --out ../results/context_causal --seeds 0,1,2
"""
import argparse
import json
import os

import numpy as np
import torch

import context_v2 as C
import rag_lib as R

ap = argparse.ArgumentParser()
ap.add_argument("--raw_glucose", default="")
ap.add_argument("--dataset", default="hupa", choices=["hupa", "d1namo"])
ap.add_argument("--raw", default="../data/raw_data")
ap.add_argument("--out", default="../results/context_causal")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--models", default="cgm_pt,rag_text_pt")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--skip_ft", action="store_true")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("RAG_THREADS", "1")))
OUT = os.path.join(a.out, "personal_baselines")
os.makedirs(OUT, exist_ok=True)

pats = C.load_hupa("../data/hupa", 28, a.raw_glucose) if a.dataset == "hupa" else C.load_d1namo(a.raw)
DS = a.dataset
T = C.make_table(pats)
sc = C.scales(T)
keys_all = C.event_keys(T, sc)
E_, _ = R.encode_texts(C.sentences(T, sc), os.path.join(a.out, "emb_cache"))
setup = json.load(open(os.path.join(a.out, f"{DS}_setup.json")))
FOLDS = setup["folds"]
NBp = C.retrieve_personal(T, keys_all, 16)


def knn_forecast(V, D, M):
    """Kernel-weighted mean of the retrieved future paths (change from the last reading), per window."""
    Dm = np.where(M, D, np.nan)
    bw = np.nanmedian(Dm, 1, keepdims=True)
    bw = np.where(np.isfinite(bw) & (bw > 0), bw, 1.0)
    w = np.where(M, np.exp(-(D / bw) ** 2), 0.0)
    ws = w.sum(1, keepdims=True)
    return np.where(ws > 0, (w[..., None] * V).sum(1) / np.maximum(ws, 1e-9), 0.0)


log = []
for fi, held_ids in enumerate(FOLDS):
    z = np.load(os.path.join(a.out, f"{DS}_f{fi}_idx.npz"))
    te, cal, ymu, ysd = z["te"], z["cal"], z["ymu"], z["ysd"]
    held = np.isin(T["pid"], held_ids)
    V, D, S, M = C.retrieve(T, ~held, keys_all)
    extra = {"nb": (V, D, S, M), "E": E_, "E_llm": None}
    last = T["X"][:, -1:]
    # --- kNN analog forecasts on test and history rows (deterministic: no seed)
    kp = R.K_POP
    knn = {"knn_per": knn_forecast(NBp[0], NBp[1], NBp[3]),
           "knn_pop": knn_forecast(V[:, :kp], D[:, :kp], M[:, :kp]),
           "knn_both": knn_forecast(np.concatenate([NBp[0], V[:, :kp]], 1), np.concatenate([NBp[1], D[:, :kp]], 1),
                                    np.concatenate([NBp[3], M[:, :kp]], 1))}
    for name, dlt in knn.items():
        np.save(os.path.join(OUT, f"{DS}_f{fi}_{name}.npy"), (last + dlt)[te])
        np.save(os.path.join(OUT, f"{DS}_f{fi}_{name}_cal.npy"), (last + dlt)[cal])
    hist_rows = cal[held[cal]]  # held-out patients' own history windows (cal also holds training-patient validation rows)
    for s in map(int, a.seeds.split(",")):
        # --- backbone + kNN blend, w chosen on the held-out patients' history windows
        Pc = np.load(os.path.join(a.out, f"{DS}_f{fi}_cgm_pt_s{s}.npy"))
        Pcc = np.load(os.path.join(a.out, f"{DS}_f{fi}_cgm_pt_s{s}_cal.npy"))
        Kc = (last + knn["knn_per"])[cal]
        Kt = (last + knn["knn_per"])[te]
        hmask = held[cal]
        Pb = Pc.copy()
        for j in range(R.H):
            y = T["Y"][cal, j]
            ok = hmask & ~np.isnan(y)
            if ok.sum() < 20:
                continue
            ws = np.linspace(0, 1, 21)
            err = [np.mean(((Pcc[ok, j] + w * (Kc[ok, j] - Pcc[ok, j])) - y[ok]) ** 2) for w in ws]
            wb = ws[int(np.argmin(err))]
            Pb[:, j] = Pc[:, j] + wb * (Kt[:, j] - Pc[:, j])
            log.append(dict(fold=fi, seed=s, h=j + 1, w=float(wb)))
        np.save(os.path.join(OUT, f"{DS}_f{fi}_cgm_knn_blend_s{s}.npy"), Pb)
        if a.skip_ft:
            continue
        # --- fine-tuning on each held-out patient's history
        for v in a.models.split(","):
            f_out = os.path.join(OUT, f"{DS}_f{fi}_{v}_ft_s{s}.npy")
            if os.path.exists(f_out):
                continue
            cfg = C.VARIANTS[v]
            P = np.full((len(te), R.H), np.nan, np.float32)
            for p in held_ids:
                h = np.where((T["pid"] == p) & T["hist"] & ~np.isnan(T["Y"]).all(1))[0]
                h = h[np.argsort(T["t"][h])]
                c = int(0.8 * len(h))
                tq = te[T["pid"][te] == p]
                Ttr, Tva = C.tensors(T, h[:c], ymu, ysd, cfg, extra, sc), C.tensors(T, h[c:], ymu, ysd, cfg, extra, sc)
                cd = Ttr["ctx"].shape[1] if "ctx" in Ttr else 0
                model = R.RAG(ctx_dim=cd, in_dim=Ttr["xn"].shape[-1]) if cfg.get("rag") else R.Base(ctx_dim=cd, in_dim=Ttr["xn"].shape[-1])
                model.load_state_dict(torch.load(os.path.join(a.out, f"{DS}_f{fi}_{v}_s{s}.pt"), weights_only=False))
                R.HW_ALPHA = cfg.get("alpha", 4.0)
                model = R.train(model, Ttr, Tva, ymu, ysd, s, epochs=a.epochs, patience=a.patience, batch=64, lr=a.lr,
                                log=lambda *_: None)
                P[np.isin(te, tq)] = R.predict(model, C.tensors(T, tq, ymu, ysd, cfg, extra, sc), ymu, ysd)
            np.save(f_out, P)
            print(f"fold {fi + 1}/{len(FOLDS)} {v} fine-tuned, seed {s}", flush=True)
json.dump(log, open(os.path.join(OUT, "blend_weights.json"), "w"))
print("done")

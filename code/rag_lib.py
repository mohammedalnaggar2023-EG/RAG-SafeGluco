"""RAG-SafeGluco: retrieval-augmented glucose forecasting with risk-controlled hypoglycemia alarms.

Building blocks shared by the experiment scripts:
  * window extraction from the prepared npz files;
  * episode memory and retrieval: a population memory (development patients, leave-patient-out during
    training) and a personal memory (the same patient's own past windows whose outcome is already known,
    at least 2 h old), both retrieved by a shape-and-level distance;
  * clinical context text per window, encoded by a frozen pretrained sentence encoder (all-MiniLM-L6-v2);
  * forecasters: BiLSTM-TCN (SafeGluco backbone) and the retrieval-augmented model;
  * the hypoglycemia-weighted loss (masked).
"""
import hashlib
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

L, H = 12, 12
GAP = 24          # personal memory: neighbours must be >= 2 h older than the query
K_POP, K_PER = 8, 8


# --------------------------------------------------------------------------------------
# windows
# --------------------------------------------------------------------------------------
def load(npz):
    z = np.load(npz)
    ids = z["ids"].tolist()
    dev = set(z["dev"].tolist()) if "dev" in z.files else set()
    pats = {}
    for p in ids:
        d = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{p}/")}
        pats[p] = d
    return pats, dev


def window_arrays(d, ts):
    """Inputs (n, L) from the interpolated series, raw targets (n, H) with NaN, interpolated futures."""
    gi, g = d["gi"], d["g"]
    idx_in = ts[:, None] + np.arange(-L + 1, 1)[None, :]
    idx_out = ts[:, None] + np.arange(1, H + 1)[None, :]
    X = gi[idx_in].astype(np.float32)
    Y = g[idx_out].astype(np.float32)
    F = gi[idx_out].astype(np.float32)
    pad = np.concatenate([np.full(35, np.nan, np.float32), gi.astype(np.float32)])
    win = np.lib.stride_tricks.sliding_window_view(pad, 36)[ts]  # 3 h ending at t
    with np.errstate(all="ignore"):
        ctx = np.stack([np.nanmin(win, 1), np.nanmax(win, 1), np.nanstd(win, 1)], 1).astype(np.float32)
    return X, Y, F, d["tod"][ts].astype(np.int16), ctx


def patient_table(pats, blocks):
    """One record per window: patient, block, issue index and arrays (concatenated)."""
    rows = {k: [] for k in ["pid", "block", "t", "X", "Y", "F", "tod", "ctx"]}
    for p, d in pats.items():
        for b in blocks:
            key = "t_" + b
            if key not in d or len(d[key]) == 0:
                continue
            ts = d[key]
            X, Y, F, tod, ctx = window_arrays(d, ts)
            n = len(ts)
            rows["pid"].append(np.full(n, p, np.int32))
            rows["block"].append(np.array([b] * n))
            rows["t"].append(ts.astype(np.int32))
            for k, v in zip(["X", "Y", "F", "tod", "ctx"], [X, Y, F, tod, ctx]):
                rows[k].append(v)
    return {k: np.concatenate(v) for k, v in rows.items()}


# --------------------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------------------
def keys(X):
    """Shape (relative to the last reading, 20 mg/dL units) and level (40 mg/dL units, weight 2)."""
    last = X[:, -1:]
    shape = (X - last) / 20.0
    level = 2.0 * (last - 120.0) / 40.0
    return np.concatenate([shape[:, :-1], level], 1).astype(np.float32)


def _topk(q, bank, k, mask_fn=None, chunk=2048):
    """Squared-Euclidean top-k with an optional per-chunk validity mask (True = allowed)."""
    qb = torch.from_numpy(q)
    bb = torch.from_numpy(bank)
    bn = (bb ** 2).sum(1)
    I = np.full((len(q), k), -1, np.int64)
    D = np.full((len(q), k), np.inf, np.float32)
    for s in range(0, len(q), chunk):
        qq = qb[s:s + chunk]
        d = (qq ** 2).sum(1, keepdim=True) + bn[None, :] - 2 * qq @ bb.T
        if mask_fn is not None:
            m = torch.from_numpy(mask_fn(s, s + len(qq)))
            d = d.masked_fill(~m, float("inf"))
        kk = min(k, d.shape[1])
        v, i = torch.topk(d, kk, dim=1, largest=False)
        D[s:s + len(qq), :kk] = v.clamp_min(0).numpy()
        I[s:s + len(qq), :kk] = i.numpy()
    I[~np.isfinite(D)] = -1
    return I, D


def retrieve(query, memory, k_pop=K_POP, k_per=K_PER, pop_ids=None):
    """Neighbour futures for every query window.

    query/memory: dicts from patient_table (memory = all windows with a complete future).
    Population neighbours come from memory windows of the patients in `pop_ids` other than the query's
    own patient; personal neighbours from the query patient's own memory windows with t_mem + GAP <= t_q.
    Returns (n, k_pop + k_per, H) neighbour future deltas, (n, k) distances, (n, k) source flags, mask.
    """
    qk = keys(query["X"])
    mk = keys(memory["X"])
    mval = memory["F"] - memory["X"][:, -1:]
    n, k = len(qk), k_pop + k_per
    V = np.zeros((n, k, H), np.float32)
    D = np.zeros((n, k), np.float32)
    S = np.zeros((n, k), np.float32)
    M = np.zeros((n, k), bool)
    pop_mask_all = np.isin(memory["pid"], list(pop_ids)) if pop_ids is not None else np.ones(len(mk), bool)
    # population: leave the query's own patient out
    for p in np.unique(query["pid"]):
        qi = np.where(query["pid"] == p)[0]
        sel = np.where(pop_mask_all & (memory["pid"] != p))[0]
        if len(sel):
            I, Dd = _topk(qk[qi], mk[sel], k_pop)
            ok = I >= 0
            V[qi[:, None], np.arange(k_pop)[None, :]] = np.where(ok[..., None], mval[sel[np.maximum(I, 0)]], 0)
            D[qi, :k_pop] = np.where(ok, Dd, 0)
            M[qi, :k_pop] = ok
        # personal: own past, at least GAP steps older
        own = np.where(memory["pid"] == p)[0]
        if len(own):
            tq, tm = query["t"][qi], memory["t"][own]
            I, Dd = _topk(qk[qi], mk[own], k_per,
                          mask_fn=lambda a, b: (tm[None, :] + GAP) <= tq[a:b, None])
            ok = I >= 0
            V[qi[:, None], k_pop + np.arange(k_per)[None, :]] = np.where(ok[..., None], mval[own[np.maximum(I, 0)]], 0)
            D[qi, k_pop:] = np.where(ok, Dd, 0)
            S[qi, k_pop:] = 1.0
            M[qi, k_pop:] = ok
    return V, D, S, M


def memory_from(table):
    ok = ~np.isnan(table["F"]).any(1)
    return {k: v[ok] for k, v in table.items()}


# --------------------------------------------------------------------------------------
# clinical context text, encoded by a frozen sentence encoder
# --------------------------------------------------------------------------------------
def _band(v):
    return ("very low" if v < 54 else "low" if v < 70 else "near the low limit" if v < 90 else
            "in range" if v <= 180 else "high" if v <= 250 else "very high")


def _trend(r):  # mg/dL per min over the last 15 min
    return ("falling fast" if r < -2 else "falling" if r < -1 else "falling slowly" if r < -0.3 else
            "steady" if r <= 0.3 else "rising slowly" if r <= 1 else "rising" if r <= 2 else "rising fast")


def _tod(m):
    h = m // 60
    return "night" if h < 6 else "morning" if h < 12 else "afternoon" if h < 18 else "evening"


def context_text(X, tod, ctx, meta_row=None):
    out = []
    for x, m, c in zip(X, tod, ctx):
        r = (x[-1] - x[-4]) / 15.0
        lo, hi, sd = c
        hist = ("went below 70 mg/dL" if lo < 70 else "stayed above 70 mg/dL")
        hist += " and above 250 mg/dL" if hi > 250 else ""
        var = "low" if sd < 10 else "moderate" if sd < 25 else "high"
        s = (f"It is {_tod(int(m))}. Glucose is {_band(x[-1])} and {_trend(r)}. "
             f"In the last three hours glucose {hist}, with {var} variability.")
        if meta_row is not None:
            s += " " + meta_row
        out.append(s)
    return out


def patient_sentence(row):
    if row is None:
        return "Patient history is not available."
    ins = "an insulin pump" if str(row.get("InsDeliveryMethod", "")).lower().startswith("pump") else "insulin injections"
    sh = row.get("NumSHSinceT1DDiag", np.nan)
    try:
        sh = float(sh)
        shs = ("no severe hypoglycemia" if sh == 0 else "one or two severe hypoglycemia events" if sh <= 2
               else "three or more severe hypoglycemia events")
    except (TypeError, ValueError):
        shs = "an unknown number of severe hypoglycemia events"
    return f"The patient is an older adult with type 1 diabetes using {ins}, with {shs} since diagnosis."


_ENC = None


def encode_texts(texts, cache_dir):
    """Embeds unique sentences once with all-MiniLM-L6-v2 (cached on disk)."""
    global _ENC
    os.makedirs(cache_dir, exist_ok=True)
    uniq, inv = np.unique(np.array(texts), return_inverse=True)
    h = hashlib.md5("\n".join(uniq).encode()).hexdigest()[:12]
    f = os.path.join(cache_dir, f"emb_{h}.npy")
    if os.path.exists(f):
        E = np.load(f)
    else:
        if _ENC is None:
            from sentence_transformers import SentenceTransformer
            _ENC = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        E = _ENC.encode(list(uniq), batch_size=256, normalize_embeddings=True, show_progress_bar=False)
        np.save(f, E.astype(np.float32))
    return E[inv].astype(np.float32), len(uniq)


def structured_context(X, tod, ctx, sh_bucket, pump):
    """The same descriptors as the text, one-hot encoded (ablation without the language encoder)."""
    r = (X[:, -1] - X[:, -4]) / 15.0
    band = np.digitize(X[:, -1], [54, 70, 90, 180.0001, 250.0001])
    tr = np.digitize(r, [-2, -1, -0.3, 0.3000001, 1.0000001, 2.0000001])
    td = np.digitize(tod // 60, [6, 12, 18])
    lo = (ctx[:, 0] < 70).astype(int)
    hi = (ctx[:, 1] > 250).astype(int)
    var = np.digitize(ctx[:, 2], [10, 25])
    parts = [np.eye(6)[band], np.eye(7)[tr], np.eye(4)[td], np.eye(2)[lo], np.eye(2)[hi], np.eye(3)[var],
             np.eye(4)[sh_bucket], np.eye(3)[pump]]
    return np.concatenate(parts, 1).astype(np.float32)


# --------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------
class TemporalBlock(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv1 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c_in, c_out, k, dilation=dilation))
        self.conv2 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c_out, c_out, k, dilation=dilation))
        self.drop = nn.Dropout(dropout)
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x):
        y = self.drop(self.act(self.conv1(nn.functional.pad(x, (self.pad, 0)))))
        y = self.drop(self.act(self.conv2(nn.functional.pad(y, (self.pad, 0)))))
        return self.act(y + self.down(x))


class Backbone(nn.Module):
    """BiLSTM-TCN encoder of the 60-min CGM input (SafeGluco)."""

    def __init__(self, in_dim=1, channels=64, hidden=64, dropout=0.2):
        super().__init__()
        layers, c = [], in_dim
        for d in (1, 2, 4):
            layers.append(TemporalBlock(c, channels, 3, d, dropout))
            c = channels
        self.tcn = nn.Sequential(*layers)
        self.lstm = nn.LSTM(channels, hidden, batch_first=True, bidirectional=True)
        self.out_dim = 2 * hidden

    def forward(self, x):
        z = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        _, (h, _) = self.lstm(z)
        return torch.cat([h[-2], h[-1]], 1)


class Base(nn.Module):
    def __init__(self, ctx_dim=0, dropout=0.2, in_dim=1):
        super().__init__()
        self.bb = Backbone(in_dim=in_dim)
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, 32), nn.ReLU()) if ctx_dim else None
        d = self.bb.out_dim + (32 if ctx_dim else 0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, H))

    def forward(self, x, nb=None, ctx=None):
        h = self.bb(x)
        if self.ctx is not None:
            h = torch.cat([h, self.ctx(ctx)], 1)
        return self.head(h)


class RAG(nn.Module):
    """Retrieval-augmented forecaster: cross-attention from the encoded input to retrieved episodes,
    plus a kernel-weighted analog forecast, optional context embedding, and a residual output head."""

    def __init__(self, ctx_dim=0, dropout=0.2, d=64, in_dim=1):
        super().__init__()
        self.bb = Backbone(in_dim=in_dim)
        self.nb = nn.Sequential(nn.Linear(H + 3, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Linear(self.bb.out_dim, d)
        self.log_tau = nn.Parameter(torch.zeros(2))
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, 32), nn.ReLU()) if ctx_dim else None
        din = self.bb.out_dim + d + 2 * H + (32 if ctx_dim else 0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(din, 128), nn.ReLU(), nn.Linear(128, H))

    def analog(self, V, D, S, M):
        outs = []
        for src in (0.0, 1.0):
            m = M & (S == src)
            w = -D / torch.exp(self.log_tau[int(src)]) - 1e4 * (~m).float()
            a = torch.softmax(w, 1) * m.float()
            a = a / a.sum(1, keepdim=True).clamp_min(1e-6)
            outs.append((a[..., None] * V).sum(1))
        return outs

    def forward(self, x, nb, ctx=None):
        V, D, S, M = nb
        h = self.bb(x)
        feats = torch.cat([V, torch.log1p(D)[..., None], S[..., None], M.float()[..., None]], -1)
        e = self.nb(feats)
        sc = (self.q(h)[:, None, :] * e).sum(-1) / np.sqrt(e.shape[-1]) - 1e4 * (~M).float()
        att = torch.softmax(sc, 1) * M.float()
        r = (att[..., None] * e).sum(1)
        a_pop, a_per = self.analog(V, D, S, M)
        z = [h, r, a_pop, a_per]
        if self.ctx is not None:
            z.append(self.ctx(ctx))
        return self.head(torch.cat(z, 1))


# --------------------------------------------------------------------------------------
# loss and training
# --------------------------------------------------------------------------------------
HW_ALPHA = 4.0  # weight of the low-glucose term; context_v2 variants may raise it


def hypo_weighted(out, ys, last, ymu, ysd, mask, alpha=None, beta=1.0, T=80.0, tau=5.0, plain=False):
    alpha = HW_ALPHA if alpha is None else alpha
    y_abs = ys * ysd + ymu + last[:, None]
    p_abs = out * ysd + ymu + last[:, None]
    if plain:
        w = torch.ones_like(out)
    else:
        s = torch.sigmoid((T - y_abs) / tau)
        w = 1.0 + alpha * s + beta * s * (p_abs > y_abs).float()
    se = w.detach() * (out - ys) ** 2 * mask
    return se.sum() / mask.sum().clamp_min(1)


def to_t(*arrs):
    return [torch.from_numpy(np.ascontiguousarray(a)) for a in arrs]


def make_batch(T, idx, drop_per=0.0, drop_pop=0.0, rng=None):
    x = T["xn"][idx]
    nb = None
    if "V" in T:
        V, D, S, M = T["V"][idx], T["D"][idx], T["S"][idx], T["M"][idx].clone()
        if rng is not None and (drop_per > 0 or drop_pop > 0):
            n = len(idx)
            dp = torch.from_numpy(rng.random(n) < drop_per)
            dq = torch.from_numpy(rng.random(n) < drop_pop)
            M = M & ~((S == 1) & dp[:, None]) & ~((S == 0) & dq[:, None])
        nb = (V, D, S, M)
    ctx = T["ctx"][idx] if "ctx" in T else None
    return x, nb, ctx


def train(model, Ttr, Tva, ymu, ysd, seed, epochs=30, patience=5, batch=256, lr=1e-3, plain=False,
          drop_per=0.3, drop_pop=0.1, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ymu_t, ysd_t = torch.from_numpy(ymu), torch.from_numpy(ysd)
    best, best_state, bad = np.inf, None, 0
    n = len(Ttr["xn"])
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            idx = torch.from_numpy(perm[s:s + batch])
            x, nb, ctx = make_batch(Ttr, idx, drop_per, drop_pop, rng)
            out = model(x, nb, ctx)
            loss = hypo_weighted(out, Ttr["ys"][idx], Ttr["last"][idx], ymu_t, ysd_t, Ttr["m"][idx], plain=plain)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl, vn = 0.0, 0
            for s in range(0, len(Tva["xn"]), 4096):
                idx = torch.arange(s, min(s + 4096, len(Tva["xn"])))
                x, nb, ctx = make_batch(Tva, idx)
                out = model(x, nb, ctx)
                m = Tva["m"][idx]
                vl += float(hypo_weighted(out, Tva["ys"][idx], Tva["last"][idx], ymu_t, ysd_t, m, plain=plain)) * float(m.sum())
                vn += float(m.sum())
        vl /= max(vn, 1)
        log(f"  epoch {ep + 1}: val loss {vl:.4f}")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def predict(model, T, ymu, ysd):
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(T["xn"]), 4096):
            idx = torch.arange(s, min(s + 4096, len(T["xn"])))
            x, nb, ctx = make_batch(T, idx)
            outs.append(model(x, nb, ctx).numpy())
    o = np.concatenate(outs)
    return o * ysd + ymu + T["last"].numpy()[:, None]

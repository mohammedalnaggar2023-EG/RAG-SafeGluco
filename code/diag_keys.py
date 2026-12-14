"""Development-only diagnostic: how much of the backbone's residual can retrieved episodes explain?
Queries = development patients' calibration windows (never unseen patients' data)."""
import numpy as np, torch
import rag_lib as R
z = dict(np.load('../results/feat_weinstock.npz', allow_pickle=True))
idx = np.load('../results/pred/index.npz'); pr = idx['pr']
P = np.mean([np.load(f'../results/pred/base_s{s}.npz')['P'] for s in range(3)], 0)
W = np.load('../data/weinstock.npz'); dev = set(W['dev'].tolist())
pats, _ = R.load('../data/weinstock.npz')
isdev = np.isin(z['pid'][pr], list(dev)); cal = (z['block'][pr] == 'cal') & isdev
q = pr[cal]; Pq = P[cal]
def long_window(p, t, n=36):
    gi = pats[p]['gi']; pad = np.concatenate([np.full(n, np.nan), gi]); return pad[t + 1: t + n + 1][None] if False else None
def hist(pids, ts, n=36):
    out = np.full((len(ts), n), np.nan, np.float32)
    for p in np.unique(pids):
        m = pids == p; gi = pats[p]['gi']; pad = np.concatenate([np.full(n, np.nan), gi])
        tt = ts[m]; out[m] = pad[tt[:, None] + 1 + np.arange(n)[None, :]]
    return out
# memory: dev train/val/cal windows with full future
mem = np.where(isdev | True)[0]
allm = np.where(np.isin(z['pid'], list(dev)) & np.isin(z['block'], ['train', 'val', 'cal']) & ~np.isnan(z['F']).any(1))[0]
Hq = hist(z['pid'][q], z['t'][q]); Hm = hist(z['pid'][allm], z['t'][allm])
def mk(X3, X, tod, kind):
    last = X[:, -1:]
    if kind == 'k1':
        return np.concatenate([(X - last)[:, :-1] / 20, 2 * (last - 120) / 40], 1)
    sh = np.nan_to_num((X3[:, ::3] - last) / 20)
    k = np.concatenate([sh, 2 * (last - 120) / 40], 1)
    if kind == 'k3':
        ang = 2 * np.pi * tod / 1440; k = np.concatenate([k, 3 * np.stack([np.cos(ang), np.sin(ang)], 1)], 1)
    return k.astype(np.float32)
Xq, Xm = z['X'][q], z['X'][allm]; tq, tm = z['tod'][q], z['tod'][allm]
val = z['F'][allm] - Xm[:, -1:]
y = z['Y'][q][:, 5]; ok = ~np.isnan(y); res = y - Pq[:, 5]
base_delta = Pq[:, 5] - Xq[:, -1]
for kind in ['k1', 'k2', 'k3']:
    kq, km = mk(Hq, Xq, tq, kind), mk(Hm, Xm, tm, kind)
    for src in ['pop', 'per']:
        A = np.full(len(q), np.nan)
        for p in np.unique(z['pid'][q]):
            mq = np.where(z['pid'][q] == p)[0]
            if src == 'pop':
                sel = np.where(z['pid'][allm] != p)[0]; I, D = R._topk(kq[mq], km[sel], 16)
            else:
                sel = np.where(z['pid'][allm] == p)[0]; tmm = z['t'][allm][sel]; tqq = z['t'][q][mq]
                I, D = R._topk(kq[mq], km[sel], 16, mask_fn=lambda a, b: (tmm[None, :] + 24) <= tqq[a:b, None])
            okk = I >= 0; w = np.exp(-D) * okk; w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
            A[mq] = (w * val[sel[np.maximum(I, 0)], 5]).sum(1)
        sig = A - base_delta
        m = ok & ~np.isnan(sig)
        c = np.corrcoef(sig[m], res[m])[0, 1]
        lo = m & (y < 70); cl = np.corrcoef(sig[lo], res[lo])[0, 1]
        print(kind, src, 'corr(analog-base, residual) all %.3f  lows %.3f' % (c, cl))

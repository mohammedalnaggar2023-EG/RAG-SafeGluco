"""Development-only diagnostic (development patients' cal + test blocks, never unseen patients):
(1) do the backbone's own past errors in similar situations predict its current error? (error retrieval)
(2) does same-time-of-day personal retrieval carry signal at 60 min?"""
import numpy as np
import rag_lib as R
z = dict(np.load('../results/feat_weinstock.npz', allow_pickle=True))
idx = np.load('../results/pred/index.npz'); pr = idx['pr']
P = np.mean([np.load(f'../results/pred/base_s{s}.npz')['P'] for s in range(3)], 0)
dev = set(np.load('../data/weinstock.npz')['dev'].tolist())
isdev = np.isin(z['pid'][pr], list(dev))
rows = np.where(isdev)[0]
pid, t, X, Y, tod = z['pid'][pr][rows], z['t'][pr][rows], z['X'][pr][rows], z['Y'][pr][rows], z['tod'][pr][rows]
Pd = P[rows]; blk = z['block'][pr][rows]
k = R.keys(X)
for h in (6, 12):
    res = Y[:, h - 1] - Pd[:, h - 1]
    for kind in ['err_knn', 'err_recent', 'tod_knn']:
        est = np.full(len(rows), np.nan)
        for p in np.unique(pid):
            m = np.where(pid == p)[0]
            q = m[blk[m] == 'test']
            mem = m[~np.isnan(res[m])]
            if kind == 'tod_knn':
                ang = 2 * np.pi * tod / 1440
                kk = np.concatenate([k, 4 * np.stack([np.cos(ang), np.sin(ang)], 1)], 1).astype(np.float32)
                val = Y[:, h - 1] - X[:, -1]  # neighbour's realised change
            else:
                kk = k; val = res
            tm, tq = t[mem], t[q]
            if kind == 'err_recent':  # mean error over the last 6 h with known outcome
                for i, qi in enumerate(q):
                    s = mem[(tm + h <= tq[i]) & (tm >= tq[i] - 72)]
                    if len(s): est[qi] = res[s].mean()
                continue
            I, D = R._topk(kk[q], kk[mem], 16, mask_fn=lambda a, b: (tm[None, :] + max(h, 24)) <= tq[a:b, None])
            ok = I >= 0; w = np.exp(-D) * ok; w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
            est[q] = (w * val[mem[np.maximum(I, 0)]]).sum(1)
            if kind == 'tod_knn':
                est[q] -= (Pd[q, h - 1] - X[q, -1])
        m = ~np.isnan(est) & ~np.isnan(res) & (blk == 'test')
        lo = m & (Y[:, h - 1] < 70)
        # gain from adding a shrunken correction (shrinkage chosen on the same dev data: upper bound)
        best = min((np.sqrt(np.mean((res[m] - a * est[m]) ** 2)), a) for a in np.linspace(0, 1, 11))
        print(f"h={h*5} {kind:10s} corr all {np.corrcoef(est[m], res[m])[0,1]:.3f} lows {np.corrcoef(est[lo], res[lo])[0,1]:.3f}"
              f"  RMSE {np.sqrt(np.mean(res[m]**2)):.2f} -> {best[0]:.2f} (a={best[1]:.1f})")

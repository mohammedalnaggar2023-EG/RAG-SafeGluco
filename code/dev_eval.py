"""Development-patient evaluation (test blocks of the 30 development patients) used for design decisions."""
import sys, glob, os
import numpy as np
z = dict(np.load('../results/feat_weinstock.npz', allow_pickle=True))
pr = np.load('../results/pred/index.npz')['pr']
dev = set(np.load('../data/weinstock.npz')['dev'].tolist())
m = np.isin(z['pid'][pr], list(dev)) & (z['block'][pr] == 'test')
Y, pid = z['Y'][pr][m], z['pid'][pr][m]
def pat_rmse(P, h, low):
    out = []
    for p in np.unique(pid):
        q = (pid == p) & ~np.isnan(Y[:, h]); 
        if low: q &= Y[:, h] < 70
        if q.sum() >= 5: out.append(np.sqrt(np.mean((P[q, h] - Y[q, h]) ** 2)))
    return np.mean(out)
vs = sorted({os.path.basename(f).rsplit('_s', 1)[0] for f in glob.glob('../results/pred/*_s*.npz')})
for v in vs:
    Ps = [np.load(f)['P'][m] for f in sorted(glob.glob(f'../results/pred/{v}_s[0-9].npz'))]
    r = [[pat_rmse(P, h, lo) for P in Ps] for h in (5, 11) for lo in (False, True)]
    print(f"{v:12s} n_seeds={len(Ps)}  30min {np.mean(r[0]):.2f} / low {np.mean(r[1]):.2f}   60min {np.mean(r[2]):.2f} / low {np.mean(r[3]):.2f}")
X = z['X'][pr][m]; P = np.repeat(X[:, -1:], 12, 1)
print('persistence      30min %.2f / low %.2f   60min %.2f / low %.2f' % tuple(pat_rmse(P, h, lo) for h in (5, 11) for lo in (False, True)))

"""Figure of the MetaboNet external validation (4 panels). Run after metabonet_analysis2.py, metabonet_memory_length.py
and metabonet_train_eval.py.  python fig_metabonet.py --res ../results --out ../results/fig_metabonet_external.png"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="../results")
ap.add_argument("--mem", default="../results/metabonet_memory/memory_length_per_patient.csv")
ap.add_argument("--out", default="../results/fig_metabonet_external.png")
a = ap.parse_args()
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
C30, C60, CH, CM = "#9aa5b1", "#1f5fa8", "#c0392b", "#1f5fa8"
rng = np.random.default_rng(0)


def boot(d, B=4000):
    d = np.asarray(d)
    m = rng.choice(d, (B, len(d))).mean(1)
    return np.percentile(m, [2.5, 97.5])


# Methods:
# 1. MetaboNet test split, HUPA-UCM records removed; first 28 days of every person with >= 7 days and >= 60% CGM coverage (332 people, 11 cohorts).
# 2. a: HUPA-UCM-trained CGM-only and RAG + sentence models (5 folds x 3 seeds) applied without retraining; per-person change in RMSE averaged over the models; bars mark cohort means.
# 3. b: alarm at the 10% target; missed share of low windows pooled within bins of people by their number of low test windows, with the start threshold from HUPA-UCM or from the other half of the MetaboNet people.
# 4. c: 64 people with >= 120 days; test days 91-120; personal memory frozen to the N days before the test; mean change in RMSE against CGM only with patient-bootstrap 95% CI.
# 5. d: models trained on MetaboNet's official training split (1,432 other people; HUPA-UCM and people split across train and test left out; metrics per seed averaged over seeds 0-2), against the HUPA-UCM-trained models on the same windows; mean change against CGM only, patient-bootstrap 95% CI.
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4), gridspec_kw=dict(width_ratios=[1.25, 1], hspace=0.45, wspace=0.42))

# a
acc = pd.read_csv(f"{a.res}/metabonet332_per_patient.csv")
w = acc.pivot_table(index=["pid", "source", "h"], columns="variant", values="rmse").reset_index()
w["d"] = w.rag_text_pt - w.cgm_pt
order = w[w.h == 60].groupby("source").size().sort_values().index.tolist()
a1 = ax[0, 0]
for k, src in enumerate(order):
    for h, off, col in ((30, 0.17, C30), (60, -0.17, C60)):
        v = w[(w.source == src) & (w.h == h)].d.values
        a1.scatter(v, k + off + rng.uniform(-0.06, 0.06, len(v)), s=5, color=col, alpha=0.55, lw=0, zorder=2)
        a1.plot([v.mean()] * 2, [k + off - 0.14, k + off + 0.14], color="black", lw=1.5, zorder=3)
a1.axvline(0, color="#888888", lw=0.6)
a1.set_yticks(range(len(order)))
a1.set_yticklabels([f"{s} ({(w[(w.source == s) & (w.h == 60)]).shape[0]})" for s in order])
a1.set_xlabel("Change in RMSE with memory (mg/dL)")
a1.set_title("a  Lower error in every cohort (332 people)")
a1.scatter([], [], s=12, color=C30, label="30 min")
a1.scatter([], [], s=12, color=C60, label="60 min")
a1.legend(loc="lower left")
a1.set_xlim(-3.4, 0.6)

# b
al = pd.read_csv(f"{a.res}/metabonet332_alarm_per_patient.csv")
al = al[(al.variant == "rag_text_pt") & (al.h == 30)]
a2 = ax[0, 1]
bins = [0, 10, 30, 60, 10 ** 6]
labs = ["≤10", "11–30", "31–60", ">60"]
for start, col, lab in (("hupa", CH, "HUPA-UCM start"), ("metabonet", CM, "MetaboNet start")):
    g = al[al.start == start].assign(b=lambda d: pd.cut(d.low, bins, labels=labs)).groupby("b", observed=True)
    pm = g.miss.sum() / g.low.sum() * 100
    a2.plot(range(4), pm.values, "-o", color=col, ms=4, lw=1.3, label=lab)
a2.axhline(10, color="#555555", lw=0.8, ls="--")
a2.text(1.5, 6.5, "10% target", fontsize=8, color="#555555", ha="center")
a2.set_xticks(range(4))
a2.set_xticklabels(labs)
a2.set_xlabel("Low windows in the person's test period")
a2.set_ylabel("Missed lows, 30 min (%)")
a2.set_title("b  Alarm on target with a matched start")
a2.legend(loc="upper right")
a2.set_ylim(0, 50)

# c
mem = pd.read_csv(a.mem)
a3 = ax[1, 0]
days = [0, 1, 3, 7, 14, 30, 60, 90]
xs = np.arange(len(days))
for h, col in ((30, C30), (60, C60)):
    m_, lo_, hi_ = [], [], []
    for d in days:
        v = mem[(mem.h == h) & (mem.memory == str(d))]["diff"].values
        m_.append(v.mean()); l_, u_ = boot(v); lo_.append(l_); hi_.append(u_)
    a3.fill_between(xs, lo_, hi_, color=col, alpha=0.25, lw=0)
    a3.plot(xs, m_, "-o", color=col, ms=3.5, lw=1.3, label=f"{h} min")
a3.axhline(0, color="#888888", lw=0.6)
a3.set_xticks(xs)
a3.set_xticklabels([str(d) for d in days])
a3.set_xlabel("Days of personal memory before the test period")
a3.set_ylabel("Change in RMSE (mg/dL)")
a3.set_title(f"c  Gain grows with memory ({mem.pid.nunique()} people)")
a3.legend(loc="lower left")

# d
tr = pd.read_csv(f"{a.res}/metabonet_official_per_patient.csv")
a4 = ax[1, 1]
cats = [("30 min", 30, ""), ("30 min, <70", 30, "_low"), ("60 min", 60, ""), ("60 min, <70", 60, "_low")]
for k, (lab, h, suf) in enumerate(cats):
    x = tr[tr.h == h]
    for off, (ref, new, col, name) in ((-0.2, ("hupa_cgm", "hupa_rag", CH, "trained on HUPA-UCM, memory")),
                                        (0.0, ("cgm", "rag", CM, "trained on MetaboNet, memory")),
                                        (0.2, ("cgm", "per", "#7a7a7a", "trained on MetaboNet, personal only"))):
        d = (x[new + suf] - x[ref + suf]).dropna().values
        l_, u_ = boot(d)
        a4.errorbar(k + off, d.mean(), yerr=[[d.mean() - l_], [u_ - d.mean()]], fmt="o", color=col, ms=4.5, capsize=2.5,
                    label=name if k == 0 else None)
a4.axhline(0, color="#888888", lw=0.6)
a4.set_xticks(range(4))
a4.set_xticklabels([c[0] for c in cats])
a4.set_ylabel("Change in RMSE with memory (mg/dL)")
a4.set_title("d  Forecasters trained on 1,432 people")
a4.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=6.5, ncol=1)
for axx, l in zip(ax.flat, "abcd"):
    pass
fig.savefig(a.out)
print("saved", a.out)

"""Figures 2 and 3 of the JDST version.

Figure 2 (fig_hupa_operating_point_subgroups.png): (a) trade-off between overall and low-range RMSE at 60 min as the
forecast switches from the standard to the low-weighted RAG + sentence model; (b) relative change in RMSE of
RAG + sentence against CGM only within subgroups of test windows.
Figure 3 (fig_hupa_memory_example.png): one falling HUPA-UCM test window with the patient's own retrieved episodes.

Run from code/:  PYTHONPATH=. python fig_jdst.py "<HUPA-UCM Raw_Data folder>"
Needs results/hupa_causal/ (extra_analyses.py) and the per-run predictions in results/context_causal/.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import context_v2 as C

RAW = sys.argv[1]
RES = "../results/hupa_causal"
OUT = "../results/context_causal"
FIG = "../figures"
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titleweight": "normal"})
RAG, PERS, GREY = "#c2185b", "#7b1fa2", "#4d4d4d"

# ---------- Figure 2
cur = pd.read_csv(f"{RES}/hupa_causal_switch_curve.csv")
c = cur[(cur.split == "test") & (cur.h == 60)].sort_values("rmse")
pp = pd.read_csv(f"{RES}/hupa_causal_per_patient_metrics.csv")
acc = pp.groupby(["variant", "h"])[["rmse", "rmse_low"]].mean()
sub = pd.read_csv(f"{RES}/hupa_causal_subgroups.csv")
order = ["meal or bolus in last 2 h", "no meal or bolus in last 2 h", "glucose changing fast (>1 mg/dL/min)",
         "glucose stable (<=1 mg/dL/min)", "night (00-06)", "day (06-24)"]
labs = ["Meal or bolus, last 2 h", "No meal or bolus", "Changing > 1 mg/dL/min", "Stable", "Night (00–06)", "Day"]

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(wspace=0.85))
ax = axs[0]
ax.plot(c.rmse, c.rmse_low, "-", color=RAG, lw=1.2, zorder=2)
ax.plot(c.rmse, c.rmse_low, "o", color=RAG, ms=3, zorder=3)
pos = {-1: ((7, 0), "left", "standard only"), 80: ((7, 0), "left", "80 mg/dL"), 100: ((7, 0), "left", "switch at 100 mg/dL"),
       120: ((7, 0), "left", "120 mg/dL"), 999: ((-6, -7), "right", "low-weighted only")}
for _, r in c.iterrows():
    if r.theta in pos:
        (dx, dy), ha, lab = pos[r.theta]
        ax.annotate(lab, (r.rmse, r.rmse_low), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=7, color=RAG)
b = acc.loc[("rag_text_pt_switch", 60)]
ax.plot(b.rmse, b.rmse_low, "*", color=PERS, ms=9, zorder=4)
ax.annotate("tuned on history", (b.rmse, b.rmse_low), xytext=(8, 0), textcoords="offset points", ha="left",
            va="center", fontsize=7, color=PERS)
for v, lab, mk, dy in (("cgm_pt", "CGM only", "s", 8), ("cgm_pt_hw", "CGM only, low-wt.", "D", -10)):
    r = acc.loc[(v, 60)]
    ax.plot(r.rmse, r.rmse_low, mk, color=GREY, ms=5, mfc="white" if v == "cgm_pt_hw" else GREY, zorder=4)
    ax.annotate(lab, (r.rmse, r.rmse_low), xytext=(0, dy), textcoords="offset points", ha="center", va="center",
                fontsize=7, color=GREY)
ax.set_xlabel("RMSE, all readings (mg/dL)")
ax.set_ylabel("RMSE below 70 mg/dL (mg/dL)")
ax.set_title("Trade-off dial, 60 min", loc="left")
ax.margins(x=0.14, y=0.1)
ax.text(0.98, 0.98, "↙ lower-left = better", transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#7f7f7f")
ax = axs[1]
yy = np.arange(len(order))[::-1]
for i, g in zip(yy, order):
    for hh, mk, off in ((30, "o", 0.15), (60, "D", -0.15)):
        r = sub[(sub.subgroup == g) & (sub.h == hh)].iloc[0]
        rel = 100 / r.rmse_ref
        ax.errorbar(r.rel_pct, i + off, xerr=[[(r["diff"] - r.lo) * rel], [(r.hi - r["diff"]) * rel]], fmt=mk, ms=4,
                    color=RAG, elinewidth=0.9, capsize=0)
ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=0)
ax.set_yticks(yy)
ax.set_yticklabels(labs)
ax.set_xlabel("Change in RMSE vs CGM only (%)")
ax.set_title("Gain in every subgroup", loc="left")
ax.margins(x=0.1, y=0.06)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=RAG, ms=4, label="30 min"),
                   Line2D([], [], marker="D", ls="", color=RAG, ms=4, label="60 min")], loc="lower left", handlelength=1)
for a, l, dx in ((axs[0], "a", -0.28), (axs[1], "b", -0.72)):
    a.text(dx, 1.02, l, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(f"{FIG}/fig_hupa_operating_point_subgroups.png")
plt.close(fig)

# ---------- Figure 3
pats = C.load_hupa("../data/hupa", 28, RAW)
T = C.make_table(pats)
sc = C.scales(T)
V, D, S, M = C.retrieve_personal(T, C.event_keys(T, sc), 16)
rows, Pc_all, Pr_all = [], [], []
for fi in range(5):
    rows.append(np.load(f"{OUT}/hupa_f{fi}_idx.npz")["te"])
    Pc_all.append(np.load(f"{OUT}/hupa_f{fi}_cgm_pt_s0.npy"))
    Pr_all.append(np.load(f"{OUT}/hupa_f{fi}_rag_text_pt_s0.npy"))
rows, Pc_all, Pr_all = np.concatenate(rows), np.concatenate(Pc_all), np.concatenate(Pr_all)
last, y60 = T["X"][rows, -1], T["Y"][rows, 11]
fall = (last > 110) & (y60 < 75)
gain = np.abs(Pc_all[:, 11] - y60) - np.abs(Pr_all[:, 11] - y60)
k = np.where(fall)[0][np.nanargmax(gain[fall])]
row = rows[k]
print("falling windows", int(fall.sum()), "chosen pid", T["pid"][row], "RAG closer in", int((gain[fall] > 0).sum()))

xin, xf = np.arange(-55, 1, 5), np.arange(5, 61, 5)
lastv, y = T["X"][row, -1], T["Y"][row]
ok = ~np.isnan(y)
valid = np.where(M[row])[0]
top = valid[np.argsort(D[row][valid])][:8]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for i, q in enumerate(top):
    ax.plot(np.r_[0, xf], lastv + np.r_[0, V[row][q]], color=PERS, lw=0.6, alpha=0.45, zorder=1,
            label="Own past episodes" if i == 0 else None)
ax.plot(xin, T["X"][row], color=GREY, lw=1.4, zorder=3, label="CGM input")
ax.plot(xf[ok], y[ok], "o", color="black", ms=3, zorder=5, label="Observed glucose")
ax.plot(np.r_[0, xf], np.r_[lastv, Pc_all[k]], color="#8c8c8c", lw=1.4, ls="--", zorder=4, label="CGM only")
ax.plot(np.r_[0, xf], np.r_[lastv, Pr_all[k]], color=RAG, lw=1.6, zorder=4, label="RAG + sentence")
ax.axhline(70, color="#d9d9d9", lw=0.8, zorder=0)
ax.text(-40, 67, "70 mg/dL", fontsize=7, color="#8c8c8c", va="top")
ax.axvline(0, color="#e0e0e0", lw=0.8, zorder=0)
ax.set_xlabel("Minutes from now")
ax.set_ylabel("Glucose (mg/dL)")
ax.set_xlim(-60, 64)
ax.set_ylim(45, 240)
ax.legend(loc="lower left", fontsize=7, handlelength=1.4, bbox_to_anchor=(0.0, 0.08))
ax.set_title("Remembering how this patient fell before", loc="left")
fig.savefig(f"{FIG}/fig_hupa_memory_example.png")
plt.close(fig)

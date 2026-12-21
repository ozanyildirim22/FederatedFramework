"""Which model FedLabel takes each pseudo-label from (local vs. global), per round.

OrganAMNIST, 5 % labeled, FLUTE settings, default FedLabel (adaptive selection), mean of 3 seeds,
10-evaluation moving average. Unlabeled training starts after the 50-round burn-in.
Usage: python3 make_selection_figure.py <dir with *_metrics.csv of the QL_organ_fedlabelflute runs>
"""
import glob, os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "pdf.fonttype": 42})
INK, LOC, GLO = "#191919", "#7fb0e8", "#fad0a6"
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
for ax, a, title in [(axs[0], "a0p1", "α = 0.1 (strong non-IID)"), (axs[1], "a1", "α = 1 (mild non-IID)")]:
    runs = []
    for f in sorted(glob.glob(os.path.join(src, f"QL_organ_fedlabelflute_l0p05_{a}_*_metrics.csv"))):
        d = pd.read_csv(f).dropna(subset=["train_local_selected"]).set_index("round")
        runs.append(d["train_local_selected"].rolling(10, min_periods=1).mean() * 100)
    loc = pd.concat(runs, axis=1).mean(axis=1)
    x = loc.index
    ax.fill_between(x, 0, loc, color=LOC, lw=0)
    ax.fill_between(x, loc, 100, color=GLO, lw=0)
    ax.plot(x, loc, color="#1F3A68", lw=1.6)
    ax.axhline(50, color="#555555", lw=1.4, ls=(0, (3, 2)))
    tail = loc[x > x.max() - 100].mean()
    ax.text(600, tail / 2, f"Local\n{tail:.0f} %", ha="center", va="center", color="#1F3A68", fontsize=19, fontweight="bold")
    ax.text(600, (tail + 100) / 2, f"Global\n{100 - tail:.0f} %", ha="center", va="center", color="#1F3A68", fontsize=19, fontweight="bold")
    ax.set_title(title, fontsize=19, color=INK, pad=8)
    ax.set_xlim(x.min(), 800); ax.set_ylim(0, 100)
    ax.set_xticks([200, 400, 600, 800])
    ax.set_xlabel("Communication round")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    print(a, len(runs), "runs, last-100 local share", round(tail, 1))
axs[0].set_ylabel("Pseudo-labels from (%)")
fig.tight_layout(w_pad=1.2)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(out, f"selection.{ext}"), dpi=300 if ext == "png" else None)

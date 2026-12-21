"""Share of unlabeled samples whose pseudo-label FedLabel takes from the LOCAL model, per round.

OrganAMNIST, 5 % labeled, FLUTE settings, default FedLabel (adaptive selection), 3 seeds.
Usage: python3 make_selection_figure.py <dir with *_metrics.csv of the QL_organ_fedlabelflute runs>
"""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
INK, GRID = "#191919", "#e6e6e6"
fig, ax = plt.subplots(figsize=(10.5, 4.6))
for a, lab, col in [("a1", "α = 1 (mild non-IID)", "#257de0"), ("a0p1", "α = 0.1 (strong non-IID)", "#f47230")]:
    runs = []
    for f in sorted(glob.glob(os.path.join(src, f"QL_organ_fedlabelflute_l0p05_{a}_*_metrics.csv"))):
        d = pd.read_csv(f).dropna(subset=["train_local_selected"]).set_index("round")
        runs.append(d["train_local_selected"].rolling(10, min_periods=1).mean() * 100)
    m = pd.concat(runs, axis=1)
    mu, sd = m.mean(axis=1), m.std(axis=1)
    ax.fill_between(mu.index, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
    ax.plot(mu.index, mu, color=col, lw=3, label=lab)
    print(a, len(runs), "runs; last-100 mean local share:", round(m[m.index > m.index.max() - 100].mean().mean(), 1))
ax.axhline(50, color=INK, lw=1.5, ls=(0, (3, 2)))
ax.text(805, 51.5, "50 %", ha="right", va="bottom", fontsize=17, color=INK)
ax.set_xlim(0, 810); ax.set_ylim(0, 100)
ax.set_xlabel("Communication round")
ax.set_ylabel("Local model chosen (%)")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.legend(loc="lower left", frameon=False, fontsize=18)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(out, f"selection.{ext}"), dpi=300 if ext == "png" else None)

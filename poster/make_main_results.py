"""Main-results bar chart for the poster: FedLabel vs FedAvg, mean +- std over 3 seeds
(seed 30/31/32, mean test accuracy of the last 100 rounds), runs_cal / runs_path."""
import statistics as S, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OURS, BASE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 21, "axes.edgecolor": INK2,
                     "xtick.color": INK, "ytick.color": INK2, "axes.labelcolor": INK})
# (group label, FedLabel seeds, FedAvg seeds, FedAvg 100 % labeled seeds)
G = [
    ("OrganAMNIST\nα = 0.1", [69.89, 78.66, 59.35], [56.04, 61.89, 49.51], [76.64, 78.18, 63.56]),
    ("OrganAMNIST\nα = 1",   [77.47, 81.81, 79.37], [61.74, 63.82, 65.14], [85.51, 87.66, 86.58]),
    ("PathMNIST\nα = 0.1",   [58.55, 50.24, 73.18], [55.77, 46.03, 59.98], [54.65, 51.85, 67.52]),
    ("PathMNIST\nα = 1",     [83.98, 73.48, 82.53], [69.87, 63.44, 73.00], [79.26, 70.29, 81.80]),
    ("CIFAR-10\nα = 0.1",   [38.42, 42.33, 39.37], [31.36, 33.50, 32.74], [44.02, 48.06, 45.67]),
    ("CIFAR-10\nα = 1",     [45.28, 43.65, 45.20], [41.59, 42.69, 42.44], [60.44, 61.23, 60.24]),
]
fig, ax = plt.subplots(figsize=(11, 8.2))
w = 0.36
for i, (lab, fl, fa, full) in enumerate(G):
    for x, v, col in ((i - w / 2 - 0.01, fa, BASE), (i + w / 2 + 0.01, fl, OURS)):
        m, s = S.mean(v), S.stdev(v)
        ax.bar(x, m, w, color=col, zorder=2)
        ax.errorbar(x, m, s, color=INK, lw=1.4, capsize=4, zorder=3)
        ax.text(x, 3, f"{round(m + 1e-9, 1):.1f}", ha="center", va="bottom", fontsize=19, rotation=90, color="white", fontweight="bold", zorder=5)
    u = S.mean(full)
    ax.plot([i - w - 0.06, i + w + 0.06], [u, u], color=INK, lw=2, ls=(0, (3, 2)), zorder=4)
ax.set_xticks(range(len(G))); ax.set_xticklabels([g[0].split("\n")[1] for g in G], fontsize=16)
for j, name in enumerate(("OrganAMNIST", "PathMNIST", "CIFAR-10")):
    ax.text(2 * j + 0.5, -0.13, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=21, fontweight="bold", color=INK)
ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 100)
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.legend(handles=[Patch(color=BASE, label="FedAvg (labeled data only)"), Patch(color=OURS, label="FedLabel (our implementation)"),
                   Line2D([], [], color=INK, lw=2, ls=(0, (3, 2)), label="Fully supervised FedAvg (100 % labeled)")],
          loc="upper center", bbox_to_anchor=(0.5, 1.3), ncol=1, frameon=False, fontsize=18.5)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"/home/user/FederatedFramework/poster/figures/main_results.{ext}", dpi=300 if ext == "png" else None)
fig.savefig("/tmp/claude-0/s/198042410041/scratchpad/main_check.png", dpi=70)

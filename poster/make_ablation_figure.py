import statistics as S, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK})

# 3-seed results (seed 30, 31, 32), mean of last 100 rounds
comp = [  # label, alpha1 seeds, alpha0.1 seeds
    ("FedLabel (uyarlamalı seçim)", [77.47, 81.81, 79.37], [69.89, 78.66, 59.35]),
    ("Hep yerel model",             [77.28, 83.19, 80.20], [67.50, 79.38, 60.07]),
    ("Hep global model",            [70.78, 58.93, 67.72], [48.39, 61.14, 37.39]),
    ("KL terimi yok (λ_KL = 0)",    [75.07, 82.57, 78.70], None),
    ("λ_KL = 1",                    [80.32, 84.59, 79.59], None),
    ("τ = 5 yerel adım",            [73.97, 79.93, 74.33], None),
]
# single seed (s30), alpha 1; base value marked
sweeps = [
    ("β",        [("0.3", 77.47, True), ("0.5", 75.21, False), ("0.7", 76.34, False), ("0.9", 75.92, False)]),
    ("τ",  [("5", 73.97, False), ("15", 74.76, False), ("30", 77.47, True), ("50", 77.16, False)]),
    ("λ_KL",            [("0", 75.07, False), ("0.05", 77.47, True), ("0.5", 79.43, False), ("1", 80.32, False)]),
    ("L2",       [("0", 77.09, False), ("10", 77.47, True)]),
    ("Isınma turu",     [("0", 77.18, False), ("50", 77.47, True)]),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.8), gridspec_kw={"width_ratios": [1.15, 1]})
fig.patch.set_facecolor("white")

# ---- panel a: component ablation, mean ± std over 3 seeds
n = len(comp)
for i, (lab, a1, a01) in enumerate(comp):
    y = n - 1 - i
    for vals, dy, col in ((a1, 0.17, BLUE), (a01, -0.17, ORANGE)):
        if vals is None:
            continue
        m, s = S.mean(vals), S.stdev(vals)
        ax1.plot([m - s, m + s], [y + dy] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
        ax1.plot(m, y + dy, "o", ms=9, color=col, mec="white", mew=2, zorder=3)
        ax1.text(m + s + 1.0, y + dy, f"{m:.1f}", va="center", fontsize=10, color=INK)
base1, base01 = S.mean(comp[0][1]), S.mean(comp[0][2])
ax1.axvline(base1, color=BLUE, lw=1, ls=(0, (4, 3)), alpha=0.6, zorder=1)
ax1.axvline(base01, color=ORANGE, lw=1, ls=(0, (4, 3)), alpha=0.6, zorder=1)
ax1.set_yticks(range(n)); ax1.set_yticklabels([c[0] for c in comp][::-1])
ax1.get_yticklabels()[-1].set_fontweight("bold")
ax1.set_xlim(30, 92); ax1.set_ylim(-0.6, n - 0.4)
ax1.set_xlabel("Test doğruluğu (%)", labelpad=4)
ax1.set_title("a) Bileşen ablasyonu — 3 seed ortalaması ± std", loc="left", fontsize=13, color=INK, pad=12)
ax1.legend(handles=[Line2D([], [], marker="o", color=BLUE, lw=2, ms=8, label="α = 1 (daha homojen)"),
                    Line2D([], [], marker="o", color=ORANGE, lw=2, ms=8, label="α = 0.1 (çok heterojen)")],
           loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, frameon=False, fontsize=10)

# ---- panel b: hyper-parameter sweeps, single seed
rows, labels, groups = [], [], []
y = 0
for gname, pts in sweeps[::-1]:
    start = y
    for v, acc, is_base in pts[::-1]:
        rows.append((y, acc, is_base)); labels.append(f"{gname} = {v}"); y += 1
    groups.append((gname, start, y - 1)); y += 0.8
base = 77.47
ax2.axvline(base, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
for yy, acc, is_base in rows:
    ax2.plot([base, acc], [yy, yy], color=BLUE, lw=2, alpha=0.35, zorder=2, solid_capstyle="round")
    ax2.plot(acc, yy, "o", ms=9, color=BLUE if not is_base else "white", mec=BLUE, mew=2, zorder=3)
    ax2.text(acc + (0.35 if acc >= base else -0.35), yy, f"{acc:.1f}", va="center",
             ha="left" if acc >= base else "right", fontsize=9.5, color=INK)
ax2.set_yticks([r[0] for r in rows]); ax2.set_yticklabels(labels, fontsize=10)
ax2.tick_params(axis="y", pad=2)
ax2.set_xlim(71.5, 82.5)
ax2.set_xlabel("Test doğruluğu (%)")
ax2.set_title("b) Hiperparametre duyarlılığı — α = 1, tek seed", loc="left", fontsize=13, color=INK, pad=12)
ax2.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=BLUE, mew=2, label="varsayılan değer (77.5)"),
                    Line2D([], [], marker="o", ls="", ms=8, color=BLUE, label="değiştirilmiş değer")],
           loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, frameon=False, fontsize=10)

for ax in (ax1, ax2):
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

fig.text(0.01, 0.01, "OrganAMNIST, %5 etiketli veri, 10 istemci, 800 tur. Değerler son 100 turun test doğruluğu ortalaması. "
         "Kesikli çizgi: varsayılan FedLabel.", fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=4)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"/home/user/FederatedFramework/poster/ablation.{ext}", dpi=300 if ext == "png" else None)
fig.savefig("/tmp/claude-0/s/198042410041/scratchpad/abl_check.png", dpi=90)

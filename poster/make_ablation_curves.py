import csv, glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/tmp/claude-0/s/198042410041/scratchpad/abl_curves"
OUT = "/home/user/FederatedFramework/poster"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # fixed categorical order
W = 10                                               # smoothing: 10 evaluations = 50 rounds
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})

def load(prefix):
    f = [p for p in glob.glob(f"{D}/{prefix}_2026*_metrics.csv")]
    assert len(f) == 1, (prefix, f)
    r, a = [], []
    for row in csv.DictReader(open(f[0])):
        if row.get("test_acc"):
            r.append(int(float(row["round"]))); a.append(float(row["test_acc"]) * 100)
    a = np.array(a); s = np.convolve(a, np.ones(W) / W, mode="valid")
    return np.array(r[W - 1:]), s

A = "organamnist_fedlabel_flute_l0p05_"
BASE = {"a1": "QL_organ_fedlabelflute_l0p05_a1_stdfrz_hp_r18_off", "a0p1": "QL_organ_fedlabelflute_l0p05_a0p1_stdfrz_hp_r18_off"}
def seeds(alpha, tag):
    names = [BASE[alpha] + s for s in ("", "_s31", "_s32")] if tag is None else \
            [f"{A}{alpha}_abl_{tag}" + s for s in ("", "_s31", "_s32")]
    runs = [load(n) for n in names]
    n = min(len(r[0]) for r in runs)
    m = np.vstack([r[1][:n] for r in runs])
    return runs[0][0][:n], m.mean(0), m.std(0, ddof=1)
base1 = load(BASE["a1"])

fig, axs = plt.subplots(2, 3, figsize=(16, 9.2))
axs = axs.ravel()

def style(ax, title, ylim):
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=8)
    ax.set_ylim(*ylim); ax.set_xlim(0, 800)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xlabel("İletişim turu"); ax.set_ylabel("Test doğruluğu (%)")
    ax.legend(frameon=False, fontsize=10, loc="lower right")

# a, b: model selection, mean ± std over 3 seeds
for ax, alpha, title, ylim in ((axs[0], "a1", "a) Model seçimi — α = 1 (3 seed, ort. ± std)", (20, 90)),
                               (axs[1], "a0p1", "b) Model seçimi — α = 0.1 (3 seed, ort. ± std)", (20, 90))):
    for (tag, lab), col in zip(((None, "Uyarlamalı (FedLabel)"), ("sel_local", "Hep yerel"), ("sel_global", "Hep global")),
                               (INK, C[0], C[1])):
        x, m, s = seeds(alpha, tag)
        ax.fill_between(x, m - s, m + s, color=col, alpha=0.12, lw=0)
        ax.plot(x, m, color=col, lw=2, label=lab)
    style(ax, title, ylim)

# c-f: single-seed sweeps, alpha 1, seed 30; default drawn in ink
def sweep(ax, title, items, ylim):
    k = 0
    for lab, tag in items:
        if tag is None:
            x, y = base1; ax.plot(x, y, color=INK, lw=2.4, label=lab + " (varsayılan)", zorder=3)
        else:
            x, y = load(A + "a1_abl_" + tag); ax.plot(x, y, color=C[k], lw=2, label=lab); k += 1
    style(ax, title, ylim)

sweep(axs[2], "c) Yerel adım sayısı τ — α = 1, tek seed",
      [("τ = 5", "tau5"), ("τ = 15", "tau15"), ("τ = 30", None), ("τ = 50", "tau50")], (50, 85))
sweep(axs[3], "d) Eşik β — α = 1, tek seed",
      [("β = 0.3", None), ("β = 0.5", "b0p5"), ("β = 0.7", "b0p7"), ("β = 0.9", "b0p9")], (50, 85))
sweep(axs[4], "e) KL ağırlığı λ_KL — α = 1, tek seed",
      [("λ_KL = 0", "kl0"), ("λ_KL = 0.05", None), ("λ_KL = 0.5", "kl0p5"), ("λ_KL = 1", "kl1")], (50, 85))
sweep(axs[5], "f) L2 cezası ve ısınma turu — α = 1, tek seed",
      [("L2 = 10, ısınma = 50", None), ("L2 = 0", "l2_0"), ("ısınma turu = 0", "burnin0")], (50, 85))

fig.text(0.01, 0.005, "OrganAMNIST, %5 etiketli veri, 10 istemci. Test doğruluğu her 5 turda ölçüldü; eğriler 50 turluk "
         "kayan ortalama ile yumuşatıldı. Siyah eğri: varsayılan FedLabel.", fontsize=10, color=INK2)
fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=2.5, w_pad=2.5)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"{OUT}/ablation_curves.{ext}", dpi=300 if ext == "png" else None)
fig.savefig("/tmp/claude-0/s/198042410041/scratchpad/curve_check.png", dpi=80)

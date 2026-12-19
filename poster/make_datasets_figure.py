"""Sample images for the poster (MedMNIST+ 64x64 test split, one image per class)."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "."
ROWS = [
    ("OrganAMNIST", f"{D}/organamnist_64.npz",
     {0: "bladder", 3: "heart", 4: "kidney (L)", 6: "liver", 7: "lung (L)", 10: "spleen"}),
    ("PathMNIST", f"{D}/pathmnist_64.npz",
     {0: "adipose", 2: "debris", 3: "lymphocytes", 5: "muscle", 6: "normal mucosa", 8: "tumour"}),
]
fig, axs = plt.subplots(2, 6, figsize=(12, 5.6))
for r, (name, path, classes) in enumerate(ROWS):
    z = np.load(path, allow_pickle=False)
    x, y = z["test_images"], z["test_labels"].ravel()
    for c, (k, lab) in enumerate(classes.items()):
        ax = axs[r, c]
        img = x[np.flatnonzero(y == k)[3]]
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, interpolation="bicubic")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(lab, fontsize=20, color="#191919", pad=6)
    axs[r, 0].set_ylabel(name, fontsize=22, fontweight="bold", color="#1F3A68", labelpad=12)
fig.tight_layout(h_pad=1.2, w_pad=0.6)
fig.savefig("/home/user/FederatedFramework/poster/figures/datasets.png", dpi=300)
fig.savefig("/tmp/claude-0/s/198042410041/scratchpad/ds_check.png", dpi=60)

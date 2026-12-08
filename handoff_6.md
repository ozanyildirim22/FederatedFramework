# Handoff 6 — this conversation (2026-12-02)

Goal from the user: **results the same as the FedLabel paper, or really close.**
Working rules unchanged (handoff 5): commit/push only when asked, Fast GPU mode, Colab only, beginner-friendly
tables, group runs by length.

## 1. New evidence: the paper's own curves (digitised from the PDF vector graphics)

Script: the figure paths and tick labels in the ICCV PDF were read with pypdf (scratch scripts, not in the repo).
Values are the curve averaged over ±25 rounds, accurate to about ±1 point.

**All CIFAR-10 / OrganAMNIST figures run 800–1000 rounds** (Fig. 4, 5, 6, 8, 9 axes) → the paper trains ~800–1000
rounds; the "Table 4 used ~200 rounds" idea from handoff 5 does not fit the figures (no α = 1 figure exists, though).

| Paper curve (α 0.1) | r100 | r200 | r300 | r400 | r600 | r800 | r1000 |
|---|---|---|---|---|---|---|---|
| CIFAR-10 FedLabel 20 %, λ₀ = 1 (Fig. 5a) | 32 | 40 | 43 | 44 | 45 | 45.6 | — |
| CIFAR-10 FedAvg (100 %) (Fig. 4a) | 39 | 43 | 43 | 43 | 43 | 43.5 | 43 |
| CIFAR-10 FedAvg 50 % (Fig. 4a) | 35 | 36 | 36 | 35 | 36 | 36 | 36 |
| CIFAR-10 FedLabel 50 % (Fig. 4a) | 37 | 43 | 46 | 47 | 48 | 49 | 50 |
| OrganAMNIST FedAvg (100 %) (Fig. 4b) | 54 | 60 | 64 | 66 | 70 | 71 | 73 |
| OrganAMNIST FedAvg 20 % (Fig. 4b) | 50 | 54 | 58 | 60 | 62 | 63 | 62 |
| OrganAMNIST FedLabel 20 % (Fig. 4b) | 45 | 59 | 64 | 69 | 70 | 70 | 71 |
| OrganAMNIST FedLabel 5 %, best λ₀ (Fig. 5c) | — | 61 | 65 | 68 | 67.5 | 67.5 | — |

**Shape:** the paper's CIFAR-10 runs rise fast and go flat by round ~200 (FedAvg 100 % is flat at 43 %).
Ours rise slowly and keep climbing (our FedLabel α 0.1: ~13 % at r50, ~23 % at r300, 44 % at r800; our FedAvg α 1
still rising at r800, 60 %). So **our training setup differs from theirs**, and the α 0.1 match at r800 was partly
luck of where the two curves cross. That also explains why α 1 overshoots: our curves keep climbing past the
paper's plateau.

The paper's Table 5 text: "assuming the same number of local updates and batch sizes across all baselines" →
FedAvg probably used τ local steps like FedLabel. Ours uses 1 local epoch (≈ 5 steps of 20 on CIFAR-10 at 20 %).

## 2. Code change (not committed)

- `data.labeled_aug: weak | none` (`ssfl/config.py`, `ssfl/data/manager.py`, `ssfl/data/gpu.py`): `none` trains on
  un-augmented labeled images (CPU and GPU pipelines). Default `weak` = unchanged. Test
  `test_labeled_aug_none_gives_plain_labeled_batches`; all 143 tests pass.
- `configs/grids/paper_calib.yaml`: 32 FedAvg runs = 4 variants (`cal_e1` current, `cal_t` τ steps, `cal_t_noaug`,
  `cal_t_lr05`) × {20 %/5 %, 100 % labels} × {α 0.1, α 1}, CIFAR-10 300 rounds then OrganAMNIST 800 rounds,
  eval every 5. Scored against the paper's 4 FedAvg numbers per dataset. Output folder `runs_calib`.

## 3. Status

- The Colab runtime was **down** (GUI page cached, every server call 404) → the user must reconnect Colab, `git pull`
  (after the commit/push is approved) and restart the GUI cell, then send the new link.
- No new results since handoff 5.

## 4. Next steps

1. Commit + push (needs the user's OK), Colab: pull + restart GUI, run `paper_calib.yaml` (Thesis grid tab,
   parallel 4, overrides `output_dir=/content/drive/MyDrive/ssfl/runs_calib data.root=/content/drive/MyDrive/ssfl/data`).
   ≈ 1.5–2 h for CIFAR-10, ≈ 2 h for OrganAMNIST.
2. Pick the variant closest to the paper (numbers and flat curve shape), run FedLabel with it (CIFAR-10 and
   OrganAMNIST, α 0.1 and 1, 800 rounds), compare with 46.05 / 48.89 / 69.43 / 79.76.
3. If no variant fits, next knobs to try: more local steps (e.g. τ = 30–50), plain SGD without momentum, batch 64.

# Handoff 5 — this conversation (2026-12-02)

Repository: https://github.com/ozanyildirim22/FederatedFramework, branch `main`, pushed up to `49122af`.
All tests pass (`.venv/Scripts/python.exe -m pytest -q tests`; 140 + 1 new). The system Python has no pytest:
use the project's `.venv`.

**Working rules from the user** (unchanged from handoff 4)
- Commit and push only when the user says so.
- Use **Fast GPU mode** for every framework run.
- The user is a beginner: explain simply, with small tables.
- Experiments run only in the framework on Colab, never on the laptop. The user opens the GUI through Colab's
  port proxy in **their own Chrome** (Claude in Chrome); the built-in browser pane is not signed in to Google.
  Last link: `https://7860-gpu-a100-hm-ass1c0-9o5pa205ujrs-c.asia-southeast1.prod.r.colab.dev/` (changes per runtime).
  Run folders: `/content/drive/MyDrive/ssfl/runs`.
- Restart the Colab GUI cell (after `git pull`) only when nothing is running; keep the Colab notebook tab open.
- Parallel runs: group by length (FedLabel runs together); queue extra runs so a freed slot starts the next one.
- The GUI page often loads blank or half-loaded ("Yükleniyor…"): wait 20–30 s and reload; buttons do nothing until
  the page has fully loaded.

---

## 1. Code changes in this conversation

| Commit | Change |
|---|---|
| `49122af` | **Parallel ETA** (`_parallel_eta` in `ssfl/gui.py`): each running run needs its own remaining rounds × its own s/round; queued runs take the slot that frees first (speed of a measured run with the same algorithm and model). Before, FedLabel (~20 s) and FedAvg (~3 s) speeds were averaged. Test `test_parallel_eta_uses_each_runs_own_speed`. **Results → Curves** hides the chart when no run is selected (removes the old legend); checked in a local GUI. |

The Colab GUI runs build `49122af`.

## 2. Colab hardware

Colab gives either an **A100 40 GB** (host name `gpu-a100-s-…`) or an **A100 80 GB** (`gpu-a100-hm-…`); the user
cannot choose. On the 40 GB machine FedLabel ran at ~32 s/round (3 parallel runs), on the 80 GB at ~16–22 s/round.
The user reconnected to get the 80 GB machine; the 4 runs were paused and continued with ⏯ Resume (from their saved
rounds 11 / 74 / 8 / not started), parallel 3.

## 3. Experiment results (CIFAR-10, α 1, 20 % labels, β 0.5, test1 settings, Fast GPU, eval every round, 800 rounds)

| Run | Model | Seed | Final | Best | Avg last 50 | Paper (Table 4) |
|---|---|---|---|---|---|---|
| `cifar10_a1_b050_r34_s43_r800` (FedLabel) | resnet34 | 43 | 79.8 | 83.2 | 75.0 | 48.89 |
| `cifar10_a1_b050_fedlabel` (handoff 4) | resnet34 | 42 | 73.7 | 83.6 | ~74 | 48.89 |
| `cifar10_a1_b050_r34in_r800_fedlabel` | resnet34_imagenet (8×8) | 42 | 57.7 | 72.3 | 66.1 | 48.89 |
| `cifar10_a1_r34_s43_r800_fedavg` | resnet34 | 43 | 62.9 | 62.9 | 58.7 | 40.11 |
| `cifar10_a1_b050_fedavg` (handoff 4) | resnet34 | 42 | 60.3 | 62.0 | 58.4 | 40.11 |
| `cifar10_a1_b050_r34in_r800_fedavg` | resnet34_imagenet (8×8) | 42 | 60.6 | 62.2 | 60.1 | 40.11 |

50-round moving average of test accuracy (from the live chart points):

| Run | r100 | r200 | r300 | r400 | r600 | r800 | first ≥ 40.1 | first ≥ 48.9 | first ≥ 57.2 |
|---|---|---|---|---|---|---|---|---|---|
| FedLabel 8×8 (s42) | 33.0 | **47.6** | 52.9 | 56.6 | 61.4 | 66.1 | r149 | r217 | r412 |
| FedAvg 8×8 (s42) | 23.2 | **39.6** | 47.1 | 51.0 | 56.8 | 60.1 | r204 | r334 | r621 |
| FedLabel resnet34 (s43) | 24.1 | 35.3 | 46.8 | 54.0 | 68.4 | 75.0 | r234 | r360 | r450 |
| FedAvg resnet34 (s43) | 31.0 | 36.9 | 41.5 | 45.3 | 52.8 | 58.7 | r266 | r503 | r736 |

## 4. Findings

- **Not seed luck:** seed 42 and 43 agree (FedLabel best 83.6 / 83.2, FedAvg best 62.0 / 62.9).
- **The 8×8 (ImageNet) stem does not explain the gap:** it lowers FedLabel (66 vs 75 avg last 50) but not FedAvg (~60).
- **No leak** (handoff 4: shuffled-label control stays at chance).
- **Our α 1 runs reach the paper's α 1 numbers at about round 200**; the 8×8 model at r200 is almost exactly the
  paper (47.6 vs 48.89, 39.6 vs 40.11). All curves still rise at r800. The paper's FedAvg (100 % labels) of 57.17 is
  passed by our FedAvg with 20 % labels at r620–740 → the paper's α 1 table most likely used a much shorter budget.
  The paper does not state the number of rounds.
- **Contradiction:** at α 0.1 our r800 results match the paper's Table 3 (FedLabel 50.1 vs 46.05, FedAvg 28.7 vs
  28.83), and our α 0.1 FedLabel at ~r200 is only 15–23 %. So "fewer rounds" fits Table 4 (α 1) but not Table 3
  (α 0.1), unless the two tables used different budgets. Question added to the e-mail (item 3).
- **For the thesis:** report curves plus accuracy at fixed rounds (e.g. r200 and r800) and the avg of the last
  50 rounds; state that the paper's round budget is unknown and that ours match it at about r200 for α 1.
- FedLabel curves swing a lot even at α 1 (8×8: final 57.7 vs best 72.3) → never report the final round alone.

## 5. Next steps

1. **E-mail to the FedLabel authors** (updated draft below): the user reviews it with the teacher and sends it.
2. **β-validation grid** (`configs/grids/beta_val.yaml`, Thesis grid tab, parallel 4, output `runs_betaval`;
   ~1.5–2 h OrganAMNIST + 6–8 h CIFAR-10 on the 80 GB A100). Not run yet.
3. **Main thesis table** (proposed in handoff 4, ~48 runs: test1 settings, chosen β, FedLabel, FedAvg, FedProx,
   FixMatch, UDA, FedMatch, FedTriNet, FedAvg 100 %, OrganAMNIST + CIFAR-10 α 0.1, seeds 42/43/44). Open decision:
   test1 settings or the ADD's full presets; and which round(s) to report.
4. **PathMNIST** runs with the `pathology` augmentation (none yet).
5. Optional sanity check: centralized supervised training on the same 20 % CIFAR-10 labels as a ceiling for FedAvg.

## 6. Useful commands

```bash
.venv/Scripts/python.exe -m pytest -q tests
python -m ssfl --grid configs/grids/beta_val.yaml --dry-run
python -m ssfl --resume <run folder>
python -m ssfl --list-resumable --runs-dir <runs dir>
```

---

## Appendix: e-mail draft to the FedLabel authors (not sent; replaces the handoff 4 draft)

**To:** yaejeec@andrew.cmu.edu · **CC:** gaurij@andrew.cmu.edu, dbdim@amazon.com
**Subject:** Reproducing FedLabel (ICCV 2023): questions about the experimental setup

Dear Dr. Cho, Prof. Joshi and Dr. Dimitriadis,

I am a student at [University], and for my thesis I am reimplementing FedLabel ("Local or Global: Selective
Knowledge Assimilation for Federated Learning with Limited Labels", ICCV 2023) in a federated learning framework
I am building. Thank you for the clear paper and appendix. I have followed the setup described in Section 5.1 and
Appendix A, but a few details that strongly affect the results are not stated, and I would be grateful if you
could clarify them:

1. **Local training:** the optimizer, learning rate (and any decay), momentum and weight decay, and the mini-batch
   size b for labeled and unlabeled data.
2. **τ and τ′:** which values were used for the results in Tables 3 and 4 for each dataset (Fig. 6 shows an
   ablation over τ, but not the default)? Were FedAvg/FedProx trained with the same number of local steps?
3. **Rounds:** how many communication rounds T were used for Table 3, and was the same number used for Table 4
   (α = 1)? On CIFAR-10 at α = 1 my runs reach your Table 4 numbers at about round 200 (FedLabel 47.6 %, FedAvg
   39.6 %, 50-round averages), while at α = 0.1 they reach your Table 3 numbers only after about 800 rounds.
4. **β and λ₀:** which values were used in Tables 3 and 4 (Appendix Fig. 8 suggests β ∈ [0.3, 0.5])?
5. **Reported accuracy:** Table 3 says "test accuracy … on each client's local data" — is it the global model on
   the pooled 15 % test set, or an average over the clients' local test data? Is it the last round, the best
   round, an average over the last rounds, or the round with the best validation accuracy (5 % validation split)?
6. **Augmentation and model:** what weak augmentation was used for the labeled data and for pseudo-labeling? Were
   horizontal flips used on OrganAMNIST, which has left/right organ classes? Did the ResNets use BatchNorm or
   GroupNorm, and the CIFAR-style stem (3×3 convolution, no max-pool) or the ImageNet stem (7×7, max-pool)?
7. **Code:** is the implementation available, or could you share it?

My reason for asking: on CIFAR-10 at α = 0.1 my results are close to yours (FedAvg 28.7 % vs. your 28.83 %;
FedLabel 50.1 % at round 800 vs. your 46.05 %). At α = 1, however, and on OrganAMNIST, my numbers are much higher,
mostly for the supervised baseline:

- CIFAR-10, α = 1 (800 rounds, two seeds): FedAvg 60.3 / 62.9 % (your 40.11 %, and above your FedAvg (100 %) of
  57.17 %), FedLabel 73.7 / 79.8 % (your 48.89 %)
- OrganAMNIST, α = 0.1: FedAvg 55.0 % (your 41.90 %), FedLabel 67.6 % (your 69.43 %)
- OrganAMNIST, α = 1: FedAvg 89.6 % (your 59.74 %, and above your FedAvg (100 %) of 81.49 %), FedLabel 93.6 %
  (your 79.76 %)

I have checked my pipeline: no image is shared between the training and test sets, exactly 5 % (OrganAMNIST) or
20 % (CIFAR-10) of each client's data is labeled, FedAvg trains only on the labeled data, and a control run with
shuffled labels stays at chance accuracy. For reference, the MedMNIST v2 benchmark reports 90.0 % for ResNet-18
(28×28) on OrganAMNIST with all labels. I therefore suspect a difference in the training configuration (most
likely the number of rounds) or in how accuracy is reported.

My OrganAMNIST setup: 10 clients, 3 per round, Dirichlet α, 5 % labels per client chosen uniformly at random;
ResNet-18 with BatchNorm, 28×28 inputs; SGD with learning rate 0.01, momentum 0.9, weight decay 5e-4; batch size
20 for labeled and unlabeled data, τ = τ′ = 30 steps, 800 rounds; weak view random crop (no flips), strong view
RandAugment (1, 10); variance confidence, λ₀ = 1, β = 0.95 (α = 0.1) and 0.5 (α = 1); evaluated on the official
MedMNIST test split. For CIFAR-10 I use 100 clients with 10 per round, ResNet-34 (CIFAR-style stem), the same
optimizer, batch size 20, τ = τ′ = 15, β = 0.5, 800 rounds, evaluated on the official test set. Numbers are from a
single seed unless stated.

Thank you very much for your time. Any details you can share would help me a lot.

Best regards,
[Your name]
[Department, University]

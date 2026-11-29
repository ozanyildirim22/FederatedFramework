# Handoff 4 — this conversation (2026-11-29)

Repository: https://github.com/ozanyildirim22/FederatedFramework, branch `main`, pushed up to `ea001d9`.
Nothing is uncommitted. All 140 tests pass (`python -m pytest -q tests`).

**Working rules from the user** (unchanged from handoff 3, plus what came up here)
- Commit and push only when the user says so.
- Use **Fast GPU mode** for every framework run.
- The user is a beginner: explain simply, with small tables.
- Experiments run on Colab (A100 80 GB). The user opens the GUI through Colab's port proxy
  (last: `https://7860-gpu-a100-hm-euw4a0-20u1r7amb176b-a.europe-west4.prod.r.colab.dev/`, changes per runtime/port) in **their own Chrome** (Claude in Chrome); the
  built-in browser pane is not signed in to Google and gets a 404. Run folders: `/content/drive/MyDrive/ssfl/runs`.
- Restart the Colab GUI cell (after `git pull`) only when nothing is running. The user keeps the Colab
  notebook tab open; a closed/idle tab killed one runtime (the FedLabel run was resumed from its checkpoint).
- When offered "workaround to save ~1 h" vs "simple way", the user chose the simple way.
- The user wants paper-like curves (evaluate every round, moving average).
- **Run experiments only in the framework on Colab, never on the user's laptop** (a local run was stopped on request).
- If the GUI tab freezes (long charts), open a new tab; a blank first load needs a reload.
- **Parallel runs: group by length.** Run FedLabel runs together, not beside a FedAvg run (FedAvg finishes in
  ~40 min and the A100 then runs one FedLabel alone for hours at low load). If short and long runs share a
  job, queue enough runs that a freed slot immediately starts the next one. The runner refills free slots
  from the job's queue; with **➕ Add to queue** more runs can be put into a job that is already running.

---

## 1. Code changes in this conversation

| Commit | Change |
|---|---|
| `317ab6e` | `configs/grids/beta_val.yaml`: FedLabel β ∈ {0.3, 0.5, 0.7, 0.9} chosen by validation (80/5/15 resplit, eval every 5, Fast GPU), OrganAMNIST then CIFAR-10, test1 settings. Run with `--parallel 4 --set output_dir=/content/drive/MyDrive/ssfl/runs_betaval data.root=/content/drive/MyDrive/ssfl/data`. **Not run yet.** |
| `5b7967f` | Moving-average line (off / 10 / 25 / 50 / 100 rounds, "Average only") in Live charts and Results → Curves; raw values drawn pale behind the average (`smooth_frame`, `color_map`). |
| `d63f87c` | Hovering a run chip in the status banner shows a details card (`_run_card`): folder, data, clients, model, lr/batch/seed, params, rounds, last/best/avg-50 accuracy, pseudo-labels, speed. |
| `3a3da55` | `data.aug_policy`: `standard` or `pathology`. **PathMNIST preset uses `pathology`**: random 90° rotations + flips, H&E stain jitter (Tellez 2019: weak 0.05, strong 0.2, in optical-density space), RandAugment without Solarize/Posterize/Equalize. CPU and GPU pipelines; `standard` is bit-identical to before. GUI dropdown; recorded in `summary.json`. Tests: `tests/test_augment.py`. No PathMNIST run with it yet. |
| `bd61caa` | Live dashboard: "Runs shown" boxes (filter live charts + cards), one labelled card row per run, accuracy chart axis ranges (Round from/to, 0 = automatic; Accuracy from/to) + Reset axes. Results → Curves follows the run selection (`.change`, re-sent colour map). Downloads (run files, leaderboard CSV, LaTeX) are `data:` links (`download_link`), because Gradio's file links pointed at Colab's internal host (`http://gpu-…internal:8007/…`) and failed with "connection to server was lost"; run files download as `<run folder>_<file>`. |

| `278c356` | **➕ Add to queue** (Experiment tab): puts the form's runs (one per ticked algorithm) into the *running* experiment job. A parallel job starts them as soon as a slot is free (`ParallelRunner.add`, refused once the runner has closed); a one-at-a-time job runs them after the current ones. Refused while pausing/stopping or for a grid job. Use it to keep every slot busy (e.g. add the next FedLabel run when FedAvg finishes). "Runs shown" keeps your choice; added runs appear ticked. Tests in `tests/test_parallel.py`. |

| `48926ad` | `resnet18_imagenet` / `resnet34_imagenet` (or `model.params.stem: imagenet`): torchvision's ImageNet stem (7×7 stride 2 + max-pool), 32×32 → 8×8 after the stem. Default CIFAR-style ResNets unchanged. |
| `ea001d9` | Results → Curves: Round from/to, Y from/to (from = to → automatic), Reset; live chart axis controls in one compact row. |

**The Colab GUI runs build `48926ad`** (Curves axis controls `ea001d9` need one more `git pull` + restart when nothing runs).

## 2. Experiment results (single seed, official test split, test1 settings, Fast GPU, eval every round unless noted)

| Run | Final (r800) | Best | Avg last 50 rounds | Paper |
|---|---|---|---|---|
| `cifar10_a0p1_b050_fedlabel` (α 0.1, β 0.5) | **50.1** | 58.2 | 44.1 | 46.05 ± 1.09 (Table 3) |
| `cifar10_a0p1_b050_fedavg` (α 0.1) | **28.7** | 36.8 | — | 28.83 |
| `cifar10_a0p1_b090_fedlabel` (α 0.1, β 0.9, eval every 50) | 47.0 | 47.0 | — | — |
| `organamnist_a1_b050_fedlabel` (α 1, β 0.5) | **93.6** | 94.3 | 93.0 | 79.76 ± 0.83 (Table 4) |
| `organamnist_a1_b050_fedavg` (α 1) | **89.6** | 91.5 | 90.4 | 59.74 (FedAvg 100 %: 81.49) |
| `organamnist_test1_fast_fedlabel` (α 0.1, β 0.95, eval every 50; handoff 3) | 67.6 | 74.7 | — | 69.43 ± 1.58 |
| `organamnist_test1_fast_fedavg` (α 0.1; handoff 3) | 55.0 | 68.6 | — | 41.90 |
| `cifar10_a1_b050_fedlabel` (α 1, β 0.5) | **73.7** | 83.6 | ~74 | 48.89 ± 0.91 (Table 4) |
| `cifar10_a1_b050_fedavg` (α 1) | **60.3** | 62.0 | 58.4 | 40.11 (FedAvg 100 %: 57.17) |

- **β 0.5 vs 0.9 (CIFAR-10 α 0.1):** β 0.5 was higher at all 16 common evaluation rounds (average 28.6 vs 21.2 %;
  rounds 600–800: 38.2 vs 33.2 %) and left the early 10 % collapse much sooner → β 0.5 used from then on.
- β 0.5 FedLabel CIFAR-10 α 0.1, 50-round averages: 13 % (r1–50) → 23 % (r251–300) → 37.6 % (r601–650) → 44 %
  (last 50); still rising at r800, per-round spread ±6–8 points; no single-class collapse rounds after r254.
- The β 0.5 run was **interrupted at r304** (runtime died) and **resumed from the r300 checkpoint** on a new
  runtime (accuracy continued at 35.7 %, not reset).
- The old `cifar10_a0p1_b090_fedavg` stopped at r186 (19.3 %) on the old build without checkpoint → replaced by
  `cifar10_a0p1_b050_fedavg` (FedAvg does not use β).
- **α 1 results are far above the paper on both datasets** (CIFAR-10 FedAvg with 20 % labels > paper's FedAvg 100 %).
  The user doubted them; checked (section 3): no leak, no bug.
- **8×8 (ImageNet-stem) test, 100 rounds, CIFAR-10 α 1, β 0.5, 4 runs in one job (parallel 4 + Add to queue):**

  | Run (100 rounds) | Final | Best | Avg last 50 |
  |---|---|---|---|
  | FedLabel `resnet34_imagenet` (`cifar10_a1_b050_r34in_r100_fedlabel`) | 39.0 | 42.8 | 32.5 |
  | FedLabel `resnet34` (`cifar10_a1_b050_r34_r100_fedlabel`) | 33.6 | 33.6 | 25.4 |
  | FedAvg `resnet34_imagenet` | 27.6 | 27.8 | 23.1 |
  | FedAvg `resnet34` | 33.4 | 35.3 | 31.1 |

  Opposite effects (FedLabel up, FedAvg down); 100 rounds and one seed are too early to say whether the model
  variant explains the gap to the paper. Speed: FedLabel ~20.6 (8×8) vs ~29.6 s/round with 4 runs sharing the GPU,
  both took 26.6 min in total; FedAvg no difference (small batches → per-step overhead dominates).
  **Proposed next:** 8×8 FedLabel + FedAvg for 800 rounds (≈ 3 h) to compare with 73.7 / 60.3 and the paper.
- **Parallel runs (A100), measured:** FedLabel 13.0 s/round alone vs ~15 s with FedAvg beside it; FedAvg 2.8 → 3.1 s
  → about **1.8× throughput** with 2 parallel runs.

## 3. Findings

- **OrganAMNIST α 1 numbers checked:** 0 identical images between train (34,561) and test (17,778); nearest-train
  pixel difference median 37/255 (no near-copies); 5 % labels = 1,729 images (142–198 per client); FedAvg trains on
  labeled data only; official MedMNIST split (test = other CT scans).
- **CIFAR-10 α 1 checked:** losses use only pseudo-labels (hidden labels only in `_pl_correct`), official test set
  (`make_holdout` → `parts[1]`), labeled split exactly 20 %, evaluation in eval mode on all 10,000 test images, model
  from scratch. **Shuffled-label control** (same pipeline, FedAvg, 40 rounds): real labels 13 → 29 %, shuffled labels
  9.8–10.8 % (chance) → no leak. Our ResNets are CIFAR-style (3×3 stem, no max-pool), possibly unlike the paper's.
- **MedMNIST v2 benchmark (corrected):** ResNet-18 (28) OrganAMNIST ACC **90.0 %**, PathMNIST **90.7 %**
  (ResNet-18 (224): 92.0 / 90.9), full labels, Adam 1e-3, 100 epochs. (An earlier answer said 93–95 % — wrong.)
- **CIFAR-10 matches the paper; OrganAMNIST is much higher than the paper** (FedAvg especially, and α 1 FedAvg with
  5 % labels > paper's FedAvg 100 %). Suspected cause: training setup the paper does not state.
- **Paper (ICCV PDF + arXiv appendix `C:\Users\ozan\Desktop\Federated Learning\arxiv_paper.pdf`) states:**
  CIFAR-10 ResNet-34, 100 clients, 10 %/round; OrganAMNIST ResNet-18, 10 clients, 30 %/round; α 0.1 default
  (Table 4 α 1); uniform labeled split; RandAugment(1, 10); variance confidence; 80/5/15 split; 3 seeds;
  β 0.3–0.5 best (Fig. 8). **Missing:** optimizer/lr/batch size, τ/τ′ used in tables, rounds, β/λ₀ in tables,
  how test accuracy is chosen (final/best/best-val; global vs "each client's local data"), weak augmentation
  and flips on OrganAMNIST, BN vs GN, code. Author e-mails in the paper: yaejeec@andrew.cmu.edu,
  gaurij@andrew.cmu.edu, dbdim@amazon.com.
- **Noise:** α 0.1 curves swing ±10 points per round (uneven classes, 10 of 100 clients per round); α 1 curves are
  smooth (OrganAMNIST α 1 looks like the paper's figures). Report averages of the last 50 rounds and 3-seed means.
- **Augmentation research:** PathMNIST's test set (CRC-VAL-HE-7K) is from another clinical center; Tellez 2019:
  without colour augmentation external AUC 0.56–0.72, with HED/HSV 0.97 → stain jitter. MedAugment excludes
  invert/equalize/solarize for medical images and beat RandAugment on 4 medical datasets (none MedMNIST). No study
  found that tests augmentations on OrganAMNIST itself. The teacher asked for dataset-specific augmentation; the
  user asked to build it **only for PathMNIST**.
- **`thesis.yaml` is too big**: 386 runs × 1000 rounds on the full presets (OrganAMNIST full preset ~29 s/round
  without fast mode) → weeks of A100 time.
- **Colab / Gradio quirks:** the GUI page sometimes loads blank → reload (once or twice). Clicking a scenario radio
  sometimes does not load the preset (fields stay on OrganAMNIST defaults) → click another scenario, then back,
  and check the values. The GUI ETA is wrong for parallel jobs. Gradio: a multiselect's `.input` delivers the old
  value; LinePlots need the colour map re-sent to redraw; `x_lim=None` does not clear an x range.

## 4. Next steps

1. **8×8 model, 800 rounds** (CIFAR-10 α 1, FedLabel + FedAvg, `resnet34_imagenet`) to test whether the model variant
   explains the gap to the paper (compare with 73.7 / 60.3 and 48.89 / 40.11). Not started; the user was asked.
2. **`git pull` + restart the Colab GUI** once nothing runs (gets `ea001d9`), and give Claude the link.
3. **E-mail to the FedLabel authors**: draft below; the user reviews it with the teacher and sends it themselves.
4. **β-validation grid** (`beta_val.yaml`, Thesis grid tab, parallel 4, output `runs_betaval`; estimate 1.5–2 h
   OrganAMNIST + 6–8 h CIFAR-10). Postponed because the user wanted α 1 results first.
5. **Main thesis table**: proposed a smaller grid instead of `thesis.yaml`: test1 settings, chosen β, FedLabel +
   FedAvg, FedProx, FixMatch, UDA, FedMatch, FedTriNet, FedAvg (100 %), OrganAMNIST and CIFAR-10 α 0.1 (α 1 if time),
   seeds 42/43/44 (~48 runs). Open decision for the user/teacher: test1 settings or the ADD's full presets.
6. **PathMNIST** runs with the new `pathology` augmentation (none yet); optionally compare with `standard`.
7. Small open issues: with no run selected, Results → Curves keeps a faint old legend; GUI ETA for parallel jobs.

## 5. Useful commands

```bash
python -m pytest -q tests                                   # 140 tests
python -m ssfl --grid configs/grids/beta_val.yaml --dry-run
python -m ssfl --grid configs/grids/beta_val.yaml --parallel 4 \
    --set output_dir=/content/drive/MyDrive/ssfl/runs_betaval data.root=/content/drive/MyDrive/ssfl/data
python -m ssfl --resume <run folder>
python -m ssfl --list-resumable --runs-dir <runs dir>
```

---

## Appendix: e-mail draft to the FedLabel authors (not sent)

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
3. **Rounds:** how many communication rounds T were used for Tables 3 and 4?
4. **β and λ₀:** which values were used in Tables 3 and 4 (Appendix Fig. 8 suggests β ∈ [0.3, 0.5])?
5. **Reported accuracy:** Table 3 says "test accuracy … on each client's local data" — is it the global model on
   the pooled 15 % test set, or an average over the clients' local test data? Is it the last round, the best
   round, or the round with the best validation accuracy (5 % validation split)?
6. **Augmentation and model:** what weak augmentation was used for the labeled data and for pseudo-labeling? Were
   horizontal flips used on OrganAMNIST, which has left/right organ classes? Did the ResNets use BatchNorm or
   GroupNorm?
7. **Code:** is the implementation available, or could you share it?

My reason for asking: on CIFAR-10 at α = 0.1 my results are close to yours (FedAvg 28.7 % vs. your 28.83 %;
FedLabel 50.1 % at round 800 vs. your 46.05 %). On OrganAMNIST, however, my numbers are much higher, mostly for
the supervised baseline:

- α = 0.1: FedAvg 55.0 % (your 41.90 %), FedLabel 67.6 % (your 69.43 %)
- α = 1: FedAvg 89.6 % (your 59.74 %, and above your FedAvg (100 %) of 81.49 %), FedLabel 93.6 % (your 79.76 %)

I have checked my pipeline: no image is shared between the training and test sets, exactly 5 % of each client's
data is labeled (1,729 images in total), and FedAvg trains only on the labeled data. For reference, the MedMNIST v2
benchmark reports 90.0 % for ResNet-18 (28×28) on OrganAMNIST with all labels. I therefore suspect a difference in
the training configuration or in how accuracy is reported.

My OrganAMNIST setup: 10 clients, 3 per round, Dirichlet α, 5 % labels per client chosen uniformly at random;
ResNet-18 with BatchNorm, 28×28 inputs; SGD with learning rate 0.01, momentum 0.9, weight decay 5e-4; batch size
20 for labeled and unlabeled data, τ = τ′ = 30 steps, 800 rounds; weak view random crop (no flips), strong view
RandAugment (1, 10); variance confidence, λ₀ = 1, β = 0.95 (α = 0.1) and 0.5 (α = 1); evaluated on the official
MedMNIST test split, one seed. For CIFAR-10 I use 100 clients with 10 per round, ResNet-34, the same optimizer,
batch size 20, τ = τ′ = 15 and β = 0.5.

Thank you very much for your time. Any details you can share would help me a lot.

Best regards,
[Your name]
[Department, University]

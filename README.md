# SSFL — Semi-Supervised Federated Learning framework

A modular, plug-and-play PyTorch framework that follows the three-tier architecture
of the project (Data Manager → Client Side → Server Side). Every component is
selected **by name from a YAML file**, and new algorithms are added with a single
decorator — no framework code has to change.

```
ssfl/
├── registry.py          # name -> class registries (the plug-and-play mechanism)
├── config.py            # typed dataclass config, YAML loading, CLI overrides
├── data/                # ── Tier 1: Data Management Module
│   ├── datasets.py      #   CIFAR-10, OrganAMNIST, PathMNIST, synthetic
│   ├── partition.py     #   Partitioner: IID / Dirichlet(alpha) non-IID + labeled/unlabeled split
│   ├── augment.py       #   Augmentation Factory: weak (flip+crop) / strong (RandAugment+Cutout); pathology policy
│   └── manager.py       #   DataManager: builds every client's labeled & unlabeled loaders
├── strategies/          # ── Tier 2: Client-Side Execution Module
│   ├── base.py          #   Training Protocol Interface (epochs, backprop, FedProx term)
│   ├── algorithms.py    #   Pseudo-Labeling Engines: supervised, pseudolabel, fixmatch, fedlabel
│   ├── baselines.py     #   fedavg, fedprox (labeled-only FL baselines)
│   ├── fedavg_flute.py  #   fedavg_flute (Microsoft FLUTE's FedAvg)
│   ├── fedmatch.py      #   FedMatch (inter-client consistency + sigma/psi decomposition)
│   └── fedtrinet.py     #   FedTriNet (local / global / combined models + dynamic threshold)
├── losses.py            #   Composite Loss Calculator (CE + masked CE + KL consistency)
├── client.py            #   Client: load W_t -> local train -> return delta_w_k
├── server/              # ── Tier 3: Server-Side Aggregation Module
│   ├── server.py        #   client selection (fraction C), broadcast, aggregation, evaluation
│   └── aggregators.py   #   fedavg, fedavgm, fedadam, fedmedian
├── models.py            # simple_cnn, resnet18, resnet34 (BatchNorm or GroupNorm); *_imagenet stems
├── experiment.py        # wires everything + logging (metrics.csv, summary.json, model)
└── grid.py              # runs a whole grid of experiments from one YAML (resumable)
```

## Google Colab

Open `colab/SSFL_Colab.ipynb` in Colab
([direct link](https://colab.research.google.com/github/ozanyildirim22/FederatedFramework/blob/main/colab/SSFL_Colab.ipynb)),
select a GPU runtime and run the cells — it clones this repository automatically.

## Install

```bash
git clone https://github.com/ozanyildirim22/FederatedFramework.git
cd FederatedFramework
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .[dev,gui]
```

## Graphical interface — SSFL Studio

```bash
python -m ssfl --gui          # opens http://127.0.0.1:7860
```

* **🧪 Experiment** — click a **scenario** card (Quick demo, OrganAMNIST, PathMNIST, CIFAR-10),
  tick one or **several algorithms** (they run one after another on the same data split),
  set the labeled ratio / rounds / non-IID α, and press **🚀 Launch**. Each algorithm's
  parameters appear as a form with explanations; nothing has to be typed as JSON.
  The dashboard shows live KPI cards (test accuracy, best accuracy, pseudo-label mask
  and accuracy, loss, ETA) and charts; **🧩 Preview split** shows how the classes are
  spread across clients. Refreshing the page re-attaches to a running job.
  **⏸ Pause** finishes the current round, saves a checkpoint and stops the queue (algorithms
  still waiting are saved too); **⏯ Resume** lists the paused runs and continues them from there.
  **Parallel runs** (*Server & run*) runs the ticked algorithms at the same time (see below).
* **🗺️ Thesis grid** — run `configs/grids/thesis.yaml` (or the seconds-long `demo.yaml`)
  with a live status table; finished runs are skipped, paused ones continue (⏸ Pause, then
  Run grid again).
* **🏆 Results** — leaderboard, curves of any metric, and the **thesis table**
  (best accuracy per algorithm × dataset × label ratio) with CSV and LaTeX download.
* **📘 Guide** — what every algorithm does and how to use the studio.
* In Colab, run the notebook's GUI cell:
  `!python -m ssfl --gui --share --data-dir "{DATA_DIR}" --runs-dir "{RUNS_DIR}"`.
  It starts the GUI as a fresh process (always the latest cloned code) and prints a public
  `gradio.live` link. The **build** chip in the header shows the git commit the GUI runs.

## Run

```bash
python -m ssfl --list                                   # show every registered component
python -m ssfl -c configs/quick_test.yaml               # 10-second sanity check, no download
python -m ssfl -c configs/cifar10_fedlabel.yaml         # cross-device, 100 clients, C = 0.1
python -m ssfl -c configs/organamnist_fedlabel.yaml     # cross-silo, 10 clients, C = 1.0
python -m ssfl -c configs/pathmnist_fedlabel.yaml
```

Change anything from the command line with `--set` (dotted keys):

```bash
python -m ssfl -c configs/cifar10_fedlabel.yaml --set data.labeled_ratio=0.5 strategy.name=fixmatch
python -m ssfl -c configs/organamnist_fedlabel.yaml --set data.labeled_ratio=0.2 data.alpha=0.1
python -m ssfl -c configs/cifar10_fedlabel.yaml --set strategy.params.selection=global   # ablation
python -m ssfl -c configs/cifar10_fedlabel.yaml --set strategy.prox_mu=0.01              # + FedProx
```

### Full thesis grid

`configs/grids/thesis.yaml` lists every run of the thesis: the 3 datasets × 2 label ratios ×
α ∈ {0.1, 1.0} × the FedLabel paper's comparison (FedAvg, FedProx, FedAvg+FixMatch, FedAvg+UDA,
FedProx+FixMatch, FedProx+UDA, FedTriNet, FedMatch, FedLabel), FedAvg / FedProx with 100% labels
(upper bounds) and FedLabel ablations on λ₀, τ (5 / 20 / 50 steps), β (0.3 to 0.9), model selection,
h(·) (max-prob, entropy) and strong augmentation on/off, following the paper and its appendix A.
Like the paper, the main runs use 3 seeds: 146 runs with seed 42 (the presets' seed) first, then 240 for seeds 43 and 44
(386 in total). The Results tab averages seeds (mean ± std); `seeds: [42]` gives a single pass.

The paper's test protocol (appendix A) is the default: `data.holdout=resplit data.val_ratio=0.05
data.test_ratio=0.15` pools all splits and re-divides them 80% train / 5% validation / 15% test.
`data.holdout=official data.val_ratio=0` uses the datasets' own test sets instead (runs before
2026-12-11; a resumed run saved before these options existed keeps them). Any run with a
validation set (`data.val_ratio > 0`) also records `val_*` metrics and the test accuracy at the
best validation round. Every round records the local training time per client (`client_s`) and
the server's own time (`server_s`), as in the paper's computation-cost table (Table 7).

```bash
python -m ssfl --grid configs/grids/thesis.yaml --dry-run              # list the runs
python -m ssfl --grid configs/grids/thesis.yaml --only organamnist     # run a subset
python -m ssfl --grid configs/grids/thesis.yaml --set output_dir=/content/drive/MyDrive/ssfl/runs
```

A run whose `runs/<name>_*/summary.json` already exists is skipped, so an interrupted grid
continues where it stopped (`--no-resume` runs everything again). A paused or interrupted run with
a checkpoint continues from that checkpoint instead of starting again.

### Parallel runs

With small batches a large GPU mostly waits for Python (an A100 is often only 25-30% busy), so
running several experiments **at the same time** finishes a batch of runs much sooner. Each run is
its own Python process (one process per run avoids Python's global interpreter lock) and gives the
same result as when it runs alone.

* GUI: **Parallel runs** under *Server & run* (Experiment tab: the ticked algorithms; also used by
  ⏯ Resume) and next to *Skip finished* in the Thesis grid tab. ⏸ Pause / ■ Stop act on every
  running run.
* Command line: `python -m ssfl --grid configs/grids/thesis.yaml --parallel 3`. Ctrl+C pauses all
  running runs after their round, Ctrl+C again stops them; the same command continues later.
* How many: 2-4 on an A100 / H100 (each run needs ~1-2 GB of GPU memory and one CPU core);
  1 on small GPUs, which are already busy with one run. Datasets are downloaded once before the
  runs start.

### Pause and resume

A run can be paused and continued later, also on another day or after a Colab disconnect:

* **Pause**: GUI **⏸ Pause**, or **Ctrl+C** on the command line (Ctrl+C twice stops at once). The run
  finishes its current round, writes `checkpoint.pt` and gets the status `paused`.
* **Automatic checkpoints**: every `server.checkpoint_every` rounds (default 25; GUI *Server & run*),
  so a crashed or disconnected run can be continued from its last checkpoint; the rounds after it
  are trained again. `0` = checkpoints only on pause.
* **Resume**: GUI **⏯ Resume**, or

```bash
python -m ssfl --list-resumable --runs-dir /content/drive/MyDrive/ssfl/runs
python -m ssfl --resume /content/drive/MyDrive/ssfl/runs/cifar10_fedlabel_l0p2_a0p1_20261127-150500
python -m ssfl --resume runs/<run folder> --set server.rounds=1500       # also: train longer
```

The run continues in the same folder: `metrics.csv` keeps the earlier rounds and the result is the
same as without the break (same model, client sampling and random numbers). The checkpoint holds the
global model, the history, every random generator and the algorithm's server-side state (FedMatch
helpers, FedTriNet local models, server momentum); it is deleted when the run finishes.

To clear previous runs (e.g. after an algorithm change), delete their folders. The command lists the
matching runs and asks first; a run that is still running is never deleted. The GUI has the same
option under **Results → 🗑️ Clear runs**.

```bash
python -m ssfl --clear-runs --dry-run                                # list every run folder in ./runs
python -m ssfl --clear-runs --algorithm fedlabel                     # all FedLabel runs
python -m ssfl --clear-runs --status unfinished --yes                # paused / queued / stopped / error / interrupted / partial
python -m ssfl --clear-runs --runs-dir /content/drive/MyDrive/ssfl/runs --only organamnist
```

Or from Python:

```python
from ssfl import Experiment
history = Experiment.from_yaml("configs/cifar10_fedlabel.yaml", ["server.rounds=50"]).run()
```

Every run writes `runs/<name>_<timestamp>/` with:

* `config.yaml`: **every** setting, including all algorithm and aggregator parameters
  (defaults written out), so this file alone reproduces the run;
* `metrics.csv`: per round loss, mask rate, pseudo-label accuracy, test accuracy and time;
* `summary.json`: status (`running` / `paused` / `finished` / `stopped` / `error`), start time, setup /
  training / total time, seconds per round, best accuracy and its round, final metrics, DataLoader
  workers, precision, and the environment (GPU, PyTorch, Python, code commit and git branch; a run resumed on another branch records both, e.g. `main → gui-lab-notebook`). It is updated after
  every round, so stopped or interrupted runs keep their timing too;
* `global_model.pt`: the final global model;
* `checkpoint.pt` + `checkpoint.json`: only while a run is paused / unfinished (see *Pause and resume*).

The GUI's **🏆 Results → 🔍 Run details** shows all of this for one run, with its curves, download
buttons and **Load these settings into Experiment**.

## Built-in algorithms

| Client strategy (`strategy.name`) | Description |
|---|---|
| `fedavg` | FedAvg (McMahan et al., 2017) on each client's labeled data. With `data.labeled_ratio=1.0` → fully supervised upper bound. (`supervised` is the same algorithm.) |
| `fedavg_flute` | FedAvg as in [Microsoft FLUTE](https://github.com/microsoft/msrflute). Differs from `fedavg`: local training is one pass over the client's labeled data, last smaller batch included (`strategy.local_steps` is not used; `desired_max_samples` can stop it earlier); clients are weighted by the labeled samples they trained on, not by their dataset size; momentum is classical, not Nesterov. FLUTE does not send BatchNorm statistics, here they are averaged. |
| `fedprox` | FedProx (Li et al., 2020): FedAvg + proximal term `mu/2·‖w − W_t‖²` (`mu`, default 0.01). |
| `fedmatch` | FedMatch (Jeong et al., ICLR 2021): weights `sigma + psi`; `sigma` learns from labeled data, `psi` from unlabeled data. Pseudo-labels come from a vote of the local model and `num_helpers` helper models chosen by the server (nearest neighbours of a model embedding), enforced on the strong view, + inter-client KL consistency and L1/L2 terms on `psi`. Params: `tau`, `lambda_s`, `lambda_iccs`, `lambda_l1`, `lambda_l2`, `num_helpers`, `helper_every`, `decompose`. |
| `fedtrinet` | FedTriNet (Che et al., 2021): `pretrain_rounds` of FedAvg on labeled data, then three players — the client's previous local model, the global model and a combined model (global shallow layers + local deep layers) — average their softmax outputs to give pseudo-labels. These are kept above a dynamic threshold `theta(t)`: clients upload `max p_G`, the server averages it, and the threshold decays with the paper's schedule (`alpha`=0.93). Params: `pretrain_rounds`, `alpha`, `lambda_u`, `finetune_steps`, `global_layers`, `unsup_view`. |
| `fedlabel` | FedLabel (Cho et al., ICCV 2023); client algorithm from the `test1` implementation, data from the framework's preprocessing. **Stage 1:** τ steps (`sup_steps`, else `strategy.local_steps`, else `sup_epochs`, else 15) of supervised training from W_t give the local model w_L. **Stage 2:** a new model w_U, again from W_t, takes τ′ unlabeled steps (`unsup_steps` / `unsup_epochs`, same order, default 15): per sample, the global and local model are scored on the weak view with h(·) (`confidence`: variance of the logits, log K − entropy, or max probability); the global model gives the hard pseudo-label only if strictly more confident (ties → local), kept if its top probability > β (`beta`). w_U trains on the kept samples' strong view only (a step with fewer than two kept samples is skipped): cross-entropy plus, where the other model predicts the same class, λ_k·KL(s̄ ‖ s(w_U)) with λ_k = λ₀·min(1, h(s̄)/h(s*)) (`lambda0`), both averaged over the samples they apply to. **Stage 3:** the client uploads Δw_L + Δw_U for parameters, the mean of the two for BatchNorm statistics; the server weights it by r_k = labeled set size + kept unlabeled samples (`weight_by_used`). `selection: local\|global` and `confidence` give the ablations. |
| `fedlabel_flute` | FedLabel as in [Microsoft FLUTE](https://github.com/microsoft/msrflute), ported from the first author's code before the paper. Differs from `fedlabel`: confidence = variance of the probabilities; KL always towards w_L (`kl_target: other` takes the model not chosen for the pseudo-label instead, as in the paper), on the weak view, with a small weight (`lambda_kl` 0.05); a penalty towards W_t (`l2_lambda`); no unlabeled training in the first `burn_in` rounds; gradients never cleared between unlabeled steps (`accumulate_grad`); the server averages w_L and w_U over the clients separately and then takes the mean of the two (`merge: sum` adds the two updates instead, weighted by r_k, as in the paper). `confidence_on: logits`, `kl_view: strong` and `unsup_reduction: batch` switch the other differences to the paper; with all of them, `lambda_kl: 1`, `l2_lambda: 0`, `burn_in: 0` and `accumulate_grad: false` it is the algorithm of `fedlabel`. Use it with `configs/cifar10_fedlabel_flute.yaml`, which sets FLUTE's learning rate, batch size, BatchNorm and augmentation; `configs/grids/flute.yaml` compares it with the paper's numbers. |
| `pseudolabel` | Hard pseudo-labels above threshold `tau` (Lee, 2013). |
| `fixmatch` | Weak-view pseudo-label enforced on strong view (FedAvg+FixMatch; with `strategy.prox_mu` FedProx+FixMatch). |
| `uda` | UDA (Xie et al., 2020): sharpened weak-view prediction (T = 0.4, confidence mask 0.8) is the KL target for the strong view (FedAvg+UDA; with `strategy.prox_mu` FedProx+UDA). |
| any + `strategy.prox_mu > 0` | Adds the FedProx proximal term to any strategy (e.g. FixMatch + FedProx). |

Each algorithm's docstring (`ssfl/strategies/*.py`) gives the equations and lists
every implementation choice the paper leaves open.

| Dataset (`data.dataset`) | Classes | Train / test | Setting in the presets |
|---|---|---|---|
| `cifar10` | 10 | 50,000 / 10,000 (32×32 RGB) | cross-device: 100 clients, C = 0.1, 20% / 50% labels, **ResNet-34** |
| `organamnist` | 11 | 34,561 / 17,778 (28×28 gray) | cross-silo: 10 clients, C = 1.0, 5% / 20% labels, ResNet-18 |
| `pathmnist` | 9 | 89,996 / 7,180 (28×28 RGB, val split unused) | cross-silo: 10 clients, C = 1.0, 5% / 20% labels, ResNet-18 |

All presets follow the ADD: Dirichlet α = 1.0 (the grid also runs 0.1), 1,000 rounds, evaluation every
5 rounds, uniform random labeled/unlabeled split per client. **Augmentation (default
`data.aug_policy=randaugment_only`)** follows the FedLabel paper, which names only RandAugment (eq. 5):
no flip and no crop; labeled images and the weak view are the plain images, the strong view is
RandAugment (N = 1, M = 10) of the plain image. `data.aug_policy=standard` gives the earlier setup
(weak view = flip + crop, strong view = weak + RandAugment, also used on labeled images), which
gives much higher accuracy than the paper reports; runs saved before this option existed keep it
when resumed. `data.freeze_aug=true` makes one weak and one strong view per image and reuses them in
every round (as FLUTE does). `data.cutout=true` adds Cutout, `data.split=stratified` keeps class
proportions. With `standard`, horizontal flips are **off for OrganAMNIST**: its classes include left and right
femur, kidney and lung, and a flipped left kidney would keep the label "left" (`data.hflip=true|false`
overrides; the run summary records what was used). **PathMNIST uses `data.aug_policy=pathology`**:
H&E tissue has no orientation and its test set comes from another clinical center, so both views add
random 90° rotations, the weak view adds light H&E stain jitter and the strong view strong stain jitter
(Tellez et al. 2019, HED-light 0.05 / HED-strong 0.2), and RandAugment leaves out Solarize, Posterize
and Equalize. Every other preset uses the default `randaugment_only`. Every evaluation reports Top-1 accuracy and macro-averaged precision, recall and F1
(`test_precision`, `test_recall`, `test_f1`); the Results tab's thesis table also gives the relative
ratio method / FedAvg (ADD Eq. 7).

The ResNets are **CIFAR-style** (3×3 first convolution, stride 1, no max-pool), so the first stage
works on the full 32×32 (or 28×28) image. `resnet18_imagenet` / `resnet34_imagenet` (or
`model.params.stem: imagenet`) use torchvision's ImageNet stem instead (7×7 convolution with stride 2,
then a 3×3 max-pool with stride 2): the image is 8×8 (7×7 for MedMNIST) after the stem, as in papers
that use `torchvision.models.resnet18/34` unchanged. Expect lower accuracy on small images with it.

All three download automatically into `data.root` the first time they are used.

| Aggregator (`server.aggregator`) | Description |
|---|---|
| `fedavg` | Dataset-size weighted average of `delta_w_k` (`weight_by: num_samples|num_labeled|uniform`). |
| `fedavgm` | FedAvg + server momentum (`beta`). |
| `fedadam` | Adaptive server optimizer (`server_lr`, `beta1`, `beta2`, `tau`). |
| `fedmedian` | Coordinate-wise median (robust aggregation). |

## Communication round (what `Experiment.run_round` does)

1. **Client selection** — server samples `round(C · N)` clients uniformly at random.
2. **Broadcast** — current global weights `W_t` are sent to the selected clients.
3. **Local execution** — each client loads `W_t`, trains on its private labeled +
   unlabeled batches with the chosen strategy, and computes `delta_w_k = w_k − W_t`.
4. **Upload** — only `delta_w_k` (and integer buffers) are returned; never data or labels.
5. **Aggregation** — the aggregator combines the updates into `W_{t+1}`.

## Adding your own components

```python
from ssfl import STRATEGIES, AGGREGATORS, Strategy, Aggregator

@STRATEGIES.register("my_algo")
class MyAlgo(Strategy):
    needs_global_model = True        # get a frozen copy of W_t as self.global_model
    def compute_loss(self, model, labeled, unlabeled):
        x, y = labeled                       # weak-augmented labeled batch
        u_weak, u_strong, _ = unlabeled      # 3rd item is the hidden true label (diagnostics only)
        ...
        return self.loss(sup=..., unsup=...)  # CompositeLoss -> (total, logs)

@AGGREGATORS.register("my_rule")
class MyRule(Aggregator):
    def combine(self, key, deltas, weights):   # deltas: (num_clients, *param_shape)
        ...
```

Algorithms with a server-side part (like FedMatch's helper selection or FedTriNet's
threshold) override the server hooks of `Strategy`: `setup(experiment)`,
`prepare_model(model)` (wrap the architecture once), `on_server_round_start(server, selected, rnd)`
and `on_server_round_end(server, updates, global_state, rnd)`. The client-side hooks are
`on_round_start(model, client)` / `on_round_end(model, client)`.

Then use `strategy.name: my_algo` / `server.aggregator: my_rule` in YAML. The same works
for `DATASETS`, `PARTITIONERS` and `MODELS`. See `examples/custom_algorithm.py`.

## Performance notes

* One local step processes `batch_size × (1 + 2·unlabeled_batch_ratio)` images
  (labeled + weak + strong views). The defaults are `unlabeled_batch_ratio: 1` (unlabeled
  batch = labeled batch, as in the FedLabel reference code) and `strategy.local_steps: 15`
  (τ = τ′ = 15 steps per client and round, for every method). Runs before 2026-12-11 used
  ratio 7 and, on the MedMNIST presets, one local epoch.
* Faster iteration while developing: `--set model.name=simple_cnn` or
  `data.unlabeled_batch_ratio=3`, fewer `server.rounds`.
* `data.num_workers` (default `-1` = auto) runs augmentation in background processes.
  Auto uses 0 on Windows (starting a worker costs seconds there) and for small rounds such
  as the quick demo, and up to 4 on Colab / Linux with real datasets. Workers start once per
  client per round, so for tiny rounds they cost more than they save.
* `strategy.grad_clip` (default 5.0) and zero-initialised residual branches keep
  early training stable.

### Large GPUs (A100 / H100 / RTX PRO class)

On a large GPU the training step itself is fast, so the CPU becomes the bottleneck. It decodes
and augments ~480 images per step, about 0.35-0.5 s per step for one process. Two options move
that work to the GPU (**⚡ Fast GPU mode** in the GUI turns on both, plus the cuDNN benchmark):

| Setting | What it does |
|---|---|
| `data.augment_device=gpu` | Keeps the dataset on the GPU (OrganAMNIST 27 MB, CIFAR-10 150 MB) and augments whole batches there: flip + reflect crop, RandAugment with torchvision's own ops and magnitudes, Cutout. About 40 ms per step instead of about 350 ms of CPU work on an RTX 3050 Laptop. Statistically the same views as the CPU pipeline, but not bit-identical: keep `cpu` to reproduce earlier runs. |
| `strategy.precision=bf16` | bfloat16 autocast. It has the float32 range, so no loss scaling is needed (fp16, the old `amp`, made training diverge). Needs hardware bf16 (Ampere or newer); elsewhere it falls back to fp32. About 20% faster on an RTX 3050 Laptop. |
| `strategy.channels_last=true` | NHWC memory layout for convolutions (optional). |
| `strategy.cudnn_benchmark=true` | cuDNN tries its convolution algorithms once per input shape and keeps the fastest. Results are unchanged up to floating-point rounding. On in the CIFAR-10 preset. |
| `strategy.compile=default` | `torch.compile` of the trained model (frozen copies and evaluation stay eager). Fuses GroupNorm / ReLU and similar ops into fewer GPU kernels, which helps when the CPU cannot launch kernels fast enough (small batches on a large GPU). `reduce-overhead` adds CUDA graphs. Needs Triton (Linux / Colab); the first round compiles (about a minute). Off by default. |

To see which of `channels_last` / `cudnn_benchmark` / `compile` helps on your GPU, time a few rounds of each
(training only, nothing is saved; the last column extrapolates to `server.rounds`):

```bash
python -m ssfl -c configs/cifar10_fedlabel.yaml --bench 5 --set data.augment_device=gpu strategy.precision=bf16
```

In SSFL Studio the **⏱️ Speed check** button (Experiment tab) does the same for the current settings
(3 timed rounds per option) and shows the table in its own dashboard tab.

On small GPUs (T4, laptops) the GPU itself is the bottleneck. CPU augmentation of the next batch
already overlaps with training, so `augment_device=gpu` gains little there and can even be slower.

```bash
python -m ssfl -c configs/organamnist_fedlabel.yaml --set data.augment_device=gpu strategy.precision=bf16
```

## Tests

```bash
pytest -q
```

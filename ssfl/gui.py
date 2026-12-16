"""SSFL Studio - graphical user interface (Gradio).

Launch locally:   python -m ssfl --gui           (opens http://127.0.0.1:7860)
Launch in Colab:  from ssfl.gui import launch; launch(share=True)

Tabs
  * Experiment  - pick a scenario and one or more algorithms, adjust the key
                  settings, preview the non-IID split, run (several algorithms
                  run one after another on the same split) and watch a live
                  dashboard. Refreshing the page re-attaches to a running job.
  * Thesis grid - run a whole grid file (configs/grids/*.yaml) with live status.
  * Results     - leaderboard, curves of any metric, thesis table, CSV/LaTeX export.
  * Guide       - what every algorithm does and how to use the studio.

Every list is filled from the registries, so custom strategies, aggregators,
datasets and models registered before ``launch()`` appear automatically.
Their constructor arguments become form fields.
"""
from __future__ import annotations

import argparse
import copy
import html
import json
import math
import re
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from .config import ExperimentConfig
from .runinfo import code_branch, code_version, default_params  # noqa: F401 - re-exported for plug-ins / tests
from .registry import AGGREGATORS, DATASETS, MODELS, PARTITIONERS, STRATEGIES
from .strategies.base import COMPILE_MODES, compile_mode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
GRID_DIR = CONFIG_DIR / "grids"

# ------------------------------------------------------------ catalogue
#: name -> (display name, venue, one-line description, kind)
ALGO_INFO: Dict[str, Tuple[str, str, str, str]] = {
    "fedavg": ("FedAvg", "Baseline · AISTATS 2017",
               "Trains on labeled data only; the server averages updates weighted by data size.", "baseline"),
    "fedavg_flute": ("FedAvg (FLUTE)", "Baseline · Microsoft FLUTE 2022",
                     "FedAvg as in Microsoft's FLUTE code: one pass over the labeled data per round (Local steps "
                     "is not used); the server weights clients by the labeled samples they trained on.", "baseline"),
    "fedprox": ("FedProx", "Baseline · MLSys 2020",
                "FedAvg plus a proximal term μ that keeps local models close to the global model.", "baseline"),
    "fedmatch": ("FedMatch", "SSFL · ICLR 2021",
                 "Weights split into σ (labeled) + ψ (unlabeled); pseudo-labels from a vote with "
                 "helper models of similar clients.", "ssl"),
    "fedtrinet": ("FedTriNet", "SSFL · BigData 2021",
                  "FedAvg warm-up, then local, global and combined models average their predictions; "
                  "dynamic confidence threshold.", "ssl"),
    "fedlabel": ("FedLabel", "SSFL · ICCV 2023",
                 "Supervised local update, then a semi-supervised update from W_t: per sample, the more "
                 "confident of the local and global model gives the pseudo-label; KL to the other model "
                 "where both agree. Uploads Δw_L + Δw_U.", "featured"),
    "fedlabel_flute": ("FedLabel (FLUTE)", "SSFL · Microsoft FLUTE 2022",
                       "FedLabel as in Microsoft's FLUTE code, ported from the first author's code before the "
                       "paper. Averages the supervised and semi-supervised models instead of adding their "
                       "updates. Use it with the CIFAR-10 (FLUTE) scenario.", "ssl"),
    "fixmatch": ("FixMatch", "SSL baseline · NeurIPS 2020",
                 "Weak-view pseudo-label above τ is enforced on the strong view.", "ssl"),
    "uda": ("UDA", "SSL baseline · NeurIPS 2020",
            "Sharpened weak-view prediction is the KL target for the strong view (FedLabel paper baseline).", "ssl"),
    "pseudolabel": ("Pseudo-Label", "SSL baseline · 2013",
                    "Hard pseudo-labels above a confidence threshold τ.", "ssl"),
    "supervised": ("Supervised", "Baseline",
                   "Same as FedAvg on labeled data; with 100% labels it is the upper bound.", "baseline"),
}
ALGO_ORDER = ["fedavg", "fedavg_flute", "fedprox", "fedmatch", "fedtrinet", "fedlabel", "fedlabel_flute", "fixmatch",
              "uda", "pseudolabel", "supervised"]

#: preset file -> (icon, title, subtitle)
PRESET_INFO = {
    "quick_test.yaml": ("", "Quick demo", "Synthetic data · runs in seconds"),
    "organamnist_fedlabel.yaml": ("", "OrganAMNIST", "Cross-silo · 10 hospitals · 100 rounds"),
    "pathmnist_fedlabel.yaml": ("", "PathMNIST", "Cross-silo · 10 hospitals · 100 rounds"),
    "cifar10_fedlabel.yaml": ("", "CIFAR-10", "Cross-device · 100 clients · ResNet-34"),
    "organamnist_fedlabel_test1.yaml": ("", "OrganAMNIST (test1)", "test1 settings · 3 of 10 clients · fast"),
    "cifar10_fedlabel_test1.yaml": ("", "CIFAR-10 (test1)", "test1 settings · batch 20 · fast"),
    "cifar10_fedlabel_flute.yaml": ("", "CIFAR-10 (FLUTE)", "Microsoft FLUTE settings · batch 64 · BatchNorm"),
    "cifar10_fedlabel_flute_paper_mean.yaml": ("", "CIFAR-10 (FLUTE, paper options)",
                                               "FedLabel as in the paper, but merge: mean"),
}

#: parameter -> (help text, choices or None)
PARAM_HELP: Dict[str, Tuple[str, Optional[List[str]]]] = {
    "tau": ("Confidence threshold to keep a pseudo-label", None),
    "lambda_u": ("Weight of the unlabeled (pseudo-label) loss", None),
    "beta": ("β: confidence threshold to keep a pseudo-label (paper appendix: 0.3–0.5 best)", None),
    "sup_steps": ("τ: SGD steps on labeled data (Step 1); empty = Local steps, else sup_epochs, "
                  "else 15", None),
    "unsup_steps": ("τ′: SGD steps on unlabeled data (Steps 2–3); empty = Local steps, else "
                    "unsup_epochs, else 15", None),
    "weight_by_used": ("Aggregation weight r_k = samples used this round (paper's Alg. 1)", None),
    "threshold": ("UDA confidence mask: keep if top probability > threshold", None),
    "lambda_kl": ("Weight of the global–local consistency (KL) loss", None),
    "l2_lambda": ("Weight of the penalty that keeps the semi-supervised model near the global model", None),
    "desired_max_samples": ("Stop the local pass after this many labeled samples; empty = use all of them", None),
    "burn_in": ("First rounds that train on labeled data only", None),
    "accumulate_grad": ("Keep adding up the gradients over the unlabeled steps, as FLUTE does; off = normal SGD", None),
    "merge": ("How the server combines the supervised and semi-supervised updates: mean = as FLUTE, "
              "sum = as the paper", ["mean", "sum"]),
    "kl_target": ("Model the KL term pulls towards: local = always the local model, as FLUTE; "
                  "other = the model not chosen for the pseudo-label, as the paper", ["local", "other"]),
    "confidence_on": ("Confidence = variance of the softmax probabilities (FLUTE) or of the logits (paper)",
                      ["probs", "logits"]),
    "kl_view": ("View the trained model sees in the KL term: weak = as FLUTE, strong = as the paper",
                ["weak", "strong"]),
    "unsup_reduction": ("Unlabeled loss divided by: kept = the samples used, batch = the whole batch (paper)",
                        ["kept", "batch"]),
    "lambda0": ("λ₀: scale of the global–local consistency weight", None),
    "sup_epochs": ("τ in epochs on labeled data (Step 1), if sup_steps and Local steps are empty; "
                   "empty = 15 steps", None),
    "unsup_epochs": ("τ′ in epochs on unlabeled data (Steps 2–3), if unsup_steps and Local steps are "
                     "empty; empty = 15 steps", None),
    "confidence": ("h(·): variance of the logits (ADD), log K − entropy, or max probability",
                   ["variance", "entropy", "max_prob"]),
    "selection": ("Pseudo-label source: adaptive = FedLabel, local/global = ablations",
                  ["adaptive", "local", "global"]),
    "mu": ("Proximal coefficient μ", None),
    "lambda_s": ("Weight of the supervised loss (on σ)", None),
    "lambda_iccs": ("Weight of the inter-client consistency (on ψ)", None),
    "lambda_l2": ("Weight of ‖σ − ψ‖²", None),
    "lambda_l1": ("Weight of the sparsity term ‖ψ‖₁", None),
    "num_helpers": ("Helper models sent to each client (H)", None),
    "helper_every": ("Refresh the helper models every k rounds", None),
    "decompose": ("Use the σ + ψ parameter decomposition", None),
    "reg_reduction": ("Average (mean) or sum the L1/L2 terms", ["mean", "sum"]),
    "embed_samples": ("Noise images used to embed client models", None),
    "pretrain_rounds": ("Rounds of labeled-only FedAvg before pseudo-labeling (phase I)", None),
    "alpha": ("Scale of the dynamic threshold (paper: 0.93)", None),
    "finetune_steps": ("Supervised steps on the combined model each round", None),
    "global_layers": ('Key prefixes taken from the global model, e.g. ["stem.", "layers.0."]; '
                      "empty = default split", None),
    "global_fraction": ("Fraction of layers from the global model (unknown models)", None),
    "hold_rounds": ("Phase-II rounds with the full threshold", None),
    "decay_end": ("Phase-II round where the threshold decay stops", None),
    "final_scale": ("Threshold scale after the decay", None),
    "unsup_view": ("View the pseudo-label loss is applied to", ["weak", "strong"]),
    "store_dtype": ("Precision of stored local models", ["float16", "float32"]),
}

METRIC_LABELS = {
    "test_acc": "Test accuracy", "test_f1": "Test macro F1", "test_precision": "Test macro precision",
    "test_recall": "Test macro recall", "test_loss": "Test loss", "train_loss": "Train loss",
    "train_mask_rate": "Pseudo-label mask rate", "train_pl_acc": "Pseudo-label accuracy",
    "train_loss_sup": "Supervised loss", "train_loss_unsup": "Unlabeled loss",
    "train_local_selected": "Local model chosen (FedLabel)", "train_kl_rate": "KL applied (FedLabel)",
    "train_lambda_k": "Mean λ_k (FedLabel)", "train_threshold": "Threshold (FedTriNet)",
    "time_s": "Seconds per round",
}


def algo_label(name: str) -> str:
    return ALGO_INFO.get(name, (name,))[0]


def algo_choices() -> List[Tuple[str, str]]:
    names = STRATEGIES.names()
    ordered = [n for n in ALGO_ORDER if n in names] + [n for n in names if n not in ALGO_ORDER]
    return [(algo_label(n), n) for n in ordered]


def preset_choices(presets: Sequence[str]) -> List[Tuple[str, str]]:
    known = [p for p in PRESET_INFO if p in presets]
    out = []
    for p in known + [p for p in presets if p not in PRESET_INFO]:
        _, title, sub = PRESET_INFO.get(p, ("", Path(p).stem, "custom preset"))
        out.append((f"{title} — {sub}", p))
    return out


# --------------------------------------------------------------- helpers
def list_presets() -> List[str]:
    return sorted(p.name for p in CONFIG_DIR.glob("*.yaml")) if CONFIG_DIR.exists() else []


def list_grids() -> List[str]:
    return sorted(str(p.relative_to(PROJECT_ROOT)).replace("\\", "/") for p in GRID_DIR.glob("*.yaml")) \
        if GRID_DIR.exists() else []


def load_preset(name: Optional[str]) -> ExperimentConfig:
    if name and (CONFIG_DIR / name).exists():
        return ExperimentConfig.from_yaml(CONFIG_DIR / name)
    return ExperimentConfig()


# Form fields (dotted config keys). The algorithm(s) and their parameters live
# outside this list: the algorithm checkbox group and the parameter-form state.
FIELDS = [
    "name", "seed", "device", "output_dir",
    "data.dataset", "data.root", "data.image_size", "data.partitioner", "data.alpha",
    "data.labeled_ratio", "data.batch_size", "data.unlabeled_batch_ratio", "data.num_workers",
    "data.strong_aug", "data.augment_device", "data.randaugment_n", "data.randaugment_m", "data.cutout",
    "data.strong_bank", "data.freeze_aug",
    "data.split", "data.hflip", "data.aug_policy", "data.holdout", "data.val_ratio", "data.test_ratio",
    "model.name", "model.norm", "model.params",
    "strategy.local_epochs", "strategy.local_steps", "strategy.optimizer",
    "strategy.lr", "strategy.momentum", "strategy.weight_decay", "strategy.prox_mu",
    "strategy.grad_clip", "strategy.precision", "strategy.channels_last", "strategy.cudnn_benchmark",
    "strategy.compile",
    "server.aggregator", "server.rounds", "server.num_clients", "server.client_fraction",
    "server.eval_every", "server.checkpoint_every", "server.params",
]
JSON_FIELDS = {"model.params", "server.params"}
INT_FIELDS = {"seed", "data.image_size", "data.batch_size", "data.unlabeled_batch_ratio",
              "data.num_workers", "data.randaugment_n", "data.randaugment_m", "data.strong_bank",
              "strategy.local_epochs", "strategy.local_steps",
              "server.rounds", "server.num_clients", "server.eval_every", "server.checkpoint_every"}


#: data.hflip in the form: None = auto (the dataset decides; off for OrganAMNIST)
HFLIP_CHOICES = {None: "auto", True: "on", False: "off"}


def _get(d: Dict[str, Any], key: str):
    for k in key.split("."):
        d = d[k]
    return d


def _set(d: Dict[str, Any], key: str, value) -> None:
    parts = key.split(".")
    for k in parts[:-1]:
        d = d.setdefault(k, {})
    d[parts[-1]] = value


def cfg_to_values(cfg: ExperimentConfig) -> List[Any]:
    d = cfg.to_dict()
    vals = []
    for key in FIELDS:
        v = _get(d, key)
        if key in JSON_FIELDS:
            v = json.dumps(v or {}, indent=2)
        elif key == "strategy.local_steps":
            v = v or 0
        elif key == "strategy.grad_clip":
            v = v or 0.0
        elif key == "data.hflip":
            v = HFLIP_CHOICES.get(v, "auto")
        elif key == "strategy.compile":
            v = compile_mode(SimpleNamespace(compile=v)) or "none"
        vals.append(v)
    return vals


def values_to_cfg(*vals, algorithm: str = "fedlabel", params: Optional[Dict[str, Any]] = None
                  ) -> ExperimentConfig:
    raw: Dict[str, Any] = {}
    for key, v in zip(FIELDS, vals):
        if key in JSON_FIELDS:
            try:
                v = json.loads(v) if (v or "").strip() else {}
            except json.JSONDecodeError as e:
                raise ValueError(f"'{key}' is not valid JSON: {e}") from e
        elif key in INT_FIELDS:
            v = int(v) if v not in (None, "") else 0
        if key == "strategy.local_steps" and not v:
            v = None
        if key == "strategy.grad_clip" and not v:
            v = None
        if key == "data.hflip":
            v = {"on": True, "off": False}.get(v)
        if key == "strategy.compile" and v in (None, "", "none"):
            v = None
        _set(raw, key, v)
    raw["strategy"]["name"] = algorithm
    raw["strategy"]["params"] = copy.deepcopy(params or {})
    return ExperimentConfig.from_dict(raw)


def _ratio_tag(r: float) -> str:
    return f"{r:g}".replace(".", "p")


def build_configs(vals: Sequence[Any], algos: Sequence[str], params_state: Dict[str, Dict[str, Any]]
                  ) -> List[ExperimentConfig]:
    """One config per selected algorithm, all on the same data split (same seed).
    An empty run name becomes ``<dataset>_<algorithm>_l<labels>``."""
    if not algos:
        raise ValueError("Select at least one algorithm.")
    out = []
    for algo in algos:
        cfg = values_to_cfg(*vals, algorithm=algo, params=(params_state or {}).get(algo, {}))
        base = (cfg.name or "").strip()
        if not base:
            cfg.name = (f"{cfg.data.dataset}_{algo}_l{_ratio_tag(cfg.data.labeled_ratio)}"
                        f"_a{_ratio_tag(cfg.data.alpha)}")
        elif len(algos) > 1:
            cfg.name = f"{base}_{algo}"
        out.append(cfg)
    return out


def _fmt_secs(s: float) -> str:
    s = int(max(0, s))
    if s >= 3600:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s}s"


#: Environment defaults (set by ``launch(data_dir=..., runs_dir=..., num_workers=...)``, e.g. the
#: Google Drive folders on Colab). They are applied on top of every preset the user loads.
ENV_DEFAULTS: Dict[str, Any] = {}


def apply_env(cfg: ExperimentConfig) -> ExperimentConfig:
    if ENV_DEFAULTS.get("data_dir"):
        cfg.data.root = ENV_DEFAULTS["data_dir"]
    if ENV_DEFAULTS.get("runs_dir"):
        cfg.output_dir = ENV_DEFAULTS["runs_dir"]
    if ENV_DEFAULTS.get("num_workers") is not None:
        cfg.data.num_workers = int(ENV_DEFAULTS["num_workers"])
    return cfg


def system_info() -> Dict[str, str]:
    import torch
    info = {"torch": torch.__version__.split("+")[0]}
    if torch.cuda.is_available():
        info["device"] = torch.cuda.get_device_name(0)
        info["mem"] = f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB"
    else:
        info["device"] = "CPU only"
    return info


# --------------------------------------------------------------- runner
class _Stopped(Exception):
    pass


class SpeedCheck:
    """The Experiment tab's speed check (:func:`ssfl.bench.bench_config`) in a background
    thread. It shares the GPU with training, so it and the RunController never run together."""

    ROUNDS = 3                                     # timed rounds per setting (after 2 warm-up rounds)

    def __init__(self):
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.rows: List[Dict[str, Any]] = []
        self.name, self.total_rounds, self.error, self.version = "", 0, None, 0

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, cfg: ExperimentConfig) -> None:
        from .bench import SETTINGS
        with self.lock:
            self.rows = [{"setting": label, "status": "queued"} for label, _ in SETTINGS]
            self.name, self.total_rounds, self.error = cfg.name, cfg.server.rounds, None
            self.version += 1
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._work, args=(cfg,), daemon=True)
        self.thread.start()

    def stop(self) -> bool:
        if not self.running:
            return False
        self.stop_event.set()
        return True

    def _set(self, rows) -> None:
        with self.lock:
            self.rows, self.version = rows, self.version + 1

    def _work(self, cfg: ExperimentConfig) -> None:
        from .bench import bench_config
        try:
            bench_config(cfg, self.ROUNDS, on_update=self._set, should_stop=self.stop_event.is_set)
        except Exception as e:  # noqa: BLE001 - e.g. the dataset failed to load
            with self.lock:
                self.error, self.version = f"{type(e).__name__}: {e}", self.version + 1

    def table(self) -> pd.DataFrame:
        with self.lock:
            rows, total = [dict(r) for r in self.rows], self.total_rounds
        out = []
        for r in rows:
            ok = r["status"] == "ok"
            out.append({
                "setting": r["setting"],
                "status": {"running": "running", "ok": "done", "failed": "failed",
                           "skipped": "skipped"}.get(r["status"], r["status"]),
                "s / round": f"{r['s_per_round']:.2f}" if ok else "",
                "s / client": f"{r['client_s']:.2f}" if ok else "",
                f"time for {total} rounds": _fmt_secs(r["s_per_round"] * total) if ok else "",
                "speed-up": f"{r['speedup']:.2f}×" if ok and r.get("speedup") else "",
                "warm-up": _fmt_secs(r["warmup_s"]) if ok else "",
                "note": r.get("error", ""),
            })
        return pd.DataFrame(out)

    def summary(self) -> str:
        with self.lock:
            rows, name, error = [dict(r) for r in self.rows], self.name, self.error
        if error:
            return f'<div class="algo-info empty">Speed check failed: {html.escape(error)}</div>'
        ok = [r for r in rows if r["status"] == "ok"]
        if self.running:
            cur = next((r["setting"] for r in rows if r["status"] == "running"), "…")
            return (f'<div class="algo-info empty">Timing <b>{html.escape(name)}</b>: '
                    f'{len([r for r in rows if r["status"] in ("ok", "failed")])}/{len(rows)} settings done, '
                    f'now <b>{html.escape(cur)}</b>. Each setting builds the run, trains 2 warm-up rounds '
                    f'and {self.ROUNDS} timed rounds; the compile settings compile in the first round.</div>')
        if not ok:
            return '<div class="algo-info empty">No setting finished.</div>'
        best = min(ok, key=lambda r: r["s_per_round"])
        if best["setting"] == "baseline" or (best.get("speedup") or 0) < 1.05:
            return (f'<div class="algo-info">For <b>{html.escape(name)}</b> no option is clearly faster than '
                    f'the baseline (within 5%): keep the settings as they are.</div>')
        return (f'<div class="algo-info">Fastest for <b>{html.escape(name)}</b>: '
                f'<b>{html.escape(best["setting"])}</b> — {best["speedup"]:.2f}× the baseline. Set it under '
                f'<i>Model &amp; local training</i> (cuDNN benchmark, channels_last, torch.compile) '
                f'before you launch.</div>')


class RunController:
    """Runs a queue of experiments in one background thread.

    The state lives here (not in the browser), so any page, including one
    opened after a refresh, can show the live progress via :meth:`snapshot`.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self._reset([], "experiment")

    def _reset(self, plan, kind: str) -> None:
        """``plan``: ``(name, cfg, status)`` or ``(name, cfg, status, resume_dir)`` rows; a
        row with ``resume_dir`` continues that run folder (:meth:`Experiment.resume`)."""
        self.kind = kind
        self.parallel = getattr(self, "parallel", 1)
        self._runner = None
        self._accepting = False             # the running queue takes runs from add()
        self._par_rows: List[Dict[str, Any]] = []
        self._par_jobs: List[Any] = []
        self.plan = [self._row(p) for p in plan]
        self.current = -1
        self.logs: List[str] = []
        self.state = "idle"     # idle | running | stopping | pausing | done | stopped | paused | error
        self.message = "Ready."
        self.started = None
        self.version = 0

    @staticmethod
    def _row(p) -> Dict[str, Any]:
        return {"name": p[0], "cfg": p[1], "status": p[2], "history": [], "best": None,
                "out_dir": None, "error": None, "started": None, "ended": None,
                "resume": p[3] if len(p) > 3 else None}

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def add(self, runs: Sequence[Tuple[str, ExperimentConfig]]) -> int:
        """Append runs to the queue of the running experiment job. They start when a slot is
        free (parallel job) or after the runs before them (one-at-a-time job). Returns how
        many were added: 0 when nothing is running, or the job is a grid, pausing, stopping or
        already finishing."""
        if (not self.running or self.kind != "experiment" or self.stop_event.is_set()
                or self.pause_event.is_set()):
            return 0
        added = 0
        if self.parallel > 1:
            from .parallel import Job
            runner = self._runner
            for name, cfg in runs:
                job = Job(name, cfg)
                if runner is None or not runner.add(job):    # outside self.lock: the runner logs
                    break
                with self.lock:
                    row = self._row((name, cfg, "queued"))
                    self.plan.append(row)
                    self._par_rows.append(row)
                    self._par_jobs.append(job)
                    self.version += 1
                added += 1
        else:
            with self.lock:
                if self._accepting:
                    self.plan.extend(self._row((n, c, "queued")) for n, c in runs)
                    added = len(runs)
                    self.version += 1
        if added:
            self._log(f"added to the queue: {', '.join(n for n, _ in runs[:added])}")
        return added

    def start(self, plan: Sequence[Tuple[str, ExperimentConfig, str]], kind: str, parallel: int = 1) -> None:
        """``parallel > 1``: that many runs at the same time, each in its own process
        (:mod:`ssfl.parallel`); 1 = one after another in this process."""
        if self.running:
            raise RuntimeError("An experiment is already running - stop it first.")
        with self.lock:
            self._reset(plan, kind)
            self.parallel = max(1, int(parallel or 1))
            self._runner = None
            self._accepting = True
            self.state, self.started = "running", time.time()
        self.stop_event.clear()
        self.pause_event.clear()
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def stop(self) -> bool:
        if not self.running:
            return False
        self.stop_event.set()
        if self._runner is not None:
            self._runner.stop()
        with self.lock:
            self.state = "stopping"
            self.message = "Stopping after the current round …"
            self.version += 1
        return True

    def pause(self) -> bool:
        """Finish the current round, save a checkpoint and stop the queue; the paused run
        and the ones still waiting can be continued with Resume."""
        if not self.running or self.stop_event.is_set():
            return False
        self.pause_event.set()
        if self._runner is not None:
            self._runner.pause()
        with self.lock:
            self.state = "pausing"
            self.message = "Pausing after the current round (saving a checkpoint) …"
            self.version += 1
        return True

    def _log(self, msg: str) -> None:
        with self.lock:
            self.logs.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            self.logs = self.logs[-2000:]
            self.version += 1

    def _work(self) -> None:
        if self.parallel > 1:
            self._work_parallel()
            return
        from .experiment import Experiment

        errors = 0
        while True:
            # the next queued run, looked up under the lock so a run added meanwhile (add())
            # is either picked up here or refused, never left waiting
            with self.lock:
                i = next((k for k, r in enumerate(self.plan) if r["status"] == "queued"), None)
                if i is None or self.stop_event.is_set():
                    self._accepting = False
                    break
                run = self.plan[i]
            root = run["cfg"].data.root
            size0 = _dir_size(root)
            with self.lock:
                self.current = i
                run["status"], run["started"] = "running", time.time()
                run["root"], run["root_size0"] = root, size0
                self.message = (f"Loading data and building clients for {run['name']} … "
                                "(the first run of a dataset also downloads it)")
                self.version += 1
            self._log(f"Start {run['name']} ({i + 1}/{len(self.plan)})")

            def on_round(rnd, rec, exp, run=run):
                with self.lock:
                    run["history"].append(dict(rec))
                    if "test_acc" in rec:
                        run["best"] = max(run["best"] or 0.0, rec["test_acc"])
                    if self.state == "running":
                        self.message = f"Training {run['name']}"
                    self.version += 1
                self._log(_fmt_round(rec))
                if self.stop_event.is_set():
                    raise _Stopped()
                if self.pause_event.is_set():
                    exp.request_pause()         # the experiment saves a checkpoint and returns

            try:
                if run.get("resume"):
                    exp = Experiment.resume(run["resume"], callbacks=[on_round], verbose=False)
                    if exp.resumed_from:
                        self._log(f"resuming after round {exp.resumed_from} of {exp.cfg.server.rounds}")
                else:
                    exp = Experiment(run["cfg"], callbacks=[on_round], verbose=False)
                with self.lock:
                    run["out_dir"] = str(exp.out_dir)
                    run["data_ready"] = True
                    run["history"] = [dict(r) for r in exp.history]      # earlier rounds of a resumed run
                    accs = [r["test_acc"] for r in exp.history if "test_acc" in r]
                    run["best"] = max(accs) if accs else None
                    if self.state == "running":
                        self.message = f"Training {run['name']}"
                    self.version += 1
                self._log(exp.data.summary())
                self._log(f"strategy={run['cfg'].strategy.name} aggregator={run['cfg'].server.aggregator} "
                          f"model={run['cfg'].model.name} device={exp.device} "
                          f"workers={exp.num_workers}{' (auto)' if run['cfg'].data.num_workers < 0 else ''} "
                          f"augment={run['cfg'].data.augment_device} precision={exp.server.precision} "
                          f"-> {exp.out_dir}")
                exp.run()
                if exp.paused:
                    self._pause_queue(i, run)
                    break
                with self.lock:
                    run["status"], run["ended"] = "done", time.time()
                    self.version += 1
                self._log(f"✓ {run['name']} finished - best test accuracy {run['best'] or 0:.4f}")
            except _Stopped:
                with self.lock:
                    run["status"], run["ended"] = "stopped", time.time()
                self._log("Stopped by user (metrics so far are saved in the run folder).")
                break
            except Exception:  # noqa: BLE001 - show any error in the UI
                errors += 1
                tb = traceback.format_exc()
                with self.lock:
                    run["status"], run["error"], run["ended"] = "error", tb, time.time()
                self._log(f"✗ {run['name']} failed:\n{tb}")
        with self.lock:
            self._accepting = False
            if self.stop_event.is_set():
                self.state, self.message = "stopped", "Stopped by user."
            elif self.state == "paused":
                pass
            elif errors:
                self.state, self.message = "error", f"Finished with {errors} failed run(s) - see the log."
            else:
                self.state, self.message = "done", "All runs finished."
            for run in self.plan:
                if run["status"] == "queued":
                    run["status"] = "cancelled"
            self.version += 1

    def _work_parallel(self) -> None:
        """The queue as separate processes, ``self.parallel`` at a time; the plan rows
        follow the jobs (status, history, best accuracy) for the dashboard."""
        import os

        from .parallel import Job, ParallelRunner
        rows = [r for r in self.plan if r["status"] == "queued"]
        jobs = [Job(r["name"], r["cfg"], r.get("resume")) for r in rows]
        runner = ParallelRunner(jobs, self.parallel, log=self._log, cwd=os.getcwd())
        with self.lock:
            self._runner = runner
            self._par_rows, self._par_jobs = rows, jobs     # add() appends to both (on_update zips them)
            self.message = (f"Starting {min(self.parallel, len(jobs))} of {len(jobs)} runs in parallel "
                            "(each in its own process) …")
            self.version += 1
        if self.pause_event.is_set():                 # pressed while the runner was being built
            runner.pause()
        if self.stop_event.is_set():
            runner.stop()

        def on_update(rn):
            with self.lock:
                for r, j in zip(rows, jobs):
                    if j.history is not r.get("_hist_src"):
                        r["_hist_src"] = j.history
                        r["history"] = [dict(h) for h in j.history]
                        accs = [h["test_acc"] for h in j.history if "test_acc" in h and h["test_acc"] == h["test_acc"]]
                        r["best"] = max(accs) if accs else None
                    r["status"] = j.status
                    r["out_dir"] = str(j.folder) if j.folder else None
                    r["started"], r["ended"], r["error"] = j.started, j.ended, j.error
                    r["data_ready"] = j.status != "queued"
                running = [i for i, r in enumerate(self.plan) if r["status"] == "running"]
                if running:
                    self.current = running[0]
                    if self.state == "running":
                        self.message = (f"Training {len(running)} runs in parallel" if len(running) > 1
                                        else f"Training {self.plan[running[0]]['name']}")
                else:
                    started = [i for i, r in enumerate(self.plan) if r["status"] not in ("queued", "finished")]
                    self.current = started[-1] if started else self.current
                self.version += 1

        try:
            runner.run(on_update)
        except Exception:  # noqa: BLE001 - show any error in the UI
            self._log(traceback.format_exc())
        runner.closed = True                          # also after an error: add() refuses from now on
        with self.lock:
            st = [r["status"] for r in rows]
            if self.stop_event.is_set():
                self.state, self.message = "stopped", "Stopped by user."
            elif any(x in ("paused", "waiting") for x in st):
                self.state = "paused"
                self.message = "Paused — press Resume to continue" if self.kind == "experiment" \
                    else "Paused — run the grid again to continue"
            elif any(x == "error" for x in st):
                self.state = "error"
                self.message = f"Finished with {st.count('error')} failed run(s) - see the log."
            else:
                self.state, self.message = "done", "All runs finished."
            for r in rows:
                r.pop("_hist_src", None)
            self.version += 1

    def _pause_queue(self, i: int, run: Dict[str, Any]) -> None:
        """After the run at ``i`` paused: the runs still waiting get a ``queued`` run folder
        (experiment queue), so Resume continues them too; a grid finds them again itself."""
        from .experiment import write_queued_run
        waiting = [r for r in self.plan[i + 1:] if r["status"] == "queued"]
        for r in waiting:
            if self.kind == "experiment":
                if r.get("resume"):                     # already has its (queued) folder
                    r["out_dir"] = r["resume"]
                else:
                    try:
                        r["out_dir"] = str(write_queued_run(r["cfg"]))
                    except OSError as e:
                        self._log(f"could not save the queued run {r['name']}: {e}")
            r["status"] = "waiting"
        with self.lock:
            run["status"], run["ended"] = "paused", time.time()
            self.state = "paused"
            self.message = (f"Paused after round {len(run['history'])}/{run['cfg'].server.rounds} — "
                            + ("press Resume to continue" if self.kind == "experiment"
                               else "run the grid again to continue"))
            self.version += 1
        self._log(f"{run['name']} paused after round {len(run['history'])} (checkpoint saved)"
                  + (f"; {len(waiting)} queued run(s) saved for Resume" if waiting and self.kind == "experiment"
                     else ""))

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "kind": self.kind, "state": self.state, "message": self.message,
                "current": self.current, "started": self.started, "version": self.version,
                "parallel": self.parallel,
                "logs": list(self.logs),
                "plan": [{**{k: v for k, v in r.items() if k not in ("history", "_hist_src")},
                          "history": list(r["history"])} for r in self.plan],
            }


def _fmt_round(rec: Dict[str, float]) -> str:
    parts = [f"round {int(rec['round']):4d}", f"loss {rec.get('train_loss', float('nan')):.4f}"]
    for k, label in [("train_mask_rate", "mask"), ("train_pl_acc", "pl_acc"), ("test_acc", "test_acc")]:
        if k in rec and rec[k] == rec[k]:
            parts.append(f"{label} {rec[k]:.4f}")
    parts.append(f"{rec.get('time_s', 0):.1f}s")
    return " | ".join(parts)


# ------------------------------------------------------- HTML renderers
STATUS_ICON = {"queued": "○", "running": "●", "done": "✓", "stopped": "■", "error": "✗",
               "cancelled": "–", "finished": "✓", "paused": "‖", "waiting": "‖"}


def _eta(snap) -> Optional[float]:
    plan, cur = snap["plan"], snap["current"]
    if cur < 0 or snap["state"] not in ("running", "stopping", "pausing"):
        return None
    run = plan[cur]
    par = snap.get("parallel", 1) or 1
    if par > 1:
        return _parallel_eta(plan, par)
    times = [r.get("time_s", 0) for r in run["history"][-5:]]
    if not times:
        return None
    per_round = float(np.mean(times))
    remaining = run["cfg"].server.rounds - len(run["history"])
    remaining += sum(r["cfg"].server.rounds for r in plan[cur + 1:] if r["status"] == "queued")
    return per_round * remaining


def _parallel_eta(plan, par: int) -> Optional[float]:
    """Time until a parallel job ends: each running run needs its own remaining rounds × its
    own s/round; queued runs then take the slot that frees first, in queue order. A queued
    run's speed is that of a measured run with the same algorithm (and model), else of any
    measured run with the same algorithm, else the mean of all measured runs."""
    def per_round(r):
        t = [h.get("time_s", 0) for h in r["history"][-5:]]
        return float(np.mean(t)) if t else None

    measured = [(r, per_round(r)) for r in plan if r["status"] in ("running", "done") and r["history"]]
    measured = [(r, s) for r, s in measured if s]
    if not measured:
        return None

    def speed(r):
        own = per_round(r) if r["status"] == "running" else None
        if own:
            return own
        for same in (lambda m: (m["cfg"].strategy.name, m["cfg"].model.name),
                     lambda m: m["cfg"].strategy.name):
            match = [s for m, s in measured if same(m) == same(r)]
            if match:
                return float(np.mean(match))
        return float(np.mean([s for _, s in measured]))

    left = lambda r: max(0, r["cfg"].server.rounds - len(r["history"]))
    slots = sorted(speed(r) * left(r) for r in plan if r["status"] == "running")[:par]
    slots += [0.0] * (par - len(slots))
    for r in plan:
        if r["status"] == "queued":
            slots.sort()
            slots[0] += speed(r) * left(r)
    return max(slots)


#: Short names of strategy parameters in the run card (others are shown as they are).
PARAM_SHORT = {"beta": "β", "lambda0": "λ₀", "lambda_u": "λᵤ", "sup_steps": "τ", "unsup_steps": "τ′",
               "sup_epochs": "τ (epochs)", "unsup_epochs": "τ′ (epochs)", "tau": "τ", "mu": "μ"}


def _run_card(r: Dict[str, Any]) -> str:
    """Hover card of a queue chip: the run's settings and progress."""
    cfg, hist = r["cfg"], r["history"]
    d, s, sv = cfg.data, cfg.strategy, cfg.server

    def fmt(v):
        return f"{v:g}" if isinstance(v, float) else html.escape(str(v))

    params = " · ".join(f"{PARAM_SHORT.get(k, html.escape(k))} {fmt(v)}" for k, v in (s.params or {}).items()
                        if v is not None and v != "")
    fast = d.augment_device == "gpu" or s.precision != "fp32"
    rows = [("Run", html.escape(r["name"])),
            ("Folder", html.escape(Path(r["out_dir"]).name) if r.get("out_dir") else "—"),
            ("Code", f"branch {html.escape(code_branch())} · build {html.escape(code_version())}"),
            ("Data", f"{html.escape(d.dataset)} · {100 * d.labeled_ratio:g}% labeled · α {d.alpha:g}"),
            ("Clients", f"{sv.num_clients} · {sv.client_fraction:g} per round"),
            ("Model", f"{html.escape(cfg.model.name)} ({html.escape(cfg.model.norm)})"),
            ("Training", f"lr {s.lr:g} · batch {d.batch_size} · seed {cfg.seed}"
                         + (" · Fast GPU mode" if fast else "")
                         + (f" · {html.escape(d.aug_policy)} augmentation" if d.aug_policy != "randaugment_only" else ""))]
    if params:
        rows.append(("Params", params))
    done = len(hist)
    rows.append(("Rounds", f"{done}/{sv.rounds} · evaluated every {sv.eval_every}"))
    evals = [h for h in hist if "test_acc" in h and h["test_acc"] == h["test_acc"]]
    if evals:
        best = max(evals, key=lambda h: h["test_acc"])
        last = evals[-1]
        window = [h["test_acc"] for h in evals if h["round"] > last["round"] - 50]
        rows.append(("Accuracy", f"last {100 * last['test_acc']:.1f}% (round {int(last['round'])}) · "
                                 f"best {100 * best['test_acc']:.1f}% (round {int(best['round'])}) · "
                                 f"avg last 50 rounds {100 * float(np.mean(window)):.1f}%"))
    pl = [h for h in hist[-1:] if "train_mask_rate" in h and h["train_mask_rate"] == h["train_mask_rate"]]
    if pl:
        acc = pl[0].get("train_pl_acc")
        rows.append(("Pseudo-labels", f"mask {100 * pl[0]['train_mask_rate']:.0f}%"
                     + (f" · accuracy {100 * acc:.0f}%" if acc is not None and acc == acc else "")))
    times = [h.get("time_s", 0) for h in hist[-10:]]
    if times and r["status"] == "running":
        per = float(np.mean(times))
        rows.append(("Speed", f"{per:.1f} s/round · this run ends in about {_fmt_secs(per * (sv.rounds - done))}"))
    elif r.get("started") and r.get("ended"):
        rows.append(("Time", _fmt_secs(r["ended"] - r["started"])))
    if r.get("error"):
        rows.append(("Error", html.escape(str(r["error"]).strip().splitlines()[-1])[:160]))
    return ('<span class="qcard">' + "".join(f"<span><b>{k}</b>{v}</span>" for k, v in rows) + "</span>")


def render_status(snap) -> str:
    state = snap["state"]
    plan, cur = snap["plan"], snap["current"]
    active = [r for r in plan if r["status"] != "finished"]
    if state == "idle" and not plan:
        return ('<div class="status status-idle"><div class="status-head"><span class="dot"></span>'
                '<b>Ready</b><span class="muted">Pick a scenario and algorithms, then press Launch</span>'
                '</div></div>')
    total_rounds = sum(r["cfg"].server.rounds for r in active) or 1
    done_rounds = sum(r["cfg"].server.rounds if r["status"] == "done" else len(r["history"]) for r in active)
    pct = 100.0 * done_rounds / total_rounds
    label = {"running": "Running", "stopping": "Stopping", "pausing": "Pausing", "paused": "Paused",
             "done": "Finished", "stopped": "Stopped", "error": "Finished with errors", "idle": "Ready"}[state]
    head = f'<span class="dot"></span><b>{label}</b>'
    if 0 <= cur < len(plan):
        r = plan[cur]
        pos = active.index(r) + 1 if r in active else cur + 1
        n_run = sum(x["status"] == "running" for x in plan)
        if snap.get("parallel", 1) > 1 and n_run > 1:
            head += (f'<span class="muted">{n_run} runs in parallel · '
                     f'{sum(x["status"] == "done" for x in plan)}/{len(active)} done</span>')
        else:
            head += f'<span class="muted">{html.escape(r["name"])} · run {pos}/{len(active)}</span>'
    ring = _ring_svg(plan[cur], state) if 0 <= cur < len(plan) else ""
    if not ring and 0 <= cur < len(plan) and state in ("running", "stopping", "pausing", "paused"):
        rr = plan[cur]
        head += (f'<span class="rd">r <b>{len(rr["history"])}</b> / {rr["cfg"].server.rounds}</span>')
    eta = _eta(snap)
    foot = [html.escape(snap["message"])]
    if (0 <= cur < len(plan) and plan[cur]["status"] == "running" and not plan[cur].get("data_ready")
            and plan[cur].get("root")):
        mb = (_dir_size(plan[cur]["root"]) - plan[cur].get("root_size0", 0)) / 2**20
        if mb > 0.05:
            foot.append(f"downloaded {mb:.1f} MB")
    if 0 <= cur < len(plan) and (plan[cur]["history"] or plan[cur].get("data_ready")):
        done, total = len(plan[cur]["history"]), plan[cur]["cfg"].server.rounds
        if state in ("running", "stopping", "pausing") and plan[cur]["status"] == "running" and done < total:
            foot.append(f"round {done + 1}/{total} in progress")
        else:
            foot.append(f"round {done}/{total}")
    if snap["started"]:
        foot.append(f"elapsed {_fmt_secs(time.time() - snap['started'])}"
                    if state in ("running", "stopping", "pausing") else "")
    if eta is not None:
        foot.append(f"ETA {_fmt_secs(eta)}")
    if state in ("running", "stopping", "pausing"):
        foot.append(gpu_usage())
    chips = ""
    if 1 < len(active) and snap["kind"] == "experiment":     # the grid tab has its own table
        chips = '<div class="queue">' + "".join(
            f'<span class="qchip q-{r["status"]}" tabindex="0">{STATUS_ICON.get(r["status"], "")} '
            f'{html.escape(algo_label(r["cfg"].strategy.name))}'
            + (f' · {100 * r["best"]:.1f}%' if r["best"] is not None else "")
            + (f'<span class="rd">r {len(r["history"])}/{r["cfg"].server.rounds}</span>'
               if r["status"] == "running" else "") + _run_card(r) + "</span>"
            for r in active) + "</div>"
    body = (f'<div class="status-head">{head}</div>'
            f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>'
            f'<div class="status-foot">{" · ".join(f for f in foot if f)}</div>{chips}')
    if ring:
        return (f'<div class="status status-{state} has-ring">{ring}'
                f'<div class="status-body">{body}</div></div>')
    return f'<div class="status status-{state}">{body}</div>'


# ------------------------------------------------------- federation ring
#: Replayed client samples per (seed, N, C): the generator and the rounds drawn so far.
_SAMPLES: Dict[Tuple[int, int, float], Tuple[Any, List[np.ndarray]]] = {}
_SAMPLES_LOCK = threading.Lock()
#: Larger federations are not drawn (the dots would overlap on the ring).
RING_MAX_CLIENTS = 160


def sampled_clients(seed: Optional[int], num_clients: int, fraction: float, rounds: int) -> List[np.ndarray]:
    """The clients the server trains in rounds 1..``rounds``, replayed from its sampler:
    :meth:`Server.select_clients` is the only user of ``default_rng(cfg.seed)``, one
    ``choice`` per round, so the same draws give the same clients (resumed runs included,
    since the checkpoint restores that generator's state). ``seed`` None: not replayable."""
    if seed is None or rounds <= 0:
        return []
    m = max(1, int(round(fraction * num_clients)))
    key = (int(seed), int(num_clients), float(fraction))
    with _SAMPLES_LOCK:
        gen, seq = _SAMPLES.setdefault(key, (np.random.default_rng(seed), []))
        while len(seq) < rounds:
            seq.append(np.sort(gen.choice(num_clients, size=m, replace=False)))
        return seq[:rounds]


def _ring_svg(run: Dict[str, Any], state: str) -> str:
    """The federation as a ring: the server in the middle with the round counter, the N
    clients around it. The clients training in the shown round are filled in the accent and
    joined to the server; the others are shaded by how often they have trained so far."""
    cfg = run["cfg"]
    n, frac, total = int(cfg.server.num_clients), float(cfg.server.client_fraction), int(cfg.server.rounds)
    if not 1 < n <= RING_MAX_CLIENTS:
        return ""
    done = len(run["history"])
    live = run["status"] == "running" and state in ("running", "stopping", "pausing") and done < total
    shown = done + 1 if live else done          # the round in progress is already sampled
    draws = sampled_clients(cfg.seed, n, frac, shown)
    picked = set(draws[-1].tolist()) if draws else set()
    count = np.zeros(n)
    for d in draws:
        count[d] += 1
    top = count.max() or 1
    size, c, rad = 184, 92.0, 76.0
    dot = max(2.0, min(6.0, 160.0 / n))
    pts = [(c + rad * math.cos(-math.pi / 2 + 2 * math.pi * i / n),
            c + rad * math.sin(-math.pi / 2 + 2 * math.pi * i / n)) for i in range(n)]
    spokes = "".join(f'<line x1="{c}" y1="{c}" x2="{x:.1f}" y2="{y:.1f}"/>'
                     for i, (x, y) in enumerate(pts) if i in picked)
    nodes = []
    for i, (x, y) in enumerate(pts):
        if i in picked:
            nodes.append(f'<circle class="on" cx="{x:.1f}" cy="{y:.1f}" r="{dot + 1:.1f}"><title>client {i}: '
                         f'training in round {shown}</title></circle>')
        else:
            op = 0.14 + 0.5 * count[i] / top
            nodes.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{dot:.1f}" fill-opacity="{op:.2f}">'
                         f'<title>client {i}: trained in {int(count[i])} of {shown} rounds</title></circle>')
    label = f"round {shown} of {total}: {len(picked)} of {n} clients training" if picked else f"{n} clients"
    return (f'<svg class="fedring" viewBox="0 0 {size} {size}" role="img" aria-label="{label}">'
            f'<circle class="orbit" cx="{c}" cy="{c}" r="{rad}"/>'
            f'<g class="spokes">{spokes}</g><g class="nodes">{"".join(nodes)}</g>'
            f'<circle class="hub" cx="{c}" cy="{c}" r="30"/>'
            f'<text class="hub-r" x="{c}" y="{c + 2}">{shown}</text>'
            f'<text class="hub-of" x="{c}" y="{c + 16}">of {total}</text></svg>')


def _kpi(label: str, value: str, sub: str = "", accent: str = "") -> str:
    return (f'<div class="kpi {accent}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def render_kpis(snap) -> str:
    """Accuracy cards: one row for a single run; with several runs, a labelled row for each
    run ticked under "Runs shown" (see ``live_rows``)."""
    plan, cur = snap["plan"], snap["current"]
    if len(plan) <= 1:
        return _kpi_row(plan[cur] if 0 <= cur < len(plan) else None)
    shown = live_rows(snap)
    if not shown:
        return '<div class="algo-info empty">Tick a run under <b>Runs shown</b> to see its cards.</div>'
    labels = _run_labels(plan)
    out = []
    for r in shown:
        color = ALGO_COLORS.get(labels[r["name"]], "var(--ss-a)")
        out.append(f'<div class="kpi-run"><span class="kpi-run-dot" style="background:{color}"></span>'
                   f'<b>{html.escape(labels[r["name"]])}</b>'
                   f'<span class="muted">{STATUS_ICON.get(r["status"], "")} {html.escape(r["name"])}</span>'
                   f'</div>{_kpi_row(r)}')
    return "".join(out)


#: Window (in rounds) of the "mean of the last rounds" metric. At low α the test accuracy of
#: one evaluation swings by ±5-10 points, so a single final / best value is noisy; the mean
#: over the last 100 rounds is the steadier number to compare runs with.
TAIL_ROUNDS = 100


def tail_stats(rounds, accs, window: int = TAIL_ROUNDS):
    """Mean and standard deviation (fractions) of the test accuracies evaluated in the last
    ``window`` rounds (round > last round - window), with the first round of the window and the
    number of evaluations. ``(None, None, None, 0)`` without evaluations."""
    pts = [(int(r), float(a)) for r, a in zip(rounds, accs) if a is not None and a == a]
    if not pts:
        return None, None, None, 0
    last = max(r for r, _ in pts)
    tail = [a for r, a in pts if r > last - window]
    return float(np.mean(tail)), float(np.std(tail)), min(r for r, _ in pts if r > last - window), len(tail)


def _kpi_row(run: Optional[Dict[str, Any]]) -> str:
    hist = run["history"] if run else []
    last_eval = next((r for r in reversed(hist) if "test_acc" in r), None)
    best = run["best"] if run else None
    last = hist[-1] if hist else {}
    pct = lambda v: f"{100 * v:.1f}<span>%</span>" if v is not None and v == v else "—"  # noqa: E731
    best_round = ""
    if best is not None:
        br = next((int(r["round"]) for r in hist if r.get("test_acc") == best), None)
        best_round = f"at round {br}" if br else ""
    evals = [r for r in hist if "test_acc" in r]
    t_mean, t_std, t_from, t_n = tail_stats([r["round"] for r in evals], [r["test_acc"] for r in evals])
    tail_sub = (f"± {100 * t_std:.1f} · rounds {t_from}–{int(evals[-1]['round'])} ({t_n} evals)"
                if t_mean is not None else "waiting for evaluation")
    pl = last.get("train_pl_acc")
    cards = [
        _kpi("Test accuracy", pct(last_eval["test_acc"] if last_eval else None),
             f"round {int(last_eval['round'])}" if last_eval else "waiting for evaluation", "a1"),
        _kpi(f"Mean, last {TAIL_ROUNDS} rounds", pct(t_mean), tail_sub, "a2"),
        _kpi("Best accuracy", pct(best), best_round, "a3"),
        _kpi("Pseudo-labels used", pct(last.get("train_mask_rate")),
             f"{100 * pl:.1f}% correct (vs hidden labels)" if pl is not None and pl == pl
             else "share of unlabeled samples", "a4"),
        _kpi("Train loss", f"{last['train_loss']:.3f}" if "train_loss" in last else "—",
             f"{last.get('time_s', 0):.1f}s / round" if last else "", "a5"),
    ]
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"


#: Series colours: muted, distinct, readable on light and dark. FedLabel (the thesis method)
#: takes the teal accent, the FedAvg baseline the graphite, the others quiet hues.
PALETTE = ["#0f766e", "#b4833c", "#5b7fa6", "#a8574f", "#6f8f5a", "#8a6fa3", "#4d8b9a", "#a0763a",
           "#71717a", "#9b6b8e", "#5f8f80", "#b07a5a", "#6b7fb0", "#8f8a4e", "#7a6a5a", "#3f6f8f",
           "#a26a6a", "#58806a", "#8a7fb0", "#6e6e78"]
ALGO_COLORS = {"FedAvg": "#71717a", "FedProx": "#5b7fa6", "FedMatch": "#b4833c", "FedTriNet": "#8a6fa3",
               "FedLabel": "#0f766e", "FixMatch": "#a8574f", "UDA": "#6f8f5a", "Pseudo-Label": "#4d8b9a",
               "Supervised": "#a1a1aa"}


#: Suffix of a moving-average series (``"FedLabel · avg 50"``), see :func:`smooth_frame`.
AVG_TAG = re.compile(r" · avg \d+$")
#: Choices of the "Moving average" dropdowns (label, window in rounds; 0 = off).
SMOOTH_CHOICES = [("off", 0), ("10 rounds", 10), ("25 rounds", 25), ("50 rounds", 50), ("100 rounds", 100)]


def _pale(hex_color: str, keep: float = 0.4) -> str:
    """``hex_color`` mixed with white (``keep`` = share of the colour that stays)."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(255 - (255 - c) * keep):02x}" for c in rgb)


def color_map(df: pd.DataFrame, col: str) -> Dict[str, str]:
    """Stable colour per series: algorithms keep their own colour, other series
    take the palette in order of appearance. A moving-average series takes the colour of
    its run, and the raw series of a run that has one is drawn pale behind it."""
    names = list(dict.fromkeys(df[col].tolist())) if col in df else []
    averaged = {AVG_TAG.sub("", v) for v in names if AVG_TAG.search(v)}
    base_color, i = {}, 0
    for v in names:
        b = AVG_TAG.sub("", v)
        if b not in base_color:
            if b in ALGO_COLORS:
                base_color[b] = ALGO_COLORS[b]
            else:
                base_color[b] = PALETTE[i % len(PALETTE)]
                i += 1
    out = {}
    for v in names:
        c = base_color[AVG_TAG.sub("", v)]
        out[v] = _pale(c) if (v in averaged and not AVG_TAG.search(v)) else c
    return out


def smooth_frame(df: pd.DataFrame, window: int, group: str = "run", only: bool = False) -> pd.DataFrame:
    """Add a moving average to every series of a long-format frame (``round``, ``value``,
    ``group``): at round r, the mean of the values from rounds r - window + 1 .. r (trailing,
    so the line never uses later rounds; any evaluation interval works). The new series are
    named ``"<series> · avg <window>"``. ``only`` drops the raw series. ``window`` <= 1: unchanged."""
    window = int(window or 0)
    if window <= 1 or df.empty:
        return df
    parts = [] if only else [df]
    for name, g in df.groupby(group, sort=False):
        g = g.sort_values("round")
        r = g["round"].to_numpy()
        csum = np.concatenate([[0.0], np.cumsum(g["value"].to_numpy(dtype="float64"))])
        hi = np.arange(1, len(r) + 1)
        lo = np.searchsorted(r, r - window, side="right")
        parts.append(pd.DataFrame({"round": r, "value": (csum[hi] - csum[lo]) / (hi - lo),
                                   group: f"{name} · avg {window}"}))
    out = pd.concat(parts, ignore_index=True)
    return out.astype({"round": "int64", "value": "float64", group: "str"})


def plot_update(df: pd.DataFrame, col: str = "run", **extra):
    """Update a native Gradio plot. Passing ``color_map`` makes the chart rebuild
    its colour scale; without it the series added after the first draw stay
    uncoloured (the scale domain is fixed when the chart is first drawn)."""
    import gradio as gr
    return gr.update(value=df, color_map=color_map(df, col) or None, **extra)


def _typed(rows: List[Dict[str, Any]], group: str = "run") -> pd.DataFrame:
    """Long-format frame with explicit dtypes (native Gradio plots infer the axis
    type from the dtype; an object column would make the y-axis categorical)."""
    df = pd.DataFrame(rows, columns=["round", "value", group])
    return df.astype({"round": "int64", "value": "float64", group: "str"})


def _run_labels(plan: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Display name of every run of a job: its algorithm (keeps the algorithm colour), or
    ``"<algorithm> · <run>"`` when several runs share an algorithm."""
    algos = [algo_label(r["cfg"].strategy.name) for r in plan]
    return {r["name"]: (a if algos.count(a) == 1 else f"{a} · {r['name']}") for r, a in zip(plan, algos)}


def _long_frame(snap, metric: str, label_by_algo: bool = True, rows_of=None) -> pd.DataFrame:
    """``rows_of``: the plan rows to include (default: all)."""
    rows = []
    plan = snap["plan"] if rows_of is None else rows_of
    labels = _run_labels(snap["plan"])
    for r in plan:
        name = labels[r["name"]] if label_by_algo else r["name"]
        for rec in r["history"]:
            if metric in rec and rec[metric] == rec[metric]:
                rows.append({"round": int(rec["round"]), "value": float(rec[metric]), "run": name})
    return _typed(rows)


#: What the live dashboard shows (one GUI process = one user: a plain dict, so the streaming
#: updates and the controls agree): moving average, the runs shown (``runs`` = names ticked for
#: the job whose names are ``runs_for``; any other job shows all its runs) and the accuracy
#: chart's axis ranges (None = automatic).
LIVE_VIEW: Dict[str, Any] = {"smooth": 50, "only": False, "runs": None, "runs_for": None,
                             "x": [None, None], "y": [0.0, 1.0]}


def live_rows(snap) -> List[Dict[str, Any]]:
    """Plan rows shown in the live charts and cards."""
    plan = snap["plan"]
    names = tuple(r["name"] for r in plan)
    sel_for = tuple(LIVE_VIEW.get("runs_for") or ())
    if len(plan) <= 1 or LIVE_VIEW.get("runs") is None or not sel_for or names[:len(sel_for)] != sel_for:
        return list(plan)                            # nothing picked, or picked for another job
    keep = set(LIVE_VIEW["runs"]) | set(names[len(sel_for):])     # runs added to the queue later: shown
    return [r for r in plan if r["name"] in keep]


def curve_axes(df: pd.DataFrame, x0=None, x1=None, y0=None, y1=None):
    """Results -> Curves: (frame, x_lim, y_lim). Rounds: 0 / empty = automatic (points outside
    the range are dropped). Y: used when "to" > "from", else automatic (from the data, padded:
    the metric can be an accuracy or a loss). Limits are always explicit, because a chart that
    had a range keeps it when sent None."""
    x0 = float(x0) if x0 not in (None, "") and float(x0) > 0 else None
    x1 = float(x1) if x1 not in (None, "") and float(x1) > 0 else None
    if len(df) and (x0 is not None or x1 is not None):
        df = df[df["round"].between(x0 if x0 is not None else -np.inf,
                                    x1 if x1 is not None else np.inf)].reset_index(drop=True)
    if not len(df):
        return df, None, None
    lo, hi = float(df["round"].min()), float(df["round"].max())
    x_lim = [x0 if x0 is not None else lo, x1 if x1 is not None else hi]
    if x_lim[1] <= x_lim[0]:
        x_lim[1] = x_lim[0] + 1.0
    y0 = float(y0) if y0 not in (None, "") else 0.0
    y1 = float(y1) if y1 not in (None, "") else 0.0
    if y1 > y0:
        y_lim = [y0, y1]
    else:
        vmin, vmax = float(df["value"].min()), float(df["value"].max())
        pad = 0.05 * (vmax - vmin) or 0.05
        y_lim = [vmin - pad, vmax + pad]
    return df, x_lim, y_lim


def curve_update(runs_dir, names, metric, smooth=0, only=False, x0=0, x1=0, y0=0, y1=0):
    """(frame, chart update) of Results -> Curves."""
    df = smooth_frame(run_curves(runs_dir, names, metric), smooth, only=only)
    df, x_lim, y_lim = curve_axes(df, x0, x1, y0, y1)
    # an empty colour map would keep the old legend; the zero-width key resets it
    cmap = color_map(df, "run") or {"​": "#000000"}
    import gradio as gr
    # no run picked: hide the chart, the only way that reliably drops the old legend
    return df, gr.update(value=df, color_map=cmap, x_lim=x_lim, y_lim=y_lim, visible=bool(names),
                         y_title=METRIC_LABELS.get(metric, metric))


def live_run_choices(snap) -> Dict[str, Any]:
    """Choices (display label, run name) and ticked runs of the "Runs shown" boxes."""
    labels = _run_labels(snap["plan"])
    return {"choices": [(labels[r["name"]], r["name"]) for r in snap["plan"]],
            "value": [r["name"] for r in live_rows(snap)]}


def live_axes(df: pd.DataFrame) -> Tuple[Optional[List[float]], List[float]]:
    """(x_lim, y_lim) of the live accuracy chart: the ranges typed in, a missing bound
    taken from the data (rounds) or 0 / 1 (accuracy). The round range is always sent
    explicitly: once a chart had an x range, ``x_lim=None`` would leave it in place."""
    x0, x1 = LIVE_VIEW["x"]
    y0, y1 = LIVE_VIEW["y"]
    x_lim = None
    if len(df) or x0 is not None or x1 is not None:
        lo = float(df["round"].min()) if len(df) else 0.0
        hi = float(df["round"].max()) if len(df) else 1.0
        x_lim = [float(x0) if x0 is not None else lo, float(x1) if x1 is not None else hi]
        if x_lim[1] <= x_lim[0]:
            x_lim[1] = x_lim[0] + 1.0
    return x_lim, [float(y0) if y0 is not None else 0.0, float(y1) if y1 is not None else 1.0]


def _live_acc(snap) -> pd.DataFrame:
    df = smooth_frame(_long_frame(snap, "test_acc", rows_of=live_rows(snap)), LIVE_VIEW["smooth"],
                      only=LIVE_VIEW["only"])
    x0, x1 = LIVE_VIEW["x"]
    if len(df) and (x0 is not None or x1 is not None):       # points outside the range are not drawn
        keep = df["round"].between(x0 if x0 is not None else -np.inf, x1 if x1 is not None else np.inf)
        df = df[keep].reset_index(drop=True)
    return df


def live_acc_update(snap):
    df = _live_acc(snap)
    x_lim, y_lim = live_axes(df)
    return plot_update(df, x_lim=x_lim, y_lim=y_lim)


def _pl_frame(snap) -> pd.DataFrame:
    rows = []
    shown = live_rows(snap)
    labels = _run_labels(snap["plan"])
    multi = len([r for r in shown if r["history"]]) > 1
    for r in shown:
        a = labels[r["name"]]
        for rec in r["history"]:
            for k, lab in (("train_mask_rate", "mask rate"), ("train_pl_acc", "PL accuracy")):
                if k in rec and rec[k] == rec[k]:
                    rows.append({"round": int(rec["round"]), "value": float(rec[k]),
                                 "series": f"{a} · {lab}" if multi else lab})
    return _typed(rows, "series")


def _metrics_table(snap) -> pd.DataFrame:
    plan, cur = snap["plan"], snap["current"]
    if not (0 <= cur < len(plan)) or not plan[cur]["history"]:
        return pd.DataFrame()
    df = pd.DataFrame(plan[cur]["history"])
    cols = ["round"] + [c for c in df.columns if c != "round"]
    return df[cols].round(4).iloc[::-1]


def render_algo_cards(selected: Sequence[str]) -> str:
    if not selected:
        return '<div class="algo-info empty">Select one or more algorithms. Several algorithms run one ' \
               'after another on the <b>same</b> data split so you can compare them.</div>'
    cards = []
    for name in selected:
        title, venue, desc, kind = ALGO_INFO.get(
            name, (name, "Custom", (STRATEGIES.get(name).__doc__ or "Registered strategy.").strip()
                   .splitlines()[0], "custom"))
        cards.append(f'<div class="algo-card k-{kind}"><div class="algo-top"><b>{html.escape(title)}</b>'
                     f'<span class="tag t-{kind}">{html.escape(venue)}</span></div>'
                     f'<div class="algo-desc">{html.escape(desc)}</div></div>')
    note = ""
    if len(selected) > 1:
        note = f'<div class="algo-note">{len(selected)} runs will be queued on the same split.</div>'
    return '<div class="algo-info">' + "".join(cards) + note + "</div>"


def render_hero() -> str:
    try:
        info = system_info()
    except Exception:  # noqa: BLE001
        info = {"device": "unknown", "torch": "?"}
    dev = info["device"] + (f" · {info['mem']}" if "mem" in info else "")
    chips = [f'<span class="chip"><i class="led {"on" if "CPU" not in dev else ""}"></i>{html.escape(dev)}</span>',
             f'<span class="chip">torch {html.escape(info["torch"])}</span>',
             f'<span class="chip">{len(STRATEGIES.names())} algorithms</span>',
             f'<span class="chip">{len(DATASETS.names())} datasets</span>',
             f'<span class="chip" title="git branch and commit of the running code">'
             f'{html.escape(code_branch())} · build {html.escape(code_version())}</span>']
    logo = """<svg viewBox="0 0 32 32" class="logo" aria-hidden="true">
      <g stroke="currentColor" stroke-width="1.5" stroke-linecap="round" opacity=".45">
        <line x1="16" y1="16" x2="6" y2="7"/><line x1="16" y1="16" x2="26" y2="7"/>
        <line x1="16" y1="16" x2="4" y2="20"/><line x1="16" y1="16" x2="28" y2="20"/>
        <line x1="16" y1="16" x2="16" y2="29"/></g>
      <circle cx="16" cy="16" r="4.5" fill="currentColor"/>
      <g fill="currentColor"><circle cx="6" cy="7" r="2.5"/><circle cx="26" cy="7" r="2.5"/>
        <circle cx="4" cy="20" r="2.5"/><circle cx="28" cy="20" r="2.5"/><circle cx="16" cy="29" r="2.5"/></g>
    </svg>"""
    return (f'<div class="hero"><div class="hero-main">{logo}<div><h1>SSFL Studio</h1>'
            '<p>Semi-supervised federated learning: configure, run and compare FedAvg, FedProx, '
            'FedMatch, FedTriNet and FedLabel on CIFAR-10, OrganAMNIST and PathMNIST</p></div></div>'
            f'<div class="chips">{"".join(chips)}</div></div>')


def render_timeline() -> str:
    """The algorithms by year of publication, on two lanes: federated learning above,
    semi-supervised learning below. FedLabel, the method the thesis studies, in the accent."""
    lanes = {"fed": [], "ssl": []}
    for name in [n for n in ALGO_ORDER if n in STRATEGIES]:
        title, venue, _, kind = ALGO_INFO[name]
        m = re.search(r"((?:19|20)\d\d)$", venue)
        if not m:
            continue
        lane = "ssl" if venue.startswith("SSL") else "fed"
        lanes[lane].append((int(m.group(1)), title, venue.split("·")[-1].strip(), kind))
    years = [y for v in lanes.values() for y, *_ in v]
    if not years:
        return ""
    y0, y1 = min(years) - 0.5, max(years) + 0.5
    W, left, right = 960.0, 120.0, 24.0
    xs = lambda y: left + (W - left - right) * (y - y0) / (y1 - y0)     # noqa: E731
    lane_y = {"fed": 116.0, "ssl": 188.0}
    axis_y = 152.0
    out = [f'<line class="axis" x1="{left}" y1="{axis_y}" x2="{W - right}" y2="{axis_y}"/>']
    for yr in range(int(y0 + 0.5), int(y1 - 0.5) + 1):
        out.append(f'<line class="tick" x1="{xs(yr):.1f}" y1="{axis_y - 3}" x2="{xs(yr):.1f}" y2="{axis_y + 3}"/>'
                   f'<text class="yr" x="{xs(yr):.1f}" y="{axis_y + 4}">{yr}</text>')
    labels = {"fed": "Federated", "ssl": "Semi-supervised"}
    for lane, items in lanes.items():
        if not items:
            continue
        ly = lane_y[lane]
        out.append(f'<text class="lane" x="0" y="{ly + 4}">{labels[lane]}</text>'
                   f'<line class="lane-l" x1="{xs(min(i[0] for i in items)):.1f}" y1="{ly}" '
                   f'x2="{xs(max(i[0] for i in items)):.1f}" y2="{ly}"/>')
        by_year: Dict[int, list] = {}
        for it in items:
            by_year.setdefault(it[0], []).append(it)
        ends: List[float] = []                  # right end of the last label on each row
        up = lane == "fed"
        for yr in sorted(by_year):
            group = by_year[yr]
            for k, (_, title, venue, kind) in enumerate(group):
                x = xs(yr) + (k - (len(group) - 1) / 2) * 14
                width = max(8.5 * len(title), 6.2 * len(venue)) + 12
                flip = x + 6 + width > W - right            # near the right edge: label to the left
                x0, x1 = (x - 6 - width, x) if flip else (x, x + 6 + width)
                row = next((r for r, e in enumerate(ends) if x0 > e + 8), len(ends))
                if row == len(ends):
                    ends.append(x1)
                else:
                    ends[row] = x1
                ty = ly - 18 - 36 * row if up else ly + 28 + 36 * row
                tx, anchor = (x - 6, "end") if flip else (x + 6, "start")
                feat = kind == "featured"
                out.append(f'<line class="lead" x1="{x:.1f}" y1="{ly + (-6 if up else 6)}" x2="{x:.1f}" '
                           f'y2="{ty + (6 if up else -16)}"/>'
                           f'<circle class="pt{" feat" if feat else ""}" cx="{x:.1f}" cy="{ly}" r="{6 if feat else 4}"/>'
                           f'<text class="nm{" feat" if feat else ""}" x="{tx:.1f}" y="{ty - (12 if up else 0)}" '
                           f'text-anchor="{anchor}">{html.escape(title)}</text>'
                           f'<text class="vn" x="{tx:.1f}" y="{ty + (2 if up else 14)}" text-anchor="{anchor}">'
                           f'{html.escape(venue)}</text>')
    return (f'<figure class="timeline"><svg viewBox="0 0 {W:.0f} 300" role="img" '
            f'aria-label="The algorithms by year of publication">{"".join(out)}</svg>'
            '<figcaption><b>Fig. 2</b> The algorithms in the studio by year of publication: federated '
            'methods above, semi-supervised methods below</figcaption></figure>')


def render_guide() -> str:
    cards = []
    for name in [n for n in ALGO_ORDER if n in STRATEGIES]:
        title, venue, desc, kind = ALGO_INFO[name]
        cards.append(f'<div class="algo-card k-{kind}"><div class="algo-top"><b>{title}</b>'
                     f'<span class="tag t-{kind}">{venue}</span></div><div class="algo-desc">{desc}</div>'
                     f'<code>strategy.name: {name}</code></div>')
    timeline = render_timeline()
    steps = [
        ("1", "Pick a scenario", "A preset loads the thesis settings: dataset, clients, rounds, model."),
        ("2", "Choose algorithms", "Tick one or several; several run in a queue on the same data split."),
        ("3", "Tune", "Labeled ratio, rounds and non-IID α are on top; everything else is in the panels."),
        ("4", "Preview", "<b>Preview split</b> shows how the classes are spread across clients."),
        ("5", "Launch", "Watch accuracy and pseudo-label quality live. Refreshing the page re-attaches."),
        ("6", "Compare", "The <b>Results</b> tab builds the leaderboard and the thesis table (LaTeX)."),
    ]
    step_html = "".join(f'<div class="step"><div class="step-n">{n}</div><div><b>{t}</b><p>{d}</p></div></div>'
                        for n, t, d in steps)
    return (f'<div class="guide"><h2>How it works</h2><div class="steps">{step_html}</div>'
            f'<h2>Algorithms</h2>{timeline}<div class="algo-grid">{"".join(cards)}</div>'
            '<h2>Tips</h2><ul class="tips">'
            '<li>On Colab set <b>DataLoader workers</b> to 2 and the output/download folders to Google Drive.</li>'
            '<li>For a fast check use the <b>Quick demo</b> scenario or set the model to <code>simple_cnn</code>.</li>'
            '<li>Every run writes <code>config.yaml</code>, <code>metrics.csv</code>, <code>summary.json</code> '
            'and <code>global_model.pt</code> to its run folder.</li>'
            '<li>The <b>Thesis grid</b> tab skips finished runs, so a stopped grid continues where it ended.</li>'
            '</ul></div>')


# ------------------------------------------------------------ results
#: Timestamp suffix of a run folder: ``_YYYYmmdd-HHMMSS`` plus ``-2``, ``-3`` ... when two
#: runs with the same name start within the same second.
RUN_STAMP = r"_\d{8}-\d{6}(?:-\d+)?$"


def _read_yaml(path: Path) -> Dict[str, Any]:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 - missing / half-written
        return {}


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _started_from_name(name: str) -> str:
    m = re.search(r"_(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})(?:-\d+)?$", name)
    return f"{m[1]}-{m[2]}-{m[3]} {m[4]}:{m[5]}" if m else ""


def _variant(algo: str, strat: Dict[str, Any], tag: Optional[str]) -> str:
    """Row label in the Results tables. FixMatch / UDA read like the FedLabel paper's
    baselines: FedAvg+FixMatch, or FedProx+FixMatch when the FedProx term was on."""
    label = algo_label(algo)
    if algo in ("fixmatch", "uda"):
        label = ("FedProx+" if float(strat.get("prox_mu") or 0) > 0 else "FedAvg+") + label
        if tag == "prox":
            tag = None
    return label + (f" ({tag})" if tag else "")


def _run_meta(run_dir: Path) -> Dict[str, Any]:
    cfg = _read_yaml(run_dir / "config.yaml")
    summ = _read_json(run_dir / "summary.json")
    base = re.sub(RUN_STAMP, "", run_dir.name)
    seed = cfg.get("seed", 0)
    group = re.sub(rf"_s{seed}$", "", base) if seed is not None else base   # grid seed repeats
    m = re.search(r"_l[0-9p]+(?:_a[0-9p]+)?(?:_(.+))?$", group)   # tag after labels / alpha
    algo = cfg.get("strategy", {}).get("name", "?")
    data, server, strat = cfg.get("data", {}), cfg.get("server", {}), cfg.get("strategy", {})
    return {"run": run_dir.name, "base": base, "group": group, "seed": seed, "dataset": data.get("dataset", "?"),
            "labels": data.get("labeled_ratio"), "alpha": data.get("alpha"),
            "clients": server.get("num_clients"), "fraction": server.get("client_fraction"),
            "algorithm": algo, "variant": _variant(algo, strat, m.group(1) if m else None),
            "aggregator": server.get("aggregator"), "model": cfg.get("model", {}).get("name"),
            "planned_rounds": server.get("rounds"),
            "fast": data.get("augment_device") == "gpu" or strat.get("precision") in ("bf16", "fp16"),
            "started": (summ.get("started_at") or "")[:16] or _started_from_name(run_dir.name),
            "branch": (summ.get("environment") or {}).get("branch") or "—",
            "summary": summ, "config": cfg}


def _status(meta: Dict[str, Any]) -> str:
    """finished | stopped | error | running | interrupted (a "running" run that stopped
    writing, e.g. a Colab session that disconnected) | partial (old runs without status)."""
    summ = meta["summary"]
    if not summ:
        return "partial"
    st = summ.get("status", "finished")
    if st == "running":
        per_round = summ.get("mean_round_s") or 60
        if time.time() - meta["mtime"] > max(600, 5 * per_round):
            return "interrupted"
    return st


STATUS_LABEL = {"finished": "✓ finished", "running": "● running", "paused": "‖ paused",
                "queued": "○ queued (not started)", "stopped": "■ stopped",
                "error": "✗ error", "interrupted": "! interrupted", "partial": "… partial"}


def run_start_key(run_dir: Path) -> Tuple[int, float, str, float]:
    """Order in which Resume continues runs: runs that already started (paused, stopped,
    interrupted) first, by their start stamp (``_YYYYMMDD-HHMMSS`` in the folder name), then
    runs that never started, in the order they were queued."""
    summ = _read_json(Path(run_dir) / "summary.json")
    queued = summ.get("status") == "queued"
    m = re.search(r"_(\d{8}-\d{6})(?:-(\d+))?$", Path(run_dir).name)
    if m:
        stamp, n = m.group(1), float(m.group(2) or 0)
    else:
        from .cleanup import _mtime
        stamp, n = time.strftime("%Y%m%d-%H%M%S", time.localtime(_mtime(Path(run_dir)))), 0.0
    return (1 if queued else 0, float(summ.get("queued_at") or 0) if queued else 0.0, stamp, n)


def scan_runs(runs_dir: str) -> List[Dict[str, Any]]:
    root = Path(runs_dir)
    if not root.exists():
        return []
    out = [m for m in (load_run(p.parent) for p in root.glob("*/metrics.csv")) if m is not None]
    return sorted(out, key=lambda m: m["mtime"], reverse=True)


def load_run(run_dir: Path) -> Optional[Dict[str, Any]]:
    """Everything the Results tab shows about one run folder (None if unreadable)."""
    csv_path = Path(run_dir) / "metrics.csv"
    meta = _run_meta(Path(run_dir))
    try:
        df = pd.read_csv(csv_path)
        meta["mtime"] = csv_path.stat().st_mtime
    except Exception:  # noqa: BLE001 - missing / half-written file
        return None
    meta["rounds"] = int(df["round"].max()) if len(df) else 0
    acc = df["test_acc"].dropna() if "test_acc" in df else pd.Series(dtype=float)
    meta["best_acc"] = float(acc.max()) if len(acc) else None
    meta["final_acc"] = float(acc.iloc[-1]) if len(acc) else None
    meta["tail_acc"], meta["tail_std"], meta["tail_from"], meta["tail_n"] = tail_stats(
        df.loc[acc.index, "round"], acc) if len(acc) else (None, None, None, 0)
    f1 = df["test_f1"].dropna() if "test_f1" in df else pd.Series(dtype=float)
    meta["best_f1"] = float(f1.max()) if len(f1) else None
    # model selection on the validation set: test accuracy at the best validation round
    meta["best_val"], meta["test_at_val"] = None, None
    if "val_acc" in df and df["val_acc"].notna().any():
        i = df["val_acc"].idxmax()
        meta["best_val"] = float(df.loc[i, "val_acc"])
        meta["test_at_val"] = float(df.loc[i, "test_acc"]) if "test_acc" in df and df.loc[i, "test_acc"] == df.loc[i, "test_acc"] else None
    cs = df["client_s"].dropna() if "client_s" in df else pd.Series(dtype=float)
    meta["client_s"] = float(cs.mean()) if len(cs) else None
    last = df.iloc[-1] if len(df) else {}
    meta["mask"] = float(last["train_mask_rate"]) if "train_mask_rate" in df and last["train_mask_rate"] == last["train_mask_rate"] else None
    meta["pl_acc"] = float(df["train_pl_acc"].dropna().iloc[-1]) if "train_pl_acc" in df and df["train_pl_acc"].notna().any() else None
    times = df["time_s"].dropna() if "time_s" in df else pd.Series(dtype=float)
    summ = meta["summary"]
    meta["time_s"] = summ.get("elapsed_s") or (float(times.sum()) if len(times) else None)
    meta["round_s"] = summ.get("mean_round_s") or (float(times.mean()) if len(times) else None)
    meta["status"] = _status(meta)
    meta["finished"] = meta["status"] == "finished"
    return meta


def _pct(v) -> str:
    return f"{100 * v:.2f}" if v is not None and v == v else "—"


def leaderboard(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    cols = ["#", "run", "started", "branch", "dataset", "labels", "α", "clients", "algorithm", "best acc",
            "final acc", f"mean last {TAIL_ROUNDS}", "best F1", "rounds", "time", "s/round", "status"]
    if not runs:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(runs).sort_values("best_acc", ascending=False, na_position="last", kind="mergesort")
    out = pd.DataFrame({
        "run": df["base"], "started": df["started"], "branch": df["branch"], "dataset": df["dataset"],
        "labels": df["labels"].map(lambda v: f"{100 * v:g}%" if v is not None and v == v else ""),
        "α": df["alpha"].map(lambda v: f"{v:g}" if v is not None and v == v else ""),
        "clients": [f"{n}×{c:g}" if n and c else (str(n) if n else "") for n, c in zip(df["clients"], df["fraction"])],
        "algorithm": df["variant"] + df["fast"].map(lambda f: " (fast)" if f else ""),
        "best acc": df["best_acc"].map(_pct), "final acc": df["final_acc"].map(_pct),
        f"mean last {TAIL_ROUNDS}": [f"{_pct(m)} ± {100 * s:.2f}" if m is not None and m == m else "—"
                                     for m, s in zip(df.get("tail_acc", [None] * len(df)),
                                                     df.get("tail_std", [None] * len(df)))],
        "best F1": df["best_f1"].map(_pct) if "best_f1" in df else "—",
        "rounds": [f"{r}/{p}" if p else str(r) for r, p in zip(df["rounds"], df["planned_rounds"])],
        "time": df["time_s"].map(lambda v: _fmt_secs(v) if v is not None and v == v else "—"),
        "s/round": df["round_s"].map(lambda v: f"{v:.1f}" if v is not None and v == v else "—"),
        "status": df["status"].map(lambda s: STATUS_LABEL.get(s, s)),
    })
    out.insert(0, "#", range(1, len(out) + 1))
    return out[cols].reset_index(drop=True)


def board_order(runs: List[Dict[str, Any]]) -> List[str]:
    """Run folders in the leaderboard's row order (same stable sort)."""
    return [r["run"] for r in sorted(runs, key=lambda r: (r["best_acc"] is None, -(r["best_acc"] or 0)))]


def clear_choices(runs_dir: str) -> List[Tuple[str, str]]:
    """Every run folder (also ones without metrics yet) for the Clear runs picker, newest first."""
    from .cleanup import list_run_dirs, run_status
    out = []
    for p in list_run_dirs(runs_dir):
        st = run_status(p)
        out.append((f"{p.name} · {STATUS_LABEL.get(st, st)}", p.name))
    return out


def run_choices(runs: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    return [(f"{r['base']} · {r['started']} · best {_pct(r['best_acc'])}%", r["run"]) for r in runs]


def _fmt_val(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if v is None:
        return "—"
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return str(v)


def _rows(pairs: Sequence[Tuple[str, Any]]) -> str:
    return "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(_fmt_val(v))}</td></tr>" for k, v in pairs)


def _param_rows(cls, given: Dict[str, Any]) -> str:
    """Every parameter with its value; values that differ from the default are highlighted."""
    defaults = default_params(cls) if cls is not None else {}
    keys = list(defaults) + [k for k in (given or {}) if k not in defaults]
    out = []
    for k in keys:
        val = (given or {}).get(k, defaults.get(k))
        changed = k in (given or {}) and k in defaults and given[k] != defaults[k]
        note = f'<span class="dflt">default {html.escape(_fmt_val(defaults[k]))}</span>' if changed else ""
        out.append(f'<tr class="{"chg" if changed else ""}"><td>{html.escape(k)}</td>'
                   f"<td>{html.escape(_fmt_val(val))}{note}</td></tr>")
    return "".join(out) or '<tr><td colspan="2">no parameters</td></tr>'


def render_run_details(meta: Dict[str, Any], run_dir: Path) -> str:
    cfg, summ = meta["config"], meta["summary"]
    data, model, strat, server = (cfg.get(k, {}) for k in ("data", "model", "strategy", "server"))
    env = summ.get("environment", {})
    status = meta["status"]
    best_round = summ.get("best_round")
    head = (f'<div class="dhead"><div><h3>{html.escape(meta["base"])}</h3>'
            f'<div class="muted">{html.escape(meta["variant"])} · {html.escape(meta["dataset"])} · '
            f'started {html.escape(meta["started"] or "?")}'
            + (f' · last update {html.escape(summ["updated_at"][:16])}' if summ.get("updated_at") else "")
            + f'</div></div><span class="badge b-{status}">{STATUS_LABEL.get(status, status)}</span></div>')
    kpis = ('<div class="kpi-grid">'
            + _kpi("Best accuracy", f"{_pct(meta['best_acc'])}<span>%</span>",
                   f"at round {best_round}" if best_round else "", "a1")
            + _kpi("Final accuracy", f"{_pct(meta['final_acc'])}<span>%</span>",
                   f"round {meta['rounds']} of {meta['planned_rounds']}", "a2")
            + _kpi(f"Mean, last {TAIL_ROUNDS} rounds",
                   f"{_pct(meta.get('tail_acc'))}<span>%</span>",
                   f"± {100 * meta['tail_std']:.2f} · rounds {meta['tail_from']}–{meta['rounds']} "
                   f"({meta['tail_n']} evals)" if meta.get("tail_acc") is not None else "", "a3")
            + _kpi("Total time", _fmt_secs(meta["time_s"]) if meta["time_s"] else "—",
                   (f"{meta['round_s']:.1f} s / round" if meta["round_s"] else "")
                   + (f" · setup {_fmt_secs(summ['setup_s'])}" if summ.get("setup_s") is not None else ""), "a4")
            + _kpi("Pseudo-labels", f"{_pct(meta['mask'])}<span>%</span>" if meta["mask"] is not None else "—",
                   f"used · {_pct(meta['pl_acc'])}% correct" if meta["pl_acc"] is not None else "used (last round)",
                   "a5") + "</div>")
    lr = strat.get("local_steps") or f"{strat.get('local_epochs', 1)} epoch(s)"
    cards = [
        ("Data", _rows([("dataset", data.get("dataset")), ("labeled per client", data.get("labeled_ratio")),
                           ("partitioner", data.get("partitioner")), ("Dirichlet α", data.get("alpha")),
                           ("image size", data.get("image_size")), ("labeled batch", data.get("batch_size")),
                           ("unlabeled ratio μ", data.get("unlabeled_batch_ratio")),
                           ("strong augmentation", f"{data.get('strong_aug')} (N={data.get('randaugment_n', 2)}, "
                                                   f"M={data.get('randaugment_m', 10)}"
                                                   f"{', + Cutout' if data.get('cutout', 'randaugment_n' not in data) else ''})"),
                           ("labeled split", data.get("split", "stratified")),
                           ("train / val / test", "re-split " + f"{100 * (1 - data.get('val_ratio', 0) - data.get('test_ratio', 0.15)):g}"
                            f" / {100 * data.get('val_ratio', 0):g} / {100 * data.get('test_ratio', 0.15):g}%"
                            if data.get("holdout") == "resplit" else
                            "official split" + (f", {100 * data['val_ratio']:g}% of train held out for validation"
                                                if data.get("val_ratio") else "")),
                           ("horizontal flip", {True: "on", False: "off"}.get(summ.get("hflip"), "on (not recorded)")),
                           ("augmentation policy", data.get("aug_policy", "standard")),
                           ("augmentation on", data.get("augment_device", "cpu")),
                           ("strong views", "one fixed view per image" if data.get("freeze_aug") else
                            f"precomputed, {data['strong_bank']} per image"
                            if data.get("strong_bank") else "new every step"),
                           ("DataLoader workers", summ.get("num_workers", data.get("num_workers")))])),
        ("Federation", _rows([("clients N", server.get("num_clients")), ("clients per round C", server.get("client_fraction")),
                                 ("rounds", f"{meta['rounds']} / {server.get('rounds')}"),
                                 ("aggregator", server.get("aggregator")), ("evaluate every", server.get("eval_every")),
                                 ("seed", cfg.get("seed")),
                                 ("local training / client / round", f"{summ['mean_client_s']:.2f} s"
                                  if summ.get("mean_client_s") is not None else "not recorded"),
                                 ("server work / round", f"{summ['mean_server_s']:.2f} s"
                                  if summ.get("mean_server_s") is not None else "not recorded")]
                                + ([("best validation acc", f"{_pct(summ['best_val_acc'])}% at round {summ.get('best_val_round')}"),
                                    ("test acc at best validation", f"{_pct(summ.get('test_acc_at_best_val'))}%")]
                                   if summ.get("best_val_acc") is not None else []))),
        ("Local training", _rows([("model", model.get("name")), ("normalisation", model.get("norm")),
                                     ("optimizer", strat.get("optimizer")), ("learning rate", strat.get("lr")),
                                     ("momentum", strat.get("momentum")), ("weight decay", strat.get("weight_decay")),
                                     ("local work", lr), ("grad clip", strat.get("grad_clip")),
                                     ("extra FedProx μ", strat.get("prox_mu")),
                                     ("precision", summ.get("precision", strat.get("precision", "fp32"))),
                                     ("channels_last", strat.get("channels_last", False)),
                                     ("cuDNN benchmark", strat.get("cudnn_benchmark", False)),
                                     ("torch.compile", strat.get("compile") or "off")])),
        (f"{html.escape(algo_label(meta['algorithm']))} parameters",
         _param_rows(STRATEGIES.get(meta["algorithm"]) if meta["algorithm"] in STRATEGIES else None,
                     strat.get("params", {}))),
        (f"Aggregator ({html.escape(str(server.get('aggregator')))})",
         _param_rows(AGGREGATORS.get(server["aggregator"]) if server.get("aggregator") in AGGREGATORS else None,
                     server.get("params", {}))),
        ("Environment", _rows([("GPU", f"{env['gpu']} · {env.get('gpu_memory_gb', '?')} GB" if env.get("gpu")
                                   else env.get("device", "not recorded")),
                                  ("PyTorch", env.get("torch")), ("Python", env.get("python")),
                                  ("branch", env.get("branch") or "not recorded"),
                                  ("SSFL build", env.get("code")), ("system", env.get("platform")),
                                  ("folder", str(run_dir))])),
    ]
    body = "".join(f'<div class="dcard"><div class="dtitle">{t}</div><table>{rows}</table></div>' for t, rows in cards)
    note = ""
    if not summ:
        note = ('<div class="muted small">This run was made with an older version: timing, hardware and '
                'default parameters were not recorded.</div>')
    return f'<div class="details">{head}{kpis}<div class="dgrid">{body}</div>{note}</div>'


DOWNLOAD_MIME = {".csv": "text/csv", ".json": "application/json", ".yaml": "text/yaml",
                 ".tex": "application/x-tex"}
#: files larger than this are not embedded in a download link (run files are far smaller)
DOWNLOAD_MAX_BYTES = 20 * 2**20


def download_link(label: str, path=None, filename: Optional[str] = None, data: Optional[bytes] = None) -> str:
    """A download button that carries the file itself (``data:`` URL in an ``<a download>``).

    Gradio's own file links (``gr.DownloadButton``) point at the address the server sees.
    Behind Colab's port proxy (``…colab.dev``) that is an internal host the browser cannot
    reach, and the download failed with "connection to server was lost". Run files are
    small, so embedding them works through any proxy, gradio.live or localhost."""
    if data is None and path is not None and Path(path).is_file() and Path(path).stat().st_size <= DOWNLOAD_MAX_BYTES:
        data = Path(path).read_bytes()
    name = filename or (Path(path).name if path is not None else label)
    if data is None:
        return f'<span class="dl-btn disabled">⬇ {html.escape(label)}</span>'
    import base64
    mime = DOWNLOAD_MIME.get(Path(name).suffix.lower(), "application/octet-stream")
    return (f'<a class="dl-btn" download="{html.escape(name, quote=True)}" '
            f'href="data:{mime};base64,{base64.b64encode(data).decode("ascii")}">⬇ {html.escape(label)}</a>')


RUN_FILES = ("config.yaml", "metrics.csv", "summary.json")


def run_file_links(run_dir: Optional[Path]) -> List[str]:
    """Download links of a run's files, saved as ``<run folder>_<file>`` so downloads of
    different runs do not overwrite each other."""
    return [download_link(n, Path(run_dir) / n if run_dir else None,
                          f"{Path(run_dir).name}_{n}" if run_dir else n) for n in RUN_FILES]


def detail_frames(run_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    try:
        df = pd.read_csv(run_dir / "metrics.csv")
    except Exception:  # noqa: BLE001
        return _typed([], "series"), _typed([], "series")

    def frame(cols):
        rows = []
        for col, label in cols:
            if col in df:
                d = df.dropna(subset=[col])
                rows += [{"round": int(r), "value": float(v), "series": label} for r, v in zip(d["round"], d[col])]
        return _typed(rows, "series")

    acc = frame([("test_acc", "test accuracy"), ("train_pl_acc", "pseudo-label accuracy"),
                 ("train_mask_rate", "pseudo-label mask")])
    loss = frame([(c, c.replace("train_loss_", "").replace("train_", "").replace("_", " "))
                  for c in df.columns if c.startswith("train_loss")] + [("test_loss", "test loss")])
    return acc, loss


THESIS_VALUES = {"acc": "Best test accuracy (%)", "f1": "Best macro F1 (%)",
                 "val": "Test accuracy at the best validation round (%)",
                 "tail": f"Mean test accuracy over the last {TAIL_ROUNDS} rounds (%)",
                 "ratio": "Relative accuracy ratio (method / FedAvg, same setting; best accuracy)",
                 "ratio_tail": f"Relative accuracy ratio (method / FedAvg, same setting; mean of the last "
                               f"{TAIL_ROUNDS} rounds)"}
THESIS_COLUMN = {"acc": "best_acc", "f1": "best_f1", "val": "test_at_val", "tail": "tail_acc",
                 "ratio": "best_acc", "ratio_tail": "tail_acc"}
RATIO_VALUES = ("ratio", "ratio_tail")


def thesis_table(runs: List[Dict[str, Any]], value: str = "acc") -> pd.DataFrame:
    """Rows = algorithm (variant), columns = dataset · labels · α.

    ``value``: ``acc`` best test accuracy (%), ``f1`` best macro F1 (%), ``val`` test accuracy
    at the round with the best validation accuracy (runs with ``data.val_ratio > 0``), ``tail``
    mean test accuracy over the last :data:`TAIL_ROUNDS` rounds (%), ``ratio`` best accuracy
    divided by FedAvg's best accuracy in the same column (the ADD's Eq. 7; FedAvg trained on the
    same labeled data, i.e. the low baseline), ``ratio_tail`` the same ratio of the last-rounds
    means (less noisy at low alpha). Only finished runs count; for
    repeated runs of the same name the most recent one is used.

    Runs that differ only in the seed (grid ``seeds``) are averaged, as in the FedLabel paper:
    the table holds the mean; ``table.attrs["std"]`` / ``table.attrs["n"]`` hold the standard
    deviation and the number of seeds per cell (see :func:`thesis_display`)."""
    rows = [r for r in runs if r["best_acc"] is not None and r["finished"]]
    if not rows:
        return pd.DataFrame()
    latest: Dict[str, Dict[str, Any]] = {}
    for r in sorted(rows, key=lambda r: r["mtime"]):
        latest[r["base"]] = r
    df = pd.DataFrame(latest.values())

    def setting(r):
        out = r["dataset"]
        if r["labels"] is not None and r["labels"] == r["labels"]:
            out += f" {100 * r['labels']:g}%"
        if r.get("alpha") is not None and r["alpha"] == r["alpha"]:
            out += f" α{r['alpha']:g}"
        return out

    col = THESIS_COLUMN.get(value, "best_acc")
    if col not in df or df[col].isna().all():
        return pd.DataFrame()
    df["setting"] = df.apply(setting, axis=1)
    df["seed"] = df["seed"].fillna(0) if "seed" in df else 0
    # one value per seed (same-seed duplicates, e.g. a GUI and a grid run: the best), then over seeds
    per_seed = df.dropna(subset=[col]).groupby(["variant", "setting", "seed"])[col].max()
    cells = per_seed.groupby(["variant", "setting"])
    piv = cells.mean().unstack("setting")
    std = cells.std(ddof=0).unstack("setting").reindex_like(piv)
    n = cells.count().unstack("setting").reindex_like(piv)
    if value in RATIO_VALUES:
        base = piv.loc["FedAvg"] if "FedAvg" in piv.index else None
        piv = piv / base if base is not None else piv * float("nan")
        std = std * float("nan")
    else:
        piv, std = piv * 100, std * 100
    order = [algo_label(a) for a in ALGO_ORDER]
    idx = sorted(piv.index, key=lambda v: (order.index(v.split(" (")[0]) if v.split(" (")[0] in order else 99, v))
    digits = 3 if value in RATIO_VALUES else 2

    def tidy(t):
        t = t.reindex(idx).round(digits).reset_index().rename(columns={"variant": "algorithm"})
        t.columns.name = None
        return t

    out = tidy(piv)
    out.attrs["std"], out.attrs["n"] = tidy(std), tidy(n)
    return out


def thesis_display(table: pd.DataFrame) -> pd.DataFrame:
    """The thesis table as text: ``mean ± std`` where a cell averages several seeds."""
    if table is None or not len(table) or "std" not in table.attrs:
        return table
    std, n = table.attrs["std"], table.attrs["n"]
    out = table.copy().astype(object)
    for c in table.columns[1:]:
        for i in range(len(table)):
            v = table.at[i, c]
            if v != v:
                out.at[i, c] = ""
            elif n.at[i, c] == n.at[i, c] and n.at[i, c] > 1 and std.at[i, c] == std.at[i, c]:
                out.at[i, c] = f"{v:g} ± {std.at[i, c]:.2f}"
            else:
                out.at[i, c] = f"{v:g}"
    return out


def _tex(text: str) -> str:
    """Escape LaTeX special characters (``%`` would otherwise start a comment)."""
    out = str(text).replace("\\", r"\textbackslash{}")
    for ch in "%_&#$":
        out = out.replace(ch, "\\" + ch)
    return out


def to_latex(table: pd.DataFrame, caption: str = "Best test accuracy (%)", digits: int = 2) -> str:
    if table is None or not len(table):
        return "% no results yet\n"
    cols = list(table.columns)
    num = table[cols[1:]].apply(pd.to_numeric, errors="coerce")
    best = num.max(axis=0)
    lines = [r"% requires \usepackage{booktabs}", r"\begin{table}[t]", r"\centering",
             f"\\caption{{{_tex(caption)}}}",
             r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(_tex(c) for c in cols) + r" \\", r"\midrule"]
    std, n = table.attrs.get("std"), table.attrs.get("n")
    for i, row in table.iterrows():
        cells = [_tex(row[cols[0]])]
        for c in cols[1:]:
            v = num.loc[i, c]
            if v != v:
                cells.append("--")
            else:
                s = f"{v:.{digits}f}"
                s = f"\\textbf{{{s}}}" if v == best[c] else s
                if std is not None and n.at[i, c] > 1 and std.at[i, c] == std.at[i, c]:
                    s += f" {{\\scriptsize$\\pm${std.at[i, c]:.2f}}}"     # mean (± std) over seeds
                cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def run_curves(runs_dir: str, names: Sequence[str], metric: str) -> pd.DataFrame:
    rows = []
    root = Path(runs_dir)
    bases = [re.sub(RUN_STAMP, "", n) for n in names or []]
    for name in names or []:
        p = root / name / "metrics.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if metric not in df:
            continue
        d = df.dropna(subset=[metric])
        label = re.sub(RUN_STAMP, "", name)
        if bases.count(label) > 1:          # repeated setting: keep the timestamp to tell them apart
            label = name
        rows += [{"round": int(r), "value": float(v), "run": label} for r, v in zip(d["round"], d[metric])]
    return _typed(rows)


# ------------------------------------------------------------- partition
#: Last dataset loaded for a preview, keyed by (name, root, image size): previews are instant
#: after the first one.
RAW_CACHE: Dict[Tuple[str, str, int], Any] = {}
#: Latest preview request per browser session (an older, still-loading preview stops updating).
PREVIEW_SEQ: Dict[str, int] = {}
LOAD_LOCKS: Dict[Tuple[str, str, int], threading.Lock] = {}


def _dir_size(root: str) -> int:
    """Bytes under ``root`` (used to show download progress)."""
    import os
    total = 0
    for dirpath, _, files in os.walk(root):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def _busy_html(msg: str) -> str:
    return f'<div class="busy"><span class="spinner"></span><span>{msg}</span></div>'


def _error_html(msg: str, details: str = "") -> str:
    more = (f'<details><summary>Details</summary><pre>{html.escape(details)}</pre></details>'
            if details else "")
    return f'<div class="busy err"><b>{html.escape(msg)}</b>{more}</div>'


def partition_frame(manager, max_clients: int = 40) -> pd.DataFrame:
    rows = []
    for cid, part in enumerate(manager.partitions[:max_clients]):
        counts = np.bincount(manager.train.labels[part], minlength=manager.num_classes)
        for c, n in enumerate(counts):
            if n:
                rows.append({"client": f"C{cid:02d}", "samples": int(n), "class": f"class {c}"})
    return pd.DataFrame(rows, columns=["client", "samples", "class"]).astype(
        {"client": "str", "samples": "int64", "class": "str"})


#: Class names of the built-in datasets (MedMNIST's own label table, CIFAR-10's order).
CLASS_NAMES: Dict[str, List[str]] = {
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    "organamnist": ["bladder", "femur-left", "femur-right", "heart", "kidney-left", "kidney-right", "liver",
                    "lung-left", "lung-right", "pancreas", "spleen"],
    "pathmnist": ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
                  "normal colon mucosa", "cancer-associated stroma", "colorectal adenocarcinoma epithelium"],
}
#: Class colours of the split figure: muted and distinct; the teal accent is left out.
CLASS_COLORS = ["#3f6f8f", "#b4833c", "#a8574f", "#6f8f5a", "#8a6fa3", "#4d8b9a", "#c29a5b", "#7a5c4f",
                "#5b7fa6", "#9b6b8e", "#8f8a4e", "#b07a5a"]
#: Clients drawn in the split figure.
SPECIMEN_MAX_CLIENTS = 100


def _nice_step(top: float, ticks: int = 4) -> float:
    raw = max(top, 1) / ticks
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)


def partition_specimen(manager, dataset: str = "", alpha: Optional[float] = None) -> str:
    """The split as a specimen plate: one column per client, as tall as its share of the
    data, stacked by class, so the non-IID skew reads at a glance. Hover a band for counts."""
    n_cls = manager.num_classes
    parts = manager.partitions[:SPECIMEN_MAX_CLIENTS]
    counts = np.array([np.bincount(manager.train.labels[p], minlength=n_cls) for p in parts])
    names = CLASS_NAMES.get(dataset, [])
    names = names if len(names) == n_cls else [f"class {c}" for c in range(n_cls)]
    W, H, left, right, top, bottom = 640.0, 300.0, 44.0, 4.0, 8.0, 24.0   # about the panel's size: text stays 1:1
    pw, ph = W - left - right, H - top - bottom
    n = len(parts)
    pitch = pw / max(n, 1)
    bw = max(1.0, pitch * (0.72 if n <= 40 else 0.8))
    vmax = counts.sum(1).max() or 1
    step = _nice_step(vmax)
    ymax = step * math.ceil(vmax / step)
    base = top + ph
    grid = []
    for k in range(0, int(ymax / step) + 1):
        y = base - ph * k * step / ymax
        grid.append(f'<line class="g" x1="{left}" y1="{y:.1f}" x2="{W - right}" y2="{y:.1f}"/>'
                    f'<text class="yl" x="{left - 8}" y="{y + 3:.1f}">{int(k * step):,}</text>')
    cols, every = [], max(1, math.ceil(n / 10))
    for i, row in enumerate(counts):
        x = left + i * pitch + (pitch - bw) / 2
        y = base
        segs = []
        for c in range(n_cls):
            if not row[c]:
                continue
            h = ph * row[c] / ymax
            y -= h
            segs.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" '
                        f'fill="{CLASS_COLORS[c % len(CLASS_COLORS)]}"><title>C{i:02d} · '
                        f'{html.escape(names[c])}: {int(row[c]):,} of {int(row.sum()):,} samples</title></rect>')
        cols.append("".join(segs))
        if i % every == 0:
            cols.append(f'<text class="xl" x="{x + bw / 2:.1f}" y="{H - 10}">C{i:02d}</text>')
    share = counts.sum(0) / max(counts.sum(), 1)
    legend = "".join(f'<span><i style="background:{CLASS_COLORS[c % len(CLASS_COLORS)]}"></i>'
                     f'{html.escape(names[c])}<em>{100 * share[c]:.0f}%</em></span>' for c in range(n_cls))
    total_clients = len(manager.partitions)
    cap = [f"{total_clients} clients" + (f", first {n} drawn" if total_clients > n else "")]
    if alpha is not None:
        cap.insert(0, f"Dirichlet α {alpha:g}")
    return (f'<figure class="specimen"><svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" '
            f'aria-label="Samples per client, stacked by class">{"".join(grid)}{"".join(cols)}'
            f'<line class="base" x1="{left}" y1="{base}" x2="{W - right}" y2="{base}"/></svg>'
            f'<div class="legend">{legend}</div>'
            f'<figcaption><b>Fig. 1</b> Samples per client, stacked by class · {" · ".join(cap)}</figcaption>'
            '</figure>')


def partition_stats(manager) -> str:
    sizes = np.array([len(p) for p in manager.partitions])
    labs = np.array([len(s[0]) for s in manager.splits])
    cls_per_client = np.array([(np.bincount(manager.train.labels[p], minlength=manager.num_classes) > 0).sum()
                               for p in manager.partitions])
    cards = [
        _kpi("Train / test", f"{len(manager.train):,}", f"{len(manager.test):,} test · "
                                                       f"{manager.num_classes} classes", "a0"),
        _kpi("Clients", str(len(sizes)), f"{sizes.min()}–{sizes.max()} samples each", "a2"),
        _kpi("Labeled", f"{100 * labs.sum() / sizes.sum():.1f}<span>%</span>",
             f"{labs.sum():,} labeled samples", "a3"),
        _kpi("Classes / client", f"{cls_per_client.mean():.1f}", f"min {cls_per_client.min()} · "
                                                                 f"max {cls_per_client.max()}", "a4"),
    ]
    return '<div class="kpi-grid four">' + "".join(cards) + "</div>"


# ------------------------------------------------------------------ app
THEME_ARGS = dict(primary_hue="blue", secondary_hue="slate", neutral_hue="slate", radius_size="md")
#: White page, dark ink; each settings panel has its own tint and the run controls sit on a navy bar.
#: Dark mode: slate panels with the same accents.
THEME_SET = dict(body_background_fill="#ffffff", body_background_fill_dark="#0f141c",
                 background_fill_primary="#ffffff", background_fill_primary_dark="#151b25",
                 background_fill_secondary="#f8fafc", background_fill_secondary_dark="#1a2230",
                 block_background_fill="#ffffff", block_background_fill_dark="#151b25",
                 border_color_primary="#e2e8f0", border_color_primary_dark="#2a3444",
                 input_background_fill="#ffffff", input_background_fill_dark="#1d2533",
                 body_text_color="#1a202c", body_text_color_dark="#e8edf4",
                 body_text_color_subdued="#4a5568", body_text_color_subdued_dark="#a3afc0",
                 block_label_text_color="#2d3748", block_label_text_color_dark="#cbd5e1",
                 block_title_text_color="#1a202c", block_title_text_color_dark="#e8edf4",
                 block_label_text_weight="600", block_title_text_weight="600",
                 button_primary_background_fill="#1e3a5f", button_primary_background_fill_hover="#16304f",
                 button_primary_text_color="#ffffff", button_primary_border_color="#1e3a5f",
                 button_primary_background_fill_dark="#3b82f6",
                 button_primary_background_fill_hover_dark="#2f6fd8",
                 button_primary_text_color_dark="#ffffff", button_primary_border_color_dark="#3b82f6",
                 button_secondary_background_fill="#f1f5f9", button_secondary_background_fill_hover="#e2e8f0",
                 button_secondary_text_color="#1a202c", button_secondary_border_color="#e2e8f0",
                 button_cancel_background_fill="#c53030", button_cancel_background_fill_hover="#a82828",
                 button_cancel_text_color="#ffffff", button_cancel_border_color="#c53030",
                 slider_color="#1d5fa8", slider_color_dark="#60a5fa",
                 checkbox_background_color_selected="#6941b8", checkbox_border_color_selected="#6941b8",
                 block_shadow="none", block_shadow_dark="none", shadow_drop="none", shadow_drop_lg="none",
                 checkbox_label_shadow="none", button_large_text_weight="600",
                 button_medium_text_weight="600", button_small_text_weight="600")


def make_theme():
    import gradio as gr
    return gr.themes.Base(**THEME_ARGS,
                          font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
                          font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"]
                          ).set(**THEME_SET)

CSS = r"""
/* SSFL Studio: white page, dark ink, sans throughout. Each settings panel has its own tint
   (scenario blue, algorithms violet, settings amber), the run controls sit on a navy bar and the
   KPI cards carry a colour stripe on the left. Spacing on a 4px grid; radii: controls 8, cards 12. */
:root { --ss-head:var(--font); --ss-a:#1d5fa8; --ss-a-soft:rgba(29,95,168,.08); --ss-ok:#2f855a; --ss-warn:#b26a00;
  --ss-err:#c53030; --ss-line:rgba(15,23,42,.08); --ss-ease:cubic-bezier(.2,0,0,1); --ss-navy:#1e3a5f;
  --ss-card:#ffffff; --ss-kline:#e2e8f0;
  --ss-p1:#eaf2fb; --ss-p1-ink:#123f72; --ss-p1-a:#1d5fa8;
  --ss-p2:#f2edfb; --ss-p2-ink:#43237f; --ss-p2-a:#6941b8;
  --ss-p3:#fbf3e6; --ss-p3-ink:#7a4800; --ss-p3-a:#b26a00;
  --ss-k1:#2f54eb; --ss-k2:#0ea5e9; --ss-k3:#16a34a; --ss-k4:#a855f7; --ss-k5:#f59e0b; --ss-k0:#64748b; }
.dark { --ss-a:#60a5fa; --ss-a-soft:rgba(96,165,250,.12); --ss-ok:#4ade80; --ss-warn:#fbbf24; --ss-err:#f87171;
  --ss-line:rgba(250,250,250,.08); --ss-navy:#1c2f4d; --ss-card:#1d2533; --ss-kline:#2a3444;
  --ss-p1:#14233a; --ss-p1-ink:#93c5fd; --ss-p1-a:#3b82f6;
  --ss-p2:#211a36; --ss-p2-ink:#c4b5fd; --ss-p2-a:#7c5cd6;
  --ss-p3:#2b2113; --ss-p3-ink:#fcd34d; --ss-p3-a:#f59e0b; }
.gradio-container { width: 100% !important; max-width: 1480px !important; margin: 0 auto !important; }
html, body { overflow-x: hidden; }
footer { display:none !important; }
.gradio-container { font-variant-numeric: tabular-nums; }

/* header */
.hero { display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap;
  padding:12px 0 16px; margin-bottom:4px; }
.hero-main { display:flex; align-items:center; gap:16px; min-width:0; }
.hero h1 { margin:0 !important; font-family:var(--ss-head); font-size:30px !important; font-weight:700 !important;
  letter-spacing:-.015em; line-height:1.1 !important; }
.hero p { margin:4px 0 0 !important; font-size:13px; line-height:1.4; max-width:600px;
  color:var(--body-text-color-subdued) !important; }
.logo { width:48px; height:48px; flex:none; padding:8px; border-radius:12px; box-sizing:border-box;
  background:var(--ss-navy); color:#fff; }
.logo circle { fill:#fff !important; } .logo line { stroke:#fff !important; }
.chips { display:flex; gap:8px; flex-wrap:wrap; font-family:var(--font-mono); font-size:12px;
  color:var(--body-text-color); }
.chip { display:inline-flex; align-items:center; gap:8px; white-space:nowrap; padding:4px 10px; border-radius:999px;
  background:var(--background-fill-secondary); border:1px solid var(--border-color-primary); }
@media (max-width: 640px) {
  .hero-main { align-items:flex-start; }
  .chips { gap:8px 16px; }
  .chip { white-space:normal; }
}
.led { width:6px; height:6px; border-radius:50%; background:var(--body-text-color-subdued); display:inline-block; }
.led.on { background:var(--ss-ok); }

/* panels and section titles */
.panel { border-radius:12px !important; border:none !important; padding:4px !important; }
/* a tinted panel: the Group and every block inside share the tint, cards and inputs stay white */
.panel.p1 { --ss-p:var(--ss-p1); --ss-p-ink:var(--ss-p1-ink); --ss-p-a:var(--ss-p1-a); }
.panel.p2 { --ss-p:var(--ss-p2); --ss-p-ink:var(--ss-p2-ink); --ss-p-a:var(--ss-p2-a); }
.panel.p3 { --ss-p:var(--ss-p3); --ss-p-ink:var(--ss-p3-ink); --ss-p-a:var(--ss-p3-a); }
.panel.p1, .panel.p2, .panel.p3 { --block-background-fill:var(--ss-p); --background-fill-primary:var(--ss-p);
  --border-color-primary:transparent; --slider-color:var(--ss-p-a); background:var(--ss-p) !important; }
.panel.p1 > *, .panel.p2 > *, .panel.p3 > * { background:var(--ss-p) !important; }
.panel .cards .wrap label, .panel .algo-card { --border-color-primary:#e2e8f0; }
.dark .panel .cards .wrap label, .dark .panel .algo-card { --border-color-primary:#2a3444; }
.panel input[type=number], .panel textarea, .panel input[type=text] { background:var(--ss-card) !important; }
.sec-title { display:flex; align-items:center; gap:10px; margin:4px 0 6px; }
.sec-title .n { width:24px; height:24px; flex:none; border-radius:7px; display:grid; place-items:center;
  font-size:12px; font-weight:700; color:#fff; background:var(--ss-p-a, var(--ss-a)); }
.sec-title b { font-family:var(--ss-head); font-size:17px; font-weight:700; color:var(--ss-p-ink, var(--body-text-color)); }
.sec-title span.muted { font-size:12px; margin-left:auto; }
.muted { color:var(--body-text-color-subdued); font-weight:400; margin-left:8px; }
.small { font-size:12px; margin-top:8px; }

/* scenario + algorithm cards (radio / checkbox groups) */
.cards .wrap { display:grid !important; grid-template-columns: repeat(auto-fill, minmax(208px, 1fr)); gap:8px; }
.cards .wrap label { margin:0 !important; padding:12px !important; border-radius:8px !important;
  border:1px solid var(--border-color-primary) !important; background:var(--ss-card) !important;
  transition: border-color .15s var(--ss-ease), background-color .15s var(--ss-ease); cursor:pointer;
  min-height:48px; font-weight:400; box-shadow:none !important; }
.cards .wrap label:hover { border-color: color-mix(in srgb, var(--body-text-color) 28%, transparent) !important; }
.cards .wrap label.selected, .cards .wrap label:has(input:checked) { border-color:var(--ss-p-a, var(--ss-a)) !important;
  background: var(--ss-card) !important; color: var(--body-text-color) !important;
  box-shadow: inset 0 0 0 1px var(--ss-p-a, var(--ss-a)) !important; }
.algos .wrap label.selected, .algos .wrap label:has(input:checked) { background:var(--ss-p-a, var(--ss-a)) !important;
  color:#fff !important; }
.algos .wrap label.selected span, .algos .wrap label:has(input:checked) span { color:#fff !important; font-weight:600; }
.cards .wrap label:has(input:focus-visible) { outline:2px solid var(--ss-a); outline-offset:2px; }
.cards:not(.algos) .wrap label.selected span, .cards:not(.algos) .wrap label:has(input:checked) span {
  color: var(--body-text-color) !important; }
.cards .wrap label span { line-height:1.4; }
.algos .wrap { grid-template-columns: repeat(auto-fill, minmax(128px, 1fr)); }

/* algorithm info */
.algo-info { display:grid; grid-template-columns: repeat(auto-fill, minmax(240px,1fr)); gap:8px; }
.algo-info.empty { display:block; color:var(--body-text-color-subdued); font-size:13px; padding:4px 0; }
.clear-note { font-size:13px; padding:4px 0; line-height:1.5; }
.clear-note ul { margin:8px 0 0 20px; }
.algo-card { border-radius:12px; padding:12px 16px; border:1px solid var(--border-color-primary);
  background:var(--ss-card); }
.algo-card.k-featured { border-color: color-mix(in srgb, var(--ss-a) 40%, transparent); }
.algo-top { display:flex; justify-content:space-between; align-items:baseline; gap:8px; margin-bottom:4px; }
.algo-top b { font-family:var(--ss-head); font-size:16px; font-weight:700; }
.algo-desc { font-size:13px; line-height:1.5; color:var(--body-text-color-subdued); }
.algo-card code { display:inline-block; margin-top:8px; font-size:12px; }
.algo-note { grid-column:1/-1; font-size:12px; color:var(--body-text-color-subdued); }
.tag { font-family:var(--font-mono); font-size:11px; white-space:nowrap; color:var(--body-text-color-subdued); }
.t-featured { color:var(--ss-a); }
.t-custom { color:var(--ss-warn); }

/* run bar: navy strip; Launch white, Stop red, the rest translucent; gaps split start / control / tools */
.runbar { background:var(--ss-navy) !important; border-radius:12px; padding:10px 12px !important; gap:8px !important;
  display:grid !important; grid-template-columns: 1.4fr 1.5fr 1fr 1fr 1fr; align-items:stretch; }
.runbar button { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.runbar > * { min-width:0 !important; }
@media (max-width: 900px) { .runbar { grid-template-columns: repeat(2, minmax(0,1fr)); } }
.runbar button { background:rgba(255,255,255,.12) !important; color:#fff !important;
  border:1px solid rgba(255,255,255,.18) !important; min-height:40px; }
.runbar button:hover { background:rgba(255,255,255,.2) !important; }
.runbar button.launch { background:#fff !important; color:var(--ss-navy) !important; border-color:#fff !important; }
.runbar button.launch:hover { background:#e8eef7 !important; }
.runbar button.stop { background:#c53030 !important; border-color:#c53030 !important; }
.runbar button.stop:hover { background:#a82828 !important; }
.runbar .gap-l { margin-left:10px !important; }
.runbar .tool { grid-row:2; min-height:36px; font-size:13px !important; }
.runbar .tool.t1 { grid-column:1; } .runbar .tool.t2 { grid-column:2; } .runbar .tool.t3 { grid-column:3; }
/* buttons: colours come from the theme */
.launch button, button.launch { font-size:15px !important; font-weight:700 !important; min-height:44px;
  box-shadow:none !important; }
button { transition: background-color .15s var(--ss-ease), border-color .15s var(--ss-ease), color .15s var(--ss-ease); }
button:active { transform: scale(.98); }

/* status banner */
.status { border-radius:12px; padding:16px 20px; border:1px solid var(--border-color-primary);
  background: var(--block-background-fill); }
.status-head { display:flex; align-items:center; gap:4px; font-size:14px; flex-wrap:wrap; }
.status-head b { font-weight:700; }
.status-running, .status-done { background:color-mix(in srgb, var(--ss-ok) 10%, var(--block-background-fill)) !important;
  border-color:color-mix(in srgb, var(--ss-ok) 35%, transparent) !important; }
.status-error { border-color:var(--ss-err) !important; }
.status-paused, .status-stopped, .status-pausing, .status-stopping {
  background:color-mix(in srgb, var(--ss-warn) 8%, var(--block-background-fill)) !important; }
.status .dot { width:8px; height:8px; border-radius:50%; background:var(--body-text-color-subdued);
  margin-right:8px; flex:none; }
/* the one moving thing: a job is training right now */
.status-running .dot { background:var(--ss-ok); animation: live 2s ease-in-out infinite; }
.status-stopping .dot, .status-pausing .dot, .status-stopped .dot, .status-paused .dot { background:var(--ss-warn); }
.status-done .dot { background:var(--ss-ok); }
.status-error .dot { background:var(--ss-err); }
@keyframes live { 50% { opacity:.35; } }
@media (prefers-reduced-motion: reduce) { .status-running .dot { animation:none; } }
.status.has-ring { display:grid; grid-template-columns:184px minmax(0,1fr); gap:24px; align-items:center; }
.status-body { min-width:0; }
.fedring { width:184px; height:184px; display:block; overflow:visible; }
.fedring .orbit { fill:none; stroke:var(--border-color-primary); stroke-width:1; stroke-dasharray:2 4; }
.fedring .spokes line { stroke:var(--ss-a); stroke-width:1; opacity:.4; }
.fedring .nodes circle { fill:var(--body-text-color); }
.fedring .nodes circle.on { fill:var(--ss-a); fill-opacity:1; stroke:var(--block-background-fill); stroke-width:1.5; }
.fedring .hub { fill:var(--block-background-fill); stroke:var(--border-color-primary); }
.status-running .fedring .hub { stroke:var(--ss-a); }
.fedring .hub-r { font-family:var(--ss-head); font-size:24px; text-anchor:middle; fill:var(--body-text-color);
  font-variant-numeric: lining-nums tabular-nums; }
.fedring .hub-of { font-family:var(--font-mono); font-size:10px; text-anchor:middle; fill:var(--body-text-color-subdued); }
@media (max-width: 640px) { .status.has-ring { grid-template-columns:1fr; justify-items:center; }
  .status-body { width:100%; } }
.rd { margin-left:auto; font-family:var(--font-mono); font-size:12px; color:var(--body-text-color-subdued);
  white-space:nowrap; }
.rd b { color:var(--body-text-color); font-weight:500; }
.bar { height:4px; border-radius:2px; background:var(--ss-line); margin:12px 0 8px; overflow:hidden; }
.bar > div { height:100%; border-radius:2px; background:var(--ss-a); transition: width .6s var(--ss-ease); }
.status-done .bar > div { background:var(--ss-ok); }
.status-paused .bar > div, .status-stopped .bar > div { background:var(--ss-warn); }
.status-foot { font-size:12px; color:var(--body-text-color-subdued); }
.queue { display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }
.qchip { font-size:12px; font-weight:500; padding:4px 8px; border-radius:6px;
  border:1px solid var(--border-color-primary); position:relative; cursor:default; }
.qchip:focus-visible { outline:2px solid var(--ss-a); outline-offset:2px; }
.qchip .rd { margin-left:4px; font-weight:400; }
/* run details when the pointer is on a chip (or it has keyboard focus) */
.qcard { display:none; position:absolute; top:calc(100% + 8px); left:0; z-index:50; min-width:340px;
  max-width:460px; padding:12px; border-radius:8px; border:1px solid var(--border-color-primary);
  background:var(--background-fill-primary); color:var(--body-text-color); font-weight:400;
  font-size:12px; line-height:1.5; box-shadow:0 8px 24px rgba(0,0,0,.12); white-space:normal; }
.qcard > span { display:grid; grid-template-columns:96px 1fr; gap:8px; }
.qcard b { color:var(--body-text-color-subdued); font-weight:500; }
.qchip:hover .qcard, .qchip:focus .qcard { display:block; }
.q-running { border-color:var(--ss-a); color:var(--ss-a); background:var(--ss-a-soft); }
.q-done { color:var(--ss-ok); }
.q-error { border-color:var(--ss-err); color:var(--ss-err); }
.q-stopped, .q-cancelled { color:var(--body-text-color-subdued); }
.q-paused, .q-waiting { color:var(--ss-warn); }

/* download links (data: URLs, see download_link) styled as buttons */
.dl-cell { min-width:0 !important; }
.dl-btn { display:flex; align-items:center; justify-content:center; width:100%; min-height:40px;
  padding:8px 16px; border-radius:8px; font-weight:500; font-size:14px;
  border:1px solid var(--border-color-primary); background:var(--button-secondary-background-fill);
  color:var(--button-secondary-text-color) !important; text-decoration:none !important; box-sizing:border-box;
  transition: background-color .15s var(--ss-ease); }
.dl-btn:hover { background:var(--button-secondary-background-fill-hover); }
.dl-btn.disabled { opacity:.45; cursor:not-allowed; }

/* axis Reset buttons: as tall as the number fields next to them */
.axes-reset { align-self:stretch; min-height:60px; }

/* cards outside the tinted panels: soft shadow so they lift off the white page */
.gradio-container { --block-shadow: 0 1px 3px rgba(16,24,40,.08); }
.dark .gradio-container { --block-shadow: 0 1px 3px rgba(0,0,0,.4); }
.panel, .panel .block { box-shadow:none !important; }
/* collapsible sections: navy stripe on the left, bold title */
.fold { border-left:4px solid var(--ss-navy) !important; background:var(--background-fill-secondary) !important; }
.dark .fold { border-left-color:#3b82f6 !important; }
.fold > .label-wrap span { font-weight:600; color:var(--ss-navy); }
.dark .fold > .label-wrap span { color:#bfdbfe; }
/* charts: same look as the collapsible sections (navy stripe on the left, light tint) */
.chart { border-style:solid !important; border-width:1px 1px 1px 4px !important; border-radius:10px !important;
  border-color:var(--ss-kline) var(--ss-kline) var(--ss-kline) var(--ss-navy) !important;
  background:var(--background-fill-secondary) !important; }
.dark .chart { border-left-color:#3b82f6 !important; }

/* KPI cards: label, figure, what it compares to */
.kpi-grid { display:grid; grid-template-columns: repeat(5, minmax(0,1fr)); gap:8px; }
.kpi-run { display:flex; align-items:center; gap:8px; font-size:13px; margin:12px 0 8px; }
.kpi-run:first-child { margin-top:0; }
.kpi-run b { font-weight:500; }
.kpi-run .muted { font-size:12px; font-family:var(--font-mono); }
.kpi-run-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.kpi-grid.four { grid-template-columns: repeat(4, minmax(0,1fr)); }
@media (max-width: 900px) { .kpi-grid, .kpi-grid.four { grid-template-columns: repeat(2, minmax(0,1fr)); } }
.kpi { border-radius:10px; padding:12px 16px; border-style:solid !important; border-width:1px 1px 1px 4px !important;
  border-color:var(--ss-kline) var(--ss-kline) var(--ss-kline) var(--ss-k, var(--ss-k0)) !important;
  background: var(--block-background-fill); }
.kpi.a0 { --ss-k:var(--ss-k0); } .kpi.a1 { --ss-k:var(--ss-k1); } .kpi.a2 { --ss-k:var(--ss-k2); }
.kpi.a3 { --ss-k:var(--ss-k3); } .kpi.a4 { --ss-k:var(--ss-k4); } .kpi.a5 { --ss-k:var(--ss-k5); }
.kpi-label { font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.04em;
  color:var(--body-text-color-subdued); }
.kpi-value { font-family:var(--font-mono); font-size:26px; font-weight:700; line-height:1.15; margin-top:6px;
  letter-spacing:-.01em; font-variant-numeric: lining-nums tabular-nums; }
.kpi-value span { font-size:14px; margin-left:2px; color:var(--body-text-color-subdued); }
.kpi-sub { font-size:12px; color:var(--body-text-color-subdued); min-height:16px; margin-top:4px; }

/* figures: the split specimen and the guide timeline */
figure.specimen, figure.timeline { margin:12px 0 0; }
.specimen svg, .timeline svg { width:100%; height:auto; display:block; overflow:visible; }
.specimen .g { stroke:var(--border-color-primary); stroke-width:1; }
.specimen .base { stroke:var(--body-text-color); stroke-width:1; opacity:.5; }
.specimen rect { stroke:var(--block-background-fill); stroke-width:.75; transition: opacity .15s var(--ss-ease); }
.specimen svg:hover rect { opacity:.55; }
.specimen svg rect:hover { opacity:1; }
.specimen .yl { font-family:var(--font-mono); font-size:11px; text-anchor:end; fill:var(--body-text-color-subdued); }
.specimen .xl { font-family:var(--font-mono); font-size:11px; text-anchor:middle; fill:var(--body-text-color-subdued); }
.specimen .legend { display:flex; flex-wrap:wrap; gap:4px 16px; margin-top:12px; font-size:12px; }
.specimen .legend span { display:inline-flex; align-items:center; gap:8px; }
.specimen .legend i { width:10px; height:10px; border-radius:2px; display:inline-block; }
.specimen .legend em { font-style:normal; font-family:var(--font-mono); color:var(--body-text-color-subdued); }
figure figcaption { margin-top:12px; font-size:13px; color:var(--body-text-color-subdued); }
figure figcaption b { font-family:var(--ss-head); font-weight:700; color:var(--body-text-color); margin-right:4px; }
.timeline { padding:16px 20px; border:1px solid var(--border-color-primary); border-radius:12px;
  background:var(--block-background-fill); margin-bottom:12px !important; }
.timeline .axis { stroke:var(--body-text-color); opacity:.35; }
.timeline .tick { stroke:var(--body-text-color); opacity:.35; }
.timeline .yr { font-family:var(--font-mono); font-size:10px; text-anchor:middle; dominant-baseline:hanging;
  fill:var(--body-text-color-subdued); transform: translateY(4px); }
.timeline .lane { font-family:var(--font-mono); font-size:11px; fill:var(--body-text-color-subdued); }
.timeline .lane-l { stroke:var(--border-color-primary); stroke-width:2; }
.timeline .lead { stroke:var(--border-color-primary); }
.timeline .pt { fill:var(--body-text-color); }
.timeline .pt.feat { fill:var(--ss-a); stroke:var(--block-background-fill); stroke-width:2; }
.timeline .nm { font-family:var(--ss-head); font-size:17px; fill:var(--body-text-color); }
.timeline .nm.feat { fill:var(--ss-a); }
.timeline .vn { font-family:var(--font-mono); font-size:10px; fill:var(--body-text-color-subdued); }

/* guide */
.guide h2 { font-family:var(--ss-head); font-size:22px !important; font-weight:700 !important;
  margin:28px 0 12px !important; }
.steps { display:grid; grid-template-columns: repeat(auto-fill, minmax(260px,1fr)); gap:8px; }
.step { display:flex; gap:12px; border-radius:12px; padding:12px 16px; border:1px solid var(--border-color-primary);
  background:var(--block-background-fill); }
.step b { font-weight:500; }
.step-n { width:24px; height:24px; flex:none; border-radius:6px; display:grid; place-items:center;
  font-family:var(--font-mono); font-size:12px; color:var(--body-text-color-subdued);
  border:1px solid var(--border-color-primary); }
.step p { margin:4px 0 0 !important; font-size:13px; color:var(--body-text-color-subdued); }
.algo-grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(280px,1fr)); gap:8px; }
.tips li { margin:4px 0; font-size:14px; }
.param-group { border-radius:12px !important; }
/* run details */
.details .dhead { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin:4px 0 12px; }
.details h3 { margin:0 !important; font-family:var(--ss-head); font-size:19px !important; font-weight:700 !important;
  word-break:break-all; }
.badge { font-size:12px; font-weight:500; padding:2px 8px; border-radius:6px; white-space:nowrap;
  border:1px solid var(--border-color-primary); }
.b-finished { color:var(--ss-ok); }
.b-running { color:var(--ss-a); border-color:var(--ss-a); }
.b-stopped, .b-interrupted, .b-partial { color:var(--ss-warn); }
.b-error { color:var(--ss-err); border-color:var(--ss-err); }
.dgrid { display:grid; grid-template-columns: repeat(auto-fill, minmax(300px,1fr)); gap:8px; margin-top:12px; }
.dcard { border-radius:12px; padding:12px 16px; border:1px solid var(--border-color-primary);
  background:var(--block-background-fill); }
.dtitle { font-weight:500; margin-bottom:8px; }
.dcard table { width:100%; border-collapse:collapse; font-size:13px; }
.dcard td { padding:4px; border-top:1px solid var(--border-color-primary); vertical-align:top; }
.dcard td:first-child { color:var(--body-text-color-subdued); width:46%; }
.dcard td:last-child { font-family: var(--font-mono); word-break:break-all; }
.dcard tr.chg td:last-child { color:var(--ss-a); font-weight:500; }
.dflt { display:block; font-weight:400; color:var(--body-text-color-subdued); font-size:11px; }
.busy { display:flex; align-items:center; gap:12px; flex-wrap:wrap; border-radius:12px; padding:12px 16px;
  border:1px solid var(--border-color-primary); background:var(--block-background-fill); font-size:14px; }
.busy.err { border-color:var(--ss-err); display:block; }
.busy.err b { font-weight:500; color:var(--ss-err); }
.busy pre { white-space:pre-wrap; font-size:12px; max-height:220px; overflow:auto; }
.spinner { width:16px; height:16px; border-radius:50%; flex:none; border:2px solid var(--ss-line);
  border-top-color:var(--ss-a); animation: spin .8s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
"""


FAST_MODE = {"data.augment_device": "gpu", "strategy.precision": "bf16", "strategy.cudnn_benchmark": True}


def _is_fast(values: Dict[str, Any]) -> bool:
    return all(values.get(k) == val for k, val in FAST_MODE.items())


def gpu_usage() -> str:
    """"GPU 63% · 5.1/96 GB" for the status bar (utilisation needs nvidia-ml-py; omitted without it)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return ""
        free, total = torch.cuda.mem_get_info()
        text = f"{(total - free) / 2**30:.1f}/{total / 2**30:.0f} GB"
        try:
            text = f"{torch.cuda.utilization()}% · " + text
        except Exception:  # noqa: BLE001 - pynvml missing
            pass
        return "GPU " + text
    except Exception:  # noqa: BLE001
        return ""


def _section(n: str, title: str, hint: str = "") -> str:
    return (f'<div class="sec-title"><div class="n">{n}</div><b>{title}</b>'
            + (f'<span class="muted">{hint}</span>' if hint else "") + "</div>")


def build_app():
    import gradio as gr

    ctrl = RunController()
    speed = SpeedCheck()
    presets = list_presets()
    start_preset = "organamnist_fedlabel.yaml" if "organamnist_fedlabel.yaml" in presets else (
        presets[0] if presets else None)
    start_cfg = apply_env(load_preset(start_preset))
    v = dict(zip(FIELDS, cfg_to_values(start_cfg)))
    v["name"] = ""
    start_algos = [start_cfg.strategy.name]
    start_params = {start_cfg.strategy.name: dict(start_cfg.strategy.params)}

    with gr.Blocks(title="SSFL Studio") as app:
        gr.HTML(render_hero())
        params_state = gr.State(start_params)

        with gr.Tabs() as main_tabs:
            # ======================================================== EXPERIMENT
            with gr.Tab("Experiment", id="experiment"):
                with gr.Row(equal_height=False):
                    # ---------------------------------------- left: configuration
                    with gr.Column(scale=5, min_width=380):
                        with gr.Group(elem_classes=["panel", "p1"]):
                            gr.HTML(_section("1", "Scenario", "loads the thesis settings"))
                            preset = gr.Radio(preset_choices(presets), value=start_preset, show_label=False,
                                              elem_classes="cards", container=False)
                        with gr.Group(elem_classes=["panel", "p2"]):
                            gr.HTML(_section("2", "Algorithms", "tick several to compare them"))
                            algos = gr.CheckboxGroup(algo_choices(), value=start_algos, show_label=False,
                                                     elem_classes=["cards", "algos"], container=False)
                            algo_info = gr.HTML(render_algo_cards(start_algos))
                        with gr.Group(elem_classes=["panel", "p3"]):
                            gr.HTML(_section("3", "Key settings"))
                            labeled_ratio = gr.Slider(0.01, 1.0, value=v["data.labeled_ratio"], step=0.01,
                                                      label="Labeled data per client",
                                                      info="Thesis: 20% / 50% (CIFAR-10), 5% / 20% (MedMNIST)")
                            rounds = gr.Slider(1, 2000, value=v["server.rounds"], step=1,   # presets: 1,000 (ADD)
                                               label="Communication rounds")
                            alpha = gr.Slider(0.01, 10, value=v["data.alpha"], step=0.01,
                                              label="Non-IID level — Dirichlet α",
                                              info="Smaller α = more skewed class mix per client")
                            with gr.Row():
                                num_clients = gr.Number(v["server.num_clients"], label="Clients N", precision=0,
                                                        minimum=1)
                                client_fraction = gr.Slider(0.01, 1.0, value=v["server.client_fraction"],
                                                            step=0.01, label="Clients per round C")
                            fast = gr.Checkbox(
                                _is_fast(v), label="Fast GPU mode",
                                info="Augmentation on the GPU + bf16 precision + cuDNN benchmark, for large GPUs (A100 / H100 / "
                                     "RTX PRO class), where CPU augmentation is the bottleneck. On small GPUs "
                                     "(T4, laptops) it gains little. Same augmentations, but not bit-identical "
                                     "to the CPU pipeline: keep it off to reproduce earlier runs.")
                        with gr.Accordion("Algorithm parameters", open=False, elem_classes="fold"):
                            gr.Markdown("Defaults come from the papers. Each run's `config.yaml` records "
                                        "every value it used, defaults included.", elem_classes="muted")

                            # One static form per registered algorithm, shown only when the algorithm
                            # is ticked. (Static components are robust behind proxies such as Colab /
                            # gradio.live; dynamically rendered forms lost edits there.)
                            param_groups: Dict[str, Any] = {}
                            param_fields: List[Tuple[str, str, type, Any]] = []
                            for _, algo in algo_choices():
                                defaults = default_params(STRATEGIES.get(algo))
                                current = {**defaults, **start_params.get(algo, {})}
                                with gr.Group(visible=algo in start_algos, elem_classes="param-group") as grp:
                                    gr.HTML(f'<div class="sec-title"><b>{html.escape(algo_label(algo))}</b>'
                                            f'<span class="muted">{len(defaults)} parameters</span></div>')
                                    if not defaults:
                                        gr.Markdown("*No parameters.*")
                                    with gr.Row(equal_height=True):
                                        for key, default in defaults.items():
                                            comp, kind = _param_field(gr, key, current.get(key), default)
                                            param_fields.append((algo, key, kind, comp))
                                param_groups[algo] = grp

                        with gr.Accordion("Data & augmentation", open=False, elem_classes="fold"):
                            with gr.Row():
                                dataset = gr.Dropdown(DATASETS.names(), value=v["data.dataset"], label="Dataset")
                                partitioner = gr.Dropdown(PARTITIONERS.names(), value=v["data.partitioner"],
                                                          label="Partitioner")
                                image_size = gr.Dropdown([28, 64, 128, 224], value=v["data.image_size"],
                                                         label="Image size (MedMNIST)")
                            with gr.Row():
                                batch_size = gr.Number(v["data.batch_size"], label="Labeled batch", precision=0)
                                unl_ratio = gr.Number(v["data.unlabeled_batch_ratio"], precision=0,
                                                      label="Unlabeled batch ratio μ")
                                num_workers = gr.Number(v["data.num_workers"], precision=0,
                                                        label="DataLoader workers", minimum=-1,
                                                        info="-1 = auto: 0 on Windows or for small rounds "
                                                             "(quick demo), up to 4 on Colab / Linux")
                            with gr.Row():
                                strong_aug = gr.Dropdown(["randaugment", "none"], value=v["data.strong_aug"],
                                                         label="Strong augmentation")
                                augment_device = gr.Dropdown(["cpu", "gpu"], value=v["data.augment_device"],
                                                             label="Augmentation on",
                                                             info="gpu: dataset kept on the GPU, batched")
                                root = gr.Textbox(v["data.root"], label="Download folder")
                            with gr.Row():
                                ra_n = gr.Number(v["data.randaugment_n"], precision=0, label="RandAugment N",
                                                 info="ops per image (ADD: 1)")
                                ra_m = gr.Number(v["data.randaugment_m"], precision=0, label="RandAugment M",
                                                 info="magnitude (ADD: 10)")
                                cutout = gr.Checkbox(v["data.cutout"], label="Cutout",
                                                     info="extra erasing on the strong view (not in the ADD)")
                                strong_bank = gr.Number(v["data.strong_bank"], precision=0, minimum=0,
                                                        label="Precomputed strong views",
                                                        info="gpu only: K RandAugment copies per image made "
                                                             "once before training (faster); 0 = new every step")
                                freeze_aug = gr.Checkbox(v["data.freeze_aug"], label="Reuse augmented views",
                                                         info="one fixed weak and strong view per image in "
                                                              "every round (FLUTE); off = new every step")
                                split = gr.Dropdown(["random", "stratified"], value=v["data.split"],
                                                    label="Labeled split", info="random = ADD")
                                hflip = gr.Dropdown(["auto", "on", "off"], value=v["data.hflip"],
                                                    label="Horizontal flip",
                                                    info="auto = off for OrganAMNIST (left/right organ classes)")
                                aug_policy = gr.Dropdown(["standard", "pathology", "randaugment_only"], value=v["data.aug_policy"],
                                                         label="Augmentation policy",
                                                         info="pathology = H&E tissue (PathMNIST): 90° rotations, "
                                                              "stain jitter, no Solarize / Posterize / Equalize; "
                                                              "randaugment_only = no flip / crop, RandAugment on "
                                                              "the strong view only (FedLabel paper)")
                            with gr.Row():
                                holdout = gr.Dropdown(["official", "resplit"], value=v["data.holdout"],
                                                      label="Test set",
                                                      info="resplit (default) = pool all and re-divide "
                                                           "(paper 80/5/15) · official = dataset's test split (ADD)")
                                val_ratio = gr.Number(v["data.val_ratio"], label="Validation share",
                                                      info="0 = none · paper 0.05 · official: share of train")
                                test_ratio = gr.Number(v["data.test_ratio"], label="Test share (resplit)",
                                                       info="paper 0.15")
                        with gr.Accordion("Model & local training", open=False, elem_classes="fold"):
                            with gr.Row():
                                model_name = gr.Dropdown(MODELS.names(), value=v["model.name"], label="Model")
                                norm = gr.Dropdown(["gn", "bn", "none"], value=v["model.norm"],
                                                   label="Normalisation", info="GroupNorm is robust to non-IID")
                                optimizer = gr.Dropdown(["sgd", "adam"], value=v["strategy.optimizer"],
                                                        label="Optimizer")
                            with gr.Row():
                                lr = gr.Number(v["strategy.lr"], label="Learning rate")
                                momentum = gr.Number(v["strategy.momentum"], label="Momentum")
                                weight_decay = gr.Number(v["strategy.weight_decay"], label="Weight decay")
                            with gr.Row():
                                local_epochs = gr.Number(v["strategy.local_epochs"], label="Local epochs",
                                                         precision=0)
                                local_steps = gr.Number(v["strategy.local_steps"], precision=0,
                                                        label="Local steps", info="0 = use epochs")
                                grad_clip = gr.Number(v["strategy.grad_clip"], label="Grad clip",
                                                      info="0 = off")
                            with gr.Row():
                                prox_mu = gr.Number(v["strategy.prox_mu"], label="Extra FedProx μ",
                                                    info="adds a proximal term to any algorithm")
                            with gr.Row():
                                precision = gr.Dropdown(["fp32", "bf16", "fp16"], value=v["strategy.precision"],
                                                        label="Precision",
                                                        info="bf16: faster on modern GPUs, no loss scaling")
                                channels_last = gr.Checkbox(v["strategy.channels_last"], label="channels_last",
                                                            info="NHWC memory layout for convolutions")
                                cudnn_benchmark = gr.Checkbox(v["strategy.cudnn_benchmark"], label="cuDNN benchmark",
                                                              info="fastest conv kernels per input shape")
                                compile_ = gr.Dropdown(["none", *COMPILE_MODES], value=v["strategy.compile"],
                                                       label="torch.compile",
                                                       info="fewer GPU kernel launches; needs Triton (Colab / "
                                                            "Linux). Check with --bench first")
                            model_params = gr.Code(v["model.params"], language="json",
                                                   label="Model parameters (JSON)", lines=2)
                        with gr.Accordion("Server & run", open=False, elem_classes="fold"):
                            with gr.Row():
                                aggregator = gr.Dropdown(AGGREGATORS.names(), value=v["server.aggregator"],
                                                         label="Aggregator")
                                eval_every = gr.Number(v["server.eval_every"], precision=0,
                                                       label="Evaluate every k rounds")
                                checkpoint_every = gr.Number(
                                    v["server.checkpoint_every"], precision=0,
                                    label="Checkpoint every k rounds",
                                    info="lets Resume continue after a crash / disconnect; 0 = only on Pause")
                            parallel_n = gr.Number(1, precision=0, minimum=1, maximum=16, label="Parallel runs",
                                                   info="ticked algorithms (and Resume) runs at the same time, each in its own process; 2-4 on an A100 / H100 (the GPU waits on Python with small batches), 1 on small GPUs")
                            server_params = gr.Code(v["server.params"], language="json",
                                                    label="Aggregator parameters (JSON)", lines=2)
                            with gr.Row():
                                name = gr.Textbox(v["name"], label="Run name",
                                                  placeholder="auto: dataset_algorithm_labels")
                                seed = gr.Number(v["seed"], label="Seed", precision=0)
                                device = gr.Dropdown(["auto", "cuda", "cpu"], value=v["device"], label="Device",
                                                     allow_custom_value=True)
                            output_dir = gr.Textbox(v["output_dir"], label="Output folder")

                    # ---------------------------------------- right: dashboard
                    with gr.Column(scale=7, min_width=480):
                        with gr.Row(elem_classes="runbar"):
                            run_btn = gr.Button("▶  Launch", variant="primary", elem_classes="launch", scale=3)
                            queue_btn = gr.Button("+ Add to queue", scale=1)
                            pause_btn = gr.Button("Pause", scale=1, elem_classes="gap-l")
                            resume_btn = gr.Button("Resume", scale=1)
                            stop_btn = gr.Button("■  Stop", variant="stop", elem_classes="stop", scale=1)
                            preview_btn = gr.Button("Preview split", scale=1, elem_classes=["tool", "t1"])
                            speed_btn = gr.Button("Speed check", scale=1, elem_classes=["tool", "t2"])
                            save_btn = gr.Button("Save preset", scale=1, elem_classes=["tool", "t3"])
                        with gr.Group(visible=False) as resume_box:
                            gr.Markdown("**Resume** — paused runs continue after their last saved round "
                                        "(checkpoint); queued runs that never started begin at round 1. "
                                        "Stopped or interrupted runs with a checkpoint can be picked too "
                                        "(rounds after their last checkpoint are trained again).",
                                        elem_classes="clear-note")
                            resume_pick = gr.Dropdown([], value=[], multiselect=True,
                                                      label="Runs to continue (in this order: oldest first)")
                            with gr.Row():
                                resume_go = gr.Button("Resume selected", variant="primary", scale=2)
                                resume_cancel = gr.Button("Cancel", scale=1)
                        notice = gr.Markdown("", visible=False)
                        status = gr.HTML(render_status(ctrl.snapshot()))
                        live_runs = gr.CheckboxGroup(**live_run_choices(ctrl.snapshot()), label="Runs shown",
                                                     info="cards and live charts show the ticked runs",
                                                     visible=len(ctrl.snapshot()["plan"]) > 1)
                        kpis = gr.HTML(render_kpis(ctrl.snapshot()))
                        with gr.Tabs() as dash_tabs:
                            with gr.Tab("Live charts", id="charts"):
                                with gr.Row():
                                    live_smooth = gr.Dropdown(SMOOTH_CHOICES, value=LIVE_VIEW["smooth"],
                                                              label="Moving average of the test accuracy",
                                                              info="mean of the last N rounds, drawn over the "
                                                                   "pale per-round values (as in paper figures)",
                                                              scale=2)
                                    live_only = gr.Checkbox(LIVE_VIEW["only"], label="Average only", scale=1)
                                with gr.Row(equal_height=True):
                                    x_from = gr.Number(LIVE_VIEW["x"][0] or 0, label="Round from", minimum=0,
                                                       precision=0, info="0 = start", scale=1, min_width=90)
                                    x_to = gr.Number(LIVE_VIEW["x"][1] or 0, label="Round to", minimum=0,
                                                     precision=0, info="0 = last", scale=1, min_width=90)
                                    y_from = gr.Number(LIVE_VIEW["y"][0], label="Accuracy from", step=0.05,
                                                       info="0 – 1", scale=1, min_width=90)
                                    y_to = gr.Number(LIVE_VIEW["y"][1], label="Accuracy to", step=0.05,
                                                     info="0 – 1", scale=1, min_width=90)
                                    axes_reset = gr.Button("↺  Reset", scale=1, min_width=90, elem_classes="axes-reset")
                                acc_plot = gr.LinePlot(_live_acc(ctrl.snapshot()), x="round",
                                                       y="value", color="run", title="Test accuracy",
                                                       y_title="accuracy", y_lim=[0, 1], height=300,
                                                       color_title="algorithm", elem_classes="chart")
                                with gr.Row():
                                    loss_plot = gr.LinePlot(_long_frame(ctrl.snapshot(), "train_loss"),
                                                            x="round", y="value", color="run",
                                                            title="Train loss", y_title="loss", height=250,
                                                            color_title="algorithm", elem_classes="chart")
                                    pl_plot = gr.LinePlot(_pl_frame(ctrl.snapshot()), x="round", y="value",
                                                          color="series", title="Pseudo-label quality",
                                                          y_title="rate", y_lim=[0, 1], height=250,
                                                          color_title=" ", elem_classes="chart")
                            # render_children: mount the chart at page load. A chart first mounted
                            # while data is arriving drew its bars without colours.
                            with gr.Tab("Data split", id="partition", render_children=True):
                                part_stats = gr.HTML('<div class="algo-info empty">Press <b>Preview split</b> '
                                                     'to see how the data is divided between clients.</div>')
                                part_plot = gr.HTML("")
                            with gr.Tab("Speed check", id="speed"):
                                speed_info = gr.HTML(
                                    '<div class="algo-info empty">Press <b>Speed check</b> to time a few rounds of '
                                    'the current settings with each speed option (baseline, cuDNN benchmark, '
                                    'channels_last, torch.compile, torch.compile + CUDA graphs). Results are '
                                    'not saved. With several algorithms selected, FedLabel (or the first one) '
                                    'is timed.</div>')
                                speed_table = gr.Dataframe(pd.DataFrame(), label="Speed per setting",
                                                           wrap=True, interactive=False)
                            with gr.Tab("Log", id="log"):
                                log = gr.Code("", language=None, label="Log", lines=22, max_lines=22)
                            with gr.Tab("Metrics", id="metrics"):
                                metrics = gr.Dataframe(pd.DataFrame(), label="Per-round metrics (newest first)",
                                                       wrap=True, max_height=480)
                            with gr.Tab("Config", id="config"):
                                yaml_view = gr.Code(language="yaml", label="Generated YAML (one document per run)",
                                                    lines=24)

            # ======================================================== GRID
            with gr.Tab("Thesis grid", id="grid"):
                gr.HTML('<div class="algo-info empty">Run every dataset × label ratio × algorithm from a grid '
                        'file. Finished runs are skipped, so a stopped grid continues where it ended.</div>')
                with gr.Row():
                    grids = list_grids()
                    grid_file = gr.Dropdown(grids, value=grids[0] if grids else None, label="Grid file", scale=2)
                    grid_only = gr.Textbox("", label="Only runs containing",
                                           placeholder="e.g. organamnist fedmatch", scale=2)
                    env_extra = " ".join(
                        f"{k}={ENV_DEFAULTS[e]}" for e, k in (("data_dir", "data.root"), ("runs_dir", "output_dir"),
                                                             ("num_workers", "data.num_workers"))
                        if ENV_DEFAULTS.get(e) not in (None, ""))
                    grid_extra = gr.Textbox(env_extra, label="Extra overrides", scale=3,
                                            placeholder="e.g. server.rounds=50 output_dir=/content/drive/MyDrive/ssfl/runs")
                    grid_skip = gr.Checkbox(True, label="Skip finished", scale=1)
                    grid_parallel = gr.Number(1, precision=0, minimum=1, maximum=16, label="Parallel runs",
                                              info="runs at the same time, each in its own process; 2-4 on an A100 / H100 (the GPU waits on Python with small batches), 1 on small GPUs", scale=1)
                with gr.Row():
                    grid_preview_btn = gr.Button("Preview runs", scale=1)
                    grid_run_btn = gr.Button("Run grid", variant="primary", elem_classes="launch", scale=2)
                    grid_pause_btn = gr.Button("Pause", scale=1)
                    grid_stop_btn = gr.Button("Stop", variant="stop", scale=1)
                grid_status = gr.HTML(render_status(ctrl.snapshot()))
                grid_table = gr.Dataframe(pd.DataFrame(), label="Runs", wrap=True, max_height=420)
                grid_plot = gr.LinePlot(_typed([]), x="round", y="value",
                                        color="run", title="Test accuracy of the grid runs", y_lim=[0, 1],
                                        y_title="accuracy",
                                        height=320, elem_classes="chart")
                with gr.Accordion("Log", open=False, elem_classes="fold"):
                    grid_log = gr.Code("", language=None, lines=16, max_lines=16)

            # ======================================================== RESULTS
            with gr.Tab("Results", id="results"):
                with gr.Row():
                    runs_dir = gr.Textbox(v["output_dir"], label="Runs folder", scale=4)
                    refresh_btn = gr.Button("Refresh", scale=1)
                    clear_open_btn = gr.Button("Clear runs", variant="stop", scale=1)
                with gr.Row():
                    f_dataset = gr.Dropdown([], value=[], multiselect=True, label="Dataset filter", scale=2)
                    f_algo = gr.Dropdown([], value=[], multiselect=True, label="Algorithm filter", scale=2)
                    metric = gr.Dropdown([(lab, k) for k, lab in METRIC_LABELS.items()], value="test_acc",
                                         label="Metric to plot", scale=2)
                res_kpis = gr.HTML("")
                board_runs = gr.State([])                  # run folders in leaderboard row order
                with gr.Tabs() as res_tabs:
                    with gr.Tab("Leaderboard", id="board"):
                        gr.Markdown("Click a row to open its details. (fast) = Fast GPU mode", elem_classes="muted")
                        board = gr.Dataframe(leaderboard([]), wrap=False, max_height=460, interactive=False)
                    with gr.Tab("Run details", id="details", render_children=True):
                        detail_pick = gr.Dropdown([], value=None, label="Run", info="newest first")
                        detail_html = gr.HTML('<div class="algo-info empty">Pick a run, or click a row in the '
                                              'leaderboard.</div>')
                        with gr.Row():
                            detail_acc = gr.LinePlot(_typed([], "series"), x="round", y="value", color="series",
                                                     title="Accuracy and pseudo-labels", y_lim=[0, 1],
                                                     y_title="rate", color_title=" ", height=300,
                                                     elem_classes="chart")
                            detail_loss = gr.LinePlot(_typed([], "series"), x="round", y="value", color="series",
                                                      title="Losses", y_title="loss", color_title=" ", height=300,
                                                      elem_classes="chart")
                        with gr.Row():
                            load_btn = gr.Button("↻  Load these settings into Experiment", variant="primary")
                            # data: links instead of gr.DownloadButton (see download_link)
                            dl_run_cfg, dl_run_metrics, dl_run_summary = (
                                gr.HTML(h, elem_classes="dl-cell") for h in run_file_links(None))
                    with gr.Tab("Curves", id="curves"):
                        with gr.Row():
                            run_select = gr.Dropdown([], value=[], multiselect=True,
                                                     label="Runs to plot (top 5 are pre-selected)", scale=4)
                            curve_smooth = gr.Dropdown(SMOOTH_CHOICES, value=50, label="Moving average",
                                                       info="mean of the last N rounds", scale=1)
                            curve_only = gr.Checkbox(False, label="Average only", scale=1)
                        with gr.Row(equal_height=True):
                            cx_from = gr.Number(0, label="Round from", minimum=0, precision=0,
                                                info="0 = start", scale=1, min_width=90)
                            cx_to = gr.Number(0, label="Round to", minimum=0, precision=0,
                                              info="0 = last", scale=1, min_width=90)
                            cy_from = gr.Number(0, label="Y from", step=0.05, info="from = to: auto",
                                                scale=1, min_width=90)
                            cy_to = gr.Number(0, label="Y to", step=0.05, info="e.g. 0.8",
                                              scale=1, min_width=90)
                            curve_reset = gr.Button("↺  Reset", scale=1, min_width=90, elem_classes="axes-reset")
                        curve_plot = gr.LinePlot(_typed([]), x="round",
                                                 y="value", color="run", height=380,
                                                 elem_classes="chart")
                    with gr.Tab("Thesis table", id="thesis"):
                        gr.Markdown("One row per algorithm, one column per dataset · labels · α, from finished "
                                    "runs (latest run of each name). Runs repeated with other seeds "
                                    "(grid `seeds`) are averaged: **mean ± std**, as in the FedLabel paper. "
                                    "The ratios divide by FedAvg in the same column (ADD Eq. 7), by the best "
                                    f"accuracy or by the mean of the last {TAIL_ROUNDS} rounds (steadier at low α). *Test acc. at best validation* needs runs with a validation "
                                    "set (`data.val_ratio`). Bold in LaTeX = best in column; the table "
                                    "uses the `booktabs` package.")
                        thesis_value = gr.Radio([(lab, k) for k, lab in THESIS_VALUES.items()], value="acc",
                                                label="Value")
                        thesis = gr.Dataframe(pd.DataFrame(), wrap=True)
                        with gr.Row():
                            dl_csv = gr.HTML(download_link("Leaderboard CSV"), elem_classes="dl-cell")
                            dl_tex = gr.HTML(download_link("Thesis table LaTeX"), elem_classes="dl-cell")
                        latex_view = gr.Code("", language="latex", label="LaTeX", lines=12)
                    with gr.Tab("Clear runs", id="clear"):
                        gr.Markdown("Delete previous run folders from the runs folder above. Deleting is "
                                    "**permanent**. A run that is still running is never deleted. The "
                                    "grid runs a deleted run again the next time.", elem_classes="muted")
                        clear_pick = gr.Dropdown([], value=[], multiselect=True, label="Runs to delete",
                                                 info="newest first")
                        with gr.Row():
                            clear_shown_btn = gr.Button("Select runs in the leaderboard (filters)", size="sm")
                            clear_unfin_btn = gr.Button("Select unfinished", size="sm")
                            clear_all_btn = gr.Button("Select all", size="sm")
                            clear_none_btn = gr.Button("Clear selection", size="sm")
                        clear_btn = gr.Button("Delete selected runs", variant="stop")
                        clear_msg = gr.HTML("")
                        with gr.Row(visible=False) as clear_confirm_row:
                            clear_yes = gr.Button("Yes, delete permanently", variant="stop")
                            clear_no = gr.Button("Cancel")

            # ======================================================== GUIDE
            with gr.Tab("Guide", id="guide"):
                gr.HTML(render_guide())

        # ============================================================ wiring
        components = [name, seed, device, output_dir,
                      dataset, root, image_size, partitioner, alpha, labeled_ratio, batch_size,
                      unl_ratio, num_workers, strong_aug, augment_device, ra_n, ra_m, cutout, strong_bank, freeze_aug,
                      split, hflip,
                      aug_policy, holdout, val_ratio, test_ratio,
                      model_name, norm, model_params,
                      local_epochs, local_steps, optimizer, lr, momentum, weight_decay,
                      prox_mu, grad_clip, precision, channels_last, cudnn_benchmark, compile_,
                      aggregator, rounds, num_clients, client_fraction, eval_every, checkpoint_every,
                      server_params]
        assert len(components) == len(FIELDS)
        cfg_inputs = components + [algos, params_state]

        def _configs(*vals):
            *fields, sel, state = vals
            return build_configs(fields, sel, state)

        def show_yaml(*vals):
            try:
                return "\n---\n".join(yaml.safe_dump(c.to_dict(), sort_keys=False) for c in _configs(*vals))
            except Exception as e:  # noqa: BLE001
                return f"# invalid configuration: {e}"

        def param_values(state) -> List[Any]:
            """Form values for every parameter field: the state's value, else the default."""
            out = []
            for algo, key, kind, _ in param_fields:
                defaults = default_params(STRATEGIES.get(algo))
                value = (state or {}).get(algo, {}).get(key, defaults.get(key))
                out.append(_display_value(kind, value))
            return out

        param_comps = [f[3] for f in param_fields]
        for algo, key, kind, comp in param_fields:
            # Every edit rewrites the whole parameter dict, so the updates must run one at a
            # time and in order (one shared queue); otherwise a slower event overwrites a
            # newer edit. Free-text JSON fields save on blur / Enter, not on every keystroke.
            events = [comp.blur, comp.submit] if kind not in (bool, int, float, str) else [comp.input]
            gr.on(events, _param_updater(algo, key, kind), [comp, params_state], params_state,
                  show_progress="hidden", concurrency_limit=1, concurrency_id="param-state",
                  trigger_mode="always_last" if kind in (int, float) else "multiple")

        def form_from_cfg(cfg):
            vals = cfg_to_values(cfg)
            vals[0] = ""                                  # auto run name
            state = {cfg.strategy.name: dict(cfg.strategy.params)}
            return (*vals, [cfg.strategy.name], state, render_algo_cards([cfg.strategy.name]),
                    _is_fast(dict(zip(FIELDS, vals))), *param_values(state))

        def on_preset(p):
            return form_from_cfg(apply_env(load_preset(p)))

        # `.input` fires only on user edits, so loading a preset keeps its tuned params.
        preset.input(on_preset, preset, components + [algos, params_state, algo_info, fast] + param_comps,
                     concurrency_limit=1, concurrency_id="param-state").then(
            show_yaml, cfg_inputs, yaml_view)

        # fast GPU mode <-> the three fields it sets
        fast.input(lambda on: ("gpu", "bf16", True) if on else ("cpu", "fp32", False), fast,
                   [augment_device, precision, cudnn_benchmark]).then(show_yaml, cfg_inputs, yaml_view)
        for comp in (augment_device, precision, cudnn_benchmark):
            comp.input(lambda a, p, b: _is_fast({"data.augment_device": a, "strategy.precision": p,
                                                 "strategy.cudnn_benchmark": b}),
                       [augment_device, precision, cudnn_benchmark], fast)

        def on_algos(sel):
            sel = sel or []
            return (render_algo_cards(sel), *[gr.update(visible=a in sel) for a in param_groups])

        algos.change(on_algos, algos, [algo_info] + list(param_groups.values()), trigger_mode="always_last",
                     show_progress="hidden").then(show_yaml, cfg_inputs, yaml_view)
        aggregator.input(lambda a: json.dumps(default_params(AGGREGATORS.get(a)), indent=2),
                         aggregator, server_params).then(show_yaml, cfg_inputs, yaml_view)
        for c in components:
            if c is not aggregator:
                c.input(show_yaml, cfg_inputs, yaml_view)
        params_state.change(show_yaml, cfg_inputs, yaml_view)

        def warn(msg):
            return gr.update(value=f"{msg}", visible=True)

        def on_save(*vals):
            try:
                cfg = _configs(*vals)[0]
            except Exception as e:  # noqa: BLE001
                return warn(e), gr.update()
            path = CONFIG_DIR / f"{cfg.name}.yaml"
            CONFIG_DIR.mkdir(exist_ok=True)
            cfg.save(path)
            return (gr.update(value=f"Saved preset **{path.name}** (first selected algorithm).", visible=True),
                    gr.update(choices=preset_choices(list_presets())))

        save_btn.click(on_save, cfg_inputs, [notice, preset])

        def on_preview(*vals, request: gr.Request = None):
            """Streams progress: the first use of a dataset downloads it (can take minutes
            on Colab / Drive), so show elapsed time and downloaded MB instead of nothing.
            A newer click in the same browser session takes over the panel."""
            from .data import DataManager
            session = getattr(request, "session_hash", None) or "default"
            my_id = PREVIEW_SEQ[session] = PREVIEW_SEQ.get(session, 0) + 1

            def superseded() -> bool:
                return PREVIEW_SEQ.get(session) != my_id

            try:
                cfg = _configs(*vals)[0]
            except Exception as e:  # noqa: BLE001
                yield gr.update(), gr.update(), warn(e), gr.update()
                return
            key = (cfg.data.dataset, str(Path(cfg.data.root).resolve()), cfg.data.image_size)
            result: Dict[str, Any] = {}

            def work():
                try:
                    # one loader per dataset at a time: a second click waits for the running
                    # download instead of writing the same file twice
                    with LOAD_LOCKS.setdefault(key, threading.Lock()):
                        raw = RAW_CACHE.get(key)
                        if raw is None:
                            raw = DATASETS.get(cfg.data.dataset)(cfg.data)
                            RAW_CACHE.clear()              # keep one dataset in memory
                            RAW_CACHE[key] = raw
                    result["dm"] = DataManager(cfg.data, cfg.server.num_clients, seed=cfg.seed, raw=raw)
                except Exception:  # noqa: BLE001 - shown in the panel
                    result["error"] = traceback.format_exc()

            t0, size0 = time.time(), _dir_size(cfg.data.root)
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            first = True
            while worker.is_alive():
                if superseded():                   # a newer preview owns the panel now
                    return
                mb = (_dir_size(cfg.data.root) - size0) / 2**20
                msg = (f"Loading <b>{html.escape(cfg.data.dataset)}</b> from "
                       f"<code>{html.escape(cfg.data.root)}</code> · elapsed {_fmt_secs(time.time() - t0)}"
                       + (f" · downloaded {mb:.1f} MB" if mb > 0.05 else
                          " · the first use of a dataset downloads it"))
                yield (gr.update(), _busy_html(msg), gr.update(visible=False),
                       gr.Tabs(selected="partition") if first else gr.update())
                first = False
                worker.join(timeout=1.0)
            if superseded():
                return
            if "error" in result:
                err = result["error"].strip().splitlines()[-1]
                yield (gr.update(), _error_html(f"Could not load the data: {err}", result["error"]),
                       warn(err), gr.Tabs(selected="partition"))
                return
            dm = result["dm"]
            yield (partition_specimen(dm, cfg.data.dataset, cfg.data.alpha), partition_stats(dm),
                   gr.update(visible=False), gr.Tabs(selected="partition"))

        on_preview.__annotations__["request"] = gr.Request
        preview_btn.click(on_preview, cfg_inputs, [part_plot, part_stats, notice, dash_tabs],
                          show_progress="hidden", trigger_mode="multiple")

        # ---------------------------------------------------- live dashboard
        def exp_view(snap):
            return (render_status(snap), render_kpis(snap), live_acc_update(snap),
                    plot_update(_long_frame(snap, "train_loss", rows_of=live_rows(snap))),
                    plot_update(_pl_frame(snap), "series"),
                    "\n".join(snap["logs"][-400:]), _metrics_table(snap),
                    gr.update(visible=len(snap["plan"]) > 1, **live_run_choices(snap)))

        exp_outputs = [status, kpis, acc_plot, loss_plot, pl_plot, log, metrics, live_runs]

        # "Runs shown", moving average and axis ranges: store them, then redraw cards and charts
        live_controls = [live_runs, live_smooth, live_only, x_from, x_to, y_from, y_to]
        live_targets = [kpis, acc_plot, loss_plot, pl_plot]

        def _num(v, zero_is_auto=False):
            if v is None or v == "" or (zero_is_auto and float(v) <= 0):
                return None
            return float(v)

        def on_live_view(runs, n, only, x0, x1, y0, y1):
            snap = ctrl.snapshot()
            names = tuple(r["name"] for r in snap["plan"])
            picked = [r for r in (runs or []) if r in names]
            # boxes of an earlier job (none of their runs in this one): show all runs
            LIVE_VIEW.update(smooth=int(n or 0), only=bool(only),
                             runs=None if (runs and not picked) else picked, runs_for=names,
                             x=[_num(x0, True), _num(x1, True)], y=[_num(y0), _num(y1)])
            return (render_kpis(snap), live_acc_update(snap),
                    plot_update(_long_frame(snap, "train_loss", rows_of=live_rows(snap))),
                    plot_update(_pl_frame(snap), "series"))

        live_runs.input(on_live_view, live_controls, live_targets, show_progress="hidden")
        for comp in (live_smooth, live_only):
            comp.input(on_live_view, live_controls, live_targets, show_progress="hidden")
        for comp in (x_from, x_to, y_from, y_to):          # when the field is left or Enter is pressed
            comp.submit(on_live_view, live_controls, live_targets, show_progress="hidden")
            comp.blur(on_live_view, live_controls, live_targets, show_progress="hidden")

        def on_axes_reset(*vals):
            runs, n, only = vals[:3]
            return (0, 0, 0.0, 1.0, *on_live_view(runs, n, only, 0, 0, 0.0, 1.0))

        axes_reset.click(on_axes_reset, live_controls, [x_from, x_to, y_from, y_to] + live_targets,
                         show_progress="hidden")

        def stream(view, kind):
            """Push a full update whenever the job changes, and refresh only the status
            banner (first output) once a second in between, so the elapsed time keeps
            counting while nothing else happens, e.g. while data loads."""
            last, n_out, last_tick = -1, None, 0.0
            series: Dict[int, frozenset] = {}         # output index -> series names drawn so far

            def full(snap):
                """The view, then (if a chart got a new series) a colour-map re-send: the
                charts fix their colour scale when they are first drawn, so a series that
                arrives later stays uncoloured until the chart is redrawn."""
                out = view(snap)
                yield out
                changed = {}
                for i, o in enumerate(out):
                    cmap = o.get("color_map") if isinstance(o, dict) else None
                    if cmap and frozenset(cmap) != series.get(i):
                        series[i] = frozenset(cmap)
                        changed[i] = gr.update(color_map={**cmap, "​": "#000000"})
                if changed:
                    time.sleep(0.4)
                    yield tuple(changed.get(i, gr.update()) for i in range(len(out)))

            while True:
                snap = ctrl.snapshot()
                if snap["kind"] == kind and snap["version"] != last:
                    last, last_tick = snap["version"], time.time()
                    for out in full(snap):
                        n_out = len(out)
                        yield out
                elif snap["kind"] == kind and n_out and time.time() - last_tick >= 1.0:
                    last_tick = time.time()
                    yield (render_status(snap), *[gr.update()] * (n_out - 1))
                if not ctrl.running:
                    snap = ctrl.snapshot()
                    if snap["kind"] == kind and snap["version"] != last:
                        yield from full(snap)
                    return
                time.sleep(0.5)

        def on_run(*vals):
            *vals, par = vals
            if ctrl.running or speed.running:
                yield (warn("A job or speed check is already running — stop it first."), gr.update(),
                       *[gr.update()] * len(exp_outputs))
                return
            try:
                cfgs = _configs(*vals)
            except Exception as e:  # noqa: BLE001
                yield (warn(e), gr.update(), *[gr.update()] * len(exp_outputs))
                return
            ctrl.start([(c.name, c, "queued") for c in cfgs], "experiment", parallel=int(par or 1))
            first = True
            for out in stream(exp_view, "experiment"):
                # hide an old notice once; later updates leave it alone so a warning from a
                # second click (e.g. "already running") stays visible
                yield (gr.update(visible=False) if first else gr.update(),
                       gr.Tabs(selected="charts") if first else gr.update(), *out)
                first = False

        run_btn.click(on_run, cfg_inputs + [parallel_n], [notice, dash_tabs] + exp_outputs,
                      show_progress="hidden")

        def on_add_queue(*vals):
            """Put the form's runs (one per ticked algorithm) into the running job's queue: a
            parallel job starts them as soon as a slot is free, so the GPU is not left with
            one run while more experiments wait."""
            if not ctrl.running:
                return warn("Nothing is running — press Launch to start these runs.")
            if ctrl.kind != "experiment":
                return warn("A grid is running — runs can only be added to an Experiment job.")
            try:
                cfgs = _configs(*vals)
            except Exception as e:  # noqa: BLE001
                return warn(e)
            n = ctrl.add([(c.name, c) for c in cfgs])
            if not n:
                return warn("The running job is pausing, stopping or finishing — nothing was added. "
                            "Launch these runs when it has ended.")
            names = ", ".join(f"`{c.name}`" for c in cfgs[:n])
            how = (f"they start as soon as one of the {ctrl.parallel} parallel slots is free"
                   if ctrl.parallel > 1 else "they start after the runs before them")
            return gr.update(value=f"Added {n} run(s) to the queue: {names} — {how}.", visible=True)

        queue_btn.click(on_add_queue, cfg_inputs, notice, show_progress="hidden")

        def on_stop():
            if speed.stop():
                return gr.update(value="Stopping the speed check after the current setting …", visible=True)
            if ctrl.stop():
                return gr.update(value="Stopping after the current round …", visible=True)
            return gr.update(value="Nothing is running.", visible=True)

        stop_btn.click(on_stop, None, notice)

        # ------------------------------------------------------ pause / resume
        def on_pause():
            if ctrl.pause():
                return gr.update(value="Pausing after the current round — a checkpoint is saved, "
                                       "then **Resume** continues from there.", visible=True)
            if ctrl.running:
                return gr.update(value="Already stopping.", visible=True)
            return gr.update(value="Nothing is running.", visible=True)

        pause_btn.click(on_pause, None, notice)
        grid_pause_btn.click(lambda: ctrl.pause() and None, None, None)

        def resume_rows(d):
            from .cleanup import resumable_runs
            return resumable_runs(d)

        def on_resume_open(d):
            rows = resume_rows(d)
            if not rows:
                return (gr.update(value=f"No run to resume in `{d}` (paused runs, queued runs and runs "
                                        f"with a checkpoint are listed).", visible=True),
                        gr.update(visible=False), gr.update())
            choices = [(f"{STATUS_LABEL.get(r['status'], r['status'])} · {r['name']} · "
                        f"round {r['rounds_done']}/{r['rounds_planned'] or '?'}", r["path"]) for r in rows]
            preset = [r["path"] for r in rows if r["status"] in ("paused", "queued")]
            return (gr.update(visible=False), gr.update(visible=True),
                    gr.update(choices=choices, value=preset))

        resume_btn.click(on_resume_open, [output_dir], [notice, resume_box, resume_pick])
        resume_cancel.click(lambda: gr.update(visible=False), None, resume_box)

        def on_resume_go(paths, par):
            if ctrl.running or speed.running:
                yield (warn("A job or speed check is already running — stop it first."), gr.update(),
                       gr.update(), *[gr.update()] * len(exp_outputs))
                return
            if not paths:
                yield (warn("Pick at least one run to resume."), gr.update(), gr.update(),
                       *[gr.update()] * len(exp_outputs))
                return
            plan = []
            for p in sorted((Path(p) for p in paths), key=run_start_key):   # paused run first, then its queue
                try:
                    cfg = ExperimentConfig.from_yaml(p / "config.yaml")
                except Exception as e:  # noqa: BLE001
                    yield (warn(f"{p.name}: {e}"), gr.update(), gr.update(), *[gr.update()] * len(exp_outputs))
                    return
                plan.append((cfg.name, cfg, "queued", str(p)))
            ctrl.start(plan, "experiment", parallel=int(par or 1))
            first = True
            for out in stream(exp_view, "experiment"):
                yield (gr.update(visible=False) if first else gr.update(),
                       gr.Tabs(selected="charts") if first else gr.update(),
                       gr.update(visible=False) if first else gr.update(), *out)
                first = False

        resume_go.click(on_resume_go, [resume_pick, parallel_n], [notice, dash_tabs, resume_box] + exp_outputs,
                        show_progress="hidden")

        def on_speed(*vals):
            if ctrl.running or speed.running:
                yield warn("A job or speed check is already running — stop it first."), gr.update(), \
                    gr.update(), gr.update()
                return
            try:
                cfgs = _configs(*vals)
            except Exception as e:  # noqa: BLE001
                yield warn(e), gr.update(), gr.update(), gr.update()
                return
            cfg = next((c for c in cfgs if c.strategy.name == "fedlabel"), cfgs[0])
            speed.start(cfg)
            last = -1
            yield gr.update(visible=False), gr.Tabs(selected="speed"), speed.summary(), speed.table()
            while True:
                running = speed.running
                if speed.version != last:
                    last = speed.version
                    yield gr.update(), gr.update(), speed.summary(), speed.table()
                if not running:
                    yield gr.update(), gr.update(), speed.summary(), speed.table()
                    return
                time.sleep(0.5)

        speed_btn.click(on_speed, cfg_inputs, [notice, dash_tabs, speed_info, speed_table],
                        show_progress="hidden")

        def reattach_experiment():
            snap = ctrl.snapshot()
            if snap["kind"] != "experiment" or not snap["plan"]:
                yield tuple(gr.update() for _ in exp_outputs)
                return
            yield from stream(exp_view, "experiment")     # one update if finished, live if running

        # --------------------------------------------------------------- grid
        def grid_plan(path, only, extra, skip):
            """Rows for the run queue; with "skip finished" a paused / interrupted run that has
            a checkpoint continues from it instead of starting again."""
            from .grid import _finished, expand_grid, resumable_dir
            if not path:
                raise ValueError("No grid file selected.")
            runs = expand_grid(PROJECT_ROOT / path if not Path(path).exists() else path,
                               (extra or "").split())
            words = (only or "").split()
            runs = [(n, c) for n, c in runs if all(w in n for w in words)]
            plan = []
            for n, c in runs:
                if skip and _finished(c):
                    plan.append((n, c, "finished"))
                    continue
                cont = resumable_dir(c) if skip else None
                plan.append((n, c, "queued", str(cont)) if cont else (n, c, "queued"))
            return plan

        def grid_frame(plan_rows) -> pd.DataFrame:
            return pd.DataFrame([{
                "status": f"{STATUS_ICON.get(r['status'], '')} {r['status']}",
                "run": r["name"], "dataset": r["cfg"].data.dataset,
                "labels": f"{100 * r['cfg'].data.labeled_ratio:g}%",
                "algorithm": algo_label(r["cfg"].strategy.name),
                "progress": f"{len(r['history'])}/{r['cfg'].server.rounds}" if r["status"] != "finished" else "✓",
                "best acc": f"{100 * r['best']:.2f}" if r.get("best") is not None else "",
            } for r in plan_rows])

        def grid_view(snap):
            return (render_status(snap), grid_frame(snap["plan"]),
                    plot_update(_long_frame(snap, "test_acc", label_by_algo=False)),
                    "\n".join(snap["logs"][-300:]))

        grid_outputs = [grid_status, grid_table, grid_plot, grid_log]

        def on_grid_preview(path, only, extra, skip):
            try:
                plan = grid_plan(path, only, extra, skip)
            except Exception as e:  # noqa: BLE001
                return (f'<div class="status status-error"><div class="status-head"><span class="dot"></span>'
                        f'<b>{html.escape(str(e))}</b></div></div>', gr.update())
            rows = [{"name": p[0], "cfg": p[1], "status": p[2], "history": [], "best": None} for p in plan]
            todo = sum(p[2] == "queued" for p in plan)
            rounds = sum(p[1].server.rounds for p in plan if p[2] == "queued")
            msg = (f'<div class="status status-idle"><div class="status-head"><span class="dot"></span>'
                   f'<b>{len(plan)} runs</b><span class="muted">{todo} to run · {len(plan) - todo} finished · '
                   f'{rounds:,} rounds in total</span></div></div>')
            return msg, grid_frame(rows)

        grid_preview_btn.click(on_grid_preview, [grid_file, grid_only, grid_extra, grid_skip],
                               [grid_status, grid_table])

        def on_grid_run(path, only, extra, skip, par):
            if ctrl.running or speed.running:
                yield ('<div class="status status-error"><div class="status-head"><span class="dot"></span>'
                       '<b>A job is already running — stop it first.</b></div></div>', *[gr.update()] * 3)
                return
            try:
                plan = grid_plan(path, only, extra, skip)
            except Exception as e:  # noqa: BLE001
                yield (f'<div class="status status-error"><div class="status-head"><span class="dot"></span>'
                       f'<b>{html.escape(str(e))}</b></div></div>', *[gr.update()] * 3)
                return
            ctrl.start(plan, "grid", parallel=int(par or 1))
            yield from stream(grid_view, "grid")

        grid_run_btn.click(on_grid_run, [grid_file, grid_only, grid_extra, grid_skip, grid_parallel], grid_outputs,
                           show_progress="hidden")
        grid_stop_btn.click(lambda: ctrl.stop() and None, None, None)

        def reattach_grid():
            snap = ctrl.snapshot()
            if snap["kind"] != "grid" or not snap["plan"]:
                yield tuple(gr.update() for _ in grid_outputs)
                return
            yield from stream(grid_view, "grid")

        # ------------------------------------------------------------ results
        def on_results(d, ds_filter, algo_filter, metric_key, value_key="acc", smooth=0, only=False,
                       cx0=0, cx1=0, cy0=0, cy1=0, keep_selection=None):
            runs = scan_runs(d)
            datasets = sorted({r["dataset"] for r in runs})
            algos_found = sorted({r["variant"] for r in runs})
            sel = [r for r in runs if (not ds_filter or r["dataset"] in ds_filter)
                   and (not algo_filter or r["variant"] in algo_filter)]
            board_df = leaderboard(sel)
            thesis_df = thesis_table(sel, value_key)
            latex = to_latex(thesis_df, THESIS_VALUES[value_key], digits=3 if value_key in RATIO_VALUES else 2)
            csv_link = download_link("Leaderboard CSV", filename="leaderboard.csv",
                                     data=board_df.to_csv(index=False).encode("utf-8"))
            tex_link = download_link("Thesis table LaTeX", filename="thesis_table.tex", data=latex.encode("utf-8"))
            names = [r["run"] for r in sel]
            ranked = [r["run"] for r in sorted(sel, key=lambda r: -(r["best_acc"] or 0))]
            chosen = [n for n in (keep_selection or []) if n in names] or ranked[:5]
            best = max((r["best_acc"] or 0 for r in sel), default=0)
            n_fin = sum(r["finished"] for r in sel)
            kp = ('<div class="kpi-grid four">'
                  + _kpi("Runs", str(len(sel)), f"{n_fin} finished · {len(sel) - n_fin} partial", "a0")
                  + _kpi("Best accuracy", f"{100 * best:.1f}<span>%</span>" if sel else "—",
                         next((r["base"] for r in sel if r["best_acc"] == best), ""), "a1")
                  + _kpi("Datasets", str(len({r['dataset'] for r in sel})),
                         ", ".join(sorted({r['dataset'] for r in sel}))[:60], "a3")
                  + _kpi("Algorithms", str(len({r['variant'] for r in sel})), "", "a4") + "</div>")
            return (gr.update(choices=datasets), gr.update(choices=algos_found),
                    gr.update(choices=names, value=chosen), board_df, thesis_display(thesis_df),
                    csv_link, tex_link, latex, kp,
                    curve_update(d, chosen, metric_key, smooth, only, cx0, cx1, cy0, cy1)[1],
                    board_order(sel), gr.update(choices=run_choices(sel)),
                    gr.update(choices=clear_choices(d)))

        res_inputs = [runs_dir, f_dataset, f_algo, metric, thesis_value, curve_smooth, curve_only,
                      cx_from, cx_to, cy_from, cy_to]
        res_outputs = [f_dataset, f_algo, run_select, board, thesis, dl_csv, dl_tex, latex_view, res_kpis,
                       curve_plot, board_runs, detail_pick, clear_pick]

        # -------------------------------------------------------- clear runs
        def on_clear_select(kind, d, shown):
            from .cleanup import list_run_dirs, select_runs
            if kind == "shown":
                names = list(shown or [])
            elif kind == "unfinished":
                names = [p.name for p in select_runs(d, statuses=["unfinished"])]
            elif kind == "all":
                names = [p.name for p in list_run_dirs(d)]
            else:
                names = []
            return gr.update(choices=clear_choices(d), value=names), "", gr.update(visible=False)

        for btn, kind in ((clear_shown_btn, "shown"), (clear_unfin_btn, "unfinished"),
                          (clear_all_btn, "all"), (clear_none_btn, "none")):
            btn.click(lambda d, shown, k=kind: on_clear_select(k, d, shown), [runs_dir, board_runs],
                      [clear_pick, clear_msg, clear_confirm_row])

        def on_clear_ask(picked, d):
            if not picked:
                return '<div class="algo-info empty">Select one or more runs first.</div>', gr.update(visible=False)
            listing = "".join(f"<li><code>{html.escape(n)}</code></li>" for n in picked[:12])
            more = f"<li>… and {len(picked) - 12} more</li>" if len(picked) > 12 else ""
            return (f'<div class="clear-note">Permanently delete <b>{len(picked)}</b> run folder(s) from '
                    f'<code>{html.escape(str(Path(d).resolve()))}</code>? This cannot be undone.'
                    f'<ul>{listing}{more}</ul></div>', gr.update(visible=True))

        def on_clear_confirm(picked, d):
            from .cleanup import delete_runs
            deleted, skipped = delete_runs(d, picked or [])
            kept = "".join(f"<li><code>{html.escape(n)}</code>: {html.escape(why)}</li>" for n, why in skipped.items())
            msg = (f'<div class="clear-note">Deleted <b>{len(deleted)}</b> run folder(s).'
                   + (f" Kept {len(skipped)}:<ul>{kept}</ul>" if skipped else "") + "</div>")
            return gr.update(choices=clear_choices(d), value=[]), msg, gr.update(visible=False)

        clear_open_btn.click(lambda d: (gr.Tabs(selected="clear"), gr.update(choices=clear_choices(d))),
                             runs_dir, [res_tabs, clear_pick])
        clear_btn.click(on_clear_ask, [clear_pick, runs_dir], [clear_msg, clear_confirm_row])
        clear_no.click(lambda: ("", gr.update(visible=False)), None, [clear_msg, clear_confirm_row])
        clear_yes.click(on_clear_confirm, [clear_pick, runs_dir], [clear_pick, clear_msg, clear_confirm_row]).then(
            on_results, res_inputs, res_outputs)

        # ------------------------------------------------------- run details
        detail_outputs = [detail_html, detail_acc, detail_loss, dl_run_cfg, dl_run_metrics, dl_run_summary]

        def on_detail(run, d):
            if not run:
                yield tuple(gr.update() for _ in detail_outputs)
                return
            run_dir = Path(d) / run
            meta = load_run(run_dir)
            if meta is None:
                yield (_error_html(f"Cannot read {run_dir}"), *[gr.update()] * 5)
                return
            try:
                acc, loss = detail_frames(run_dir)
                files = run_file_links(run_dir)
                page = render_run_details(meta, run_dir)
            except Exception as e:  # noqa: BLE001 - show it in the panel, not as a failed update
                yield (_error_html(f"Cannot show {run}: {e}", traceback.format_exc()), *[gr.update()] * 5)
                return
            yield (page, plot_update(acc, "series"), plot_update(loss, "series"), *files)
            # colour scales are fixed when a chart is first drawn: re-send them now the data is in
            time.sleep(0.4)
            yield (gr.update(), *[gr.update(color_map={**color_map(f, "series"), "​": "#000000"})
                                  for f in (acc, loss)], gr.update(), gr.update(), gr.update())

        detail_pick.input(on_detail, [detail_pick, runs_dir], detail_outputs)

        def on_board_select(runs, evt: gr.SelectData):
            row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            run = runs[row] if runs and 0 <= row < len(runs) else None
            return gr.update(value=run), gr.Tabs(selected="details")

        # string annotations (from __future__) cannot see the local `gr`: give Gradio the class
        on_board_select.__annotations__["evt"] = gr.SelectData
        board.select(on_board_select, board_runs, [detail_pick, res_tabs]).then(
            on_detail, [detail_pick, runs_dir], detail_outputs)

        def on_load_run(run, d):
            if not run or not (Path(d) / run / "config.yaml").exists():
                return (*[gr.update()] * (len(components) + 4 + len(param_comps)), gr.update())
            cfg = ExperimentConfig.from_yaml(Path(d) / run / "config.yaml")
            return (*form_from_cfg(cfg), gr.Tabs(selected="experiment"))

        load_btn.click(on_load_run, [detail_pick, runs_dir],
                       components + [algos, params_state, algo_info, fast] + param_comps + [main_tabs]).then(
            show_yaml, cfg_inputs, yaml_view)
        refresh_btn.click(on_results, res_inputs, res_outputs)
        f_dataset.input(on_results, res_inputs, res_outputs)
        f_algo.input(on_results, res_inputs, res_outputs)
        thesis_value.input(on_results, res_inputs, res_outputs)
        def on_curves(d, names, m, smooth=0, only=False, x0=0, x1=0, y0=0, y1=0):
            df, upd = curve_update(d, names, m, smooth, only, x0, x1, y0, y1)
            yield upd
            # the chart may not redraw a changed set of runs from one update (e.g. after the
            # selection was emptied): re-send the colour scale, as the run details view does
            time.sleep(0.4)
            yield gr.update(color_map={**(color_map(df, "run") or {}), "​": "#000000"})

        curve_inputs = [runs_dir, run_select, metric, curve_smooth, curve_only, cx_from, cx_to, cy_from, cy_to]
        # run_select: .change, not .input - a multiselect fires .input before its value is
        # updated when a run is removed or added, so the chart kept showing the old runs
        run_select.change(on_curves, curve_inputs, curve_plot, show_progress="hidden")
        for comp in (metric, curve_smooth, curve_only):
            comp.input(on_curves, curve_inputs, curve_plot)
        for comp in (cx_from, cx_to, cy_from, cy_to):          # Enter, or leaving the field
            comp.submit(on_curves, curve_inputs, curve_plot, show_progress="hidden")
            comp.blur(on_curves, curve_inputs, curve_plot, show_progress="hidden")

        def on_curve_reset(d, names, m, smooth, only, *_):
            for upd in on_curves(d, names, m, smooth, only, 0, 0, 0, 0):
                yield 0, 0, 0, 0, upd

        curve_reset.click(on_curve_reset, curve_inputs, [cx_from, cx_to, cy_from, cy_to, curve_plot],
                          show_progress="hidden")

        # --------------------------------------------------------------- load
        app.load(show_yaml, cfg_inputs, yaml_view)
        app.load(on_results, res_inputs, res_outputs)
        app.load(reattach_experiment, None, exp_outputs, show_progress="hidden")
        app.load(reattach_grid, None, grid_outputs, show_progress="hidden")

    return app


#: Optional integer parameters (default None): shown as number fields, empty = default.
INT_PARAMS = {"sup_epochs", "unsup_epochs", "sup_steps", "unsup_steps"}


def _display_value(kind: type, value: Any) -> Any:
    if kind in (bool, int, float, str):
        return value
    return "" if value is None else json.dumps(value)          # JSON text field


def _param_field(gr, key: str, value: Any, default: Any):
    """One form field for an algorithm parameter. Returns ``(component, kind)``."""
    help_text, choices = PARAM_HELP.get(key, ("", None))
    info = help_text + (f" (default {default})" if default is not None and not isinstance(default, bool) else "")
    kind = int if key in INT_PARAMS else type(default if default is not None else value)
    if choices:
        comp = gr.Dropdown(choices, value=value, label=key, info=info, min_width=200)
    elif kind is bool:
        comp = gr.Checkbox(bool(value), label=key, info=help_text, min_width=200)
    elif kind is int:
        comp = gr.Number(value, label=key, info=info, precision=0, min_width=160)
    elif kind is float:
        # arrows / mouse wheel move by a tenth of the default's order of magnitude
        # (tau 0.95 -> 0.01, lambda 10 -> 1, lambda_l1 1e-4 -> 1e-5) instead of the default 1
        ref = abs(default if isinstance(default, (int, float)) and default else 0.1)
        step = 10 ** (math.floor(math.log10(ref)) - 1)
        comp = gr.Number(value, label=key, info=info, min_width=160, step=float(f"{step:.0e}"))
    elif kind is str:
        comp = gr.Textbox(value, label=key, info=info, min_width=200)
    else:                                      # None / list / dict -> JSON
        comp = gr.Textbox(_display_value(kind, value), label=key, info=info + " — JSON", min_width=240)
    return comp, kind


def _param_updater(algo: str, key: str, kind: type):
    """Event handler that writes one edited parameter into the parameter state."""

    def update(new, state, algo=algo, key=key, kind=kind):
        state = copy.deepcopy(state or {})
        p = state.setdefault(algo, {})
        if kind not in (bool, int, float, str) and not isinstance(new, (bool, int, float)):
            text = (new or "").strip()
            if not text:
                p.pop(key, None)
                return state
            try:
                new = json.loads(text)
            except json.JSONDecodeError:
                return state                    # keep the last valid value while typing
        if new is None or new == "":
            p.pop(key, None)
        else:
            p[key] = int(new) if kind is int else new
        return state

    return update


def launch(data_dir: Optional[str] = None, runs_dir: Optional[str] = None,
           num_workers: Optional[int] = None, **kwargs):
    """Build and launch the GUI.

    ``data_dir`` / ``runs_dir`` / ``num_workers`` become the defaults of the download
    folder, output/runs folder and DataLoader workers, also after loading a preset
    (on Colab: the Google Drive folders and 2 workers).
    """
    import gradio as gr

    ENV_DEFAULTS.update(data_dir=data_dir, runs_dir=runs_dir, num_workers=num_workers)
    print(f"[ssfl] SSFL Studio, build {code_version()}", flush=True)
    app = build_app()
    app.queue(default_concurrency_limit=8)
    kwargs.setdefault("theme", make_theme())
    kwargs.setdefault("css", CSS)
    return app.launch(**kwargs)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="ssfl.gui", description="SSFL Studio - graphical interface")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--data-dir", help="default download folder")
    p.add_argument("--runs-dir", help="default output / runs folder")
    p.add_argument("--workers", type=int, help="default DataLoader workers")
    args = p.parse_args(argv)
    launch(data_dir=args.data_dir, runs_dir=args.runs_dir, num_workers=args.workers,
           server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

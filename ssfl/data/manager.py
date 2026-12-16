"""Data Manager: ingestion, partitioning and per-client loader construction."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..registry import DATASETS, PARTITIONERS
from .augment import AugmentationFactory
from .datasets import RawDataset
from .partition import split_labeled_unlabeled


def _to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(img[..., 0] if img.shape[-1] == 1 else img)


def _frozen(transform, img: Image.Image, seed: Optional[int], image: int, view: int):
    """``transform(img)``; with a ``seed`` (``data.freeze_aug``) always the same random draw for
    the same image and view. The training random stream is left untouched."""
    if seed is None:
        return transform(img)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed((int(seed) * 1_000_003 + int(image)) * 2 + view)
        return transform(img)


class LabeledView(Dataset):
    """Returns ``(transform(x), y)``. ``frozen``: seed of the fixed views (``data.freeze_aug``)."""

    def __init__(self, raw: RawDataset, indices: np.ndarray, transform, frozen: Optional[int] = None):
        self.raw, self.indices, self.transform = raw, np.asarray(indices), transform
        self.frozen = frozen

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return _frozen(self.transform, _to_pil(self.raw.images[j]), self.frozen, j, 0), int(self.raw.labels[j])


class UnlabeledView(Dataset):
    """Returns ``(weak(x), strong(x))``. Labels are never exposed to the client.

    The true label is kept only for diagnostics (pseudo-label accuracy) and is
    returned as a third element that strategies must not train on.
    """

    def __init__(self, raw: RawDataset, indices: np.ndarray, weak, strong, frozen: Optional[int] = None):
        self.raw, self.indices, self.frozen = raw, np.asarray(indices), frozen
        self.weak, self.strong = weak, strong

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        img = _to_pil(self.raw.images[j])
        return (_frozen(self.weak, img, self.frozen, j, 0), _frozen(self.strong, img, self.frozen, j, 1),
                int(self.raw.labels[j]))


#: Images a client must load per round (labeled + weak + strong views) before
#: worker processes pay for their start-up, which happens for every client in
#: every round.
AUTO_WORKERS_MIN_IMAGES = 1000


def auto_num_workers(splits, batch_size: int, mu: int, local_steps: Optional[int], local_epochs: int) -> int:
    """DataLoader workers for ``data.num_workers = -1``.

    * Windows: 0. Workers are started with ``spawn``, which re-imports PyTorch and
      costs seconds per worker, more than the augmentation they save.
    * Small rounds (e.g. the synthetic quick demo): 0. Starting workers for every
      client in every round costs more than the augmentation they save.
    * Otherwise (Colab / Linux with real datasets): up to 4, limited by the CPU count.
      Augmentation (RandAugment on 2 views of every unlabeled image) is then done in
      parallel with the GPU instead of before it.
    """
    import os
    import sys

    cpus = os.cpu_count() or 1
    if sys.platform == "win32" or cpus < 2:
        return 0
    per_round = []
    for lab, unl in splits:
        n_lab = math.ceil(len(lab) / batch_size) if len(lab) else 0
        n_unl = math.ceil(len(unl) / (batch_size * mu)) if len(unl) else 0
        steps = local_steps or local_epochs * max(n_lab, n_unl, 1)
        per_round.append(steps * batch_size * (1 + 2 * mu))
    return min(4, cpus) if float(np.median(per_round)) >= AUTO_WORKERS_MIN_IMAGES else 0


@dataclass
class ClientData:
    client_id: int
    labeled: Optional[DataLoader]
    unlabeled: Optional[DataLoader]
    num_labeled: int
    num_unlabeled: int
    label_histogram: np.ndarray

    @property
    def num_samples(self) -> int:
        return self.num_labeled + self.num_unlabeled


def make_holdout(parts, mode: str, val_ratio: float, test_ratio: float, seed: int):
    """``(train, val, test)`` from a loader's splits.

    * ``official`` - the dataset's own train / test split (the ADD). ``val_ratio > 0`` holds
      out that fraction of the training set as a validation set; 0 = no validation set.
    * ``resplit`` - every split pooled and divided at random into
      ``1 - val_ratio - test_ratio`` / ``val_ratio`` / ``test_ratio``: the FedLabel paper's
      80% / 5% / 15% (appendix A) with ``val_ratio 0.05, test_ratio 0.15``.

    ``resplit`` 0.05 / 0.15 is the default (2026-12-11 on); runs before used ``official`` with
    no validation set. Uses its own random stream, so ``official`` without validation still
    partitions the clients exactly as before."""
    train, test = parts[0], parts[1]
    if mode not in ("official", "resplit"):
        raise ValueError(f"Unknown holdout '{mode}' (official | resplit)")
    if not 0 <= val_ratio < 1 or (mode == "resplit" and not 0 < test_ratio < 1 - val_ratio):
        raise ValueError(f"Bad holdout ratios: val_ratio={val_ratio}, test_ratio={test_ratio}")
    rng = np.random.default_rng([int(seed), 7919])
    if mode == "official":
        if val_ratio <= 0:
            return train, None, test
        perm = rng.permutation(len(train))
        n_val = max(1, int(round(val_ratio * len(train))))
        return train.subset(np.sort(perm[n_val:])), train.subset(np.sort(perm[:n_val])), test
    pool = RawDataset.concat(list(parts))
    perm = rng.permutation(len(pool))
    n_test = int(round(test_ratio * len(pool)))
    n_val = int(round(val_ratio * len(pool)))
    test = pool.subset(np.sort(perm[:n_test]))
    val = pool.subset(np.sort(perm[n_test:n_test + n_val])) if n_val else None
    return pool.subset(np.sort(perm[n_test + n_val:])), val, test


class DataManager:
    """Loads a dataset, partitions it across clients and builds DataLoaders."""

    def __init__(self, cfg, num_clients: int, seed: int = 0, raw=None):
        """``raw`` = the loader's already loaded splits ``(train, test[, val])`` (skips loading,
        e.g. a GUI cache)."""
        self.cfg = cfg
        self.num_clients = num_clients
        self.rng = np.random.default_rng(seed)

        parts = tuple(raw if raw is not None else DATASETS.get(cfg.dataset)(cfg))
        self.train, self.val, self.test = make_holdout(
            parts, getattr(cfg, "holdout", "official"), float(getattr(cfg, "val_ratio", 0.0) or 0.0),
            float(getattr(cfg, "test_ratio", 0.15)), seed)
        self.num_classes = self.train.num_classes
        self.in_channels = self.train.in_channels
        hflip = getattr(cfg, "hflip", None)
        self.hflip = self.train.hflip_safe if hflip is None else bool(hflip)   # None = dataset decides
        self.aug = AugmentationFactory(self.train.image_size, self.train.mean, self.train.std,
                                       cfg.strong_aug, cfg.randaugment_n, cfg.randaugment_m,
                                       cutout=getattr(cfg, "cutout", False), hflip=self.hflip,
                                       policy=getattr(cfg, "aug_policy", "standard"))

        self.partitions: List[np.ndarray] = PARTITIONERS.get(cfg.partitioner)(
            self.train.labels, num_clients, self.rng, alpha=cfg.alpha,
            min_samples_per_client=cfg.min_samples_per_client)
        self.splits = [split_labeled_unlabeled(p, self.train.labels, cfg.labeled_ratio, self.rng,
                                               mode=getattr(cfg, "split", "random"))
                       for p in self.partitions]

        # data.num_workers = -1 means "auto"; resolve_workers() picks the number
        self.num_workers = max(0, int(cfg.num_workers))
        if getattr(cfg, "augment_device", "cpu") not in ("cpu", "gpu"):
            raise ValueError(f"Unknown augment_device '{cfg.augment_device}' (cpu | gpu)")
        self.device = torch.device("cpu")
        self.strong_bank = int(getattr(cfg, "strong_bank", 0) or 0)
        if self.strong_bank < 0:
            raise ValueError("data.strong_bank must be >= 0")
        if self.strong_bank and not self.on_gpu:
            raise ValueError("data.strong_bank needs data.augment_device: gpu (Fast GPU mode)")
        # data.freeze_aug: seed of the fixed views, None = new views every step
        self.frozen_seed = int(seed) if getattr(cfg, "freeze_aug", False) else None
        if self.frozen_seed is not None and self.strong_bank:
            raise ValueError("data.freeze_aug already stores one strong view per image: set data.strong_bank to 0")
        if self.frozen_seed is not None and self.on_gpu and getattr(cfg, "cutout", False):
            raise ValueError("data.freeze_aug with data.augment_device: gpu does not support data.cutout")
        self._views = None                            # FrozenViews (freeze_aug on the GPU), lazy
        self._gpu = None                              # (DeviceDataset train, test, GPUAugment), lazy
        self._bank = None                             # StrongBank (data.strong_bank > 0), lazy
        self._gpu_val = None

    @property
    def on_gpu(self) -> bool:
        return getattr(self.cfg, "augment_device", "cpu") == "gpu"

    def set_device(self, device: torch.device) -> None:
        """Training device; with ``augment_device: gpu`` the data and augmentation live there."""
        self.device = torch.device(device)

    def _gpu_parts(self):
        if self._gpu is None:
            from .gpu import DeviceDataset, GPUAugment
            aug = GPUAugment(self.train.image_size, self.train.mean, self.train.std, self.cfg.strong_aug,
                             self.cfg.randaugment_n, self.cfg.randaugment_m, device=self.device,
                             cutout=getattr(self.cfg, "cutout", False), hflip=self.hflip,
                             policy=getattr(self.cfg, "aug_policy", "standard"))
            self._gpu = (DeviceDataset(self.train, self.device), DeviceDataset(self.test, self.device), aug)
        return self._gpu

    def _strong_bank(self):
        """The precomputed strong views of all clients' unlabeled images (``data.strong_bank``)."""
        if self._bank is None and self.strong_bank and self.cfg.strong_aug != "none":
            from .gpu import StrongBank
            train, _, aug = self._gpu_parts()
            unl = np.concatenate([s[1] for s in self.splits]) if self.splits else np.array([], int)
            self._bank = StrongBank(train, unl, aug, self.strong_bank)
        return self._bank

    def _frozen_views(self):
        """The fixed weak / strong views of all training images (``data.freeze_aug``, GPU pipeline)."""
        if self._views is None and self.frozen_seed is not None:
            from .gpu import FrozenViews
            train, _, aug = self._gpu_parts()
            self._views = FrozenViews(train, aug, self.frozen_seed)
        return self._views

    # -------------------------------------------------------------- workers
    def resolve_workers(self, local_steps: Optional[int], local_epochs: int) -> int:
        """Set the DataLoader worker count; ``data.num_workers = -1`` chooses it automatically."""
        if self.on_gpu:                               # no DataLoader, nothing to parallelise
            self.num_workers = 0
        elif self.cfg.num_workers >= 0:
            self.num_workers = int(self.cfg.num_workers)
        else:
            self.num_workers = auto_num_workers(self.splits, self.cfg.batch_size,
                                                self.cfg.unlabeled_batch_ratio, local_steps, local_epochs)
        return self.num_workers

    # -------------------------------------------------------------- loaders
    def _loader(self, ds: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
        return DataLoader(ds, batch_size=min(batch_size, max(1, len(ds))), shuffle=shuffle,
                          drop_last=shuffle and len(ds) > batch_size,
                          num_workers=self.num_workers,
                          pin_memory=torch.cuda.is_available())

    def _labeled_weak(self) -> bool:
        mode = getattr(self.cfg, "labeled_aug", "weak")
        if mode not in ("weak", "none"):
            raise ValueError(f"Unknown data.labeled_aug '{mode}' (choose weak or none)")
        return mode == "weak"

    def client_data(self, cid: int) -> ClientData:
        lab_idx, unl_idx = self.splits[cid]
        hist = np.bincount(self.train.labels[self.partitions[cid]], minlength=self.num_classes)
        if self.on_gpu:
            from .gpu import TensorBatches
            train, _, aug = self._gpu_parts()
            b = self.cfg.batch_size
            kind = "labeled" if self._labeled_weak() else "labeled_plain"
            views = self._frozen_views()
            labeled = TensorBatches(train, lab_idx, b, True, kind, aug, views=views) if len(lab_idx) else None
            unlabeled = (TensorBatches(train, unl_idx, b * self.cfg.unlabeled_batch_ratio, True, "unlabeled", aug,
                                       bank=self._strong_bank(), views=views)
                         if len(unl_idx) else None)
            return ClientData(cid, labeled, unlabeled, len(lab_idx), len(unl_idx), hist)
        lab_tf = self.aug.weak() if self._labeled_weak() else self.aug.test()
        labeled = (self._loader(LabeledView(self.train, lab_idx, lab_tf, self.frozen_seed),
                                self.cfg.batch_size, True) if len(lab_idx) else None)
        unlabeled = (self._loader(UnlabeledView(self.train, unl_idx, self.aug.weak(), self.aug.strong(),
                                                self.frozen_seed),
                                  self.cfg.batch_size * self.cfg.unlabeled_batch_ratio, True)
                     if len(unl_idx) else None)
        return ClientData(cid, labeled, unlabeled, len(lab_idx), len(unl_idx), hist)

    def test_loader(self, batch_size: int = 256) -> DataLoader:
        if self.on_gpu:
            from .gpu import TensorBatches
            _, test, aug = self._gpu_parts()
            return TensorBatches(test, np.arange(len(self.test)), batch_size, False, "test", aug)
        ds = LabeledView(self.test, np.arange(len(self.test)), self.aug.test())
        return self._loader(ds, batch_size, False)

    def val_loader(self, batch_size: int = 256) -> Optional[DataLoader]:
        """The validation set (``data.val_ratio`` / ``data.holdout``), or None without one."""
        if self.val is None:
            return None
        if self.on_gpu:
            from .gpu import DeviceDataset, TensorBatches
            _, _, aug = self._gpu_parts()
            if self._gpu_val is None:
                self._gpu_val = DeviceDataset(self.val, self.device)
            return TensorBatches(self._gpu_val, np.arange(len(self.val)), batch_size, False, "test", aug)
        return self._loader(LabeledView(self.val, np.arange(len(self.val)), self.aug.test()), batch_size, False)

    def summary(self) -> str:
        sizes = np.array([len(p) for p in self.partitions])
        n_lab = sum(len(s[0]) for s in self.splits)
        val = f" / {len(self.val)} val" if self.val is not None else ""
        return (f"{self.cfg.dataset}: {len(self.train)} train{val} / {len(self.test)} test"
                f"{' (re-split)' if getattr(self.cfg, 'holdout', 'official') == 'resplit' else ''}, "
                f"{self.num_classes} classes | {self.num_clients} clients "
                f"({self.cfg.partitioner}, alpha={self.cfg.alpha}) samples/client "
                f"min={sizes.min()} mean={sizes.mean():.0f} max={sizes.max()} | "
                f"labeled={n_lab} ({100 * n_lab / sizes.sum():.1f}%)"
                + (f" | strong bank {self.strong_bank} copies ({self._bank.nbytes / 2**20:.0f} MB)"
                   if self._bank is not None else "")
                + (" | one fixed augmentation per image" if self.frozen_seed is not None else ""))

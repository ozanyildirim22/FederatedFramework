"""FedAvg as implemented in Microsoft FLUTE (``FedAvg``).

Source: https://github.com/microsoft/msrflute (MIT, archived), commit 8bfe085:
``core/strategies/fedavg.py`` (weights and server step), ``core/trainer.py: run_train_epoch`` (local
training), ``core/client.py: process_round`` (the update). Reimplemented here, not copied.
"""
from __future__ import annotations

import copy
import math
from typing import Optional

import torch
from torch.utils.data import DataLoader

from ..registry import STRATEGIES
from .algorithms import Supervised


def _full_pass(loader):
    """``loader`` with its last, smaller batch included (our training loaders drop it)."""
    if not loader.drop_last:
        return loader
    if isinstance(loader, DataLoader):
        return DataLoader(loader.dataset, batch_size=loader.batch_size, shuffle=True, drop_last=False,
                          num_workers=loader.num_workers, pin_memory=loader.pin_memory)
    loader = copy.copy(loader)                       # TensorBatches (data.augment_device: gpu)
    loader.drop_last = False
    return loader


@STRATEGIES.register("fedavg_flute")
class FedAvgFlute(Supervised):
    """FedAvg, FLUTE version. Like ``fedavg`` it trains on the labeled data only. Differences:

    * **Local training** is one shuffled pass over the client's labeled data, last smaller batch
      included, and stops early once ``desired_max_samples`` samples were used. The number of steps
      therefore depends on the client; ``strategy.local_steps`` and ``local_epochs`` are not used.
    * **Aggregation weight** = labeled samples the client trained on this round. ``fedavg`` uses the
      client's dataset size, unlabeled data included. A client without labeled data has weight 0.
    * **SGD momentum**, if any, is the classical one (``fedavg``: Nesterov).

    The server step is ``W_{t+1} = W_t - server_lr * sum_k n_k (W_t - w_k) / sum_k n_k``: the ``fedavg``
    aggregator with ``weight_by: num_samples`` (default); ``server_lr`` is 1 in FLUTE's configs.

    Not the same as FLUTE: it sends only parameters, so the BatchNorm statistics used for testing are
    whatever the last client on that worker left behind. Here they are averaged like the weights.

    Parameters
    ----------
    desired_max_samples  stop the local pass after this many samples (checked before each batch);
                         None = the whole labeled set.
    """

    def __init__(self, cfg, num_classes, desired_max_samples: Optional[int] = None, **params):
        super().__init__(cfg, num_classes, **params)
        self.desired_max_samples = None if desired_max_samples is None else int(desired_max_samples)
        if self.desired_max_samples is not None and self.desired_max_samples < 1:
            raise ValueError("fedavg_flute: desired_max_samples must be at least 1 (or empty = no limit)")

    def make_optimizer(self, model):
        c = self.cfg
        if c.optimizer == "sgd":
            return torch.optim.SGD(model.parameters(), lr=c.lr, momentum=c.momentum, weight_decay=c.weight_decay)
        return super().make_optimizer(model)

    def num_steps(self, client) -> int:
        loader = client.data.labeled
        if loader is None:
            return 0
        n = client.data.num_labeled              # len(loader.dataset) counts batches in Fast GPU mode
        return math.ceil(min(n, self.desired_max_samples or n) / loader.batch_size)

    def local_train(self, model, client, device):
        loader, steps = client.data.labeled, self.num_steps(client)
        if steps == 0:
            self.aggregation_weight = 0
            return {}
        self.prepare(model, device)
        self.on_round_start(model, client)
        self.total_steps = steps
        sums = self.optimize(model, steps, iter(_full_pass(loader)), None)
        self.on_round_end(model, client)
        self._global_params = None
        used = min(client.data.num_labeled, steps * loader.batch_size)
        self.aggregation_weight = used
        return {**self.summarize(sums, steps), "used_samples": float(used)}

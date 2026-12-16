"""FedLabel as implemented in Microsoft FLUTE (``FedLabels``).

Source: https://github.com/microsoft/msrflute (MIT, archived), commit 0e8762b0 (December 2022):
``core/strategies/fedlabels.py`` (server), ``core/trainer.py: run_train_epoch_sup`` (client),
``utils/utils.py: get_label_VAT`` (pseudo-labels), ``experiments/semisupervision`` (CIFAR-100
settings). It was ported from the code of the paper's first author, but it is older than the
ICCV 2023 paper and differs from it in several places. ``fedlabel`` follows the paper; this
strategy follows that code. Reimplemented here, not copied.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from ..registry import STRATEGIES
from .base import Strategy, round_batches


@STRATEGIES.register("fedlabel_flute")
class FedLabelFlute(Strategy):
    """FedLabel, FLUTE version.

    **Client, stage 1.** ``w_L`` = ``W_t`` + ``sup_steps`` SGD steps of cross-entropy on labeled batches.

    **Client, stage 2** (from round ``burn_in`` + 1 on). ``w_U`` starts from ``W_t`` and takes
    ``unsup_steps`` steps. Per unlabeled sample, ``W_t`` and ``w_L`` (both in eval mode) predict the
    weak view; the one whose softmax **probabilities** have the larger variance gives the
    pseudo-label (ties: ``W_t``), kept if its top probability is > ``beta``. Loss:

        mean over kept of CE(w_U(strong), y_hat)
        + lambda_kl * mean over agreeing of ratio * KL(softmax(target(weak)) || softmax(w_U(weak)))
        + l2_lambda * sum over parameter tensors of mean((w_U - W_t)^2)

    ``agreeing`` = kept samples where ``W_t`` and ``w_L`` predict the same class; ``ratio`` = smaller /
    larger variance. The KL target is always ``w_L`` (``kl_target: local``, FLUTE), or per sample the
    model that did not give the pseudo-label (``kl_target: other``, the paper's eq. 6), so that the
    discarded model's knowledge is used too. With no kept sample the step is skipped. FLUTE never
    clears the gradient between these steps, so every step also applies all earlier gradients of the
    round (``accumulate_grad``; the same as SGD with momentum 1).

    **Server**, ``merge: mean`` (FLUTE). The two models are averaged over the clients separately,
    then with each other:

        W_{t+1} = 1/2 * mean_k(w_L,k) + 1/2 * sum_k(n_k * w_U,k) / sum_k(n_k)

    with ``n_k`` = pseudo-labels the client used this round (1 if none). BatchNorm statistics are
    averaged the same way. During the burn-in ``w_U`` = ``W_t``, so a round moves the model by half
    the supervised update.

    **Server**, ``merge: sum`` (ICCV 2023 paper, Algorithm 1). Each client's two updates are added, and
    the sum has one weight:

        W_{t+1} = W_t + sum_k(r_k * (dw_L,k + dw_U,k)) / sum_k(r_k)

    with ``r_k`` = labeled samples of the client + pseudo-labels it used this round. BatchNorm
    statistics are not added (a running variance could become negative): they take the mean of the
    two updates, or ``dw_L`` alone if ``w_U`` was not trained. During the burn-in a round applies the
    full supervised update. Everything on the client is the same as with ``mean``.

    **Following the paper.** The defaults are FLUTE. ``merge: sum``, ``kl_target: other``,
    ``confidence_on: logits``, ``kl_view: strong``, ``unsup_reduction: batch``, ``lambda_kl: 1``,
    ``l2_lambda: 0``, ``burn_in: 0`` and ``accumulate_grad: false`` together give the algorithm of
    ``fedlabel`` (with the same beta and steps); only two corner cases differ: a tie in the confidence
    goes to ``W_t`` here and to ``w_L`` there, and ``fedlabel`` skips a batch with a single kept sample.

    Either way the strategy computes the step itself, so ``server.params.weight_by`` has no effect.

    FLUTE's other settings belong to the config, see ``configs/cifar10_fedlabel_flute.yaml``.

    Parameters
    ----------
    beta             pseudo-label threshold (strict ``>``).
    lambda_kl        weight of the consistency term (FLUTE ``vat_consis``).
    lambda_u         weight of the pseudo-label cross-entropy (``unsup_lamb``).
    l2_lambda        weight of the penalty that keeps ``w_U`` near ``W_t``.
    sup_steps        SGD steps on labeled data (``train_ep``); ``strategy.local_steps`` is not used.
    unsup_steps      SGD steps on unlabeled data (``unsuptrain_ep``).
    burn_in          first rounds without unlabeled training (``burnout_round``).
    accumulate_grad  True = as FLUTE; False = clear the gradient every step (normal SGD).
                     With True, ``strategy.momentum`` applies to stage 1 only.
    merge            how the server combines w_L and w_U: ``mean`` = as FLUTE, ``sum`` = as the paper.
    kl_target        model the KL term pulls w_U towards: ``local`` = always w_L, as FLUTE; ``other`` =
                     the one of W_t / w_L not chosen for the pseudo-label, as the paper.
    confidence_on    what the variance (model choice and KL ratio) is computed on: ``probs`` = softmax
                     probabilities, as FLUTE; ``logits`` = as the paper.
    kl_view          view w_U sees in the KL term: ``weak`` = as FLUTE; ``strong`` = as the paper, the
                     same forward pass as the cross-entropy. The target always sees the weak view.
    unsup_reduction  ``kept`` = as FLUTE: CE averaged over the kept, KL over the agreeing samples;
                     ``batch`` = as the paper (eq. 8-9): both summed, then divided by the batch size.
    """

    needs_global_model = True

    def __init__(self, cfg, num_classes, beta: float = 0.3, lambda_kl: float = 0.05, lambda_u: float = 1.0,
                 l2_lambda: float = 10.0, sup_steps: int = 30, unsup_steps: int = 10, burn_in: int = 50,
                 accumulate_grad: bool = True, merge: str = "mean", kl_target: str = "local",
                 confidence_on: str = "probs", kl_view: str = "weak", unsup_reduction: str = "kept", **params):
        super().__init__(cfg, num_classes, **params)
        self.beta, self.lambda_kl, self.lambda_u = float(beta), float(lambda_kl), float(lambda_u)
        self.l2_lambda = float(l2_lambda)
        self.sup_steps, self.unsup_steps, self.burn_in = int(sup_steps), int(unsup_steps), int(burn_in)
        self.accumulate_grad = bool(accumulate_grad)
        if self.accumulate_grad and cfg.optimizer != "sgd":
            raise ValueError("fedlabel_flute: accumulate_grad needs strategy.optimizer: sgd")
        for name, value, allowed in (("merge", merge, ("mean", "sum")), ("kl_target", kl_target, ("local", "other")),
                                     ("confidence_on", confidence_on, ("probs", "logits")),
                                     ("kl_view", kl_view, ("weak", "strong")),
                                     ("unsup_reduction", unsup_reduction, ("kept", "batch"))):
            if value not in allowed:
                raise ValueError(f"fedlabel_flute: unknown {name} '{value}' ({' | '.join(allowed)})")
        self.merge, self.kl_target = merge, kl_target
        self.confidence_on, self.kl_view, self.unsup_reduction = confidence_on, kl_view, unsup_reduction
        self.local_model: Optional[torch.nn.Module] = None
        self._stage2 = False
        self._reset_sums()

    # ------------------------------------------------------------ server side
    def _reset_sums(self) -> None:
        """Running sums of this round's client updates (kept on the training device)."""
        self._sum_l: Dict[str, torch.Tensor] = {}
        self._sum_u: Dict[str, torch.Tensor] = {}
        self._clients, self._weight_u = 0, 0.0
        self._sum_both: Dict[str, torch.Tensor] = {}         # merge: sum
        self._weight_both = 0.0

    def on_server_round_start(self, server, selected, rnd: int) -> None:
        super().on_server_round_start(server, selected, rnd)
        self._reset_sums()

    def on_server_round_end(self, server, updates, global_state, rnd: int) -> None:
        """Give every upload the merged step, so the aggregator's weighted mean of
        them is exactly that step, whatever its weights are."""
        if self.merge == "sum":
            step = {k: (s / self._weight_both).cpu() for k, s in self._sum_both.items()}
        else:
            step = {k: (0.5 * s / self._clients + 0.5 * self._sum_u[k] / self._weight_u).cpu()
                    for k, s in self._sum_l.items()}
        for u in updates:
            u.delta = step
        self._reset_sums()

    # ------------------------------------------------------------ client side
    def num_steps(self, client) -> int:
        return ((self.sup_steps if client.data.labeled is not None else 0)
                + (self.unsup_steps if self._unlabeled_on(client) else 0))

    def _unlabeled_on(self, client) -> bool:
        return client.data.unlabeled is not None and self.round > self.burn_in

    def make_optimizer(self, model):
        if not (self._stage2 and self.accumulate_grad):
            return super().make_optimizer(model)
        # gradients that are never cleared: step i applies g_1 + ... + g_i, which is momentum 1
        return torch.optim.SGD(model.parameters(), lr=self.cfg.lr, momentum=1.0,
                               weight_decay=self.cfg.weight_decay)

    def _sup_loss(self, model, labeled, _):
        x, y = labeled
        loss = F.cross_entropy(model(x), y.long().view(-1))
        return loss, {"loss_sup": loss.detach()}

    def _unsup_loss(self, model, _, unlabeled):
        u_w, u_s, u_true = unlabeled
        with torch.no_grad():
            s_g, s_l = self.global_model(u_w).float(), self.local_model(u_w).float()
            p_g, p_l = F.softmax(s_g, dim=1), F.softmax(s_l, dim=1)
            h_g, h_l = ((s_g.var(dim=1), s_l.var(dim=1)) if self.confidence_on == "logits"
                        else (p_g.var(dim=1), p_l.var(dim=1)))
            use_local = h_l > h_g                            # tie -> global model
            top, pseudo = torch.where(use_local[:, None], p_l, p_g).max(dim=1)
            kept = top > self.beta
            ratio = torch.minimum(h_g, h_l) / torch.maximum(h_g, h_l).clamp_min(1e-12)
            agree = kept & (p_g.argmax(dim=1) == p_l.argmax(dim=1))
        zero = u_w.new_zeros(())
        n_kept = int(kept.sum())
        logs = {"mask_rate": kept.float().mean(), "local_selected": use_local.float().mean(),
                "kl_rate": agree.float().mean(), "loss_unsup": zero, "loss_kl": zero, "loss_l2": zero,
                "_pl_correct": ((pseudo == u_true) & kept).float().sum(), "_pl_count": kept.float().sum(),
                "_used_unlabeled": float(n_kept)}
        if n_kept == 0:
            return None, logs

        per_batch, b = self.unsup_reduction == "batch", u_w.size(0)
        out_s = model(u_s[kept]).float()
        ce = F.cross_entropy(out_s, pseudo[kept], reduction="sum") / b if per_batch else \
            F.cross_entropy(out_s, pseudo[kept])
        # weak view: a forward pass of its own, as in FLUTE: BatchNorm sees the two views separately
        log_p_u = F.log_softmax(out_s if self.kl_view == "strong" else model(u_w[kept]).float(), dim=1)
        s_kl = s_l if self.kl_target == "local" else torch.where(use_local[:, None], s_g, s_l)
        kl_each = F.kl_div(log_p_u, F.log_softmax(s_kl[kept], dim=1), reduction="none", log_target=True).sum(dim=1)
        on = agree[kept].float()
        kl = (kl_each * ratio[kept] * on).sum() / (b if per_batch else on.sum().clamp_min(1.0))
        l2 = sum(F.mse_loss(p, g) for p, g in zip(model.parameters(), self.global_model.parameters()))
        logs.update(loss_unsup=ce.detach(), loss_kl=kl.detach(), loss_l2=l2.detach())
        return self.lambda_u * ce + self.lambda_kl * kl + self.l2_lambda * l2, logs

    def local_train(self, model, client, device):
        self.prepare(model, device)                          # frozen copy of W_t
        self.on_round_start(model, client)
        start = {k: v.detach().clone() for k, v in model.state_dict().items()}
        lab, unl = client.data.labeled, client.data.unlabeled
        tau = self.sup_steps if lab is not None else 0
        tau_u = self.unsup_steps if self._unlabeled_on(client) else 0
        self.total_steps = tau + tau_u
        sums: Dict[str, object] = defaultdict(float)

        # Stage 1: supervised model w_L
        self._stage2 = False
        if tau:
            self.optimize(model, tau, round_batches(lab, tau), None, self._sup_loss, sums)
        after_l = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # Stage 2: semi-supervised model w_U, again from W_t
        after_u = start
        if tau_u:
            self.local_model = copy.deepcopy(model).eval()
            for p in self.local_model.parameters():
                p.requires_grad_(False)
            model.load_state_dict(start)
            self._stage2 = True
            self.optimize(model, tau_u, None, round_batches(unl, tau_u), self._unsup_loss, sums)
            self._stage2 = False
            after_u = {k: v.detach() for k, v in model.state_dict().items()}

        # Upload: both models (here: added to the server's running sums)
        used_u = float(sums.pop("_used_unlabeled", 0.0))
        if self.merge == "sum":
            weight = max(1.0, float(client.data.num_labeled) + used_u)
            merged = self._add_sum(model, start, after_l, after_u, weight, trained_u=used_u > 0)
        else:
            weight = max(1.0, used_u)
            merged = self._add_mean(start, after_l, after_u, weight)
        self.aggregation_weight = weight
        model.load_state_dict(merged)
        self.on_round_end(model, client)
        self.global_model, self.local_model, self._global_params = None, None, None

        metrics = self.summarize(sums, {"loss_sup": tau, "loss_prox": tau + tau_u, "": tau_u})
        metrics["used_samples"] = float(client.data.num_labeled) + used_u
        metrics["loss"] = (metrics.get("loss_sup", 0.0) + self.lambda_u * metrics.get("loss_unsup", 0.0)
                           + self.lambda_kl * metrics.get("loss_kl", 0.0)
                           + self.l2_lambda * metrics.get("loss_l2", 0.0))
        return metrics

    def _add_mean(self, start, after_l, after_u, n_k: float) -> Dict[str, torch.Tensor]:
        """``merge: mean``: add the client's two updates to their separate sums."""
        merged = dict(start)
        for k, v0 in start.items():
            if v0.is_floating_point():
                d_l, d_u = after_l[k] - v0, after_u[k] - v0
                self._sum_l[k] = self._sum_l.get(k, 0.0) + d_l
                self._sum_u[k] = self._sum_u.get(k, 0.0) + n_k * d_u
                merged[k] = v0 + 0.5 * (d_l + d_u)
        self._clients += 1
        self._weight_u += n_k
        return merged

    def _add_sum(self, model, start, after_l, after_u, r_k: float, trained_u: bool) -> Dict[str, torch.Tensor]:
        """``merge: sum``: add ``r_k * (dw_L + dw_U)``; BatchNorm statistics are averaged instead."""
        params = {k for k, _ in model.named_parameters()}
        merged = dict(start)
        for k, v0 in start.items():
            if v0.is_floating_point():
                d_l, d_u = after_l[k] - v0, after_u[k] - v0
                if k in params:
                    d = d_l + d_u
                else:
                    d = 0.5 * (d_l + d_u) if trained_u else d_l
                self._sum_both[k] = self._sum_both.get(k, 0.0) + r_k * d
                merged[k] = v0 + d
        self._weight_both += r_k
        return merged

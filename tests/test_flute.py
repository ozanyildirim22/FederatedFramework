"""fedlabel_flute (Microsoft FLUTE's FedLabels), data.freeze_aug and zero_init_residual."""
import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ssfl import STRATEGIES, Experiment, ExperimentConfig
from ssfl.config import ModelConfig, StrategyConfig, apply_overrides
from ssfl.models import build_model

CPU = torch.device("cpu")


def cfg_for(tmp_path, **over) -> ExperimentConfig:
    raw = {
        "name": "flute", "device": "cpu", "output_dir": str(tmp_path),
        "data": {"dataset": "synthetic", "batch_size": 8, "unlabeled_batch_ratio": 1, "labeled_ratio": 0.2},
        "model": {"name": "simple_cnn", "norm": "bn", "params": {"width": 8}},
        "strategy": {"name": "fedlabel_flute", "lr": 0.01, "momentum": 0.0, "weight_decay": 0.0, "grad_clip": None,
                     "params": {"beta": 0.0, "sup_steps": 3, "unsup_steps": 2, "burn_in": 0}},
        "server": {"rounds": 2, "num_clients": 4, "client_fraction": 0.75},
    }
    return ExperimentConfig.from_dict(apply_overrides(raw, over))


class Fixed(nn.Module):
    """Returns the given logits, whatever the input."""

    def __init__(self, out):
        super().__init__()
        self.out = nn.Parameter(out)

    def forward(self, x):
        return self.out[: len(x)]


class Table(nn.Module):
    """Logits looked up by the input value, so the weak and strong views can differ."""

    def __init__(self, rows):
        super().__init__()
        self.rows = nn.Parameter(rows)

    def forward(self, x):
        return self.rows[x.long().view(-1)]


def _flute_loss(w_global, w_local, student_weak, student_strong, beta, lam):
    """FLUTE's get_label_VAT + loss, written as its per-sample loop (reference for the test)."""
    pg, pl = F.softmax(w_global, 1), F.softmax(w_local, 1)
    labels, idx, var = [], [], []
    for i in range(len(pg)):
        vg, vl = pg[i].var(), pl[i].var()
        if vg >= vl and pg[i].max() > beta:
            labels.append(pg[i].argmax()), idx.append(i), var.append(vl / vg)
        if vg < vl and pl[i].max() > beta:
            labels.append(pl[i].argmax()), idx.append(i), var.append(vg / vl)
    ce = F.cross_entropy(student_strong[idx], torch.stack(labels))
    kl = F.kl_div(F.log_softmax(student_weak[idx], 1), F.log_softmax(w_local[idx], 1),
                  reduction="none", log_target=True)
    agree = [j for j, i in enumerate(idx) if pg[i].argmax() == pl[i].argmax()]
    consist = sum((kl[j] * var[j]).sum() for j in agree) / len(agree)
    return ce + lam * consist, len(idx), len(agree)


def test_unsup_loss_matches_flute_reference():
    torch.manual_seed(3)
    G = torch.tensor([[5., 0, 0], [0, 3., 0], [.1, 0, 0], [0, 0, 6.], [2., 0, 0]])
    L = torch.tensor([[4., 0, 0], [0, 9., 0], [0, 0, .1], [8., 0, 0], [2., 0, 0]])      # last row: a tie
    rows = torch.randn(10, 3)                                        # 0-4 weak view, 5-9 strong view
    s = STRATEGIES.build("fedlabel_flute", StrategyConfig(), 3, beta=0.6, lambda_kl=0.05, l2_lambda=10.0)
    student = Table(rows)
    weak, strong = torch.arange(5.).view(-1, 1), torch.arange(5., 10.).view(-1, 1)
    s.global_model, s.local_model = Fixed(G), Fixed(L)
    s.l2_lambda = 0.0                                                # the fixed "models" have other shapes
    s.global_model.parameters = lambda recurse=True: iter([rows.clone()])
    loss, logs = s._unsup_loss(student, None, (weak, strong, torch.tensor([0, 1, 0, 2, 0])))
    expect, n_kept, n_agree = _flute_loss(G, L, rows[:5], rows[5:], 0.6, 0.05)
    assert torch.allclose(loss, expect)
    assert n_kept == 4 and float(logs["_used_unlabeled"]) == 4 and float(logs["mask_rate"]) == pytest.approx(0.8)
    assert n_agree == 3 and float(logs["kl_rate"]) == pytest.approx(0.6)


def test_kl_target_other_is_the_model_not_chosen_for_the_pseudo_label():
    """Paper eq. 6: KL(s(w_U) , s(discarded model)), checked sample by sample."""
    torch.manual_seed(3)
    #                 global chosen  local chosen  disagree      local chosen  tie (global chosen)
    G = torch.tensor([[5., 0, 0], [0, 3., 0], [0, 0, 6.], [1.5, 0, 0], [2., 0, .5]])
    L = torch.tensor([[2., 1, 0], [0, 9., 1], [8., 0, 0], [4.0, 1, 0], [2., .5, 0]])
    rows = torch.randn(10, 3)
    weak, strong = torch.arange(5.).view(-1, 1), torch.arange(5., 10.).view(-1, 1)

    def run(target):
        s = STRATEGIES.build("fedlabel_flute", StrategyConfig(), 3, beta=0.5, lambda_kl=1.0, l2_lambda=0.0,
                             kl_target=target)
        s.global_model, s.local_model, student = Fixed(G), Fixed(L), Table(rows)
        s.global_model.parameters = lambda recurse=True: iter([rows.clone()])
        loss, logs = s._unsup_loss(student, None, (weak, strong, torch.tensor([0, 1, 0, 0, 0])))
        loss.backward()
        return loss.detach(), logs, student.rows.grad

    pg, pl, q = F.softmax(G, 1), F.softmax(L, 1), F.softmax(rows[:5], 1)
    expect = {"local": [], "other": []}
    chose_local = []
    for i in range(5):
        vg, vl = pg[i].var(), pl[i].var()
        chose_local.append(bool(vl > vg))
        if pg[i].argmax() != pl[i].argmax():
            continue
        ratio = min(vg, vl) / max(vg, vl)
        for name, t in (("local", pl[i]), ("other", pg[i] if vl > vg else pl[i])):
            expect[name].append(ratio * (t * (t.log() - q[i].log())).sum())
    assert chose_local == [False, True, True, True, False] and len(expect["other"]) == 4
    (loss_l, logs_l, _), (loss_o, logs_o, grad_o) = run("local"), run("other")
    assert torch.allclose(logs_l["loss_kl"], torch.stack(expect["local"]).mean(), atol=1e-6)
    assert torch.allclose(logs_o["loss_kl"], torch.stack(expect["other"]).mean(), atol=1e-6)
    assert not torch.allclose(logs_l["loss_kl"], logs_o["loss_kl"])
    assert grad_o[:5].abs().sum() > 0                                # the KL term trains the student
    for k in logs_l:                                                 # only the KL term changes
        if k != "loss_kl":
            assert torch.allclose(torch.as_tensor(logs_l[k]), torch.as_tensor(logs_o[k])), k
    assert torch.allclose(loss_o - loss_l, logs_o["loss_kl"] - logs_l["loss_kl"], atol=1e-6)


@pytest.mark.parametrize("merge", ["mean", "sum"])
def test_kl_target_defaults_to_flute_and_changes_training(tmp_path, merge):
    build = lambda **kw: STRATEGIES.build("fedlabel_flute", StrategyConfig(), 3, **kw)
    assert build().kl_target == "local" and build(kl_target="other").kl_target == "other"
    with pytest.raises(ValueError, match="kl_target"):
        build(kl_target="global")

    def final(sub, **over):
        exp = Experiment(cfg_for(tmp_path / sub, **{"strategy.params.merge": merge, "strategy.lr": 0.05,
                                                    "strategy.params.lambda_kl": 1.0, **over}), verbose=False)
        exp.run()
        return exp.server.global_state
    default, local, other = final("a"), final("b", **{"strategy.params.kl_target": "local"}), \
        final("c", **{"strategy.params.kl_target": "other"})
    assert all(torch.equal(default[k], local[k]) for k in default)
    assert any(not torch.equal(local[k], other[k]) for k in local)
    assert all(torch.isfinite(v).all() for v in other.values() if v.is_floating_point())


#: every option of fedlabel_flute set to the paper
PAPER = {"merge": "sum", "kl_target": "other", "confidence_on": "logits", "kl_view": "strong",
         "unsup_reduction": "batch", "lambda_kl": 1.0, "l2_lambda": 0.0, "burn_in": 0, "accumulate_grad": False}


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_paper_options_give_the_loss_of_fedlabel(beta):
    torch.manual_seed(1)
    n, k = 64, 4
    G, rows = 2 * torch.randn(n, k), torch.randn(2 * n, k)           # rows: weak view, then strong view
    L = G + 1.5 * torch.randn(n, k)                                  # the two models often agree
    weak, strong = torch.arange(float(n)).view(-1, 1), torch.arange(float(n), 2. * n).view(-1, 1)
    y = torch.randint(k, (n,))

    def run(name, **params):
        s = STRATEGIES.build(name, StrategyConfig(), k, beta=beta, **params)
        s.global_model, s.local_model, student = Fixed(G), Fixed(L), Table(rows.clone())
        if name == "fedlabel_flute":
            s.global_model.parameters = lambda recurse=True: iter([rows.clone()])
        loss, logs = s._unsup_loss(student, None, (weak, strong, y))
        loss.backward()
        return loss.detach(), logs, student.rows.grad
    (a, la, ga), (b, lb, gb) = run("fedlabel_flute", **PAPER), run("fedlabel", lambda0=1.0)
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(ga, gb, atol=1e-7)
    for key in ("loss_unsup", "loss_kl", "mask_rate", "local_selected", "kl_rate", "_pl_correct", "_used_unlabeled"):
        assert float(la[key]) == pytest.approx(float(lb[key]), abs=1e-5), key
    assert 0 < float(la["kl_rate"]) < float(la["mask_rate"]) and 0 < float(la["local_selected"]) < 1
    assert (float(la["mask_rate"]) < 1) == (beta > 0)
    assert ga[:n].abs().sum() == 0                                   # the student never sees the weak view
    for key, flute in (("confidence_on", "probs"), ("kl_view", "weak"), ("unsup_reduction", "kept"),
                       ("kl_target", "local")):                      # each option matters
        assert not torch.allclose(run("fedlabel_flute", **{**PAPER, key: flute})[0], b, atol=1e-5), key


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_paper_options_train_the_same_model_as_fedlabel(tmp_path, device):
    """Two rounds only: later the rounding differences (~1e-7) grow by themselves, as they also do
    between two ``fedlabel`` runs whose initial weights differ by 1e-7."""
    def final(sub, name, params):
        cfg = cfg_for(tmp_path / sub, **{"strategy.lr": 0.05, "server.rounds": 2, "data.augment_device": device})
        cfg.strategy.name = name
        cfg.strategy.params = {"beta": 0.0, "sup_steps": 5, "unsup_steps": 3, **params}
        exp = Experiment(cfg, verbose=False)
        hist = exp.run()
        return exp.server.global_state, hist[-1]
    (a, ha), (b, hb) = final("a", "fedlabel_flute", PAPER), final("b", "fedlabel", {"lambda0": 1.0})
    assert ha["train_kl_rate"] > 0
    for key in a:
        assert torch.allclose(a[key].float(), b[key].float(), atol=1e-5), key
    assert ha["test_acc"] == pytest.approx(hb["test_acc"], abs=1e-6)
    flute, _ = final("c", "fedlabel_flute", {"burn_in": 0})
    assert any(not torch.allclose(a[key].float(), flute[key].float(), atol=1e-5) for key in a)


@pytest.mark.parametrize("name,flute", [("confidence_on", "probs"), ("kl_view", "weak"), ("unsup_reduction", "kept")])
def test_new_options_default_to_flute_and_reject_other_values(name, flute):
    assert getattr(STRATEGIES.build("fedlabel_flute", StrategyConfig(), 3), name) == flute
    with pytest.raises(ValueError, match=name):
        STRATEGIES.build("fedlabel_flute", StrategyConfig(), 3, **{name: "other_value"})


def test_l2_penalty_is_sum_of_per_tensor_means():
    s = STRATEGIES.build("fedlabel_flute", StrategyConfig(), 3, beta=0.0, l2_lambda=10.0)
    s.global_model = nn.Linear(4, 3)
    s.local_model = copy.deepcopy(s.global_model)
    student = copy.deepcopy(s.global_model)
    with torch.no_grad():
        student.weight += 0.1
        student.bias += 0.2
    x = torch.randn(6, 4)
    _, logs = s._unsup_loss(student, None, (x, x, torch.zeros(6, dtype=torch.long)))
    assert float(logs["loss_l2"]) == pytest.approx(0.1 ** 2 + 0.2 ** 2, rel=1e-4)


def test_accumulated_gradients_equal_never_calling_zero_grad():
    """accumulate_grad is implemented as momentum 1: compare it with a loop without zero_grad()."""
    torch.manual_seed(0)
    xs, ys = [torch.randn(5, 4) for _ in range(4)], [torch.randint(3, (5,)) for _ in range(4)]
    for accumulate in (True, False):
        s = STRATEGIES.build("fedlabel_flute", StrategyConfig(lr=0.1, momentum=0.0, weight_decay=0.0, grad_clip=None),
                             3, accumulate_grad=accumulate)
        model = nn.Linear(4, 3)
        ref = copy.deepcopy(model)
        s._stage2 = True
        s.optimize(model, 4, iter(zip(xs, ys)), None, lambda m, b, _: (F.cross_entropy(m(b[0]), b[1]), {}))
        opt = torch.optim.SGD(ref.parameters(), lr=0.1)
        for x, y in zip(xs, ys):
            if not accumulate:
                opt.zero_grad()
            F.cross_entropy(ref(x), y).backward()
            opt.step()
        assert torch.allclose(model.weight, ref.weight, atol=1e-6)


@pytest.mark.parametrize("aggregator", ["fedavg", "fedmedian"])
def test_server_averages_the_two_models_separately(tmp_path, aggregator):
    """W_{t+1} = mean(w_L)/2 + pseudo-label-weighted mean(w_U)/2, BatchNorm statistics included."""
    exp = Experiment(cfg_for(tmp_path, **{"server.aggregator": aggregator, "strategy.params.beta": 0.25,
                                          "strategy.lr": 0.1, "strategy.params.sup_steps": 10}), verbose=False)
    s, states, orig = exp.strategy, [], exp.strategy.optimize
    w0 = {k: v.clone() for k, v in exp.server.global_state.items()}

    def spy(m, steps, lab_it, unl_it, loss_fn=None, sums=None):
        start = {k: v.clone() for k, v in m.state_dict().items()}
        assert all(torch.equal(start[k], w0[k]) for k in w0)          # both stages start from W_t
        out = orig(m, steps, lab_it, unl_it, loss_fn, sums)
        states.append(({k: v.clone() for k, v in m.state_dict().items()}, float(sums.get("_used_unlabeled", 0))))
        return out
    s.optimize = spy
    exp.run_round(1)
    sup, unsup = states[0::2], states[1::2]
    assert len(sup) == len(unsup) == 3
    n = torch.tensor([max(1.0, u) for _, u in unsup])
    assert len(set(n.tolist())) > 1                                  # the weights really differ
    for k, v in exp.server.global_state.items():
        if v.is_floating_point():
            mean_l = sum(st[k] for st, _ in sup) / 3
            mean_u = sum(w * st[k] for w, (st, _) in zip(n / n.sum(), unsup))
            assert torch.allclose(v, 0.5 * mean_l + 0.5 * mean_u, atol=1e-5), k


def _round_with_stage_states(exp):
    """Run round 1; return W_0 and the model after every local stage, with its pseudo-label count."""
    s, states, orig = exp.strategy, [], exp.strategy.optimize
    w0 = {k: v.clone() for k, v in exp.server.global_state.items()}

    def spy(m, steps, lab_it, unl_it, loss_fn=None, sums=None):
        out = orig(m, steps, lab_it, unl_it, loss_fn, sums)
        states.append(({k: v.clone() for k, v in m.state_dict().items()}, float(sums.get("_used_unlabeled", 0))))
        return out
    s.optimize = spy
    exp.run_round(1)
    return w0, states


@pytest.mark.parametrize("aggregator", ["fedavg", "fedmedian"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_merge_sum_adds_the_two_updates_as_in_the_paper(tmp_path, aggregator, device):
    """W_{t+1} = W_t + sum_k r_k (dw_L + dw_U) / sum_k r_k; BatchNorm statistics take the mean of the two."""
    exp = Experiment(cfg_for(tmp_path, **{"server.aggregator": aggregator, "strategy.params.beta": 0.25,
                                          "strategy.lr": 0.1, "strategy.params.sup_steps": 10,
                                          "data.augment_device": device, "strategy.params.merge": "sum"}),
                     verbose=False)
    picked, train = [], exp.strategy.local_train
    exp.strategy.local_train = lambda m, c, d: (picked.append(c.data.num_labeled), train(m, c, d))[1]
    w0, states = _round_with_stage_states(exp)
    sup, unsup = [st for st, _ in states[0::2]], states[1::2]
    assert len(sup) == len(unsup) == len(picked) == 3
    r = torch.tensor([n_l + used for n_l, (_, used) in zip(picked, unsup)])
    assert any(used > 0 for _, used in unsup) and len(set(r.tolist())) > 1        # the weights really differ
    params = {k for k, _ in exp.server.model.named_parameters()}
    assert any(k not in params and v.is_floating_point() for k, v in w0.items())   # BatchNorm statistics exist
    for k, v in exp.server.global_state.items():
        if v.is_floating_point():
            step = 0.0
            for w, a, (b, used) in zip(r / r.sum(), sup, unsup):
                # a client without any pseudo-label has w_U = W_t: its statistics come from w_L alone
                scale = 1.0 if k in params or used == 0 else 0.5
                step = step + w * scale * ((a[k] - w0[k]) + (b[k] - w0[k]))
            assert torch.allclose(v, w0[k] + step, atol=1e-5), k


@pytest.mark.parametrize("over", [{"strategy.params.burn_in": 1}, {"strategy.params.beta": 1.0}])
def test_merge_sum_without_unlabeled_training_is_the_full_supervised_update(tmp_path, over):
    """Burn-in, or no pseudo-label kept: plain FedAvg of w_L (``mean`` moves only half as far)."""
    exp = Experiment(cfg_for(tmp_path, **{"server.client_fraction": 1.0, "strategy.params.merge": "sum", **over}),
                     verbose=False)
    n = torch.tensor([float(c.data.num_labeled) for c in exp.clients])
    order, train = [], exp.strategy.local_train
    exp.strategy.local_train = lambda m, c, d: (order.append(float(c.data.num_labeled)), train(m, c, d))[1]
    _, states = _round_with_stage_states(exp)
    sup = states if "strategy.params.burn_in" in over else states[0::2]
    assert len(sup) == 4 and sorted(order) == sorted(n.tolist())
    for k, v in exp.server.global_state.items():
        if v.is_floating_point():
            assert torch.allclose(v, sum(w * st[k] for w, (st, _) in zip(order, sup)) / n.sum(), atol=1e-5), k


def test_merge_defaults_to_flute_and_rejects_other_values(tmp_path):
    build = lambda **kw: STRATEGIES.build("fedlabel_flute", StrategyConfig(), 3, **kw)
    assert build().merge == "mean" and build(merge="sum").merge == "sum"
    with pytest.raises(ValueError, match="merge"):
        build(merge="average")

    def final(sub, **over):
        exp = Experiment(cfg_for(tmp_path / sub, **over), verbose=False)
        exp.run()
        return exp.server.global_state
    default, mean, both = final("a"), final("b", **{"strategy.params.merge": "mean"}), \
        final("c", **{"strategy.params.merge": "sum"})
    assert all(torch.equal(default[k], mean[k]) for k in default)
    assert any(not torch.equal(mean[k], both[k]) for k in mean)
    assert all((v > 0).all() for k, v in both.items() if k.endswith("running_var"))


def test_burn_in_trains_on_labeled_data_only(tmp_path):
    exp = Experiment(cfg_for(tmp_path, **{"strategy.params.burn_in": 1}), verbose=False)
    hist = exp.run()
    assert "train_mask_rate" not in hist[0] and hist[1]["train_mask_rate"] == 1.0
    assert exp.strategy._sum_l == {} and exp.strategy.local_model is None      # nothing kept between rounds


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_used_samples_counts_samples_not_batches(tmp_path, device):
    exp = Experiment(cfg_for(tmp_path, **{"strategy.params.beta": 1.0, "server.client_fraction": 1.0,
                                          "data.augment_device": device}), verbose=False)
    rec = exp.run_round(1)                                           # beta = 1: no pseudo-label is kept
    labeled = [c.data.num_labeled for c in exp.clients]
    assert rec["train_used_samples"] == pytest.approx(sum(labeled) / len(labeled))


def test_no_confident_sample_keeps_the_global_model(tmp_path):
    """beta = 1 keeps nothing: the round is half of the supervised update."""
    hist = Experiment(cfg_for(tmp_path, **{"strategy.params.beta": 1.0}), verbose=False).run()
    assert hist[-1]["train_mask_rate"] == 0 and "test_acc" in hist[-1]


@pytest.mark.parametrize("merge", ["mean", "sum"])
def test_resume_continues_the_same_run(tmp_path, merge):
    from ssfl.experiment import Experiment as E
    over = {"server.rounds": 3, "data.freeze_aug": True, "data.augment_device": "gpu", "data.aug_policy": "standard",
            "strategy.params.merge": merge}
    full = E(cfg_for(tmp_path / "a", **over), verbose=False)
    full.run()
    part = E(cfg_for(tmp_path / "b", **over), verbose=False, callbacks=[lambda r, rec, e: e.request_pause()])
    part.run()
    rest = E.resume(part.out_dir, verbose=False)
    rest.run()
    for k, v in full.server.global_state.items():
        assert torch.allclose(v.float(), rest.server.global_state[k].float(), atol=1e-6), k


# ------------------------------------------------------------------ data.freeze_aug
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_frozen_views_are_the_same_every_time(device):
    from ssfl.config import DataConfig
    from ssfl.data.manager import DataManager

    def manager(freeze):
        return DataManager(DataConfig(dataset="synthetic", num_workers=0, aug_policy="standard", batch_size=8,
                                      augment_device=device, freeze_aug=freeze), 2, seed=5)

    def views(dm, idx):
        unl = dm.client_data(0).unlabeled
        if device == "gpu":
            return unl._batch(unl.indices[idx])[:2]
        items = [unl.dataset[i] for i in idx]
        return torch.stack([a for a, _, _ in items]), torch.stack([b for _, b, _ in items])
    idx = list(range(8))
    dm = manager(True)
    torch.manual_seed(1)
    before = torch.get_rng_state()
    w1, s1 = views(dm, idx)
    assert torch.equal(before, torch.get_rng_state())                # training random stream untouched
    torch.manual_seed(2)
    w2, s2 = views(dm, idx)
    w3, s3 = views(manager(True), idx)                               # a rebuilt (resumed) run
    for a, b, c in ((w1, w2, w3), (s1, s2, s3)):
        assert torch.equal(a, b) and torch.equal(a, c)
    assert not torch.equal(w1, s1)
    assert len({tuple(x.flatten().tolist()) for x in w1}) == 8
    dm = manager(False)                                              # default: new views every step
    assert not torch.equal(views(dm, idx)[0], views(dm, idx)[0])


@pytest.mark.parametrize("over", [{"data.strong_bank": 2}, {"data.cutout": True}])
def test_freeze_aug_rejects_conflicting_options(tmp_path, over):
    with pytest.raises(ValueError, match="freeze_aug"):
        Experiment(cfg_for(tmp_path, **{"data.freeze_aug": True, "data.augment_device": "gpu", **over}), verbose=False)


# ------------------------------------------------------------------ preset, grid, model init
def test_zero_init_residual_is_on_unless_switched_off():
    def n2(params):
        torch.manual_seed(0)
        return build_model(ModelConfig(name="resnet18", norm="bn", params={"width": 8, **params}), 10, 3).layers[0].n2.weight
    assert float(n2({}).abs().sum()) == 0
    assert torch.equal(n2({"zero_init_residual": False}), torch.ones(8))


def test_flute_preset_and_grid():
    from ssfl.grid import expand_grid
    cfg = ExperimentConfig.from_yaml("configs/cifar10_fedlabel_flute.yaml")
    assert (cfg.strategy.lr, cfg.strategy.momentum, cfg.strategy.weight_decay) == (0.003, 0.0, 0.0)
    assert cfg.strategy.grad_clip is None and cfg.data.batch_size == 64 and cfg.model.norm == "bn"
    assert (cfg.data.holdout, cfg.data.val_ratio, cfg.data.test_ratio) == ("resplit", 0.05, 0.15)
    STRATEGIES.build(cfg.strategy.name, cfg.strategy, 10, **cfg.strategy.params)
    runs = expand_grid("configs/grids/flute.yaml")
    assert [c.strategy.name for _, c in runs] == ["fedlabel_flute"] * 2 + ["fedavg"] * 4
    assert len({n for n, _ in runs}) == 6
    for _, c in runs:
        assert c.data.freeze_aug and c.data.augment_device == "gpu" and c.strategy.local_steps == 30
        assert c.model.params == {"zero_init_residual": False}
    assert runs[0][1].strategy.params == cfg.strategy.params
    assert {c.data.partitioner for _, c in runs} == {cfg.data.partitioner} == {"dirichlet_hsu"}
    assert all(n.endswith("_flute_hsu") for n, _ in runs)           # not mixed up with the old split


def test_paper_mean_preset_changes_only_the_algorithm_options():
    cfg = ExperimentConfig.from_yaml("configs/cifar10_fedlabel_flute_paper_mean.yaml")
    flute = ExperimentConfig.from_yaml("configs/cifar10_fedlabel_flute.yaml")
    assert cfg.strategy.params == {"beta": 0.3, "lambda_u": 1.0, "sup_steps": 30, "unsup_steps": 10,
                                   **PAPER, "merge": "mean"}
    STRATEGIES.build(cfg.strategy.name, cfg.strategy, 10, **cfg.strategy.params)
    assert (cfg.data.augment_device, cfg.strategy.precision, cfg.server.rounds) == ("gpu", "bf16", 800)
    cfg.data.augment_device, flute.data.augment_device = "gpu", "gpu"
    assert cfg.data == flute.data and cfg.model == flute.model
    assert (cfg.strategy.lr, cfg.strategy.momentum) == (flute.strategy.lr, flute.strategy.momentum)


def test_paper_fedlabel_is_unchanged():
    s = STRATEGIES.build("fedlabel", StrategyConfig(), 10)
    assert type(s).__name__ == "FedLabel" and s.beta == 0.5 and s.unsup_reduction == "batch"


# ------------------------------------------------------------------ fedavg_flute
def _avg_cfg(tmp_path, **over):
    return cfg_for(tmp_path, **{"strategy.name": "fedavg_flute", "strategy.params": {}, **over})


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("limit", [None, 10])
def test_fedavg_flute_one_pass_weighted_by_samples_used(tmp_path, device, limit):
    """Same round as FLUTE's run_train_epoch (local pass) + FedAvg.combine_payloads (server)."""
    exp = Experiment(_avg_cfg(tmp_path, **{"strategy.params.desired_max_samples": limit, "strategy.local_steps": 99,
                                           "strategy.momentum": 0.9, "data.augment_device": device}), verbose=False)
    s, orig, clients = exp.strategy, exp.strategy.optimize, []
    w0 = copy.deepcopy(exp.server.global_state)

    def spy(m, steps, lab_it, unl_it, loss_fn=None, sums=None):
        batches = list(lab_it)                                       # what a full pass gives
        assert unl_it is None
        ref = copy.deepcopy(m).train()
        opt = torch.optim.SGD(ref.parameters(), lr=0.01, momentum=0.9)
        used = 0
        for x, y in batches:                                         # FLUTE's loop
            if limit is not None and used >= limit:
                break
            opt.zero_grad()
            F.cross_entropy(ref(x), y.long().view(-1)).backward()
            opt.step()
            used += len(x)
        clients.append((ref.state_dict(), used, sum(len(x) for x, _ in batches)))
        return orig(m, steps, iter(batches), unl_it, loss_fn, sums)
    s.optimize = spy
    rec = exp.run_round(1)
    sizes = [c.data.num_labeled for c in exp.server.clients]
    assert len(clients) == 3 and all(n in sizes for _, _, n in clients)      # last small batch included
    assert any(n % 8 for _, _, n in clients)
    used = torch.tensor([float(u) for _, u, _ in clients])
    assert rec["train_used_samples"] == pytest.approx(float(used.mean()))
    for k, v in exp.server.global_state.items():
        if v.is_floating_point():
            pseudo = sum(n * (w0[k] - st[k]) for n, (st, _, _) in zip(used, clients)) / used.sum()
            assert torch.allclose(v, w0[k] - pseudo, atol=1e-5), k


def test_fedavg_flute_client_without_labels_has_no_weight(tmp_path):
    exp = Experiment(_avg_cfg(tmp_path, **{"server.client_fraction": 1.0}), verbose=False)
    exp.server.clients[0].data.labeled = None
    seen, orig = [], exp.server.aggregate
    exp.server.aggregate = lambda ups: (seen.extend(ups), orig(ups))
    exp.run_round(1)
    assert seen[0].num_samples == 0 and all(float(d.abs().sum()) == 0 for d in seen[0].delta.values())
    assert all(u.num_samples == u.num_labeled > 0 for u in seen[1:])


def test_fedavg_flute_options(tmp_path):
    from ssfl import gui
    assert "fedavg_flute" in gui.ALGO_ORDER and "fedavg_flute" in gui.ALGO_INFO
    with pytest.raises(ValueError, match="desired_max_samples"):
        STRATEGIES.build("fedavg_flute", StrategyConfig(), 3, desired_max_samples=0)
    assert "test_acc" in Experiment(_avg_cfg(tmp_path), verbose=False).run()[-1]

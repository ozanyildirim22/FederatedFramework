"""Hsu et al. client-wise Dirichlet partitioners (``dirichlet_hsu``, ``dirichlet_hsu_prior``)."""
import numpy as np
import pytest

from ssfl import PARTITIONERS, Experiment, ExperimentConfig
from ssfl.data.partition import dirichlet_partition

NAMES = ["dirichlet_hsu", "dirichlet_hsu_prior"]


def _skew(parts, labels):
    """Mean share of each client's largest class."""
    return np.mean([np.bincount(labels[p]).max() / len(p) for p in parts])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("labels", [
    np.repeat(np.arange(10), 500),                                    # balanced (CIFAR-like)
    np.repeat(np.arange(11), [1950, 1390, 1360, 1170, 3560, 3920, 6160, 3820, 3600, 3560, 1060]),
], ids=["balanced", "imbalanced"])                                    # imbalanced (OrganAMNIST-like)
@pytest.mark.parametrize("num_clients", [10, 100])
@pytest.mark.parametrize("alpha", [0.1, 1.0])
def test_hsu_partition_is_an_equal_size_partition(name, labels, num_clients, alpha):
    parts = PARTITIONERS.get(name)(labels, num_clients, np.random.default_rng(0), alpha=alpha)
    allidx = np.concatenate(parts)
    assert len(parts) == num_clients
    assert len(allidx) == len(labels) and len(np.unique(allidx)) == len(labels)   # disjoint, complete
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1                                            # equal sizes


@pytest.mark.parametrize("name", NAMES)
def test_hsu_partition_is_deterministic(name):
    labels = np.repeat(np.arange(10), 300)
    a = PARTITIONERS.get(name)(labels, 20, np.random.default_rng(7), alpha=0.1)
    b = PARTITIONERS.get(name)(labels, 20, np.random.default_rng(7), alpha=0.1)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_hsu_skew_follows_alpha():
    labels = np.repeat(np.arange(10), 5000)
    rng = lambda: np.random.default_rng(42)
    hsu = {a: _skew(PARTITIONERS.get("dirichlet_hsu")(labels, 100, rng(), alpha=a), labels) for a in (0.1, 1.0)}
    pri = {a: _skew(PARTITIONERS.get("dirichlet_hsu_prior")(labels, 100, rng(), alpha=a), labels) for a in (0.1, 1.0)}
    ours = {a: _skew(dirichlet_partition(labels, 100, rng(), alpha=a), labels) for a in (0.1, 1.0)}
    assert hsu[0.1] > hsu[1.0] and pri[0.1] > pri[1.0]
    assert pri[1.0] > hsu[1.0] + 0.2                 # Dir(alpha * p) is far more skewed
    assert abs(hsu[1.0] - ours[1.0]) < 0.1           # same concentration per class as `dirichlet`


def test_default_partitioner_is_unchanged():
    assert ExperimentConfig().data.partitioner == "dirichlet"
    assert "dirichlet" in PARTITIONERS.names()


@pytest.mark.parametrize("name", NAMES)
def test_experiment_runs_with_hsu_partition(tmp_path, name):
    from ssfl.config import apply_overrides
    raw = {"name": "t", "device": "cpu", "output_dir": str(tmp_path),
           "data": {"dataset": "synthetic", "batch_size": 8, "labeled_ratio": 0.2,
                    "partitioner": name, "alpha": 0.1},
           "model": {"name": "simple_cnn", "params": {"width": 8}},
           "strategy": {"name": "fedavg", "local_steps": 2},
           "server": {"rounds": 2, "num_clients": 4, "client_fraction": 0.5}}
    exp = Experiment(ExperimentConfig.from_dict(apply_overrides(raw, {})))
    sizes = [len(p) for p in exp.data.partitions]
    assert max(sizes) - min(sizes) <= 1
    exp.run()


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("num_clients,counts", [
    (100, np.full(10, 5000)),                                                       # CIFAR-like
    (10, np.array([1950, 1390, 1360, 1170, 3560, 3920, 6160, 3820, 3600, 3560, 1060])),  # Organ-like
], ids=["cifar", "organ"])
@pytest.mark.parametrize("alpha", [0.1, 1.0])
def test_hsu_assignment_has_no_order_bias(prior, num_clients, counts, alpha):
    """Balanced assignment: the deviation of a client's classes from its own Dirichlet draw
    must not grow with its position. Filling clients one after another gave the last 10 % of
    the clients a deviation of ~1.3-1.9 (L1) against ~0.05-0.2 for the first 10 %."""
    from ssfl.data.partition import _hsu_counts
    conc = alpha * counts / counts.sum() if prior else np.full(len(counts), alpha)
    first, last = [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        q = rng.dirichlet(conc, size=num_clients)
        sizes = np.full(num_clients, counts.sum() // num_clients)
        sizes[: counts.sum() % num_clients] += 1
        a = _hsu_counts(counts, sizes, q, rng)
        assert (a.sum(1) == sizes).all() and (a.sum(0) == counts).all() and (a >= 0).all()
        l1 = np.abs(a / sizes[:, None] - q).sum(1)
        d = max(1, num_clients // 10)
        first.append(l1[:d].mean())
        last.append(l1[-d:].mean())
    assert np.mean(last) < 1.5 * np.mean(first) + 0.1, (np.mean(first), np.mean(last))


def test_hsu_extra_samples_go_to_random_clients():
    labels = np.repeat(np.arange(10), 503)                       # 5030 = 10 * 503 -> 100 clients: 30 get 51
    parts = PARTITIONERS.get("dirichlet_hsu")(labels, 100, np.random.default_rng(3), alpha=1.0)
    big = [k for k, p in enumerate(parts) if len(p) == 51]
    assert len(big) == 30 and big != list(range(30))

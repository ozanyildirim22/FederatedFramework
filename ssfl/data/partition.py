"""Partitioners: split a global dataset into client subsets.

A partitioner is any callable ``(labels, num_clients, rng, **kw) -> list[np.ndarray]``
returning one index array per client. Register new ones with
``@PARTITIONERS.register("name")``.
"""
from __future__ import annotations

from typing import List

import numpy as np

from ..registry import PARTITIONERS


@PARTITIONERS.register("iid")
def iid_partition(labels: np.ndarray, num_clients: int, rng: np.random.Generator, **_) -> List[np.ndarray]:
    idx = rng.permutation(len(labels))
    return [np.sort(part) for part in np.array_split(idx, num_clients)]


@PARTITIONERS.register("dirichlet")
def dirichlet_partition(labels: np.ndarray, num_clients: int, rng: np.random.Generator,
                        alpha: float = 0.5, min_samples_per_client: int = 10,
                        max_retries: int = 100, **_) -> List[np.ndarray]:
    """Label-skew non-IID split.

    For every class ``c`` a vector ``p_c ~ Dir(alpha * 1_K)`` is drawn and the
    samples of class ``c`` are distributed across the ``K`` clients in those
    proportions. Small ``alpha`` (e.g. 0.1) -> highly skewed; large ``alpha``
    (e.g. 100) -> close to IID. Resamples until every client has at least
    ``min_samples_per_client`` samples.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    n = len(labels)
    min_req = min(min_samples_per_client, n // num_clients)
    for _ in range(max_retries):
        buckets: List[list] = [[] for _ in range(num_clients)]
        for c in classes:
            idx_c = rng.permutation(np.where(labels == c)[0])
            p = rng.dirichlet(np.full(num_clients, alpha))
            # Balance trick (Wang et al., 2020): stop giving to clients that are already full.
            sizes = np.array([len(b) for b in buckets])
            p = p * (sizes < n / num_clients)
            p = p / p.sum() if p.sum() > 0 else np.full(num_clients, 1.0 / num_clients)
            cuts = (np.cumsum(p) * len(idx_c)).astype(int)[:-1]
            for b, part in zip(buckets, np.split(idx_c, cuts)):
                b.extend(part.tolist())
        if min(len(b) for b in buckets) >= min_req:
            return [np.sort(np.array(b, dtype=np.int64)) for b in buckets]
    raise RuntimeError(
        f"Could not build a Dirichlet partition with >= {min_req} samples per client "
        f"after {max_retries} tries; increase alpha or reduce num_clients.")


def _hsu_counts(class_counts: np.ndarray, sizes: np.ndarray, q: np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
    """Balanced assignment: how many samples of each class every client gets.

    ``q`` (clients x classes) holds each client's class distribution, ``sizes`` its number of
    samples. Clients take turns, one sample each per pass in a new random order, every sample
    drawn from the client's ``q`` restricted to the classes still available (a client whose
    classes are all used up takes from what is left, in proportion). Filling the clients one
    after another instead would let the first clients follow their ``q`` and hand the leftovers
    of the exhausted classes to the last ones (order bias); taking turns spreads the shortage
    over all clients. Returns the clients x classes count matrix (row sums = ``sizes``,
    column sums = ``class_counts``)."""
    left = np.asarray(class_counts, dtype=np.int64).copy()
    need = np.asarray(sizes, dtype=np.int64).copy()
    counts = np.zeros((len(need), len(left)), dtype=np.int64)
    active = np.nonzero(need)[0]
    while len(active):
        for k in rng.permutation(active):
            p = q[k] * (left > 0)
            if p.sum() <= 0:                       # the client's classes ran out: use the rest
                p = left.astype(float)
            cum = np.cumsum(p)
            c = min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), len(left) - 1)
            while left[c] == 0:                    # float edge case: step to an available class
                c = (c + 1) % len(left)
            counts[k, c] += 1
            left[c] -= 1
            need[k] -= 1
        active = np.nonzero(need)[0]
    return counts


def _hsu_partition(labels: np.ndarray, num_clients: int, rng: np.random.Generator,
                   concentration: np.ndarray) -> List[np.ndarray]:
    """Client-wise Dirichlet split of Hsu et al. (2019), "Measuring the effects of
    non-identical data distribution for federated visual classification" (cited by the
    FedLabel paper for its partitioning): every client gets the same number of samples
    (``n % num_clients`` randomly chosen clients one more) and its own class distribution
    ``q_k ~ Dir(concentration)``; the samples are handed out by :func:`_hsu_counts`
    (balanced assignment, no order bias) and drawn at random within each class."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    n = len(labels)
    sizes = np.full(num_clients, n // num_clients, dtype=np.int64)
    sizes[rng.permutation(num_clients)[: n % num_clients]] += 1
    q = rng.dirichlet(concentration, size=num_clients)
    pools = [rng.permutation(np.where(labels == c)[0]) for c in classes]
    counts = _hsu_counts(np.array([len(p) for p in pools]), sizes, q, rng)
    parts: List[list] = [[] for _ in range(num_clients)]
    for ci, pool in enumerate(pools):
        for k, chunk in enumerate(np.split(pool, np.cumsum(counts[:, ci])[:-1])):
            parts[k].extend(chunk.tolist())
    return [np.sort(np.array(p, dtype=np.int64)) for p in parts]


@PARTITIONERS.register("dirichlet_hsu")
def dirichlet_hsu_partition(labels: np.ndarray, num_clients: int, rng: np.random.Generator,
                            alpha: float = 0.5, **_) -> List[np.ndarray]:
    """Hsu et al. split, equal client sizes, ``q_k ~ Dir(alpha * 1)``: the same concentration
    per class as ``dirichlet`` (the most common reading of "Dir(alpha)"), so the class skew
    per client is similar to ``dirichlet`` but no client is much larger than another."""
    return _hsu_partition(labels, num_clients, rng, np.full(len(np.unique(labels)), float(alpha)))


@PARTITIONERS.register("dirichlet_hsu_prior")
def dirichlet_hsu_prior_partition(labels: np.ndarray, num_clients: int, rng: np.random.Generator,
                                  alpha: float = 0.5, **_) -> List[np.ndarray]:
    """Hsu et al.'s formula taken literally, ``q_k ~ Dir(alpha * p)`` with ``p`` the class
    frequencies of the dataset: the concentration per class is ``alpha * p_c`` (``alpha / 10``
    for 10 balanced classes), i.e. much more skewed than ``dirichlet`` at the same alpha."""
    _, counts = np.unique(labels, return_counts=True)
    return _hsu_partition(labels, num_clients, rng, float(alpha) * counts / counts.sum())


def split_labeled_unlabeled(indices: np.ndarray, labels: np.ndarray, labeled_ratio: float,
                            rng: np.random.Generator, mode: str = "stratified"):
    """Per-client split into labeled / unlabeled index sets.

    * ``random``     - a uniform random ``labeled_ratio`` of the client's samples (the ADD);
                       a class can, by chance, end up with no labels on a client.
    * ``stratified`` - the same fraction of every class.
    """
    if mode == "random":
        perm = rng.permutation(indices)
        k = int(round(labeled_ratio * len(perm)))
        if k == 0 and len(perm) > 0 and labeled_ratio > 0:            # guarantee >= 1 label
            k = 1
        return np.sort(perm[:k]), np.sort(perm[k:])
    if mode != "stratified":
        raise ValueError(f"Unknown split '{mode}' (random | stratified)")
    labeled, unlabeled = [], []
    for c in np.unique(labels[indices]):
        idx_c = rng.permutation(indices[labels[indices] == c])
        k = int(round(labeled_ratio * len(idx_c)))
        labeled.append(idx_c[:k])
        unlabeled.append(idx_c[k:])
    labeled = np.concatenate(labeled) if labeled else np.array([], dtype=np.int64)
    unlabeled = np.concatenate(unlabeled) if unlabeled else np.array([], dtype=np.int64)
    if len(labeled) == 0 and len(indices) > 0 and labeled_ratio > 0:  # guarantee >= 1 label
        labeled, unlabeled = unlabeled[:1], unlabeled[1:]
    return np.sort(labeled), np.sort(unlabeled)

"""data.aug_policy: the pathology policy (PathMNIST) and the unchanged standard policy."""
import json

import pytest
import torch
from PIL import Image
from torchvision import transforms as T

from ssfl import Experiment
from ssfl.config import ExperimentConfig
from ssfl.data.augment import (PATHOLOGY_EXCLUDED_OPS, AugmentationFactory, HEDJitter, RandomRot90,
                               SafeRandAugment, hed_jitter)
from ssfl.data.gpu import GPUAugment, _reflect

from test_framework import tiny_cfg

MEAN, STD = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)


def _tissue(b=4, size=28, seed=0):
    """Pink / purple H&E-like uint8 images (B, 3, H, W)."""
    g = torch.Generator().manual_seed(seed)
    base = torch.tensor([200, 120, 180], dtype=torch.float32).view(1, 3, 1, 1)
    return (base + torch.randn(b, 3, size, size, generator=g) * 25).clamp(0, 255).to(torch.uint8)


def test_hed_jitter_round_trip_and_variation():
    x = _tissue()
    assert torch.equal(hed_jitter(x, 0.0), x)
    # a tiny sigma only re-encodes the image: at most one grey level of rounding
    assert (hed_jitter(x, 1e-9).int() - x.int()).abs().max() <= 1
    torch.manual_seed(0)
    y = hed_jitter(x, 0.2)
    assert y.dtype == torch.uint8 and y.shape == x.shape
    diff = (y.float() - x.float()).abs().mean(dim=(1, 2, 3))
    assert (diff > 1).all()                                   # every image changed
    assert len(set(diff.round().tolist())) > 1                # with its own random stain draw
    light = (hed_jitter(x, 0.05).float() - x.float()).abs().mean()
    assert light < diff.mean()                                # HED-light changes less than HED-strong
    with pytest.raises(ValueError):
        hed_jitter(x[:, :1], 0.1)                             # grayscale


def test_pathology_randaugment_excludes_colour_breaking_ops():
    ra = SafeRandAugment(num_ops=1, magnitude=10)
    names = set(ra._augmentation_space(31, (28, 28)))
    assert not names & PATHOLOGY_EXCLUDED_OPS and {"Rotate", "Brightness", "Contrast", "Color"} <= names
    gpu = GPUAugment(28, MEAN, STD, policy="pathology")
    assert not {n for n, _, _ in gpu.ops} & PATHOLOGY_EXCLUDED_OPS
    std = GPUAugment(28, MEAN, STD)
    assert PATHOLOGY_EXCLUDED_OPS <= {n for n, _, _ in std.ops}           # standard keeps all of them


def test_cpu_policies():
    std = AugmentationFactory(28, MEAN, STD)
    # standard policy is unchanged: flip + crop, then RandAugment
    assert [type(t) for t in std.weak().transforms[:2]] == [T.RandomHorizontalFlip, T.RandomCrop]
    assert type(std.strong().transforms[2]) is T.RandAugment
    path = AugmentationFactory(28, MEAN, STD, policy="pathology")
    assert [type(t) for t in path.weak().transforms[:4]] == [RandomRot90, T.RandomHorizontalFlip, T.RandomCrop,
                                                             HEDJitter]
    strong = path.strong().transforms
    assert strong[3].sigma > path.weak().transforms[3].sigma and type(strong[4]) is SafeRandAugment
    img = Image.fromarray(_tissue(1)[0].permute(1, 2, 0).numpy())
    torch.manual_seed(0)
    for view in (path.weak(), path.strong(), path.test()):
        out = view(img)
        assert out.shape == (3, 28, 28) and torch.isfinite(out).all()
    with pytest.raises(ValueError):
        AugmentationFactory(28, (0.5,), (0.25,), policy="pathology")     # grayscale (OrganAMNIST)
    with pytest.raises(ValueError):
        AugmentationFactory(28, MEAN, STD, policy="nonsense")


def test_rot90_covers_all_orientations():
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.uint8).view(2, 3, 4, 4)[:1].repeat(64, 1, 1, 1)
    torch.manual_seed(0)
    out = GPUAugment(4, MEAN, STD, policy="pathology")._rot90(x)
    seen = set()
    for o in out:
        k = next(r for r in range(4) if torch.equal(o, torch.rot90(x[0], r, dims=(1, 2))))
        seen.add(k)
    assert seen == {0, 1, 2, 3}
    pil = Image.fromarray(x[0].permute(1, 2, 0).numpy())
    torch.manual_seed(0)
    rots = {RandomRot90()(pil).tobytes() for _ in range(64)}
    assert len(rots) == 4


def test_gpu_views_and_standard_unchanged():
    x = _tissue(8)
    path = GPUAugment(28, MEAN, STD, policy="pathology")
    torch.manual_seed(0)
    w, s = path.weak_view(x), path.strong_view(x)
    assert w.shape == s.shape == (8, 3, 28, 28) and torch.isfinite(w).all() and torch.isfinite(s).all()
    # standard: exactly the original weak view (same random draws: flip, then crop offsets)
    std = GPUAugment(28, MEAN, STD)
    assert not std.rot90 and std.stain_weak == std.stain_strong == 0
    torch.manual_seed(1)
    got = std.weak_view(x)
    torch.manual_seed(1)
    b, _, h, wd = x.shape
    flip = torch.rand(b) < 0.5
    ref = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    p = std.pad
    oy = torch.randint(0, 2 * p + 1, (b,)) - p
    ox = torch.randint(0, 2 * p + 1, (b,)) - p
    rows = _reflect(oy[:, None] + torch.arange(h), h)
    cols = _reflect(ox[:, None] + torch.arange(wd), wd)
    ref = ref.permute(0, 2, 3, 1)[torch.arange(b)[:, None, None], rows[:, :, None], cols[:, None, :]]
    ref = ref.permute(0, 3, 1, 2)
    assert torch.equal(got, (ref.float() / 255.0 - std.mean) / std.std)
    with pytest.raises(ValueError):
        GPUAugment(28, (0.5,), (0.25,), policy="pathology")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_pathology_policy_runs_end_to_end(tmp_path, device):
    cfg = tiny_cfg(out=tmp_path, **{"data.aug_policy": "pathology", "data.augment_device": device})
    exp = Experiment(cfg)
    hist = exp.run()
    summary = json.loads((exp.out_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(hist) == 2 and summary["aug_policy"] == "pathology"


def test_pathmnist_preset_uses_pathology_policy():
    cfg = ExperimentConfig.from_yaml("configs/pathmnist_fedlabel.yaml")
    assert cfg.data.aug_policy == "pathology"
    for preset in ("organamnist_fedlabel.yaml", "cifar10_fedlabel.yaml", "organamnist_fedlabel_test1.yaml",
                   "cifar10_fedlabel_test1.yaml"):
        assert ExperimentConfig.from_yaml(f"configs/{preset}").data.aug_policy == "randaugment_only"


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_labeled_aug_none_gives_plain_labeled_batches(device):
    """data.labeled_aug: none -> labeled batches are the un-augmented (test-view) images."""
    from ssfl.data.manager import DataManager
    from ssfl.config import DataConfig

    def first_batch(mode):
        torch.manual_seed(0)
        dm = DataManager(DataConfig(dataset="synthetic", num_workers=0, labeled_aug=mode, aug_policy="standard",
                                    augment_device=device), 4, seed=0)
        cd = dm.client_data(0)
        return [b for b in cd.labeled]

    plain_a, plain_b = first_batch("none"), first_batch("none")
    # no randomness besides the shuffle order: same images in a fixed order once sorted
    key = lambda bs: sorted(x.flatten().tolist()[:8] for b in bs for x in b[0])
    assert key(plain_a) == key(plain_b)
    weak = first_batch("weak")
    assert key(weak) != key(plain_a)
    with pytest.raises(ValueError):
        first_batch("strong")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_randaugment_only_policy(tmp_path, device):
    """randaugment_only: no flip / crop; weak view = plain image, strong view = RandAugment only."""
    x = _tissue(8)
    gpu = GPUAugment(28, MEAN, STD, policy="randaugment_only")
    assert torch.equal(gpu.weak_view(x), gpu.test_view(x))           # weak = plain image
    assert gpu.strong_view(x).shape == x.shape
    fac = AugmentationFactory(28, MEAN, STD, policy="randaugment_only")
    assert not any(isinstance(t, (T.RandomCrop, T.RandomHorizontalFlip)) for t in fac.weak().transforms)
    assert [type(t) for t in fac.strong().transforms][:1] == [T.RandAugment]
    pil = Image.fromarray(x[0].permute(1, 2, 0).numpy())
    assert torch.equal(fac.weak()(pil), fac.test()(pil))
    hist = Experiment(tiny_cfg(out=tmp_path, **{"data.aug_policy": "randaugment_only",
                                                "data.augment_device": device}), verbose=False).run()
    assert len(hist) == 2

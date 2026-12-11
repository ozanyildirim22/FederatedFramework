"""Augmentation Factory: weak / strong views of the same sample.

Three policies (``data.aug_policy``):

* ``standard``  - the FedLabel / FixMatch setup used for every dataset so far: flip + padded
  random crop (weak), plus RandAugment (strong).
* ``pathology`` - for H&E histology (PathMNIST): tissue has no "up" or "left", and its test
  set comes from another clinical center with different staining. Weak = random 90°
  rotation + flip (all 8 orientations) + padded random crop + light H&E stain jitter;
  strong = the same with strong stain jitter, plus RandAugment without the operations that
  create colours stained tissue never has (Solarize, Posterize, Equalize). Stain jitter
  follows Tellez et al. 2019 ("HED-light" / "HED-strong"): each image is split into its
  haematoxylin / eosin / DAB optical densities, every channel is scaled by
  ``U(1 - s, 1 + s)`` and shifted by ``U(-s, s)``, and the image is recombined.
* ``randaugment_only`` - only the augmentation the FedLabel paper names (eq. 5): RandAugment
  on the strong view, no flip and no crop anywhere. Labeled images and the weak view (used for
  confidence and pseudo-labels) are the plain images; the strong view is RandAugment of the
  plain image (+ Cutout only if ``data.cutout``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

AUG_POLICIES = ("standard", "pathology", "randaugment_only")
#: RandAugment operations the pathology policy leaves out (unrealistic stain colours; MedAugment
#: also excludes Solarize and Equalize for medical images)
PATHOLOGY_EXCLUDED_OPS = frozenset({"Solarize", "Posterize", "Equalize"})
#: stain jitter strengths (Tellez et al. 2019: HED-light 0.05, HED-strong 0.2)
STAIN_WEAK, STAIN_STRONG = 0.05, 0.2

# Ruifrok & Johnston stain vectors (rows: haematoxylin, eosin, DAB), as in skimage.color
_RGB_FROM_HED = np.array([[0.65, 0.70, 0.29],
                          [0.07, 0.99, 0.11],
                          [0.27, 0.57, 0.78]], dtype=np.float64)
_HED_FROM_RGB = np.linalg.inv(_RGB_FROM_HED)


def hed_jitter(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Random H&E stain variation. ``x``: uint8 ``(B, 3, H, W)`` -> uint8, own draw per image.

    Optical density ``OD = -log((v + 1) / 256)`` is split into stains with the inverse stain
    matrix, each stain is scaled by ``U(1 - sigma, 1 + sigma)`` and shifted by
    ``U(-sigma, sigma)`` (optical-density units), and the image is recombined.
    ``sigma = 0`` returns the image unchanged."""
    if sigma <= 0:
        return x
    if x.shape[1] != 3:
        raise ValueError("stain jitter needs RGB images")
    b, dev = x.shape[0], x.device
    hed_from_rgb = torch.as_tensor(_HED_FROM_RGB, dtype=torch.float32, device=dev)
    rgb_from_hed = torch.as_tensor(_RGB_FROM_HED, dtype=torch.float32, device=dev)
    od = -torch.log((x.float() + 1.0) / 256.0).permute(0, 2, 3, 1)          # (B, H, W, 3)
    stains = od @ hed_from_rgb
    alpha = 1.0 + (torch.rand(b, 1, 1, 3, device=dev) * 2 - 1) * sigma
    beta = (torch.rand(b, 1, 1, 3, device=dev) * 2 - 1) * sigma
    od = (stains * alpha + beta) @ rgb_from_hed
    out = (256.0 * torch.exp(-od) - 1.0).clamp_(0, 255).round_()
    return out.permute(0, 3, 1, 2).to(torch.uint8).contiguous()


class HEDJitter:
    """PIL transform wrapper of :func:`hed_jitter` (CPU pipeline)."""

    def __init__(self, sigma: float):
        self.sigma = sigma

    def __call__(self, img: Image.Image) -> Image.Image:
        x = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1)[None]
        return Image.fromarray(hed_jitter(x, self.sigma)[0].permute(1, 2, 0).numpy())

    def __repr__(self) -> str:
        return f"HEDJitter(sigma={self.sigma})"


class RandomRot90:
    """Rotate by 0, 90, 180 or 270 degrees, uniformly (with a random flip: all 8 orientations)."""

    _OPS = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)

    def __call__(self, img: Image.Image) -> Image.Image:
        op = self._OPS[int(torch.randint(4, ()).item())]
        return img if op is None else img.transpose(op)

    def __repr__(self) -> str:
        return "RandomRot90()"


class SafeRandAugment(T.RandAugment):
    """RandAugment without the operations in ``exclude`` (same magnitudes otherwise)."""

    def __init__(self, exclude=PATHOLOGY_EXCLUDED_OPS, **kwargs):
        super().__init__(**kwargs)
        self.exclude = frozenset(exclude)

    def _augmentation_space(self, num_bins, image_size):
        space = super()._augmentation_space(num_bins, image_size)
        return {k: v for k, v in space.items() if k not in self.exclude}


class AugmentationFactory:
    """Builds the transforms used across the framework.

    * ``weak``   - flip + padded random crop (``pathology``: + 90° rotations and light stain
                   jitter); used for confidence evaluation and for the labeled (supervised) branch.
    * ``strong`` - weak + RandAugment (N ops, magnitude M; the ADD uses N=1, M=10),
                   optionally + Cutout; used for the pseudo-label loss (``pathology``: strong
                   stain jitter, RandAugment without Solarize / Posterize / Equalize).
    * ``test``   - normalisation only.
    """

    def __init__(self, image_size: int, mean: Sequence[float], std: Sequence[float],
                 strong_aug: str = "randaugment", randaugment_n: int = 1, randaugment_m: int = 10,
                 cutout: bool = False, hflip: bool = True, policy: str = "standard"):
        if policy not in AUG_POLICIES:
            raise ValueError(f"Unknown data.aug_policy '{policy}' (choose from {', '.join(AUG_POLICIES)})")
        if policy == "pathology" and len(mean) != 3:
            raise ValueError("data.aug_policy 'pathology' needs RGB images (stain jitter)")
        self.cutout, self.hflip, self.policy = cutout, hflip, policy
        self.image_size = image_size
        self.normalize = [T.ToTensor(), T.Normalize(mean, std)]
        pad = max(2, image_size // 8)
        orient = ([RandomRot90()] if policy == "pathology" and hflip else []) + \
                 ([T.RandomHorizontalFlip()] if hflip else [])
        crop = [T.RandomCrop(image_size, padding=pad, padding_mode="reflect")]
        if policy == "randaugment_only":                  # no flip / crop anywhere
            orient, crop = [], []
        self._weak = orient + crop + ([HEDJitter(STAIN_WEAK)] if policy == "pathology" else [])
        self._strong_base = orient + crop + ([HEDJitter(STAIN_STRONG)] if policy == "pathology" else [])
        self._strong_extra = []
        if strong_aug == "randaugment":
            self._strong_extra = [SafeRandAugment(num_ops=randaugment_n, magnitude=randaugment_m)
                                  if policy == "pathology" else
                                  T.RandAugment(num_ops=randaugment_n, magnitude=randaugment_m)]
        elif strong_aug != "none":
            raise ValueError(f"Unknown strong_aug '{strong_aug}'")

    def weak(self) -> T.Compose:
        return T.Compose(self._weak + self.normalize)

    def strong(self) -> T.Compose:
        tail = [T.RandomErasing(p=1.0, scale=(0.02, 0.15), ratio=(0.5, 2.0), value=0)] if self.cutout else []
        return T.Compose(self._strong_base + self._strong_extra + self.normalize + tail)

    def test(self) -> T.Compose:
        return T.Compose(self.normalize)

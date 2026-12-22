"""
End-to-end defence: image in, cleaned image and the class it should have got out.
"""

from pathlib import Path

import numpy as np
import torch
import torchvision.models as models
from skimage.metrics import structural_similarity as ssim_fn

from .estimator import estimate_delta_hat
from .filters import CIFAR_MEAN, CIFAR_STD, apply_filter, denormalize
from .selector import select_filter
from .vote import vote

WEIGHTS = "https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/main/pytorch_model.bin"      # a public CIFAR-10 ResNet18, 95% on the test set
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


class ResNet18_CIFAR(torch.nn.Module):
    """CIFAR-10 adapted ResNet18 (3x3 conv1, no maxpool, 10-class head)."""

    def __init__(self):
        super().__init__()
        model = models.resnet18(weights=None)
        model.conv1   = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = torch.nn.Identity()
        model.fc      = torch.nn.Linear(512, 10)
        self.model = model

    def forward(self, x):
        return self.model(x)


class BlindDefenseSystem:
    """
    system = BlindDefenseSystem()                  # downloads a trained ResNet18 (43 MB) the first time
    result = system.defend(image)                  # float32 in [0, 1], (H, W, 3)

    With your own weights: BlindDefenseSystem("project_data") reads project_data/resnet18_cifar10.pth.

    result: label, confidence, defended_image (H, W, 3), filter_selected, scores {class or filter: float}, metrics {ssim}
    """

    def __init__(self, data_dir=None, device="cpu"):
        self.device = torch.device(device)
        self.model = ResNet18_CIFAR().to(self.device)
        if data_dir: weights = torch.load(Path(data_dir) / "resnet18_cifar10.pth", map_location=self.device, weights_only=True)
        else: weights = torch.hub.load_state_dict_from_url(WEIGHTS, file_name="resnet18_cifar10.bin", map_location=self.device, weights_only=True)
        self.model.model.load_state_dict(weights); self.model.eval()
        profiles = {f: Path(data_dir or ".") / f"H_{f}_mean.npy" for f in ("lowpass", "gaussian", "median", "bilateral")}
        self.H_profiles = {f: np.load(p) for f, p in profiles.items()} if data_dir and all(p.exists() for p in profiles.values()) else None

    def defend(self, image, image_format="hwc", method="vote"):
        """method="spectral" is the first version, which guessed the attack's spectrum and picked one filter for it. The vote beats it on every attack tried."""
        chw = (image.transpose(2, 0, 1) if image_format == "hwc" else image).astype(np.float32)
        x = (chw - CIFAR_MEAN.reshape(3, 1, 1)) / CIFAR_STD.reshape(3, 1, 1)
        if method == "vote":
            p, names, cleaned = vote(self.model, x[None], self.device); name, clean, p = names[0], cleaned[0], p[0]; scores = {c: float(v) for c, v in zip(CLASSES, p)}
        elif method == "spectral":
            if not self.H_profiles: raise ValueError("the spectral method needs the filter profiles: run phase4_filter_profiles.py and pass its folder")
            name, scores = select_filter(estimate_delta_hat(x, self.model, self.device), x, self.H_profiles); clean = apply_filter(x, name)
            with torch.no_grad(): p = torch.softmax(self.model(torch.tensor(clean[None], dtype=torch.float32, device=self.device)), 1)[0].cpu().numpy()
        else: raise ValueError(f"unknown method {method!r}, use vote or spectral")
        before, after = denormalize(x), denormalize(clean)
        return {"label": CLASSES[int(p.argmax())], "confidence": float(p.max()), "defended_image": after, "filter_selected": name, "scores": scores,
                "metrics": {"ssim": float(ssim_fn(before, after, data_range=1.0, channel_axis=2))}}

    def batch_defend(self, images):
        """defend() for each (H, W, 3) image, one at a time."""
        for im in images: yield self.defend(im)


__all__ = ["BlindDefenseSystem"]

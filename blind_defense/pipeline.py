"""
End-to-End Blind Defense Pipeline

Flow: image [0,1] → normalize → estimate δ̂ → select filter → apply filter → denormalize → [0,1]
"""

import numpy as np
import torch
import torchvision.models as models
from pathlib import Path
from skimage.metrics import structural_similarity as ssim_fn

from .estimator import estimate_delta_hat
from .filters import apply_filter, denormalize, CIFAR_MEAN, CIFAR_STD
from .selector import select_filter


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
    End-to-end blind adversarial defense.

    Usage:
        system = BlindDefenseSystem("path/to/project_data")
        result = system.defend(image_hwc_01)   # HWC float32 [0,1]

    Result dict:
        defended_image  : (H, W, 3) float32 [0,1]  — defended image for display
        filter_selected : str                        — name of chosen filter
        S_scores        : dict {name: float}         — S_sel per filter
        metrics         : {ssim: float}
    """

    def __init__(self, data_dir="project_data", device="cpu"):
        self.device   = torch.device(device)
        self.data_dir = Path(data_dir)

        # ── Load model ──────────────────────────────────────────────────────
        self.model    = ResNet18_CIFAR().to(self.device)
        ckpt_path     = self.data_dir / "resnet18_cifar10.pth"
        ckpt          = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.model.load_state_dict(ckpt)
        self.model.eval()

        # ── Load filter profiles ─────────────────────────────────────────────
        self.H_profiles = {}
        for fname in ["lowpass", "gaussian", "median", "bilateral"]:
            profile_path = self.data_dir / f"H_{fname}_mean.npy"
            self.H_profiles[fname] = np.load(profile_path)

        print(f"✓ BlindDefenseSystem ready (device={self.device})")

    # ────────────────────────────────────────────────────────────────────────
    def defend(self, image_chw_or_hwc, image_format="hwc"):
        """
        Defend a single image.

        Args:
            image_chw_or_hwc : float32 array in [0, 1]
            image_format      : "hwc" (default) or "chw"

        Returns:
            dict with keys: defended_image (HWC [0,1]), filter_selected,
                            S_scores, metrics {ssim}
        """
        # ── 1. Standardise to CHW [0,1] ─────────────────────────────────────
        if image_format == "hwc":
            img_chw_01 = image_chw_or_hwc.transpose(2, 0, 1).astype(np.float32)
        else:
            img_chw_01 = image_chw_or_hwc.astype(np.float32)

        # ── 2. Normalize to CIFAR space ──────────────────────────────────────
        img_norm = (img_chw_01 - CIFAR_MEAN.reshape(3, 1, 1)) / CIFAR_STD.reshape(3, 1, 1)

        # ── 3. Blind perturbation estimate ───────────────────────────────────
        delta_hat = estimate_delta_hat(img_norm, self.model, self.device)

        # ── 4. Select best filter ────────────────────────────────────────────
        best_filter, S_scores = select_filter(delta_hat, img_norm, self.H_profiles)

        # ── 5. Apply filter (returns normalized CHW) ─────────────────────────
        defended_norm = apply_filter(img_norm, best_filter)

        # ── 6. Denormalize both to [0,1] HWC for metrics + display ──────────
        original_hwc  = denormalize(img_norm)       # (H, W, 3) [0,1]
        defended_hwc  = denormalize(defended_norm)  # (H, W, 3) [0,1]

        # ── 7. SSIM in [0,1] space ──────────────────────────────────────────
        ssim_score = ssim_fn(
            original_hwc,
            defended_hwc,
            data_range=1.0,
            channel_axis=2,
        )

        return {
            "defended_image":  defended_hwc,          # HWC [0,1] — ready for display
            "filter_selected": best_filter,
            "S_scores":        S_scores,
            "metrics": {
                "ssim": float(ssim_score),
            },
        }

    # ────────────────────────────────────────────────────────────────────────
    def batch_defend(self, images_batch, batch_size=32):
        """
        Defend a batch of images.

        Args:
            images_batch: (N, H, W, 3) float32 [0,1]  or list of HWC arrays
            batch_size:   chunk size (unused currently, kept for API compat)

        Yields:
            result dicts from defend()
        """
        for img in images_batch:
            yield self.defend(img, image_format="hwc")


__all__ = ["BlindDefenseSystem"]
"""CPU smoke test: the full defend() path runs on a random model and made-up filter profiles."""
import numpy as np
import torch

from blind_defense import BlindDefenseSystem
from blind_defense.pipeline import ResNet18_CIFAR

FILTERS = ["lowpass", "gaussian", "median", "bilateral"]


def make_data_dir(tmp_path):
    torch.manual_seed(0)
    torch.save(ResNet18_CIFAR().model.state_dict(), tmp_path / "resnet18_cifar10.pth")
    for i, name in enumerate(FILTERS):  # different low-pass shapes so the selector has a real choice
        np.save(tmp_path / f"H_{name}_mean.npy", np.linspace(1.0, 0.1 * i, 16))
    return tmp_path


def test_defend_random_image(tmp_path):
    system = BlindDefenseSystem(str(make_data_dir(tmp_path)))
    img = np.random.default_rng(0).random((32, 32, 3), dtype=np.float32)
    res = system.defend(img)
    assert res["filter_selected"] in FILTERS
    assert set(res["S_scores"]) == set(FILTERS)
    assert res["defended_image"].shape == (32, 32, 3)
    assert 0.0 <= res["defended_image"].min() and res["defended_image"].max() <= 1.0
    assert -1.0 <= res["metrics"]["ssim"] <= 1.0

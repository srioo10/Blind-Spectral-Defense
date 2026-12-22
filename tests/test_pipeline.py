"""CPU smoke test: the full defend() path runs on a random model and made-up filter profiles."""
import numpy as np
import pytest
import torch

from blind_defense import BlindDefenseSystem
from blind_defense.filters import VIEWS
from blind_defense.pipeline import CLASSES, ResNet18_CIFAR
from blind_defense.vote import vote

FILTERS = ["lowpass", "gaussian", "median", "bilateral"]


def make_data_dir(tmp_path):
    torch.manual_seed(0)
    torch.save(ResNet18_CIFAR().model.state_dict(), tmp_path / "resnet18_cifar10.pth")
    for i, name in enumerate(FILTERS):  # different low-pass shapes so the selector has a real choice
        np.save(tmp_path / f"H_{name}_mean.npy", np.linspace(1.0, 0.1 * i, 16))
    return tmp_path


@pytest.mark.parametrize("method", ["vote", "spectral"])
def test_defend_random_image(tmp_path, method):
    system = BlindDefenseSystem(str(make_data_dir(tmp_path)))
    img = np.random.default_rng(0).random((32, 32, 3), dtype=np.float32)
    res = system.defend(img, method=method)
    assert res["filter_selected"] in (VIEWS if method == "vote" else FILTERS) and res["label"] in CLASSES and 0.1 <= res["confidence"] <= 1
    assert res["defended_image"].shape == (32, 32, 3) and 0.0 <= res["defended_image"].min() and res["defended_image"].max() <= 1.0
    assert -1.0 <= res["metrics"]["ssim"] <= 1.0


def test_only_the_weights_are_needed_to_vote(tmp_path):
    torch.save(ResNet18_CIFAR().model.state_dict(), tmp_path / "resnet18_cifar10.pth"); system = BlindDefenseSystem(tmp_path); img = np.zeros((32, 32, 3), np.float32)
    assert system.defend(img)["label"] in CLASSES
    with pytest.raises(ValueError): system.defend(img, method="spectral")


def test_one_fooled_view_is_outvoted():
    """A classifier that calls everything class 1, except the untouched-looking view it's sure is class 2."""
    calls = []
    def model(x): calls.append(1); out = torch.zeros(len(x), 10); out[:, 2 if len(calls) == 1 else 1] = 4.; return out
    p, names, cleaned = vote(model, np.zeros((3, 3, 32, 32), np.float32)); assert (p.argmax(1) == 1).all() and list(VIEWS)[0] not in names and cleaned.shape == (3, 3, 32, 32)

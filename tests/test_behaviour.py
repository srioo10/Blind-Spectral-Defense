"""What the parts promise: the score picks the filter that hits the attack, filters remove noise, attacks stay in budget."""
import numpy as np
import pytest
import torch

from blind_defense.attacks import fgsm_attack, pgd_attack
from blind_defense.filters import FILTERS, VIEWS, apply_filter, denormalize, normalize
from blind_defense.pipeline import ResNet18_CIFAR
from blind_defense.selector import compute_S_selectivity, select_filter

y, x = np.mgrid[:32, :32] / 32
SMOOTH = np.stack([0.5 + 0.2 * np.sin(2 * np.pi * x), 0.5 + 0.2 * np.cos(2 * np.pi * y), 0.5 + 0.1 * np.sin(2 * np.pi * (x + y))], -1).astype(np.float32)
CHECKER = 0.06 * ((np.indices((32, 32)).sum(0) % 2) * 2 - 1).astype(np.float32)      # the highest frequency an image can hold
LOW, HIGH = np.r_[np.ones(6), np.zeros(10)], np.r_[np.zeros(6), np.ones(10)]            # pass only low, pass only high


def test_score_prefers_the_filter_that_removes_the_attack():
    delta = np.repeat(CHECKER[None], 3, 0)
    best, scores = select_filter(delta, normalize(SMOOTH), {"keeps low": LOW, "keeps high": HIGH})
    assert best == "keeps low" and scores["keeps low"] > 100 * scores["keeps high"]


def test_score_parts_are_shares_of_energy():
    _, overlap, destruction = compute_S_selectivity(np.repeat(CHECKER[None], 3, 0), normalize(SMOOTH), LOW)
    assert overlap > 0.9 and destruction < 0.05


def test_normalize_round_trip():
    assert np.allclose(denormalize(normalize(SMOOTH)), SMOOTH, atol=1e-6)


@pytest.mark.parametrize("name", ["lowpass", "gaussian", "median"])
def test_filter_removes_high_frequency_noise(name):
    noisy = np.clip(SMOOTH + CHECKER[..., None], 0, 1)
    error = lambda img: np.abs(img - SMOOTH)[4:-4, 4:-4].mean()
    assert error(denormalize(apply_filter(normalize(noisy), name))) < 0.6 * error(noisy)


def test_every_filter_keeps_shape_and_range():
    for name in {**FILTERS, **VIEWS}:
        out = denormalize({**FILTERS, **VIEWS}[name](normalize(SMOOTH)))
        assert out.shape == SMOOTH.shape and 0 <= out.min() and out.max() <= 1


def test_unknown_filter_is_refused():
    with pytest.raises(ValueError): apply_filter(normalize(SMOOTH), "magic")


@pytest.mark.parametrize("attack", [fgsm_attack, pgd_attack])
def test_attacks_stay_in_budget(attack):
    torch.manual_seed(0); model = ResNet18_CIFAR().eval()
    adv, delta = attack(SMOOTH, model, "cpu", epsilon=0.03)
    assert 0 < np.abs(delta).max() <= 0.03 + 1e-6 and 0 <= adv.min() and adv.max() <= 1

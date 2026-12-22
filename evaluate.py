"""How much does each defence recover, and does it survive an attacker who knows about it?

    python evaluate.py [--first 1000 --images 1000]        # a few CPU hours; downloads CIFAR-10 and a pretrained ResNet18

Uses the package exactly as it ships, on a classifier this project didn't train.
"""
import argparse, json, time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from blind_defense.estimator import EPS, compute_psd_2d
from blind_defense.filters import CIFAR_MEAN, CIFAR_STD, FILTERS, VIEWS, apply_filter
from blind_defense.pipeline import WEIGHTS, ResNet18_CIFAR
from blind_defense.selector import N_BINS, select_filter
from blind_defense.vote import vote

MEAN, STD = (torch.tensor(x).view(1, 3, 1, 1) for x in (CIFAR_MEAN, CIFAR_STD))
BUDGET = 8 / 255


def normal(x): return (x - MEAN) / STD
def right(model, x, y):
    with torch.no_grad(): return torch.cat([model(b).argmax(1) for b in normal(x).split(250)]) == y


def profiles(images):
    """How much of each frequency ring each filter lets through, measured on the filters that are really applied."""
    yy, xx = np.ogrid[:32, :32]; r = np.hypot(xx - 16, yy - 16); ring = np.minimum((r / np.hypot(16, 16) * N_BINS).astype(int), N_BINS - 1)
    power = lambda im: sum(compute_psd_2d(c) for c in im)
    out = {}
    for name in FILTERS:
        ratio = np.mean([np.clip(power(apply_filter(im, name)) / (power(im) + EPS), 0, 1) for im in images], axis=0)
        out[name] = np.array([ratio[ring == i].mean() for i in range(N_BINS)])
    return out


def estimates(model, x):
    """`estimate_delta_hat` for a whole batch."""
    out = []
    for b in normal(x).split(250):
        b = b.clone().requires_grad_(); g, = torch.autograd.grad(model(b).max(1)[0].sum(), b); g = g.abs()
        out.append(0.1 * g / (g.amax((1, 2, 3), keepdim=True) + EPS))
    return torch.cat(out).numpy()


def choose(model, x, H): return [select_filter(d, im, H)[0] for d, im in zip(estimates(model, x), normal(x).numpy())]
def clean(x, names): return torch.stack([torch.tensor(apply_filter(im, n), dtype=torch.float32) for im, n in zip(normal(x).numpy(), names)]) * STD + MEAN


def voted(model, x, y): return torch.cat([torch.tensor(vote(model, b.numpy())[0].argmax(1)) for b in normal(x).split(250)]) == y


def through_the_vote(model, x, y):
    """The gradient an attacker gets by running every view and passing it straight through the cleanups (BPDA)."""
    seen = [torch.tensor(np.stack([f(im) for im in normal(x).numpy()]), dtype=torch.float32).requires_grad_() for f in VIEWS.values()]
    p = torch.stack([torch.softmax(model(v), 1) for v in seen]).mean(0); return sum(torch.autograd.grad(F.nll_loss(torch.log(p + 1e-12), y), seen)) / STD


def pgd(model, x, y, steps=20, grad=None):
    """`grad` is how the attacker gets a direction. By default from the bare classifier, as if there were no defence."""
    adv = (x + torch.empty_like(x).uniform_(-BUDGET, BUDGET)).clamp(0, 1)
    for _ in range(steps):
        if grad: g = grad(model, adv, y)
        else: seen = adv.clone().requires_grad_(); g, = torch.autograd.grad(F.cross_entropy(model(normal(seen)), y), seen)
        adv = torch.clamp(x + (adv + BUDGET / 4 * g.sign() - x).clamp(-BUDGET, BUDGET), 0, 1)
    return adv


def square(model, x, y, tries=1000):
    """A small Square attack: random coloured squares, kept when the true class loses ground. Never looks inside the model."""
    n, sign = len(x), lambda *s: torch.randint(0, 2, s).float() * 2 - 1
    adv = (x + BUDGET * sign(n, 3, 1, 32)).clamp(0, 1); best = torch.cat([margin(model, b, c) for b, c in zip(adv.split(250), y.split(250))])
    for i in range(tries):
        side = max(1, round(32 * (0.3 * (1 - i / tries) ** 2) ** 0.5)); alive = (best > 0).nonzero()[:, 0]
        if not len(alive): break
        new = adv[alive].clone()
        for k, (r, c) in enumerate(torch.randint(0, 33 - side, (len(alive), 2)).tolist()):
            new[k, :, r:r + side, c:c + side] = (x[alive[k], :, r:r + side, c:c + side] + BUDGET * sign(3, 1, 1)).clamp(0, 1)
        m = torch.cat([margin(model, b, y[a]) for b, a in zip(new.split(250), alive.split(250))])
        better = m < best[alive]; adv[alive[better]] = new[better]; best[alive[better]] = m[better]
    return adv


def margin(model, z, y):
    with torch.no_grad(): o = model(normal(z))
    return o.gather(1, y[:, None])[:, 0] - o.scatter(1, y[:, None], -1e9).amax(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=int, default=1000); p.add_argument("--first", type=int, default=1000); p.add_argument("--out", default="results/evaluation.json"); a = p.parse_args()
    torch.manual_seed(0); np.random.seed(0); start = time.time()
    model = ResNet18_CIFAR(); model.model.load_state_dict(torch.hub.load_state_dict_from_url(WEIGHTS, file_name="resnet18_cifar10.bin", map_location="cpu", weights_only=True)); model.eval()
    for q in model.parameters(): q.requires_grad_(False)
    load = lambda train: torchvision.datasets.CIFAR10("data", train=train, download=True)
    def take(data, i, n): return torch.tensor(data.data[i:i + n]).permute(0, 3, 1, 2).float() / 255, torch.tensor(data.targets[i:i + n])
    x, y = take(load(False), a.first, a.images); H = profiles(normal(take(load(True), 0, 500)[0]).numpy())      # profiles come from training images
    batched = lambda f: torch.cat([f(b, c) for b, c in zip(x.split(250), y.split(250))])
    inputs = {"no attack": x, "FGSM": batched(lambda b, c: (b + BUDGET * _step(model, b, c)).clamp(0, 1)), "PGD": batched(lambda b, c: pgd(model, b, c)),
              "Square": square(model, x, y)}
    inputs["PGD that knows the vote"] = batched(lambda b, c: pgd(model, b, c, grad=through_the_vote))
    out = {"images": [a.first, a.first + a.images], "budget": "8/255", "profiles": {k: v.tolist() for k, v in H.items()}, "accuracy": {}, "chosen": {}}
    for name, z in inputs.items():
        chosen = choose(model, z, H); each = {f: right(model, clean(z, [f] * len(z)), y) for f in FILTERS}
        score = {"no defence": right(model, z, y), **{f"always {f}": v for f, v in each.items()},
                 "a random filter": torch.stack([each[f][i] for i, f in enumerate(np.random.choice(list(FILTERS), len(z)))]),
                 "first version (S_sel)": torch.stack([each[f][i] for i, f in enumerate(chosen)]), **{f"always {v}": torch.cat([model(torch.tensor(np.stack([f(im) for im in b]), dtype=torch.float32)).argmax(1) for b in np.array_split(normal(z).numpy(), max(1, len(z) // 250))]) == y for v, f in VIEWS.items() if v not in FILTERS},
                 "the vote": voted(model, z, y)}
        out["accuracy"][name] = {k: round(100 * v.float().mean().item(), 1) for k, v in score.items()}
        out["chosen"][name] = {f: chosen.count(f) for f in FILTERS}
        print(name, out["accuracy"][name], out["chosen"][name], f"{time.time() - start:.0f}s", flush=True)
    import pathlib; pathlib.Path(a.out).parent.mkdir(exist_ok=True); pathlib.Path(a.out).write_text(json.dumps(out, indent=1))


def _step(model, x, y):
    x = x.clone().requires_grad_(); return torch.autograd.grad(F.cross_entropy(model(normal(x)), y), x)[0].sign()


if __name__ == "__main__": main()

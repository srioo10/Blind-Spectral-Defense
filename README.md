# Blind Spectral Defense

**Cleans images that were tampered with to fool a classifier, without knowing which attack was used.**

![Attacked images before and after cleaning](paper_figures/fig5_visual_grid.png)

An adversarial attack changes each pixel a little, tuned so that the classifier sees something else. That tuning is fragile. This defence cleans the image
four mild ways (bilateral, bilateral + median, bilateral + Gaussian, JPEG), shows the classifier all four and averages what it says. The attack rarely
survives all of them, and the object always does.

How often the classifier is right, on 1000 CIFAR-10 test images with every pixel changed by at most 8/255:

| | no attack | FGSM | PGD | Square (sees only the output) |
|---|---|---|---|---|
| no defence | **95%** | 27% | 0% | 6% |
| first version of this project | 65% | 28% | 18% | 50% |
| best single filter on average (bilateral + Gaussian) | 75% | 54% | 60% | 69% |
| **the vote** | 86% | **55%** | 57% | **78%** |

The images and the pass rule ([`results/vote_rule.md`](results/vote_rule.md)) were fixed before scoring, and the classifier isn't one I trained. `python evaluate.py` repeats it in a few CPU hours.

**What it doesn't stop:** an attacker who has the model *and* knows about the vote. Sending the attack through all four cleanups brings it down to 12%. For that you
need adversarial training. This is for attacks made without knowing the defence, or for a classifier you can't retrain. It also costs four passes through the model and 9 points on clean images.

## Try it

Needs Python 3.10 or newer. Install the PyTorch build for your machine first (see pytorch.org), then:

```bash
git clone https://github.com/srioo10/Blind-Spectral-Defense.git
cd Blind-Spectral-Defense
python -m venv .venv && source .venv/bin/activate
pip install -e .
blind-defense                       # opens on http://127.0.0.1:7860
```

The demo attacks a CIFAR-10 image in front of you and then defends it. The first start downloads a trained ResNet18 (43 MB), so there's nothing to train.
It listens on localhost only; set `BLIND_DEFENSE_HOST=0.0.0.0` to share it on your network.

```python
from blind_defense import BlindDefenseSystem

result = BlindDefenseSystem().defend(image)      # (32, 32, 3), float32 in [0, 1]
result["label"], result["confidence"]            # what the vote says it is
result["defended_image"]                         # the cleaned copy that backs the winner most
```

Already have a classifier? `blind_defense.vote(model, batch)` works with any PyTorch model that takes CIFAR-normalized images.

## The first version, and why it's gone

This started as a frequency idea: estimate the attack's spectrum from the model's gradients, then pick the one filter that removes the most attack and the least
image (`S_sel`). When I tested it on a classifier it wasn't built with, it did worse than picking a filter at random, because the gradient says little about
the attack and the score always liked the two strongest blurs. Knowing the best filter for each image would have scored 58 to 91%, so filters weren't the problem, choosing one was.
Voting doesn't have to choose.

The old method is still there as `defend(image, method="spectral")`. Its study is in [`docs/FINAL_PROJECT_REPORT.md`](docs/FINAL_PROJECT_REPORT.md), with numbers from its own
classifier, and the `phase1` to `phase7` scripts reproduce it (`pip install -e '.[experiments]'`).

Companion to [WaveFence](https://github.com/srioo10/WaveFence), which looks at the same problem from the model's side.

## Tests

```bash
pip install -e '.[test]'
python -m pytest
```

The tests run on CPU with no downloads: the whole defence on a random model, the vote with a fooled view,
the old filter score on a known attack pattern, the filters on noise, and the attack budgets. CI runs them on every push. They check that the code works, not the
numbers above.

## Licence

MIT, see [LICENSE](LICENSE).

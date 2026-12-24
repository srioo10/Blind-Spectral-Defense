# Blind Spectral Defense

**Helps an image classifier see through images that were changed to fool it.**

An attacker can change an image so little that you don't notice, and the classifier suddenly sees something else. The trick is fragile, though. This cleans the image in four mild ways, shows the classifier all four and lets them vote. An answer it's surer about counts for more.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/vote-dark.png">
  <img src="docs/vote-light.png" width="800" alt="Three attacked images and what the classifier says about each cleaned copy. The vote gets the cat and the ship right again. The airplane still fools it.">
</picture>

The vote saves the cat and the ship here. The airplane still fools it.

## How well does it work?

1000 CIFAR-10 images, with the classifier's score before and after:

| | Without | With the vote |
|---|---|---|
| PGD, a strong attack | 0% | **57%** |
| FGSM, a quick one | 27% | **55%** |
| Square, which only sees the answers | 6% | **78%** |
| images nobody attacked | 95% | 86% |

The last row is the price: it gets 9 points worse on normal images. The test's rules were [written down first](results/vote_rule.md).

## Try it

You need Python 3.10 or newer.

```bash
git clone https://github.com/srioo10/Blind-Spectral-Defense.git
cd Blind-Spectral-Defense
python -m venv .venv && source .venv/bin/activate
pip install -e .
blind-defense                       # opens on http://127.0.0.1:7860
```

The demo attacks an image in front of you and then defends it. It downloads a trained model (43 MB) the first time.

In your own code, with any PyTorch model that takes CIFAR-normalized images:

```python
from blind_defense import vote
probabilities, best_view, cleaned = vote(model, batch)
```

## Limits

- **An attacker who knows about the vote still wins.** Attacking all four copies at once brings it down to 12%. Against that you need adversarial training.
- It runs the model four times per image.
- It was tested on small images (CIFAR-10) with one classifier.

It began as something else, and that version did worse than picking at random. [What went wrong](docs/first-version.md).

Sister project: [WaveFence](https://github.com/srioo10/WaveFence), which measures how easy a model is to fool.

MIT licence. By Sooraj S.

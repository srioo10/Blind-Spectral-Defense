"""Clean the image a few mild ways and let the classifier vote.

An attack is tuned to the exact pixels it was made on. Four light cleanups each disturb it differently but leave the object alone,
so the true class tends to win once their probabilities are averaged. Nothing about the attack is estimated or assumed.
"""
import numpy as np
import torch

from .filters import VIEWS


def vote(model, batch, device="cpu"):
    """(probabilities, name of the best view, cleaned images) for normalized (N, 3, H, W) images. The best view is the one that backs the winner most."""
    views = {n: np.stack([f(im) for im in batch]).astype(np.float32) for n, f in VIEWS.items()}
    with torch.no_grad(): p = np.stack([torch.softmax(model(torch.tensor(v, device=device)), 1).cpu().numpy() for v in views.values()])      # views x images x classes
    mean = p.mean(0); win = mean.argmax(1); i = np.arange(len(batch)); best = p[:, i, win].argmax(0); names = list(VIEWS)
    return mean, [names[b] for b in best], np.stack([views[names[b]][k] for k, b in enumerate(best)])


__all__ = ["vote"]

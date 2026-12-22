# The vote: the rule, written before scoring it

Written 2026-12-22. The first version of this defence guessed the attack's spectrum and picked one filter for it. On 1000 CIFAR-10 test images
(0 to 999, `first_version.json`) it did worse than picking a filter at random. The vote replaces it. It was designed on test images 5000 to 5299 only.

**Test:** `evaluate.py --first 1000 --images 1000`, images nobody looked at, with a classifier this project didn't train. FGSM, PGD (20 steps) and Square (1000 tries), all at 8/255, run once.

**The vote passes if** it beats the first version by at least 10 points under each of the three attacks, no single fixed filter has a better average over the three, and it keeps
at least 80% on images nobody attacked.

An attacker who knows about the vote and sends gradients through it is measured too, but isn't part of the rule: filters alone aren't expected to stop that.

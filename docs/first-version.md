# The first version, and why it's gone

This started as a frequency idea: estimate the attack's spectrum from the model's gradients, then pick the one filter that removes the most attack and the least
image (`S_sel`). When I tested it on a classifier it wasn't built with, it did worse than picking a filter at random, because the gradient says little about
the attack and the score always liked the two strongest blurs. Knowing the best filter for each image would have scored 58 to 91%, so filters weren't the problem, choosing one was.
Voting doesn't have to choose.

The old method is still there as `defend(image, method="spectral")`. Its study is in [`FINAL_PROJECT_REPORT.md`](FINAL_PROJECT_REPORT.md), with numbers from its own
classifier, and the `phase1` to `phase7` scripts reproduce it (`pip install -e '.[experiments]'`).

Companion to [WaveFence](https://github.com/srioo10/WaveFence), which looks at the same problem from the model's side.

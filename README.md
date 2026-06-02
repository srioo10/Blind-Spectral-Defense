# Blind Spectral Defense

Blind Spectral Defense is a research prototype for adaptive adversarial-image defense. It estimates perturbation structure without knowing the attack type, scores candidate filters using a selectivity ratio, and applies the filter predicted to suppress the attack while preserving image content.

The project includes the full experiment pipeline, a reusable `blind_defense` Python module, paper-style figures, and a Gradio demo.

## Highlights

- Blind perturbation estimation from model gradients
- Adaptive filter selection without attack labels
- Selectivity ratio: `S_sel = attack overlap / image destruction`
- Four defense filters: low-pass, Gaussian, median, and bilateral
- CIFAR-10 experiments against FGSM, PGD, DeepFool, CW, and unseen Square Attack
- Gradio interface for single-image, batch, and attack-defense demos

## Project Structure

```text
.
|-- blind_defense/              # Deployable Python module and Gradio app
|-- phase1_setup.py             # Dataset/model setup
|-- phase2_attacks.py           # Adversarial attack generation
|-- phase3_blind_estimator.py   # Blind perturbation estimation
|-- phase4_filter_profiles.py   # Defense filter profiling
|-- phase5_spectral_overlap.py  # S_sel metric validation
|-- phase6_validation.py        # Defense validation and ablations
|-- phase7_figures.py           # Paper figure generation
|-- paper_figures/              # Final figures
|-- FINAL_PROJECT_REPORT.md     # Project report
|-- requirements.txt            # Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
```

The Gradio app expects trained/model artifacts in a `project_data/` directory, including:

```text
project_data/
|-- resnet18_cifar10.pth
|-- clean_tensors.npy
|-- clean_labels.npy
|-- H_lowpass_mean.npy
|-- H_gaussian_mean.npy
|-- H_median_mean.npy
|-- H_bilateral_mean.npy
```

If these files are not included in the repository, generate them by running the phase scripts in order or provide them separately through GitHub Releases, Git LFS, Hugging Face, or another artifact store.

## Run the Demo

```bash
python -m blind_defense.app
```

The local app opens at:

```text
http://localhost:7860
```

## Python API

```python
from blind_defense import BlindDefenseSystem

system = BlindDefenseSystem("project_data")
result = system.defend(image_hwc, image_format="hwc")

print(result["filter_selected"])
print(result["S_scores"])
defended_image = result["defended_image"]
```

## Method Summary

1. Estimate an adversarial perturbation from gradients without using a clean reference image.
2. Convert the perturbation and image signal into radial spectral profiles.
3. Score each defense filter with `S_sel`.
4. Select the filter with the highest score.
5. Apply the selected filter and return the defended image.

## Reported Results

From the included project report:

- Baseline CIFAR-10 model accuracy: 94.70%
- Average blind-estimation improvement over random baseline: 45% KL reduction
- Per-attack S_sel correlation with defense effectiveness: above 0.98
- Main defense recovery: about +10% above no defense
- Unseen Square Attack recovery: about +22%

These results are from the local experimental pipeline and should be reproduced before using the method as a benchmark claim.

## Notes for GitHub

Generated files such as `__pycache__/`, `.pyc`, local datasets, checkpoints, and large `.npy` artifacts should generally be excluded from normal commits unless they are intentionally published as reproducibility assets.

## Citation

```bibtex
@article{blind_spectral_defense,
  title={Blind Spectral Defense: Adaptive Filter Selection Without Attack Knowledge},
  author={Sooraj S},
  year={2026}
}
```

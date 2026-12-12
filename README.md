# Blind Spectral Defense

**Cleans adversarial images before they reach the classifier, without knowing which attack was used. It estimates the attack's noise spectrum from the model's gradients and picks the filter that removes that noise while keeping the image.**

![Attacked images before and after the chosen filter](paper_figures/fig5_visual_grid.png)

Most input-filter defenses apply one fixed filter to every image. Attacks differ, though: some hide noise in fine texture, others in smoother patterns. This project scores four classic filters (low-pass, Gaussian, median, bilateral) per image with a selectivity ratio, `S_sel = attack overlap / image destruction`, and applies the best one.

Companion to [WaveFence](https://github.com/srioo10/WaveFence), which looks at the same frequency view from the model's side.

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
|-- docs/                       # Project report and figure notes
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

From the project report (CIFAR-10, ResNet18):

- Baseline CIFAR-10 model accuracy: 94.70%
- Average blind-estimation improvement over random baseline: 45% KL reduction
- Per-attack S_sel correlation with defense effectiveness: above 0.98
- Main defense recovery: about +10% above no defense
- Unseen Square Attack recovery: about +22%

These results are from the local experimental pipeline and should be reproduced before using the method as a benchmark claim.

Full write-up: [`docs/FINAL_PROJECT_REPORT.md`](docs/FINAL_PROJECT_REPORT.md).

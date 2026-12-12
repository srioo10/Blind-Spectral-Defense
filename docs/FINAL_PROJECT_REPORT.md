# Blind Spectral Defense System - Final Project Report

## Overview

Blind Spectral Defense is an adversarial defense pipeline that selects an image restoration filter without knowing the attack type. The system estimates perturbation structure from model gradients, evaluates multiple defense filters with a spectral selectivity score, and applies the filter predicted to suppress adversarial energy while preserving the original image signal.

Project dates: April 5-8, 2026  
Status: Research prototype with deployable Gradio demo  
Dataset/model scope: CIFAR-10 with a ResNet18-style classifier

## Executive Summary

The project built and validated a complete adversarial defense workflow:

- Trained or loaded a CIFAR-10 ResNet18-style classifier.
- Generated adversarial examples for FGSM, PGD, DeepFool, CW, and Square Attack.
- Estimated adversarial perturbations blindly, without a clean reference image.
- Characterized four defense filters in the frequency domain.
- Defined and tested the selectivity ratio `S_sel`.
- Built a deployable Python module and Gradio interface.

Reported headline results:

- Baseline model accuracy: 94.70%
- Blind estimation: 45% KL reduction versus random baseline
- S_sel per-attack correlation with defense effectiveness: above 0.98
- Filter ranking correctness: 4/4 attack families in the reported experiments
- Average defense recovery: about +10% above no defense
- Unseen Square Attack recovery: about +22%

## Core Idea

Most simple defenses apply a fixed filter, such as always using median filtering or Gaussian blur. This project instead chooses the filter adaptively.

The core score is:

```text
S_sel = Overlap / Destruction
```

Where:

- `Overlap` measures how much adversarial perturbation energy a filter is expected to suppress.
- `Destruction` measures how much useful image energy the same filter is expected to remove.

A high `S_sel` means the filter is selective: it removes more attack signal than image signal.

## Phase 1: Model Training and Dataset Preparation

File: `phase1_setup.py`

Main outputs:

- `resnet18_cifar10.pth`
- `clean_tensors.npy`
- `clean_labels.npy`
- `clean_uint8.npy`
- `holdout_tensors.npy`
- `phase1_metadata.json`

Work completed:

- Adapted ResNet18 for 32x32 CIFAR-10 images.
- Replaced the original large first convolution with a 3x3 convolution.
- Removed max pooling to preserve small-image spatial detail.
- Created balanced main and holdout splits with seed 42.

Reported result:

```text
Model: ResNet18_CIFAR
Baseline test accuracy: 94.70%
Main images: 1000
Holdout images: 200
```

## Phase 2: Adversarial Attack Generation

File: `phase2_attacks.py`

Main outputs:

- `adv_fgsm.npy`, `adv_pgd.npy`, `adv_deepfool.npy`, `adv_cw.npy`
- `delta_fgsm.npy`, `delta_pgd.npy`, `delta_deepfool.npy`, `delta_cw.npy`
- `adv_square.npy`, `delta_square.npy`
- `phase2_metadata.json`

Work completed:

- Generated adversarial examples for FGSM, PGD, DeepFool, and CW.
- Generated Square Attack as an unseen attack for generalization testing.
- Stored true perturbations as `delta = adversarial - clean`.

Reported attack summary:

```text
FGSM:     epsilon=0.03, success rate about 85.3%
PGD:      epsilon=0.03, success rate about 94.7%
DeepFool: average L-infinity about 0.018, success rate about 98.2%
CW:       average L-infinity about 0.035, success rate about 99.1%
Square:   epsilon=0.05, success rate about 96.0%
```

## Phase 3: Blind Perturbation Estimation

File: `phase3_blind_estimator.py`

Main outputs:

- `delta_hat_fgsm.npy`
- `delta_hat_pgd.npy`
- `delta_hat_deepfool.npy`
- `delta_hat_cw.npy`
- `delta_hat_square.npy`
- `phase3_metadata.json`

Method:

```text
For each adversarial image:
1. Compute model gradients with respect to the input image.
2. Convert gradients into a channel-wise perturbation magnitude estimate.
3. Normalize the estimate.
4. Use the result as delta_hat.
```

Reported result:

```text
Average improvement: about 45% KL reduction versus random baseline
```

## Phase 4: Filter Profile Characterization

File: `phase4_filter_profiles.py`

Main outputs:

- `H_lowpass_mean.npy`, `H_lowpass_std.npy`
- `H_gaussian_mean.npy`, `H_gaussian_std.npy`
- `H_median_mean.npy`, `H_median_std.npy`
- `H_bilateral_mean.npy`, `H_bilateral_std.npy`
- `phase4_filter_profiles.png`

Filters studied:

- Low-pass filtering
- Gaussian blur
- Median filtering
- Bilateral filtering

Work completed:

- Applied each filter to held-out examples.
- Measured attenuation in the frequency domain.
- Collapsed frequency responses into radial profiles.
- Stored each filter profile as a reusable artifact.

## Phase 5: Selectivity Ratio Validation

File: `phase5_spectral_overlap.py`

Main outputs:

- `S_sel_true_matrix.npy`
- `S_sel_per_image_fgsm.npy`
- `S_sel_per_image_pgd.npy`
- `S_sel_per_image_deepfool.npy`
- `S_sel_per_image_cw.npy`
- `phase5_S_matrix.png`
- `phase5_correlation.png`
- `phase5_defense_heatmap.png`

Work completed:

- Computed `S_sel` for filter and attack combinations.
- Compared the score against measured defense effectiveness.
- Checked whether high-scoring filters recovered more classifier accuracy.

Reported result:

```text
Global correlation with defense effectiveness: r = 0.4678
Per-attack correlations: above 0.98
Filter ranking correctness: 4/4 attack families
```

## Phase 6: Defense Validation

File: `phase6_validation.py`

Main outputs:

- `S_revised_per_image_*.npy`
- `phase6_ablation.png`
- `phase6_rq3_strategies.png`
- `phase6_rq4_square.png`
- `phase6_metadata.json`

Work completed:

- Applied the selected defense filter to adversarial images.
- Compared S_sel selection with random and oracle-style baselines.
- Tested generalization on Square Attack.

Reported result:

```text
Average recovery on main attacks: about +10% above no defense
Unseen Square Attack recovery: about +22%
```

## Phase 7: Figure Generation

File: `phase7_figures.py`

Main outputs:

- `paper_figures/fig1_radial_psd.png`
- `paper_figures/fig2_filter_profiles.png`
- `paper_figures/fig3_S_matrix.png`
- `paper_figures/fig4_correlation.png`
- `paper_figures/fig5_visual_grid.png`
- `paper_figures/fig6_ablation_rq4.png`

Work completed:

- Generated final paper-style visualizations.
- Created figures for spectral profiles, filter profiles, S matrices, correlations, visual comparisons, and ablations.

## Deployable Module

Location: `blind_defense/`

```text
blind_defense/
|-- estimator.py      # Blind perturbation estimation
|-- filters.py        # Defense filters and normalization helpers
|-- selector.py       # S_sel computation and filter selection
|-- pipeline.py       # End-to-end defense system
|-- attacks.py        # Attack generation and classification helpers
|-- app.py            # Gradio web interface
|-- requirements.txt  # Module dependencies
|-- README.md         # Module documentation
|-- __init__.py
```

The main API is:

```python
from blind_defense import BlindDefenseSystem

system = BlindDefenseSystem("project_data")
result = system.defend(image_hwc, image_format="hwc")
```

Returned fields:

```text
defended_image   HWC image in [0, 1]
filter_selected  selected filter name
S_scores         selectivity scores for all filters
metrics          image quality metrics such as SSIM
```

## Gradio Application

File: `blind_defense/app.py`

The app includes:

- Single-image defense
- Batch processing
- Adversarial attack-defense demonstration

Run with:

```bash
python -m blind_defense.app
```

Expected local URL:

```text
http://localhost:7860
```

## Required Runtime Artifacts

The app expects a `project_data/` directory containing the trained model and filter/data artifacts.

Important files include:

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

If these artifacts are not committed to GitHub, they should be generated from the phase scripts or distributed separately through GitHub Releases, Git LFS, Hugging Face, Google Drive, or another artifact store.

## Research Contributions

1. A blind perturbation estimation pipeline that does not require a clean reference image.
2. A spectral selectivity metric for comparing defense filters.
3. Adaptive per-image filter selection instead of a fixed static defense.
4. Evidence of generalization to an unseen attack family.
5. A runnable demo and Python module for experimentation.

## Limitations

- The method does not fully recover clean accuracy.
- The experiments are limited to CIFAR-10 scale images.
- The filter bank contains only four filters.
- The current repository needs external model/data artifacts for the app to run.
- Claims should be reproduced before using the method as a benchmark result.

## Recommended GitHub Packaging

Commit:

```text
blind_defense/
phase1_setup.py
phase2_attacks.py
phase3_blind_estimator.py
phase4_filter_profiles.py
phase5_spectral_overlap.py
phase6_validation.py
phase7_figures.py
paper_figures/
README.md
requirements.txt
FINAL_PROJECT_REPORT.md
PAPER_FIGURES_ANALYSIS.md
FIGURES_QUICK_REFERENCE.md
```

Avoid committing:

```text
__pycache__/
*.pyc
large generated .npy files unless intentionally published
model checkpoints unless using Git LFS or Releases
```

## Next Steps

- Add a `.gitignore`.
- Decide how to distribute `project_data/`.
- Fix or normalize broken Unicode text in source comments and UI strings.
- Add reproducibility instructions for each phase.
- Add a small smoke test for `BlindDefenseSystem`.

## Conclusion

Blind Spectral Defense is a solid research prototype and a worthwhile GitHub project. It is strongest as a portfolio/research repository that demonstrates an original defense idea, a complete experiment pipeline, and a deployable interface. With cleaned artifacts and reproducibility instructions, it can become a clear and credible public project.

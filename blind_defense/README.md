# Blind Spectral Defense System

A deployable adversarial defense system that selects optimal filters **without knowing the attack type**.

## Quick Start

### Install
From the repository root: `pip install -e .`, then build `project_data/` as the main README says.

### Launch Gradio app
```bash
blind-defense
```

Opens at `http://127.0.0.1:7860`

### Python API
```python
from blind_defense import BlindDefenseSystem

system = BlindDefenseSystem("path/to/project_data")
result = system.defend(image_chw)  # (3, 32, 32) normalized image

print(f"Selected filter: {result['filter_selected']}")
print(f"S_sel scores: {result['S_scores']}")
defended_image = result['defended_image']
```

## Architecture

```
blind_defense/
├── estimator.py    # Blind perturbation estimation
├── filters.py      # 4 defense filters (lowpass, gaussian, median, bilateral)
├── selector.py     # Selectivity ratio S_sel computation
├── pipeline.py     # End-to-end orchestration
├── app.py          # Gradio web interface
└── __init__.py
```

## How It Works

1. **Estimate perturbation** (blind) using spectral-gradient analysis
2. **Compute S_sel** for all 4 filters:
   - S_sel = overlap_term / destruction_penalty
   - Overlap: how much filter suppresses attack
   - Destruction: how much filter destroys image signal
3. **Select best filter** (argmax S_sel)
4. **Apply filter** and return defended image

## Performance

- **Held-out accuracy**: +10.38% above no defense
- **Oracle gap**: 12.25% (blind vs hindsight oracle)
- **Filter selection**: 4/4 correct on CIFAR-10 attacks
- **Generalization**: Works on unseen Square Attack

## Citation

```bibtex
@article{blind_spectral_defense,
  title={Blind Spectral Defense: Adaptive Filter Selection Without Attack Knowledge},
  author={Sooraj S and Collaborators},
  year={2026}
}
```

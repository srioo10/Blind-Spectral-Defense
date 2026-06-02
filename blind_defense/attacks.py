"""
Adversarial Attack Generator + Image Classifier

Attacks are calibrated for 32x32 CIFAR-10 images:
  - epsilon=0.03 for FGSM  (strong enough to fool, weak enough to recover)
  - epsilon=0.03 for PGD   (same budget, more iterations)

epsilon=0.1 on 32x32 is basically maximum visible distortion —
the model gets fooled with 99% confidence and NO filter can recover it.
epsilon=0.03 is the standard benchmark from Madry et al. 2018.
"""

import numpy as np
import torch
import torch.nn.functional as F

CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD  = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def _normalize_torch(img_chw_01_np, device):
    """[0,1] CHW numpy → normalized torch tensor."""
    t    = torch.tensor(img_chw_01_np[np.newaxis], dtype=torch.float32, device=device)
    mean = torch.tensor(CIFAR_MEAN, device=device).reshape(1, 3, 1, 1)
    std  = torch.tensor(CIFAR_STD,  device=device).reshape(1, 3, 1, 1)
    return (t - mean) / std


def classify_image(img_hwc_01, model, device):
    """
    Classify a [0,1] HWC image.

    Returns:
        pred_idx:   int
        pred_name:  str
        confidence: float
        top5:       list of (name, prob)
    """
    model.eval()
    img_chw = img_hwc_01.transpose(2, 0, 1)
    with torch.no_grad():
        t_norm = _normalize_torch(img_chw, device)
        logits = model(t_norm)
        probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred     = int(probs.argmax())
    top5_idx = probs.argsort()[::-1][:5]
    top5     = [(CIFAR10_CLASSES[i], float(probs[i])) for i in top5_idx]
    return pred, CIFAR10_CLASSES[pred], float(probs[pred]), top5


def fgsm_attack(img_hwc_01, model, device, epsilon=0.03):
    """
    FGSM: single-step gradient attack.
    epsilon=0.03 is the standard CIFAR-10 benchmark (Madry et al. 2018).
    DO NOT use epsilon>0.05 on 32x32 — attack becomes unrecoverable.
    """
    model.eval()
    img_chw = img_hwc_01.transpose(2, 0, 1).astype(np.float32)

    t = torch.tensor(img_chw[np.newaxis], dtype=torch.float32,
                     requires_grad=True, device=device)
    mean = torch.tensor(CIFAR_MEAN, device=device).reshape(1, 3, 1, 1)
    std  = torch.tensor(CIFAR_STD,  device=device).reshape(1, 3, 1, 1)

    logits = model((t - mean) / std)
    pred   = logits.argmax(dim=1).detach()
    loss   = F.cross_entropy(logits, pred)
    loss.backward()

    adv_chw = img_chw + epsilon * np.sign(t.grad.detach().cpu().numpy()[0])
    adv_chw = np.clip(adv_chw, 0, 1).astype(np.float32)
    delta   = adv_chw - img_chw

    return adv_chw.transpose(1, 2, 0), delta.transpose(1, 2, 0)


def pgd_attack(img_hwc_01, model, device, epsilon=0.03, alpha=0.007, steps=20):
    """
    PGD: iterative projected gradient attack.
    epsilon=0.03, alpha=0.007, steps=20 — strong but recoverable.
    """
    model.eval()
    img_chw  = img_hwc_01.transpose(2, 0, 1).astype(np.float32)
    x_orig   = torch.tensor(img_chw[np.newaxis], dtype=torch.float32, device=device)
    mean     = torch.tensor(CIFAR_MEAN, device=device).reshape(1, 3, 1, 1)
    std      = torch.tensor(CIFAR_STD,  device=device).reshape(1, 3, 1, 1)

    with torch.no_grad():
        pred = model((x_orig - mean) / std).argmax(dim=1)

    # Random start within epsilon ball
    x_adv = x_orig + torch.empty_like(x_orig).uniform_(-epsilon * 0.5, epsilon * 0.5)
    x_adv = x_adv.clamp(0, 1).detach()

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        logits = model((x_adv - mean) / std)
        loss   = F.cross_entropy(logits, pred)
        loss.backward()

        x_adv = x_adv + alpha * x_adv.grad.sign()
        x_adv = torch.max(torch.min(x_adv, x_orig + epsilon), x_orig - epsilon)
        x_adv = x_adv.clamp(0, 1).detach()

    adv_chw = x_adv[0].cpu().numpy().astype(np.float32)
    delta   = adv_chw - img_chw
    return adv_chw.transpose(1, 2, 0), delta.transpose(1, 2, 0)


def deepfool_attack(img_hwc_01, model, device, max_iter=30, overshoot=0.02):
    """DeepFool: minimal perturbation to cross decision boundary."""
    model.eval()
    img_chw = img_hwc_01.transpose(2, 0, 1).astype(np.float32)
    mean    = torch.tensor(CIFAR_MEAN, device=device).reshape(1, 3, 1, 1)
    std     = torch.tensor(CIFAR_STD,  device=device).reshape(1, 3, 1, 1)

    x_orig = torch.tensor(img_chw[np.newaxis], dtype=torch.float32, device=device)
    x_pert = x_orig.clone()

    with torch.no_grad():
        pred_orig = model((x_orig - mean) / std).argmax().item()

    for _ in range(max_iter):
        x_pert = x_pert.detach().requires_grad_(True)
        logits = model((x_pert - mean) / std)[0]
        pred   = logits.argmax().item()
        if pred != pred_orig:
            break

        grads, fs = [], []
        for c in range(10):
            if c == pred:
                continue
            g = torch.autograd.grad(logits[c] - logits[pred], x_pert,
                                    retain_graph=True)[0]
            grads.append(g.detach())
            fs.append((logits[c] - logits[pred]).item())

        ws = [abs(fs[i]) / (grads[i].norm().item() + 1e-8) for i in range(len(fs))]
        l  = int(np.argmin(ws))
        r  = (abs(fs[l]) / (grads[l].norm()**2 + 1e-8)) * grads[l]
        x_pert = (x_pert + (1 + overshoot) * r).clamp(0, 1).detach()

    adv_chw = x_pert[0].cpu().numpy().astype(np.float32)
    delta   = adv_chw - img_chw
    return adv_chw.transpose(1, 2, 0), delta.transpose(1, 2, 0)


ATTACK_FNS = {
    "fgsm":     fgsm_attack,
    "pgd":      pgd_attack,
    "deepfool": deepfool_attack,
}


def generate_attack(img_hwc_01, attack_type, model, device):
    """
    Generate adversarial example.

    Args:
        img_hwc_01:  (H, W, 3) float32 [0,1]
        attack_type: 'fgsm' | 'pgd' | 'deepfool'
        model:       ResNet18_CIFAR
        device:      torch device

    Returns:
        adv_hwc_01:  (H, W, 3) adversarial image [0,1]
        delta_hwc:   (H, W, 3) perturbation
    """
    key = attack_type.lower()
    if key not in ATTACK_FNS:
        raise ValueError(f"Unknown attack '{attack_type}'. Options: {list(ATTACK_FNS)}")
    return ATTACK_FNS[key](img_hwc_01, model, device)


__all__ = ["generate_attack", "classify_image", "CIFAR10_CLASSES", "ATTACK_FNS"]
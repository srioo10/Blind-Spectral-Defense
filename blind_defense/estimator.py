import numpy as np
import torch

EPS = 1e-8
N_BINS = 16


def compute_psd_2d(signal_hw):
    """Compute 2D power spectral density"""
    F = np.fft.fft2(signal_hw.astype(np.float64))
    F = np.fft.fftshift(F)
    return np.abs(F) ** 2


def radial_profile(psd_hw, n_bins=N_BINS):
    """Collapse 2D PSD to radial bins"""
    H, W = psd_hw.shape
    cy, cx = H // 2, W // 2
    y, x = np.ogrid[:H, :W]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_max = np.sqrt(cx ** 2 + cy ** 2)
    edges = np.linspace(0, r_max, n_bins + 1)
    prof = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (r >= edges[i]) & (r < edges[i + 1])
        if mask.sum() > 0:
            prof[i] = psd_hw[mask].mean()
    return prof / (prof.sum() + EPS)


def estimate_delta_hat(img_chw_normalized, model, device):
    model.eval()

    img_tensor = torch.tensor(
        img_chw_normalized[np.newaxis], dtype=torch.float32, requires_grad=True
    ).to(device)

    logits = model(img_tensor)
    loss = logits.max(dim=1)[0].sum()
    loss.backward()

    grad = img_tensor.grad.detach().cpu().numpy()[0]  # (3, H, W)

    # Spectral analysis of gradient (unused directly but kept for future use)
    grad_spectrum = np.zeros(grad.shape[1:])
    for c in range(grad.shape[0]):
        grad_spectrum += compute_psd_2d(grad[c])
    grad_spectrum /= grad.shape[0]

    # Normalize gradient magnitude per channel → perturbation estimate
    grad_norm = np.clip(np.abs(grad) / (np.abs(grad).max() + EPS), 0, 1)
    delta_hat = grad_norm * 0.1  # scale to realistic perturbation magnitude

    return delta_hat


__all__ = ["estimate_delta_hat", "compute_psd_2d", "radial_profile"]
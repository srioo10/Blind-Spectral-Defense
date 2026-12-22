"""
Defense Filters

Four filters for adversarial defense:
  1. Low-pass (ideal): hard cutoff in frequency domain
  2. Gaussian: smooth frequency domain response
  3. Median: nonlinear spatial domain filter
  4. Bilateral: edge-preserving spatial domain filter

CRITICAL for 32x32 CIFAR images:
  - ksize=3 median covers only ~0.9% of image pixels — nearly useless
  - ksize=5 median covers ~2.4% — much stronger, actually removes perturbations
  - Lowpass cutoff=0.20 instead of 0.30 — more aggressive HF removal
  - Gaussian sigma=0.6 instead of 1.0 — tighter rolloff
"""

import numpy as np
import cv2

CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD  = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


def denormalize(img_chw_normalized):
    """CIFAR normalized CHW → [0,1] HWC"""
    img = img_chw_normalized.transpose(1, 2, 0)
    img = img * CIFAR_STD + CIFAR_MEAN
    return np.clip(img, 0, 1).astype(np.float32)


def normalize(img_hwc_01):
    """[0,1] HWC → CIFAR normalized CHW"""
    img = img_hwc_01.astype(np.float32).transpose(2, 0, 1)
    return (img - CIFAR_MEAN.reshape(3, 1, 1)) / CIFAR_STD.reshape(3, 1, 1)


def _is_small(H, W):
    return min(H, W) <= 32


def lowpass_filter(img_chw_normalized, cutoff_frac=None):
    """Ideal low-pass: hard frequency cutoff. Tighter for small images."""
    H, W   = img_chw_normalized.shape[1:]
    if cutoff_frac is None:
        cutoff_frac = 0.20 if _is_small(H, W) else 0.30

    img_01 = denormalize(img_chw_normalized)
    result = np.zeros_like(img_01)

    cy, cx = H // 2, W // 2
    y, x   = np.ogrid[:H, :W]
    r      = np.sqrt((x - cx)**2 + (y - cy)**2)
    r_max  = np.sqrt(cx**2 + cy**2)
    mask   = (r < cutoff_frac * r_max).astype(np.float32)

    for c in range(3):
        F      = np.fft.fftshift(np.fft.fft2(img_01[:, :, c]))
        result[:, :, c] = np.clip(
            np.fft.ifft2(np.fft.ifftshift(F * mask)).real, 0, 1
        )
    return normalize(result)


def gaussian_filter(img_chw_normalized, sigma=None):
    """Gaussian frequency-domain filter. Tighter sigma for small images."""
    H, W   = img_chw_normalized.shape[1:]
    if sigma is None:
        sigma = 0.6 if _is_small(H, W) else 1.0

    img_01 = denormalize(img_chw_normalized)
    cy, cx = H // 2, W // 2
    u      = np.arange(W) - cx
    v      = np.arange(H) - cy
    u, v   = np.meshgrid(u, v)
    H_g    = np.exp(-2 * np.pi**2 * sigma**2 * (u**2 + v**2) / max(H, W)**2)

    result = np.zeros_like(img_01)
    for c in range(3):
        F      = np.fft.fftshift(np.fft.fft2(img_01[:, :, c]))
        result[:, :, c] = np.clip(
            np.fft.ifft2(np.fft.ifftshift(F * H_g)).real, 0, 1
        )
    return normalize(result)


def median_filter(img_chw_normalized, ksize=None):
    """
    Median filter. ksize=5 for 32x32 — critical difference.
    ksize=3 on 32x32 CIFAR is nearly ineffective against epsilon>=0.03 attacks.
    """
    H, W   = img_chw_normalized.shape[1:]
    if ksize is None:
        ksize = 5 if _is_small(H, W) else 3

    img_01   = denormalize(img_chw_normalized)
    img_u8   = (img_01 * 255).astype(np.uint8)
    filtered = cv2.medianBlur(img_u8, ksize=ksize)
    return normalize(filtered.astype(np.float32) / 255.0)


def bilateral_filter(img_chw_normalized, d=None, sigma_color=None, sigma_space=None):
    """Bilateral filter. Stronger params for small images."""
    H, W = img_chw_normalized.shape[1:]
    if _is_small(H, W):
        d            = d            or 7
        sigma_color  = sigma_color  or 60
        sigma_space  = sigma_space  or 60
    else:
        d            = d            or 9
        sigma_color  = sigma_color  or 75
        sigma_space  = sigma_space  or 75

    img_01   = denormalize(img_chw_normalized)
    img_u8   = (img_01 * 255).astype(np.uint8)
    filtered = cv2.bilateralFilter(img_u8, d=d,
                                   sigmaColor=sigma_color,
                                   sigmaSpace=sigma_space)
    return normalize(filtered.astype(np.float32) / 255.0)


FILTERS = {
    "lowpass":   lowpass_filter,
    "gaussian":  gaussian_filter,
    "median":    median_filter,
    "bilateral": bilateral_filter,
}


def jpeg_filter(img_chw_normalized, quality=50):
    """JPEG round trip: throws away what the eye wouldn't miss, which is where most of an attack sits."""
    u8 = (denormalize(img_chw_normalized) * 255).round().astype(np.uint8)
    out = cv2.imdecode(cv2.imencode(".jpg", u8[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)[:, :, ::-1]
    return normalize(out.astype(np.float32) / 255.0)


# What the vote looks at: bilateral first takes the noise off flat areas, then a light blur breaks up what's left at the edges.
VIEWS = {
    "bilateral":          bilateral_filter,
    "bilateral+median":   lambda im: median_filter(bilateral_filter(im), 3),
    "bilateral+gaussian": lambda im: gaussian_filter(bilateral_filter(im)),
    "jpeg":               jpeg_filter,
}


def apply_filter(img_chw_normalized, filter_name):
    if filter_name not in FILTERS:
        raise ValueError(f"Unknown filter '{filter_name}'. Options: {list(FILTERS)}")
    return FILTERS[filter_name](img_chw_normalized)


__all__ = ["apply_filter", "FILTERS", "VIEWS", "denormalize", "normalize", "CIFAR_MEAN", "CIFAR_STD"]
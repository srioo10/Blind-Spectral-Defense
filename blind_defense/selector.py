"""
Filter Selection via Selectivity Ratio S_sel

S_sel = overlap_term / destruction_penalty

Where:
  overlap_term      = dot product of perturbation PSD with filter suppression mask
  destruction_penalty = dot product of image PSD with filter suppression mask

High S_sel = good: filter selectively hits attack while sparing image content
Low S_sel  = bad:  filter destroys everything indiscriminately
"""

import numpy as np
from .estimator import compute_psd_2d

EPS    = 1e-8
N_BINS = 16


def compute_psd_spectral(arr_chw):
    """
    Compute spatially normalized 2D PSD averaged across channels.
    Input:  (3, H, W)
    Output: (H, W) normalized so values sum to 1
    """
    psd = np.zeros(arr_chw.shape[1:], dtype=np.float64)
    for c in range(arr_chw.shape[0]):
        psd += compute_psd_2d(arr_chw[c])
    psd /= arr_chw.shape[0]
    return psd / (psd.sum() + EPS)


def make_H_2d(H_filter_r, H, W):
    """
    Map a radial filter profile (N_BINS,) to a full 2D frequency grid (H, W).
    Uses concentric ring binning matching the radial_profile convention.
    """
    cy, cx = H // 2, W // 2
    y, x   = np.ogrid[:H, :W]
    r      = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_max  = np.sqrt(cx ** 2 + cy ** 2)
    edges  = np.linspace(0, r_max, N_BINS + 1)

    H_2d = np.zeros((H, W), dtype=np.float64)
    for i in range(N_BINS):
        mask = (r >= edges[i]) & (r < edges[i + 1])
        H_2d[mask] = H_filter_r[i]

    return H_2d


def compute_S_selectivity(delta_hat_chw, img_chw, H_filter_r):
    """
    Compute selectivity ratio S_sel for one filter.

    Args:
        delta_hat_chw: (3, H, W) estimated perturbation
        img_chw:       (3, H, W) input image (normalized)
        H_filter_r:    (N_BINS,) radial filter pass-band profile

    Returns:
        S_sel:              float — selectivity score (higher = better filter choice)
        overlap_term:       float — how much perturbation energy the filter suppresses
        destruction_penalty: float — how much image energy the filter destroys
    """
    H, W       = delta_hat_chw.shape[1:]
    H_2d       = make_H_2d(H_filter_r, H, W)
    suppression = 1.0 - H_2d   # what the filter removes (stop-band)

    psd_delta  = compute_psd_spectral(delta_hat_chw)
    psd_img    = compute_psd_spectral(img_chw)

    overlap    = float((psd_delta * suppression).sum())
    destruction = float((psd_img  * suppression).sum())
    S_sel      = overlap / (destruction + EPS)

    return S_sel, overlap, destruction


def select_filter(delta_hat_chw, img_chw, H_profiles):
    """
    Select the best filter by argmax S_sel.

    Args:
        delta_hat_chw: (3, H, W) estimated perturbation
        img_chw:       (3, H, W) input image (normalized)
        H_profiles:    dict {filter_name: (N_BINS,) H_r array}

    Returns:
        best_filter: str  — name of selected filter
        scores:      dict — {filter_name: S_sel_value}
    """
    scores = {}
    for fname, H_r in H_profiles.items():
        S_sel, _, _ = compute_S_selectivity(delta_hat_chw, img_chw, H_r)
        scores[fname] = S_sel

    best_filter = max(scores, key=scores.get)
    return best_filter, scores


__all__ = ["compute_S_selectivity", "select_filter", "make_H_2d", "compute_psd_spectral"]
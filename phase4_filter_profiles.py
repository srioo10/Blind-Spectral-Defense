"""
=============================================================================
PHASE 4: Filter Attenuation Profiles
Project: Blind Spectral Defense
=============================================================================
What this file does:
  1. Derives analytical frequency responses for linear filters
       - Ideal low-pass (hard cutoff at r_c = 30% of max frequency)
       - Gaussian (closed-form in frequency domain)
  2. Measures empirical attenuation profiles for nonlinear filters
       - Median filter (ksize=3)
       - Bilateral filter (d=9, sigmaColor=75, sigmaSpace=75)
     by computing E[P_out(u,v) / P_in(u,v)] over 500 natural CIFAR-10 images
  3. Reports per-bin variance as uncertainty for nonlinear filters
  4. Saves all profiles as numpy arrays for phase 5
  5. Generates Figure 2 — filter attenuation curves with uncertainty bands
=============================================================================
"""

import os
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED     = 42
np.random.seed(SEED)

SAVE_DIR = "project_data"
os.makedirs(SAVE_DIR, exist_ok=True)

CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD  = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

H, W     = 32, 32          # CIFAR-10 image size
N_BINS   = 16              # radial frequency bins
N_CALIB  = 500             # images for empirical profile estimation
EPS      = 1e-8
R_C_FRAC = 0.30            # ideal low-pass cutoff: inner 30% of frequencies


# ═════════════════════════════════════════════════════════════════════════════
# frequency domain utilities
# ═════════════════════════════════════════════════════════════════════════════

def compute_psd_2d(signal_hw):
    """2D PSD, DC-centered."""
    F   = np.fft.fft2(signal_hw.astype(np.float64))
    F   = np.fft.fftshift(F)
    return np.abs(F) ** 2

def radial_bins_mask(H, W, n_bins):
    """
    Returns (n_bins, H, W) boolean array.
    bins[i] is True for pixels in the i-th concentric ring.
    """
    cy, cx = H // 2, W // 2
    y, x   = np.ogrid[:H, :W]
    r      = np.sqrt((x - cx)**2 + (y - cy)**2)
    r_max  = np.sqrt(cx**2 + cy**2)
    edges  = np.linspace(0, r_max, n_bins + 1)
    masks  = np.zeros((n_bins, H, W), dtype=bool)
    for i in range(n_bins):
        masks[i] = (r >= edges[i]) & (r < edges[i+1])
    return masks, edges

def psd_to_radial(psd_hw, masks):
    """Collapse (H,W) PSD to (n_bins,) radial profile."""
    profile = np.zeros(len(masks))
    for i, m in enumerate(masks):
        if m.sum() > 0:
            profile[i] = psd_hw[m].mean()
    profile /= (profile.sum() + EPS)
    return profile

# precompute bin masks once — reused throughout
BIN_MASKS, BIN_EDGES = radial_bins_mask(H, W, N_BINS)
R_BINS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2   # bin centers


# ═════════════════════════════════════════════════════════════════════════════
# 1. analytical filter responses
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1/5] Computing analytical filter frequency responses...")

cy, cx = H // 2, W // 2
y_grid, x_grid = np.ogrid[:H, :W]
r_grid = np.sqrt((x_grid - cx)**2 + (y_grid - cy)**2)
r_max  = np.sqrt(cx**2 + cy**2)
r_norm = r_grid / r_max   # normalized radial frequency ∈ [0,1]

# ── ideal low-pass ────────────────────────────────────────────────────────────
# H(u,v) = 1 if r/r_max < r_c else 0
H_lowpass_2d = (r_norm < R_C_FRAC).astype(np.float64)
H_lowpass_r  = psd_to_radial(H_lowpass_2d, BIN_MASKS)

print(f"      Ideal low-pass:  cutoff r_c = {R_C_FRAC:.0%} of max frequency")
print(f"        H=1 for {(H_lowpass_2d==1).sum()} bins, "
      f"H=0 for {(H_lowpass_2d==0).sum()} bins")

# ── Gaussian filter ───────────────────────────────────────────────────────────
# H(u,v) = exp(-2π²σ²(u²+v²)/N²)  where u,v are centered coordinates
# equivalently in normalized radial coords:
# H(r_norm) = exp(-2π²σ²r_norm²)  with σ=1.0 pixel
SIGMA_GAUSS = 1.0
u = x_grid - cx
v = y_grid - cy
H_gauss_2d  = np.exp(-2 * np.pi**2 * SIGMA_GAUSS**2 *
                      (u**2 + v**2) / (max(H, W)**2))
H_gauss_r   = psd_to_radial(H_gauss_2d, BIN_MASKS)

print(f"      Gaussian:  σ={SIGMA_GAUSS} pixel, "
      f"H(0)={H_gauss_2d[cy,cx]:.4f}, "
      f"H(r_max)={H_gauss_2d[0,0]:.4f}")


# ═════════════════════════════════════════════════════════════════════════════
# 2. empirical profiles for nonlinear filters
# ═════════════════════════════════════════════════════════════════════════════
print("\n[2/5] Computing empirical attenuation profiles (500 CIFAR images)...")
print("      NOTE: these are attenuation profiles, not true frequency responses")
print("      (median and bilateral are nonlinear — no closed-form H exists)")

# load calibration images from clean_uint8
clean_uint8  = np.load(os.path.join(SAVE_DIR, "clean_uint8.npy"))   # (1000,32,32,3)
calib_images = clean_uint8[:N_CALIB]   # first 500 — never touched attacks
print(f"      Using {len(calib_images)} calibration images")

def empirical_attenuation(filter_fn, images_hwc_u8, masks):
    """
    Compute empirical attenuation profile Ĥ_f(r):
      Ĥ_f(r) = E_x[ P_out(r) / P_in(r) ]

    Returns:
      profile_mean  (n_bins,) — mean attenuation per radial bin
      profile_std   (n_bins,) — std across images (uncertainty)
      ratio_maps    (N, n_bins) — per-image ratios
    """
    ratio_maps = []
    for img_u8 in images_hwc_u8:
        img_f  = img_u8.astype(np.float32) / 255.0
        out_f  = filter_fn(img_f)

        # PSD per channel, averaged
        psd_in  = np.zeros((H, W))
        psd_out = np.zeros((H, W))
        for c in range(3):
            psd_in  += compute_psd_2d(img_f[:, :, c])
            psd_out += compute_psd_2d(out_f[:, :, c])
        psd_in  /= 3.0
        psd_out /= 3.0

        # per-bin ratio
        ratio = np.zeros(len(masks))
        for i, m in enumerate(masks):
            if m.sum() > 0:
                pin_bin  = psd_in[m].mean()
                pout_bin = psd_out[m].mean()
                ratio[i] = pout_bin / (pin_bin + EPS)

        ratio_maps.append(ratio)

    ratio_maps   = np.stack(ratio_maps)                  # (N, n_bins)
    profile_mean = ratio_maps.mean(axis=0).clip(0, 1)   # clamp to [0,1]
    profile_std  = ratio_maps.std(axis=0)
    return profile_mean, profile_std, ratio_maps

# ── median filter ─────────────────────────────────────────────────────────────
def median_filter_fn(img_hwc_01):
    img8 = (img_hwc_01 * 255).astype(np.uint8)
    out  = cv2.medianBlur(img8, ksize=3)
    return out.astype(np.float32) / 255.0

print("\n      Median filter (ksize=3)...")
H_median_r, H_median_std, _ = empirical_attenuation(
    median_filter_fn, calib_images, BIN_MASKS
)
print(f"        Mean attenuation: {H_median_r.mean():.4f} "
      f"± {H_median_std.mean():.4f}")

# ── bilateral filter ──────────────────────────────────────────────────────────
def bilateral_filter_fn(img_hwc_01):
    img8 = (img_hwc_01 * 255).astype(np.uint8)
    out  = cv2.bilateralFilter(img8, d=9, sigmaColor=75, sigmaSpace=75)
    return out.astype(np.float32) / 255.0

print("\n      Bilateral filter (d=9, sigmaColor=75, sigmaSpace=75)...")
H_bilateral_r, H_bilateral_std, _ = empirical_attenuation(
    bilateral_filter_fn, calib_images, BIN_MASKS
)
print(f"        Mean attenuation: {H_bilateral_r.mean():.4f} "
      f"± {H_bilateral_std.mean():.4f}")


# ═════════════════════════════════════════════════════════════════════════════
# 3. save all profiles
# ═════════════════════════════════════════════════════════════════════════════
print("\n[3/5] Saving filter profiles...")

profiles = {
    "lowpass":   {"mean": H_lowpass_r,   "std": np.zeros(N_BINS),
                  "type": "analytical"},
    "gaussian":  {"mean": H_gauss_r,     "std": np.zeros(N_BINS),
                  "type": "analytical"},
    "median":    {"mean": H_median_r,    "std": H_median_std,
                  "type": "empirical"},
    "bilateral": {"mean": H_bilateral_r, "std": H_bilateral_std,
                  "type": "empirical"},
}

for name, p in profiles.items():
    np.save(os.path.join(SAVE_DIR, f"H_{name}_mean.npy"), p["mean"])
    np.save(os.path.join(SAVE_DIR, f"H_{name}_std.npy"),  p["std"])
    print(f"      Saved: H_{name}_mean.npy  H_{name}_std.npy  "
          f"({p['type']})")

# save bin centers for plotting in later phases
np.save(os.path.join(SAVE_DIR, "filter_r_bins.npy"), R_BINS)

# print profile table
print(f"\n  {'Bin':>4s}  {'r_center':>8s}  "
      f"{'LowPass':>8s}  {'Gaussian':>9s}  "
      f"{'Median':>8s}  {'Bilateral':>10s}")
print("  " + "─" * 58)
for i in range(N_BINS):
    print(f"  {i:4d}  {R_BINS[i]:8.2f}  "
          f"{H_lowpass_r[i]:8.4f}  {H_gauss_r[i]:9.4f}  "
          f"{H_median_r[i]:8.4f}  {H_bilateral_r[i]:10.4f}")


# ═════════════════════════════════════════════════════════════════════════════
# 4. compute stopband fractions
# ═════════════════════════════════════════════════════════════════════════════
print("\n[4/5] Computing stopband suppression fractions...")
print("      (fraction of frequency content each filter suppresses)")

filter_names  = ["lowpass", "gaussian", "median", "bilateral"]
filter_labels = {
    "lowpass":   "Ideal low-pass",
    "gaussian":  "Gaussian (σ=1)",
    "median":    "Median (k=3)",
    "bilateral": "Bilateral",
}

for fname in filter_names:
    profile = profiles[fname]["mean"]
    suppressed = (1 - profile).mean()
    high_freq_supp = (1 - profile[N_BINS//2:]).mean()
    low_freq_pass  = profile[:N_BINS//4].mean()
    print(f"      {filter_labels[fname]:20s}  "
          f"overall supp={suppressed:.3f}  "
          f"HF supp={high_freq_supp:.3f}  "
          f"LF pass={low_freq_pass:.3f}")


# ═════════════════════════════════════════════════════════════════════════════
# 5. Figure 2 — filter attenuation profiles
# ═════════════════════════════════════════════════════════════════════════════
print("\n[5/5] Generating Figure 2 — filter attenuation profiles...")

colors = {
    "lowpass":   "#185FA5",
    "gaussian":  "#1D9E75",
    "median":    "#BA7517",
    "bilateral": "#993C1D",
}
styles = {
    "lowpass":   "-",
    "gaussian":  "-",
    "median":    "--",
    "bilateral": "--",
}

fig, (ax_main, ax_supp) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(
    "Figure 2 — Filter attenuation profiles H(r)\n"
    "(solid = analytical, dashed = empirical with uncertainty band)",
    fontsize=12
)

# ── main plot: H(r) — how much each filter passes ────────────────────────────
for fname in filter_names:
    p    = profiles[fname]["mean"]
    s    = profiles[fname]["std"]
    col  = colors[fname]
    ls   = styles[fname]
    lbl  = filter_labels[fname]
    if profiles[fname]["type"] == "empirical":
        lbl += " ±1σ"

    ax_main.plot(R_BINS, p, color=col, linestyle=ls,
                 linewidth=2.2, label=lbl)
    if profiles[fname]["type"] == "empirical":
        ax_main.fill_between(
            R_BINS, (p - s).clip(0), (p + s).clip(0, 1),
            alpha=0.18, color=col
        )

ax_main.axvline(R_BINS[N_BINS//2], color="gray", linestyle=":",
                linewidth=1, alpha=0.6, label="Mid-frequency")
ax_main.set_xlabel("Radial frequency (pixels from DC)", fontsize=11)
ax_main.set_ylabel("Attenuation H(r)  [1=pass, 0=suppress]", fontsize=11)
ax_main.set_title("Filter pass characteristics", fontsize=11)
ax_main.legend(fontsize=9)
ax_main.set_ylim(-0.05, 1.10)
ax_main.grid(True, alpha=0.3)

# ── suppression plot: (1 - H(r)) — what each filter kills ────────────────────
for fname in filter_names:
    p   = profiles[fname]["mean"]
    s   = profiles[fname]["std"]
    col = colors[fname]
    ls  = styles[fname]
    ax_supp.plot(R_BINS, 1 - p, color=col, linestyle=ls,
                 linewidth=2.2, label=filter_labels[fname])
    if profiles[fname]["type"] == "empirical":
        ax_supp.fill_between(
            R_BINS,
            (1 - (p + s)).clip(0),
            (1 - (p - s)).clip(0, 1),
            alpha=0.18, color=col
        )

ax_supp.set_xlabel("Radial frequency (pixels from DC)", fontsize=11)
ax_supp.set_ylabel("Suppression (1 - H(r))", fontsize=11)
ax_supp.set_title("Filter suppression characteristics", fontsize=11)
ax_supp.legend(fontsize=9)
ax_supp.set_ylim(-0.05, 1.10)
ax_supp.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(SAVE_DIR, "phase4_filter_profiles.png")
plt.savefig(fig_path, dpi=130, bbox_inches="tight")
plt.close()
print(f"      Saved: {fig_path}")

# ── uncertainty summary for nonlinear filters ─────────────────────────────────
fig2, axes = plt.subplots(1, 2, figsize=(11, 4))
fig2.suptitle(
    "Empirical attenuation profile uncertainty\n"
    "(per-bin std across 500 calibration images)",
    fontsize=11
)
for ax, fname in zip(axes, ["median", "bilateral"]):
    p = profiles[fname]["mean"]
    s = profiles[fname]["std"]
    ax.bar(range(N_BINS), p, color=colors[fname], alpha=0.7, label="Mean H(r)")
    ax.errorbar(range(N_BINS), p, yerr=s, fmt="none",
                color="black", capsize=3, linewidth=1)
    ax.set_title(filter_labels[fname], fontsize=11)
    ax.set_xlabel("Radial frequency bin")
    ax.set_ylabel("H(r)")
    ax.set_ylim(0, 1.2)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig2_path = os.path.join(SAVE_DIR, "phase4_uncertainty.png")
plt.savefig(fig2_path, dpi=130, bbox_inches="tight")
plt.close()
print(f"      Saved: {fig2_path}")

# ── save metadata ──────────────────────────────────────────────────────────────
meta = {
    "r_c_frac":       R_C_FRAC,
    "sigma_gauss":    SIGMA_GAUSS,
    "n_calib_images": N_CALIB,
    "n_bins":         N_BINS,
    "filter_types": {
        "lowpass":   "analytical",
        "gaussian":  "analytical",
        "median":    "empirical",
        "bilateral": "empirical",
    },
    "suppression_summary": {
        fname: {
            "overall":   round(float((1 - profiles[fname]["mean"]).mean()), 4),
            "high_freq": round(
                float((1 - profiles[fname]["mean"][N_BINS//2:]).mean()), 4),
            "low_freq_pass": round(
                float(profiles[fname]["mean"][:N_BINS//4].mean()), 4),
            "uncertainty_mean": round(
                float(profiles[fname]["std"].mean()), 4),
        }
        for fname in filter_names
    }
}
with open(os.path.join(SAVE_DIR, "phase4_metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("      Saved: phase4_metadata.json")

# ── final summary ──────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  Phase 4 complete")
print("═" * 60)
print(f"\n  Filter profiles saved (radial, {N_BINS} bins):")
for fname in filter_names:
    t = profiles[fname]["type"]
    s = meta["suppression_summary"][fname]
    print(f"    {filter_labels[fname]:22s}  "
          f"({t:10s})  "
          f"HF suppression={s['high_freq']:.3f}  "
          f"uncertainty={s['uncertainty_mean']:.4f}")
print(f"\n  Next → phase5_spectral_overlap.py")
print("═" * 60)
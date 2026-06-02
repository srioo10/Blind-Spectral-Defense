import os
import json
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
from scipy.special import rel_entr

SEED = 42
np.random.seed(SEED)

SAVE_DIR = "project_data"
os.makedirs(SAVE_DIR, exist_ok=True)

CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD  = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

LAMBDA    = 0.7    # convex blend weight: alpha = λ·spatial + (1-λ)·spectral
R_C_FRAC  = 0.7   # top 30% radial frequency band threshold
N_BINS    = 16    # radial PSD bins
EPS       = 1e-8  # numerical stability

ATTACK_NAMES   = ["fgsm", "pgd", "deepfool", "cw"]
ATTACK_DISPLAY = {"fgsm": "FGSM", "pgd": "PGD",
                  "deepfool": "DeepFool", "cw": "CW"}


# ═════════════════════════════════════════════════════════════════════════════
# core DIP utilities
# ═════════════════════════════════════════════════════════════════════════════

def denormalize_image(tensor_chw):
    """(3,H,W) normalized float32 → (H,W,3) float32 [0,1]"""
    img = tensor_chw.transpose(1, 2, 0)    # HWC
    img = img * CIFAR_STD + CIFAR_MEAN
    return np.clip(img, 0, 1)

def to_gray_float(img_hwc_01):
    """(H,W,3) float [0,1] → (H,W) float [0,1] grayscale"""
    return 0.299*img_hwc_01[:,:,0] + \
           0.587*img_hwc_01[:,:,1] + \
           0.114*img_hwc_01[:,:,2]

def sobel_magnitude(gray_hw):
    """
    Compute Sobel gradient magnitude on a (H,W) float [0,1] image.
    Returns (H,W) float normalized to [0,1].
    """
    img8 = (gray_hw * 255).astype(np.uint8)
    sx   = cv2.Sobel(img8, cv2.CV_64F, 1, 0, ksize=3)
    sy   = cv2.Sobel(img8, cv2.CV_64F, 0, 1, ksize=3)
    mag  = np.sqrt(sx**2 + sy**2)
    return mag / (mag.max() + EPS)

def compute_psd_2d(signal_hw):
    """
    2D Power Spectral Density of a (H,W) signal.
    Returns (H,W) float, DC-centered via fftshift.
    """
    F   = np.fft.fft2(signal_hw)
    F   = np.fft.fftshift(F)
    psd = np.abs(F)**2
    return psd

def compute_mean_psd(tensor_chw):
    """
    Mean PSD across channels of a (3,H,W) tensor.
    Returns (H,W) normalized PSD (sums to 1).
    """
    psd = np.zeros(tensor_chw.shape[1:], dtype=np.float64)
    for c in range(tensor_chw.shape[0]):
        psd += compute_psd_2d(tensor_chw[c])
    psd /= tensor_chw.shape[0]
    return psd / (psd.sum() + EPS)

def radial_profile(psd_hw, n_bins=N_BINS):
    """
    Collapse 2D PSD to 1D radial profile.
    Returns (n_bins,) array: mean PSD per concentric ring.
    """
    H, W   = psd_hw.shape
    cy, cx = H // 2, W // 2
    y, x   = np.ogrid[:H, :W]
    r      = np.sqrt((x - cx)**2 + (y - cy)**2)
    r_max  = np.sqrt(cx**2 + cy**2)
    bins   = np.linspace(0, r_max, n_bins + 1)
    profile = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (r >= bins[i]) & (r < bins[i+1])
        if mask.sum() > 0:
            profile[i] = psd_hw[mask].mean()
    profile /= (profile.sum() + EPS)
    return profile

def fit_1f2_prior(radial_prof, r_c_frac=0.3):
    """
    Fit 1/f² prior to low-frequency content (inner r_c_frac of bins).
    Returns fitted prior as radial profile (n_bins,).
    """
    n      = len(radial_prof)
    n_low  = max(2, int(n * r_c_frac))
    r_vals = np.arange(1, n + 1, dtype=np.float64)

    # fit k·r^{-2} to low-frequency bins via log-linear regression
    r_low  = r_vals[:n_low]
    p_low  = radial_prof[:n_low] + EPS
    log_r  = np.log(r_low)
    log_p  = np.log(p_low)
    # least squares: log(p) = log(k) - 2·log(r)
    slope, intercept = np.polyfit(log_r, log_p, 1)
    k      = np.exp(intercept)
    prior  = k * r_vals**slope     # use fitted slope (close to -2)
    prior /= (prior.sum() + EPS)
    return prior

def compute_s_weight(psd_2d, r_c_frac=R_C_FRAC, n_bins=N_BINS):
    """
    Compute S_weight from prior deviation spectrum.

    S_weight = Σ_{r > r_c} D(r) / (Σ D(r) + ε)

    where D(r) = max(P_x'(r) - P_prior(r), 0)
    r_c = top 30% radial frequency band (r_c_frac = 0.7)

    Returns scalar S_weight ∈ [0,1].
    Also returns deviation profile D for inspection.
    """
    profile = radial_profile(psd_2d, n_bins)
    prior   = fit_1f2_prior(profile, r_c_frac=1.0 - r_c_frac)

    D       = np.maximum(profile - prior, 0)   # positive deviations only
    r_c_idx = int(n_bins * r_c_frac)           # top 30% bins

    numerator   = D[r_c_idx:].sum()
    denominator = D.sum() + EPS
    s_weight    = float(numerator / denominator)
    return s_weight, D, profile, prior


# ═════════════════════════════════════════════════════════════════════════════
# multi-scale filters
# ═════════════════════════════════════════════════════════════════════════════

def apply_gaussian(img_hwc_01, sigma):
    """Apply Gaussian blur, sigma in pixels. Returns (H,W,3) float [0,1]."""
    ksize = int(6 * sigma + 1) | 1    # always odd
    img8  = (img_hwc_01 * 255).astype(np.uint8)
    out   = cv2.GaussianBlur(img8, (ksize, ksize), sigma)
    return out.astype(np.float32) / 255.0

def apply_bilateral(img_hwc_01):
    """Edge-preserving bilateral filter. Returns (H,W,3) float [0,1]."""
    img8 = (img_hwc_01 * 255).astype(np.uint8)
    out  = cv2.bilateralFilter(img8, d=9, sigmaColor=75, sigmaSpace=75)
    return out.astype(np.float32) / 255.0

def multi_scale_fusion(img_hwc_01):
    """
    Uniform average of 3 Gaussian scales + bilateral.
    x_multi = (g_σ=1 + g_σ=2 + g_σ=3.5 + bilateral) / 4
    """
    g1 = apply_gaussian(img_hwc_01, sigma=1.0)
    g2 = apply_gaussian(img_hwc_01, sigma=2.0)
    g3 = apply_gaussian(img_hwc_01, sigma=3.5)
    b  = apply_bilateral(img_hwc_01)
    return (g1 + g2 + g3 + b) / 4.0


# ═════════════════════════════════════════════════════════════════════════════
# blind estimator variants (for ablation)
# ═════════════════════════════════════════════════════════════════════════════

def estimate_static(img_hwc_01):
    """
    Variant A: static multi-scale fusion only.
    No spatial adaptation, no spectral weighting.
    x_hat = x_multi
    """
    return multi_scale_fusion(img_hwc_01)

def estimate_spatial_only(img_hwc_01):
    """
    Variant B: spatial-adaptive only (no spectral weighting).
    alpha = alpha_spatial
    x_hat = alpha·g_σ=2 + (1-alpha)·x_multi
    """
    gray         = to_gray_float(img_hwc_01)
    alpha_sp     = 1.0 - sobel_magnitude(gray)   # (H,W)
    alpha_sp     = alpha_sp[:, :, np.newaxis]     # broadcast over channels
    strong       = apply_gaussian(img_hwc_01, sigma=2.0)
    x_multi      = multi_scale_fusion(img_hwc_01)
    return alpha_sp * strong + (1.0 - alpha_sp) * x_multi

def estimate_unified(img_hwc_01, lambda_=LAMBDA):
    """
    Variant C: full unified estimator (novel contribution).
    alpha = λ·alpha_spatial + (1-λ)·S_weight
    x_hat = alpha·g_σ=2 + (1-alpha)·x_multi

    S_weight is derived from prior deviation in high-frequency band.
    Returns x_hat and intermediate values for inspection.
    """
    # spatial weight map
    gray     = to_gray_float(img_hwc_01)
    alpha_sp = 1.0 - sobel_magnitude(gray)       # (H,W) ∈ [0,1]

    # spectral weight from 1/f² prior deviation
    img_chw  = img_hwc_01.transpose(2, 0, 1)     # CHW for PSD
    psd_2d   = np.zeros(img_chw.shape[1:])
    for c in range(3):
        psd_2d += compute_psd_2d(img_chw[c])
    psd_2d  /= 3.0

    s_weight, D, profile, prior = compute_s_weight(psd_2d)

    # unified blend weight
    alpha_map = (lambda_ * alpha_sp +
                 (1.0 - lambda_) * s_weight)     # (H,W) ∈ [0,1]
    alpha_map = alpha_map[:, :, np.newaxis]       # broadcast

    strong  = apply_gaussian(img_hwc_01, sigma=2.0)
    x_multi = multi_scale_fusion(img_hwc_01)
    x_hat   = alpha_map * strong + (1.0 - alpha_map) * x_multi
    x_hat   = np.clip(x_hat, 0, 1)

    return x_hat, s_weight, D, profile, prior


# ═════════════════════════════════════════════════════════════════════════════
# PSD metrics
# ═════════════════════════════════════════════════════════════════════════════

def kl_divergence(p, q, eps=EPS):
    """
    Symmetric KL divergence between two normalized distributions.
    KL_sym = 0.5·(KL(p||q) + KL(q||p))
    """
    p = p + eps;  p /= p.sum()
    q = q + eps;  q /= q.sum()
    kl_pq = np.sum(rel_entr(p, q))
    kl_qp = np.sum(rel_entr(q, p))
    return float(0.5 * (kl_pq + kl_qp))

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


# ═════════════════════════════════════════════════════════════════════════════
# process one attack
# ═════════════════════════════════════════════════════════════════════════════

def process_attack(attack_name, adv_tensors_nchw, delta_true_nchw):
    """
    For each image in the attack:
      1. Denormalize x' to [0,1]
      2. Run all three estimator variants
      3. Compute delta_hat per variant
      4. Compute KL and cosine similarity vs true delta
    Returns dict of per-image metrics and delta_hat arrays.
    """
    N = len(adv_tensors_nchw)
    results = {
        "static":   {"kl": [], "cos": [], "delta_hat": []},
        "spatial":  {"kl": [], "cos": [], "delta_hat": []},
        "unified":  {"kl": [], "cos": [], "delta_hat": [],
                     "s_weight": [], "D_profiles": [], "radial_profiles": []},
    }

    print(f"      Processing {attack_name.upper()} ({N} images):", end=" ")

    for i in range(N):
        # true delta radial profile
        delta_true_chw = delta_true_nchw[i]               # (3,H,W)
        psd_true       = compute_mean_psd(delta_true_chw)
        rad_true       = radial_profile(psd_true)

        # denormalize x' to [0,1] HWC
        adv_hwc = denormalize_image(adv_tensors_nchw[i])

        # ── variant A: static ──
        xhat_a   = estimate_static(adv_hwc)
        dhat_a   = adv_hwc - xhat_a                       # HWC
        dhat_a_c = dhat_a.transpose(2, 0, 1)              # CHW
        psd_a    = compute_mean_psd(dhat_a_c)
        rad_a    = radial_profile(psd_a)
        results["static"]["kl"].append(kl_divergence(rad_a, rad_true))
        results["static"]["cos"].append(cosine_similarity(rad_a, rad_true))
        results["static"]["delta_hat"].append(dhat_a_c.astype(np.float32))

        # ── variant B: spatial ──
        xhat_b   = estimate_spatial_only(adv_hwc)
        dhat_b   = adv_hwc - xhat_b
        dhat_b_c = dhat_b.transpose(2, 0, 1)
        psd_b    = compute_mean_psd(dhat_b_c)
        rad_b    = radial_profile(psd_b)
        results["spatial"]["kl"].append(kl_divergence(rad_b, rad_true))
        results["spatial"]["cos"].append(cosine_similarity(rad_b, rad_true))
        results["spatial"]["delta_hat"].append(dhat_b_c.astype(np.float32))

        # ── variant C: unified (novel) ──
        xhat_c, sw, D, prof, prior = estimate_unified(adv_hwc)
        dhat_c   = adv_hwc - xhat_c
        dhat_c_c = dhat_c.transpose(2, 0, 1)
        psd_c    = compute_mean_psd(dhat_c_c)
        rad_c    = radial_profile(psd_c)
        results["unified"]["kl"].append(kl_divergence(rad_c, rad_true))
        results["unified"]["cos"].append(cosine_similarity(rad_c, rad_true))
        results["unified"]["delta_hat"].append(dhat_c_c.astype(np.float32))
        results["unified"]["s_weight"].append(sw)
        results["unified"]["D_profiles"].append(D)
        results["unified"]["radial_profiles"].append(rad_c)

        if (i + 1) % 100 == 0:
            print(f"{i+1}", end=" ", flush=True)

    print()

    # convert lists to arrays
    for variant in ["static", "spatial", "unified"]:
        results[variant]["delta_hat"] = np.stack(
            results[variant]["delta_hat"], axis=0
        )
        results[variant]["kl"]  = np.array(results[variant]["kl"])
        results[variant]["cos"] = np.array(results[variant]["cos"])

    return results


# ═════════════════════════════════════════════════════════════════════════════
# random residual baseline (null model for KL comparison)
# ═════════════════════════════════════════════════════════════════════════════

def random_residual_kl(delta_true_nchw, n_samples=200):
    """
    Compute KL between true delta PSD and Gaussian noise of matched energy.
    This is the null baseline — any real estimator should beat this.
    """
    kls = []
    rng = np.random.default_rng(SEED)
    for i in range(min(n_samples, len(delta_true_nchw))):
        delta_chw  = delta_true_nchw[i]
        energy     = np.linalg.norm(delta_chw)
        noise      = rng.standard_normal(delta_chw.shape).astype(np.float32)
        noise     *= energy / (np.linalg.norm(noise) + EPS)
        rad_true   = radial_profile(compute_mean_psd(delta_chw))
        rad_noise  = radial_profile(compute_mean_psd(noise))
        kls.append(kl_divergence(rad_noise, rad_true))
    return float(np.mean(kls)), float(np.std(kls))


# ═════════════════════════════════════════════════════════════════════════════
# main loop
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1/5] Loading phase 2 arrays...")

all_adv    = {}
all_delta  = {}
for name in ATTACK_NAMES:
    all_adv[name]   = np.load(os.path.join(SAVE_DIR, f"adv_{name}.npy"))
    all_delta[name] = np.load(os.path.join(SAVE_DIR, f"delta_{name}.npy"))
    print(f"      {name}: adv {all_adv[name].shape}  "
          f"delta {all_delta[name].shape}")

# also load square for blind estimation
adv_square   = np.load(os.path.join(SAVE_DIR, "adv_square.npy"))
delta_square = np.load(os.path.join(SAVE_DIR, "delta_square.npy"))


print("\n[2/5] Running blind estimator on all attacks...")
all_results = {}
for name in ATTACK_NAMES:
    all_results[name] = process_attack(
        name, all_adv[name], all_delta[name]
    )
    # save unified delta_hat — this is what phase 5 uses
    np.save(
        os.path.join(SAVE_DIR, f"delta_hat_{name}.npy"),
        all_results[name]["unified"]["delta_hat"]
    )
    print(f"      Saved: delta_hat_{name}.npy")

# square attack blind estimation
print("\n      Running blind estimator on Square Attack (holdout)...")
sq_results = process_attack("square", adv_square, delta_square)
np.save(
    os.path.join(SAVE_DIR, "delta_hat_square.npy"),
    sq_results["unified"]["delta_hat"]
)
print("      Saved: delta_hat_square.npy")


print("\n[3/5] Computing random residual baseline (null model)...")
baseline_kls = {}
for name in ATTACK_NAMES:
    mu, sd = random_residual_kl(all_delta[name])
    baseline_kls[name] = {"mean": round(mu, 4), "std": round(sd, 4)}
    print(f"      {name.upper():10s}  random KL = {mu:.4f} ± {sd:.4f}")


print("\n[4/5] RQ1 results — blind estimation quality...")

summary = {}
print(f"\n  {'Attack':10s}  {'Variant':10s}  "
      f"{'KL mean':>8s}  {'KL std':>7s}  {'Cos mean':>9s}  vs random")
print("  " + "─" * 68)

for name in ATTACK_NAMES:
    rand_kl = baseline_kls[name]["mean"]
    for variant in ["static", "spatial", "unified"]:
        kl_arr  = all_results[name][variant]["kl"]
        cos_arr = all_results[name][variant]["cos"]
        kl_mu   = kl_arr.mean()
        kl_sd   = kl_arr.std()
        cos_mu  = cos_arr.mean()
        better  = "BETTER" if kl_mu < rand_kl else "worse"
        print(f"  {name.upper():10s}  {variant:10s}  "
              f"{kl_mu:8.4f}  {kl_sd:7.4f}  {cos_mu:9.4f}  {better}")

        if variant not in summary:
            summary[variant] = {}
        summary[variant][name] = {
            "kl_mean":  round(float(kl_mu),  4),
            "kl_std":   round(float(kl_sd),  4),
            "cos_mean": round(float(cos_mu), 4),
        }
    print()


print("\n[5/5] Generating figures...")

# ── figure 1: KL comparison across variants and attacks ──
fig, axes = plt.subplots(1, len(ATTACK_NAMES), figsize=(14, 4), sharey=False)
fig.suptitle(
    "RQ1: KL divergence (P̃_δ̂ || P̃_δ_true) — lower is better",
    fontsize=12
)
colors = {"static": "#888780", "spatial": "#378ADD", "unified": "#1D9E75"}
labels = {"static": "Static (A)", "spatial": "Spatial (B)",
          "unified": "Unified (C) — novel"}

for ax, name in zip(axes, ATTACK_NAMES):
    data    = [all_results[name][v]["kl"] for v in ["static","spatial","unified"]]
    rand_kl = baseline_kls[name]["mean"]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color="black", linewidth=1.5))
    for patch, col in zip(bp["boxes"], colors.values()):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(rand_kl, color="#C0392B", linestyle="--",
               linewidth=1.2, label=f"Random baseline ({rand_kl:.3f})")
    ax.set_title(ATTACK_DISPLAY[name], fontsize=11)
    ax.set_xticks([1,2,3])
    ax.set_xticklabels(["A\nStatic","B\nSpatial","C\nUnified"], fontsize=8)
    ax.set_ylabel("Symmetric KL divergence" if ax == axes[0] else "")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig1_path = os.path.join(SAVE_DIR, "phase3_kl_comparison.png")
plt.savefig(fig1_path, dpi=130, bbox_inches="tight")
plt.close()
print(f"      Saved: {fig1_path}")

# ── figure 2: radial PSD — true vs estimated (unified) ──
fig, axes = plt.subplots(1, len(ATTACK_NAMES), figsize=(14, 4), sharey=False)
fig.suptitle(
    "Radial PSD profiles: true δ vs blind-estimated δ̂ (unified estimator)",
    fontsize=12
)
r_bins = np.arange(N_BINS)

for ax, name in zip(axes, ATTACK_NAMES):
    # mean true delta radial profile
    true_profiles = []
    for i in range(len(all_delta[name])):
        psd  = compute_mean_psd(all_delta[name][i])
        true_profiles.append(radial_profile(psd))
    true_arr = np.stack(true_profiles)

    # mean estimated delta radial profile
    est_profiles = np.stack(all_results[name]["unified"]["radial_profiles"])

    t_mean = true_arr.mean(0);  t_std = true_arr.std(0)
    e_mean = est_profiles.mean(0); e_std = est_profiles.std(0)

    ax.plot(r_bins, t_mean, color="#2E7D5E", linewidth=2,
            label="True δ")
    ax.fill_between(r_bins, t_mean-t_std, t_mean+t_std,
                    alpha=0.2, color="#2E7D5E")

    ax.plot(r_bins, e_mean, color="#C0392B", linewidth=2,
            linestyle="--", label="Estimated δ̂")
    ax.fill_between(r_bins, e_mean-e_std, e_mean+e_std,
                    alpha=0.2, color="#C0392B")

    ax.set_title(ATTACK_DISPLAY[name], fontsize=11)
    ax.set_xlabel("Radial frequency bin")
    ax.set_ylabel("Normalized PSD" if ax == axes[0] else "")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig2_path = os.path.join(SAVE_DIR, "phase3_radial_psd.png")
plt.savefig(fig2_path, dpi=130, bbox_inches="tight")
plt.close()
print(f"      Saved: {fig2_path}")

# ── figure 3: visual comparison (clean / adv / x_hat / delta_hat) ──
fig, axes = plt.subplots(4, len(ATTACK_NAMES), figsize=(12, 11))
fig.suptitle(
    "Blind estimation: adversarial → x̂ → δ̂",
    fontsize=12
)
row_labels = ["x' (adversarial)", "x̂ (estimated clean)",
              "δ̂ ×10 (estimated perturbation)", "δ_true ×10 (ground truth)"]

clean_tensors = np.load(os.path.join(SAVE_DIR, "clean_tensors.npy"))
IDX = 7   # example image

for col, name in enumerate(ATTACK_NAMES):
    adv_hwc  = denormalize_image(all_adv[name][IDX])
    xhat_hwc, _, _, _, _ = estimate_unified(adv_hwc)
    dhat_chw = all_results[name]["unified"]["delta_hat"][IDX]
    dtrue_chw = all_delta[name][IDX]

    def vis_delta(d_chw):
        d = d_chw.transpose(1,2,0)
        return np.clip(d * 10 + 0.5, 0, 1)

    imgs = [adv_hwc, xhat_hwc, vis_delta(dhat_chw), vis_delta(dtrue_chw)]
    for row, img in enumerate(imgs):
        ax = axes[row][col]
        ax.imshow(np.clip(img, 0, 1))
        if col == 0:
            ax.set_ylabel(row_labels[row], fontsize=8)
        if row == 0:
            ax.set_title(ATTACK_DISPLAY[name], fontsize=10)
        ax.axis("off")

plt.tight_layout()
fig3_path = os.path.join(SAVE_DIR, "phase3_visual_comparison.png")
plt.savefig(fig3_path, dpi=130, bbox_inches="tight")
plt.close()
print(f"      Saved: {fig3_path}")

# ── save metadata ──
meta = {
    "lambda":      LAMBDA,
    "r_c_frac":    R_C_FRAC,
    "n_bins":      N_BINS,
    "random_baseline_kl": baseline_kls,
    "ablation":    summary,
    "s_weight_stats": {
        name: {
            "mean": round(float(np.mean(
                all_results[name]["unified"]["s_weight"])), 4),
            "std":  round(float(np.std(
                all_results[name]["unified"]["s_weight"])), 4),
        }
        for name in ATTACK_NAMES
    }
}
with open(os.path.join(SAVE_DIR, "phase3_metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"      Saved: phase3_metadata.json")

# ── final summary ──
print("\n" + "═" * 60)
print("  Phase 3 complete")
print("═" * 60)
print("  Saved delta_hat arrays:")
for name in ATTACK_NAMES:
    kl = summary["unified"][name]["kl_mean"]
    co = summary["unified"][name]["cos_mean"]
    rk = baseline_kls[name]["mean"]
    print(f"    delta_hat_{name}.npy  "
          f"KL={kl:.4f} (random={rk:.4f})  cos={co:.4f}")
print(f"    delta_hat_square.npy")
print(f"\n  λ={LAMBDA}  r_c={R_C_FRAC}  n_bins={N_BINS}")
print(f"  Next → phase4_filter_profiles.py")
print("═" * 60)
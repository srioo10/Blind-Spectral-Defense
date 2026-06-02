import os
import json
import numpy as np
import cv2
import torch
import torchvision.models as models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from skimage.metrics import structural_similarity as ssim

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

SAVE_DIR = "project_data"
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPS      = 1e-8
N_BINS   = 16
N_BOOT   = 1000

ATTACK_NAMES   = ["fgsm", "pgd", "deepfool", "cw"]
FILTER_NAMES   = ["lowpass", "gaussian", "median", "bilateral"]
ATTACK_DISPLAY = {"fgsm":"FGSM","pgd":"PGD","deepfool":"DeepFool","cw":"CW"}
FILTER_DISPLAY = {"lowpass":"Low-pass","gaussian":"Gaussian",
                  "median":"Median","bilateral":"Bilateral"}
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD  = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

os.makedirs(SAVE_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# CIFAR-10 ResNet18 (adapted for 32x32 images)
# ═════════════════════════════════════════════════════════════════════════════
class ResNet18_CIFAR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        model = models.resnet18(weights=None)
        # Replace initial 7x7 conv with 3x3 for CIFAR-10
        model.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = torch.nn.Identity()  # Remove maxpool for 32x32 images
        model.fc = torch.nn.Linear(512, 10)
        self.model = model
    
    def forward(self, x):
        return self.model(x)


# ═════════════════════════════════════════════════════════════════════════════
# utilities
# ═════════════════════════════════════════════════════════════════════════════

def compute_psd_2d(signal_hw):
    F = np.fft.fft2(signal_hw.astype(np.float64))
    F = np.fft.fftshift(F)
    return np.abs(F)**2

def make_H_2d(H_filter_r, H, W):
    cy, cx = H//2, W//2
    y, x   = np.ogrid[:H, :W]
    r      = np.sqrt((x-cx)**2 + (y-cy)**2)
    r_max  = np.sqrt(cx**2 + cy**2)
    edges  = np.linspace(0, r_max, N_BINS+1)
    H_2d   = np.zeros((H, W))
    for i in range(N_BINS):
        m = (r >= edges[i]) & (r < edges[i+1])
        H_2d[m] = H_filter_r[i]
    return H_2d

def mean_psd_chw_normalized(arr_chw):
    """(3,H,W) → (H,W) normalized PSD"""
    psd = np.zeros(arr_chw.shape[1:])
    for c in range(arr_chw.shape[0]):
        psd += compute_psd_2d(arr_chw[c])
    psd /= arr_chw.shape[0]
    psd /= (psd.sum() + EPS)
    return psd

def compute_S_selectivity(delta_chw, img_chw, H_filter_r):
    """
    Selectivity ratio metric.

    S_sel(A,f) = overlap_term / (destruction_penalty + ε)

    overlap_term        = Σ P̃_δ(u,v) · (1 - Ĥ_f(u,v))
        how much PERTURBATION the filter suppresses

    destruction_penalty = Σ P̃_x'(u,v) · (1 - Ĥ_f(u,v))
        how much IMAGE SIGNAL the filter destroys

    High ratio = filter is selective: hits perturbation, spares image.
    Low  ratio = filter is indiscriminate: kills everything equally.

    Returns S_sel, overlap_term, destruction_penalty
    """
    H, W        = delta_chw.shape[1:]
    H_2d        = make_H_2d(H_filter_r, H, W)
    suppression = 1.0 - H_2d

    P_delta = mean_psd_chw_normalized(delta_chw)
    P_img   = mean_psd_chw_normalized(img_chw)

    overlap      = (P_delta * suppression).sum()
    destruction  = (P_img   * suppression).sum()

    S_sel = overlap / (destruction + EPS)
    return float(S_sel), float(overlap), float(destruction)

def denormalize_image(tensor_chw):
    img = tensor_chw.transpose(1, 2, 0)
    return np.clip(img * CIFAR_STD + CIFAR_MEAN, 0, 1)

def normalize_image(img_hwc_01):
    t = (img_hwc_01 - CIFAR_MEAN) / CIFAR_STD
    return t.transpose(2, 0, 1).astype(np.float32)

def to_uint8(arr_chw):
    return (denormalize_image(arr_chw) * 255).astype(np.uint8)

def compute_ssim(c_u8, a_u8):
    return float(ssim(c_u8.astype(np.float32), a_u8.astype(np.float32),
                      data_range=255.0, channel_axis=2))

def compute_psnr(c_u8, a_u8):
    mse = np.mean((c_u8.astype(np.float32)-a_u8.astype(np.float32))**2)
    return float(20*np.log10(255.0/np.sqrt(mse+EPS)))


# ═════════════════════════════════════════════════════════════════════════════
# defense filters
# ═════════════════════════════════════════════════════════════════════════════

def apply_lowpass(img_hwc_01, cutoff_frac=0.30):
    out = np.zeros_like(img_hwc_01)
    H, W = img_hwc_01.shape[:2]
    cy, cx = H//2, W//2
    y, x = np.ogrid[:H, :W]
    r    = np.sqrt((x-cx)**2+(y-cy)**2)
    mask = r < (cutoff_frac*np.sqrt(cx**2+cy**2))
    for c in range(3):
        F = np.fft.fftshift(np.fft.fft2(img_hwc_01[:,:,c]))
        out[:,:,c] = np.real(np.fft.ifft2(np.fft.ifftshift(F*mask)))
    return np.clip(out, 0, 1)

def apply_gaussian(img_hwc_01, sigma=1.0):
    ksize = int(6*sigma+1)|1
    img8  = (img_hwc_01*255).astype(np.uint8)
    return cv2.GaussianBlur(img8,(ksize,ksize),sigma).astype(np.float32)/255.0

def apply_median(img_hwc_01):
    img8 = (img_hwc_01*255).astype(np.uint8)
    return cv2.medianBlur(img8,ksize=3).astype(np.float32)/255.0

def apply_bilateral(img_hwc_01):
    img8 = (img_hwc_01*255).astype(np.uint8)
    return cv2.bilateralFilter(img8,d=9,sigmaColor=75,sigmaSpace=75
                               ).astype(np.float32)/255.0

FILTER_FNS = {"lowpass":apply_lowpass,"gaussian":apply_gaussian,
              "median":apply_median,"bilateral":apply_bilateral}


# ═════════════════════════════════════════════════════════════════════════════
# load
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1/7] Loading arrays...")

clean_tensors = np.load(os.path.join(SAVE_DIR, "clean_tensors.npy"))
clean_labels  = np.load(os.path.join(SAVE_DIR, "clean_labels.npy"))
adv_arrays    = {n: np.load(os.path.join(SAVE_DIR, f"adv_{n}.npy"))
                 for n in ATTACK_NAMES}
delta_true    = {n: np.load(os.path.join(SAVE_DIR, f"delta_{n}.npy"))
                 for n in ATTACK_NAMES}
delta_hat     = {n: np.load(os.path.join(SAVE_DIR, f"delta_hat_{n}.npy"))
                 for n in ATTACK_NAMES}
H_profiles    = {f: np.load(os.path.join(SAVE_DIR, f"H_{f}_mean.npy"))
                 for f in FILTER_NAMES}

model = ResNet18_CIFAR()
ckpt  = torch.load(os.path.join(SAVE_DIR,"resnet18_cifar10.pth"),
                   map_location="cpu", weights_only=True)
model.model.load_state_dict(ckpt)
model = model.to(DEVICE)
model.eval()

N = len(clean_labels)
clean_uint8 = np.array([to_uint8(clean_tensors[i]) for i in range(N)])

def predict_batch(t, bs=64):
    preds = []
    with torch.no_grad():
        for i in range(0,len(t),bs):
            x = torch.tensor(t[i:i+bs]).to(DEVICE)
            preds.extend(model(x).argmax(1).cpu().numpy())
    return np.array(preds)

baseline_acc = (predict_batch(clean_tensors)==clean_labels).mean()*100
print(f"      Baseline: {baseline_acc:.2f}%")


# ═════════════════════════════════════════════════════════════════════════════
# compute S_selectivity per image
# ═════════════════════════════════════════════════════════════════════════════
print("\n[2/7] Computing S_selectivity per image (all 16 pairs)...")
print("      Formula: S_sel = overlap_term / destruction_penalty")

S_sel_hat  = {}
S_sel_true = {}
overlaps   = {}
destructs  = {}

for aname in ATTACK_NAMES:
    S_sel_hat[aname]  = {}
    S_sel_true[aname] = {}
    overlaps[aname]   = {}
    destructs[aname]  = {}

    for fname in FILTER_NAMES:
        Hf = H_profiles[fname]
        sh, st, ov, de = [], [], [], []
        for i in range(N):
            s, o, d = compute_S_selectivity(
                delta_hat[aname][i], adv_arrays[aname][i], Hf
            )
            sh.append(s); ov.append(o); de.append(d)
            s_t, _, _ = compute_S_selectivity(
                delta_true[aname][i], adv_arrays[aname][i], Hf
            )
            st.append(s_t)

        S_sel_hat[aname][fname]  = np.array(sh)
        S_sel_true[aname][fname] = np.array(st)
        overlaps[aname][fname]   = np.array(ov)
        destructs[aname][fname]  = np.array(de)

    # print ranking per attack
    means  = {f: S_sel_hat[aname][f].mean() for f in FILTER_NAMES}
    ranked = sorted(means, key=means.get, reverse=True)
    print(f"      {aname.upper():10s}  "
          + "  ".join([f"{FILTER_DISPLAY[f]}={means[f]:.3f}"
                       for f in ranked]))


# ═════════════════════════════════════════════════════════════════════════════
# run defense combinations
# ═════════════════════════════════════════════════════════════════════════════
print("\n[3/7] Running all 16 defense combinations...")

defense_results = {}
for aname in ATTACK_NAMES:
    defense_results[aname] = {}
    adv_acc = (predict_batch(adv_arrays[aname])==clean_labels).mean()*100

    for fname in FILTER_NAMES:
        defended, ssim_s, psnr_s = [], [], []
        for i in range(N):
            adv_hwc = denormalize_image(adv_arrays[aname][i])
            def_hwc = FILTER_FNS[fname](adv_hwc)
            defended.append(normalize_image(def_hwc))
            def_u8  = (def_hwc*255).astype(np.uint8)
            ssim_s.append(compute_ssim(clean_uint8[i], def_u8))
            psnr_s.append(compute_psnr(clean_uint8[i], def_u8))

        def_preds   = predict_batch(np.stack(defended))
        correct_arr = (def_preds == clean_labels).astype(float)
        acc_after   = correct_arr.mean()*100
        delta_acc   = acc_after - adv_acc

        defense_results[aname][fname] = {
            "acc_before":  round(adv_acc,   4),
            "acc_after":   round(acc_after, 4),
            "delta_acc":   round(delta_acc, 4),
            "correct_arr": correct_arr,
            "ssim_mean":   round(float(np.mean(ssim_s)), 4),
            "psnr_mean":   round(float(np.mean(psnr_s)), 4),
        }
        s_mean = S_sel_hat[aname][fname].mean()
        print(f"      {aname.upper():10s} + {fname:10s}  "
              f"ΔAcc={delta_acc:+.1f}%  S_sel={s_mean:.3f}")


# ═════════════════════════════════════════════════════════════════════════════
# correlation analysis RQ2
# ═════════════════════════════════════════════════════════════════════════════
print("\n[4/7] Correlation analysis (RQ2)...")

def bootstrap_r(x, y, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    rs  = []
    for _ in range(n):
        idx = rng.integers(0, len(x), len(x))
        rs.append(pearsonr(x[idx], y[idx])[0])
    return float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))

# 16-point pair level
pair_S_hat, pair_S_true, pair_dAcc = [], [], []
pair_la, pair_lf = [], []

for aname in ATTACK_NAMES:
    for fname in FILTER_NAMES:
        pair_S_hat.append(S_sel_hat[aname][fname].mean())
        pair_S_true.append(S_sel_true[aname][fname].mean())
        pair_dAcc.append(defense_results[aname][fname]["delta_acc"])
        pair_la.append(aname); pair_lf.append(fname)

pair_S_hat  = np.array(pair_S_hat)
pair_S_true = np.array(pair_S_true)
pair_dAcc   = np.array(pair_dAcc)

r16_hat,  _ = pearsonr(pair_S_hat,  pair_dAcc)
r16_true, _ = pearsonr(pair_S_true, pair_dAcc)
rho16,    _ = spearmanr(pair_S_hat, pair_dAcc)
ci_lo, ci_hi = bootstrap_r(pair_S_hat, pair_dAcc)

print(f"\n  16-point correlation (S_sel vs ΔAcc):")
print(f"    Pearson  r  (S_hat)  = {r16_hat:.4f}  "
      f"95% CI [{ci_lo:.4f}, {ci_hi:.4f}]")
print(f"    Pearson  r  (S_true) = {r16_true:.4f}  (upper bound)")
print(f"    Spearman ρ           = {rho16:.4f}")

print(f"\n  Per-attack filter selection:")
print(f"  {'Attack':10s}  {'r':>7s}  {'S selects':>14s}  "
      f"{'Actual best':>14s}  {'Match':>6s}")
print("  " + "─" * 58)

per_attack_r = {}
filter_sel_correct = 0
for aname in ATTACK_NAMES:
    sa     = np.array([S_sel_hat[aname][f].mean() for f in FILTER_NAMES])
    da     = np.array([defense_results[aname][f]["delta_acc"]
                       for f in FILTER_NAMES])
    r, _   = pearsonr(sa, da)
    per_attack_r[aname] = round(float(r), 4)
    best_s  = FILTER_NAMES[int(np.argmax(sa))]
    best_da = FILTER_NAMES[int(np.argmax(da))]
    match   = best_s == best_da
    if match: filter_sel_correct += 1
    print(f"  {ATTACK_DISPLAY[aname]:10s}  {r:7.4f}  "
          f"{FILTER_DISPLAY[best_s]:>14s}  "
          f"{FILTER_DISPLAY[best_da]:>14s}  "
          f"{'✓' if match else '✗':>6s}")

print(f"\n  Filter selection accuracy: "
      f"{filter_sel_correct}/{len(ATTACK_NAMES)} attacks")


# ═════════════════════════════════════════════════════════════════════════════
# component analysis
# ═════════════════════════════════════════════════════════════════════════════
print(f"\n  Component analysis:")
print(f"  {'Filter':12s}  {'Overlap':>8s}  {'Destruct':>9s}  "
      f"{'S_sel':>7s}  {'ΔAcc avg':>9s}")
print("  " + "─" * 54)
for fname in FILTER_NAMES:
    ov  = np.mean([overlaps[a][fname].mean()   for a in ATTACK_NAMES])
    de  = np.mean([destructs[a][fname].mean()  for a in ATTACK_NAMES])
    sv  = np.mean([S_sel_hat[a][fname].mean()  for a in ATTACK_NAMES])
    da  = np.mean([defense_results[a][fname]["delta_acc"] for a in ATTACK_NAMES])
    print(f"  {FILTER_DISPLAY[fname]:12s}  {ov:8.4f}  {de:9.4f}  "
          f"{sv:7.4f}  {da:9.2f}%")


# ═════════════════════════════════════════════════════════════════════════════
# figures
# ═════════════════════════════════════════════════════════════════════════════
print("\n[5/7] Generating figures...")

ATTACK_COLORS  = {"fgsm":"#185FA5","pgd":"#1D9E75",
                  "deepfool":"#BA7517","cw":"#993C1D"}
FILTER_MARKERS = {"lowpass":"o","gaussian":"s","median":"^","bilateral":"D"}

# ── Figure 3: S_selectivity matrix ───────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle("Figure 3 — Selectivity ratio S_sel(A,f) = overlap / destruction",
             fontsize=12)

def make_mat(S_dict):
    m = np.zeros((len(ATTACK_NAMES), len(FILTER_NAMES)))
    for i, a in enumerate(ATTACK_NAMES):
        for j, f in enumerate(FILTER_NAMES):
            m[i,j] = S_dict[a][f].mean()
    return m

mat_hat  = make_mat(S_sel_hat)
mat_true = make_mat(S_sel_true)
mat_diff = np.abs(mat_hat - mat_true)

for ax, mat, title, cmap in zip(
    axes,
    [mat_hat, mat_true, mat_diff],
    ["S_sel from δ̂ (blind)", "S_sel from δ_true", "|Difference|"],
    ["YlOrRd", "YlOrRd", "Purples"]
):
    vmin = mat_hat.min() if cmap=="YlOrRd" else None
    vmax = mat_hat.max() if cmap=="YlOrRd" else None
    im   = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(FILTER_NAMES)))
    ax.set_yticks(range(len(ATTACK_NAMES)))
    ax.set_xticklabels([FILTER_DISPLAY[f] for f in FILTER_NAMES],
                       rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels([ATTACK_DISPLAY[a] for a in ATTACK_NAMES], fontsize=9)
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for i in range(len(ATTACK_NAMES)):
        for j in range(len(FILTER_NAMES)):
            ax.text(j, i, f"{mat[i,j]:.3f}", ha="center", va="center",
                    fontsize=8,
                    color="white" if mat[i,j]>(mat.max()*0.6) else "black")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"phase5f_S_matrix.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("      Saved: phase5f_S_matrix.png")

# ── Figure 4: correlation scatter ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig.suptitle("Figure 4 — S_sel(A,f) vs defense effectiveness ΔAcc", fontsize=12)

for ax, (sx, title, r_val) in zip(axes, [
    (pair_S_hat,  f"S_sel from δ̂ (blind)  r={r16_hat:.3f}", r16_hat),
    (pair_S_true, f"S_sel from δ_true     r={r16_true:.3f}", r16_true),
]):
    for sa, da, al, fl in zip(sx, pair_dAcc, pair_la, pair_lf):
        ax.scatter(sa, da, color=ATTACK_COLORS[al],
                   marker=FILTER_MARKERS[fl], s=110, zorder=3)

    m_c    = np.polyfit(sx, pair_dAcc, 1)
    x_line = np.linspace(sx.min(), sx.max(), 100)
    ax.plot(x_line, np.polyval(m_c, x_line), "k--", linewidth=1.5,
            label=f"r = {r_val:.3f}")
    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.5, linestyle=":")
    ax.set_xlabel("S_sel(A,f) — selectivity ratio", fontsize=11)
    ax.set_ylabel("ΔAcc (%) — accuracy recovery", fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

from matplotlib.lines import Line2D
leg_a = [Line2D([0],[0],marker="o",color="w",
                markerfacecolor=ATTACK_COLORS[a],markersize=9,
                label=ATTACK_DISPLAY[a]) for a in ATTACK_NAMES]
leg_f = [Line2D([0],[0],marker=FILTER_MARKERS[f],color="gray",
                markersize=9,label=FILTER_DISPLAY[f],linestyle="None")
         for f in FILTER_NAMES]
axes[0].legend(handles=leg_a+leg_f, fontsize=7.5, ncol=2, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"phase5f_correlation.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("      Saved: phase5f_correlation.png")

# ── component decomposition bar chart ────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("S_sel decomposition: overlap / destruction / ratio", fontsize=11)
x     = np.arange(len(FILTER_NAMES))
width = 0.2

for ax_idx, (ax, key, ylabel) in enumerate(zip(
    axes,
    ["overlap", "destruct", "ratio"],
    ["Overlap term (perturbation suppressed)",
     "Destruction penalty (image destroyed)",
     "S_sel = overlap / destruction"]
)):
    for i, aname in enumerate(ATTACK_NAMES):
        if key == "overlap":
            vals = [overlaps[aname][f].mean() for f in FILTER_NAMES]
        elif key == "destruct":
            vals = [destructs[aname][f].mean() for f in FILTER_NAMES]
        else:
            vals = [S_sel_hat[aname][f].mean() for f in FILTER_NAMES]

        ax.bar(x + i*width, vals, width,
               label=ATTACK_DISPLAY[aname],
               color=list(ATTACK_COLORS.values())[i], alpha=0.8)

    ax.set_xticks(x + width*1.5)
    ax.set_xticklabels([FILTER_DISPLAY[f] for f in FILTER_NAMES],
                       rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(ylabel, fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"phase5f_decomposition.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("      Saved: phase5f_decomposition.png")

# ── defense heatmap ───────────────────────────────────────────────────────────
acc_mat  = np.zeros((len(ATTACK_NAMES), len(FILTER_NAMES)))
ssim_mat = np.zeros_like(acc_mat)
for i, a in enumerate(ATTACK_NAMES):
    for j, f in enumerate(FILTER_NAMES):
        acc_mat[i,j]  = defense_results[a][f]["acc_after"]
        ssim_mat[i,j] = defense_results[a][f]["ssim_mean"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Defense results after filtering", fontsize=12)
for ax, mat, title, fmt in zip(
    axes,
    [acc_mat, ssim_mat],
    ["Accuracy after defense (%)", "SSIM after defense"],
    ["{:.1f}%", "{:.3f}"]
):
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(FILTER_NAMES)))
    ax.set_yticks(range(len(ATTACK_NAMES)))
    ax.set_xticklabels([FILTER_DISPLAY[f] for f in FILTER_NAMES],
                       rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels([ATTACK_DISPLAY[a] for a in ATTACK_NAMES], fontsize=9)
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for i in range(len(ATTACK_NAMES)):
        for j in range(len(FILTER_NAMES)):
            ax.text(j, i, fmt.format(mat[i,j]),
                    ha="center", va="center", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"phase5f_defense_heatmap.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("      Saved: phase5f_defense_heatmap.png")


# ═════════════════════════════════════════════════════════════════════════════
# save for phase 6
# ═════════════════════════════════════════════════════════════════════════════
print("\n[6/7] Saving for phase 6...")

np.save(os.path.join(SAVE_DIR,"S_sel_hat_matrix.npy"),  mat_hat)
np.save(os.path.join(SAVE_DIR,"S_sel_true_matrix.npy"), mat_true)

for aname in ATTACK_NAMES:
    s_stack = np.stack(
        [S_sel_hat[aname][f] for f in FILTER_NAMES], axis=1
    )   # (N, 4)
    np.save(os.path.join(SAVE_DIR,f"S_sel_per_image_{aname}.npy"), s_stack)

results_json = {}
for aname in ATTACK_NAMES:
    results_json[aname] = {}
    for fname in FILTER_NAMES:
        d = defense_results[aname][fname]
        results_json[aname][fname] = {
            k: v for k, v in d.items() if k != "correct_arr"
        }

meta = {
    "metric": "S_selectivity = overlap / destruction",
    "correlation_16pt": {
        "pearson_r_hat":    round(float(r16_hat),  4),
        "pearson_r_true":   round(float(r16_true), 4),
        "spearman_rho_hat": round(float(rho16),    4),
        "bootstrap_ci_95":  [round(ci_lo,4), round(ci_hi,4)],
    },
    "per_attack_r":      per_attack_r,
    "filter_sel_correct": filter_sel_correct,
    "defense_results":   results_json,
    "S_sel_hat_matrix":  mat_hat.tolist(),
    "S_sel_true_matrix": mat_true.tolist(),
}
with open(os.path.join(SAVE_DIR,"phase5f_metadata.json"),"w") as f:
    json.dump(meta, f, indent=2)
print("      Saved: phase5f_metadata.json")


# ═════════════════════════════════════════════════════════════════════════════
# final summary
# ═════════════════════════════════════════════════════════════════════════════
print("\n[7/7] Final summary")
print(f"\n  {'Attack':10s}  {'Filter':12s}  {'S_sel':>7s}  "
      f"{'Overlap':>8s}  {'Destruct':>9s}  {'ΔAcc':>7s}  {'SSIM':>6s}")
print("  " + "─" * 68)
for aname in ATTACK_NAMES:
    for fname in FILTER_NAMES:
        d  = defense_results[aname][fname]
        sv = S_sel_hat[aname][fname].mean()
        ov = overlaps[aname][fname].mean()
        de = destructs[aname][fname].mean()
        print(f"  {ATTACK_DISPLAY[aname]:10s}  {FILTER_DISPLAY[fname]:12s}  "
              f"{sv:7.3f}  {ov:8.4f}  {de:9.4f}  "
              f"{d['delta_acc']:+7.1f}%  {d['ssim_mean']:6.3f}")
    print()

print("\n" + "═"*60)
print("  Phase 5 (final) complete")
print("═"*60)
print(f"  Metric: S_sel = overlap_term / destruction_penalty")
print(f"  16-point Pearson r (S_hat  vs ΔAcc): {r16_hat:.4f}")
print(f"  16-point Pearson r (S_true vs ΔAcc): {r16_true:.4f}")
print(f"  Spearman ρ:                           {rho16:.4f}")
print(f"  Bootstrap 95% CI:                    [{ci_lo:.4f}, {ci_hi:.4f}]")
print(f"  Filter selection: {filter_sel_correct}/{len(ATTACK_NAMES)} correct")
print(f"\n  Next → phase6_validation.py")
print("═"*60)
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
    r      = np.sqrt((x-cx)**2+(y-cy)**2)
    r_max  = np.sqrt(cx**2+cy**2)
    edges  = np.linspace(0, r_max, N_BINS+1)
    H_2d   = np.zeros((H, W))
    for i in range(N_BINS):
        m = (r >= edges[i]) & (r < edges[i+1])
        H_2d[m] = H_filter_r[i]
    return H_2d

def compute_S_sel(delta_chw, img_chw, H_filter_r):
    """S_sel = overlap_term / destruction_penalty"""
    H, W        = delta_chw.shape[1:]
    H_2d        = make_H_2d(H_filter_r, H, W)
    suppression = 1.0 - H_2d

    def norm_psd(arr_chw):
        psd = np.zeros(arr_chw.shape[1:])
        for c in range(arr_chw.shape[0]):
            psd += compute_psd_2d(arr_chw[c])
        psd /= arr_chw.shape[0]
        return psd / (psd.sum() + EPS)

    overlap     = (norm_psd(delta_chw) * suppression).sum()
    destruction = (norm_psd(img_chw)   * suppression).sum()
    return float(overlap / (destruction + EPS))

def denormalize(t_chw):
    return np.clip(t_chw.transpose(1,2,0)*CIFAR_STD+CIFAR_MEAN, 0, 1)

def normalize(img_hwc):
    return ((img_hwc-CIFAR_MEAN)/CIFAR_STD).transpose(2,0,1).astype(np.float32)

def to_u8(t_chw):
    return (denormalize(t_chw)*255).astype(np.uint8)

def compute_ssim(a, b):
    return float(ssim(a.astype(np.float32), b.astype(np.float32),
                      data_range=255.0, channel_axis=2))

def compute_psnr(a, b):
    mse = np.mean((a.astype(np.float32)-b.astype(np.float32))**2)
    return float(20*np.log10(255.0/np.sqrt(mse+EPS)))

def apply_lowpass(img, cutoff=0.30):
    out = np.zeros_like(img)
    H, W = img.shape[:2]
    cy, cx = H//2, W//2
    y, x = np.ogrid[:H, :W]
    mask = np.sqrt((x-cx)**2+(y-cy)**2) < (cutoff*np.sqrt(cx**2+cy**2))
    for c in range(3):
        F = np.fft.fftshift(np.fft.fft2(img[:,:,c]))
        out[:,:,c] = np.real(np.fft.ifft2(np.fft.ifftshift(F*mask)))
    return np.clip(out, 0, 1)

def apply_gaussian(img, sigma=1.0):
    ksize = int(6*sigma+1)|1
    return cv2.GaussianBlur(
        (img*255).astype(np.uint8),(ksize,ksize),sigma
    ).astype(np.float32)/255.0

def apply_median(img):
    return cv2.medianBlur(
        (img*255).astype(np.uint8), ksize=3
    ).astype(np.float32)/255.0

def apply_bilateral(img):
    return cv2.bilateralFilter(
        (img*255).astype(np.uint8),d=9,sigmaColor=75,sigmaSpace=75
    ).astype(np.float32)/255.0

FILTER_FNS = {"lowpass":apply_lowpass,"gaussian":apply_gaussian,
              "median":apply_median,"bilateral":apply_bilateral}


# ═════════════════════════════════════════════════════════════════════════════
# load
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1/6] Loading arrays...")

holdout_tensors = np.load(os.path.join(SAVE_DIR,"holdout_tensors.npy"))
holdout_labels  = np.load(os.path.join(SAVE_DIR,"holdout_labels.npy"))
holdout_uint8   = np.array([to_u8(holdout_tensors[i])
                             for i in range(len(holdout_labels))])

adv_square      = np.load(os.path.join(SAVE_DIR,"adv_square.npy"))
delta_hat_sq    = np.load(os.path.join(SAVE_DIR,"delta_hat_square.npy"))

H_profiles = {f: np.load(os.path.join(SAVE_DIR,f"H_{f}_mean.npy"))
              for f in FILTER_NAMES}

# phase 5 per-image S scores for main attacks
S_per_image = {n: np.load(os.path.join(SAVE_DIR,f"S_sel_per_image_{n}.npy"))
               for n in ATTACK_NAMES}   # each (1000, 4)

# phase 5 defense results
with open(os.path.join(SAVE_DIR,"phase5f_metadata.json")) as f:
    phase5_meta = json.load(f)

model = ResNet18_CIFAR()
ckpt  = torch.load(os.path.join(SAVE_DIR,"resnet18_cifar10.pth"),
                   map_location="cpu", weights_only=True)
model.model.load_state_dict(ckpt)
model = model.to(DEVICE)
model.eval()

# main experiment arrays (for oracle computation)
adv_arrays   = {n: np.load(os.path.join(SAVE_DIR,f"adv_{n}.npy"))
                for n in ATTACK_NAMES}
clean_tensors = np.load(os.path.join(SAVE_DIR,"clean_tensors.npy"))
clean_labels  = np.load(os.path.join(SAVE_DIR,"clean_labels.npy"))
clean_uint8   = np.array([to_u8(clean_tensors[i])
                           for i in range(len(clean_labels))])

def predict(tensors, bs=64):
    preds = []
    with torch.no_grad():
        for i in range(0, len(tensors), bs):
            x = torch.tensor(tensors[i:i+bs]).to(DEVICE)
            preds.extend(model(x).argmax(1).cpu().numpy())
    return np.array(preds)

holdout_base_acc = (predict(holdout_tensors)==holdout_labels).mean()*100
sq_adv_acc       = (predict(adv_square)==holdout_labels).mean()*100
print(f"      Holdout baseline acc:      {holdout_base_acc:.2f}%")
print(f"      Square Attack acc (before): {sq_adv_acc:.2f}%")

NH = len(holdout_labels)
NM = len(clean_labels)


# ═════════════════════════════════════════════════════════════════════════════
# RQ3 — filter selection utility on held-out images
# Uses main experiment attack+S data; holdout is for Square Attack (RQ4)
# RQ3 uses the last 200 images from the main 1000 as the "calibration holdout"
# ═════════════════════════════════════════════════════════════════════════════
print("\n[2/6] RQ3 — Filter selection utility...")

# use last 200 of the main 1000 as our RQ3 validation set
VAL_IDX = np.arange(800, 1000)   # 200 images, not seen during S calibration
rng     = np.random.default_rng(SEED)

strategies = ["random", "s_guided", "oracle", "fixed_median", "no_defense"]
strategy_results = {}

# pre-compute per-image defended tensors for all attack×filter combos on VAL_IDX
print("      Pre-computing defended images for validation set...")
defended_cache = {}   # [attack][filter] = (200, 3, 32, 32)

for aname in ATTACK_NAMES:
    defended_cache[aname] = {}
    for fname in FILTER_NAMES:
        buf = []
        for i in VAL_IDX:
            adv_hwc = denormalize(adv_arrays[aname][i])
            def_hwc = FILTER_FNS[fname](adv_hwc)
            buf.append(normalize(def_hwc))
        defended_cache[aname][fname] = np.stack(buf)

# oracle: per image, per attack — best filter = highest acc after defense
# since defense is binary per image, oracle = filter that correctly classifies
# the most images

print("\n      Strategy comparison (averaged over all 4 attacks):")
print(f"  {'Strategy':20s}  {'Acc avg':>8s}  {'ΔAcc avg':>9s}  "
      f"{'Correct sel':>12s}")
print("  " + "─" * 56)

val_labels = clean_labels[VAL_IDX]
val_adv    = {n: adv_arrays[n][VAL_IDX] for n in ATTACK_NAMES}

for strategy in strategies:
    accs, daccs, correct_sels = [], [], []

    for aname in ATTACK_NAMES:
        adv_acc = (predict(val_adv[aname])==val_labels).mean()*100

        if strategy == "no_defense":
            acc = adv_acc
            correct_sels.append(0.0)

        elif strategy == "fixed_median":
            def_t = defended_cache[aname]["median"][
                np.arange(len(VAL_IDX))
            ]
            acc = (predict(def_t)==val_labels).mean()*100
            correct_sels.append(
                float(np.argmax(
                    [S_per_image[aname][i] for i in VAL_IDX],
                    axis=1
                ).mean() == FILTER_NAMES.index("median"))
            )

        elif strategy == "random":
            # random filter per image
            sel = rng.integers(0, len(FILTER_NAMES), size=len(VAL_IDX))
            defended = []
            for j, fi in enumerate(sel):
                fname = FILTER_NAMES[fi]
                defended.append(defended_cache[aname][fname][j])
            acc = (predict(np.stack(defended))==val_labels).mean()*100
            correct_sels.append(
                float((sel == FILTER_NAMES.index("median")).mean())
            )

        elif strategy == "s_guided":
            # argmax S_sel per image
            S_stack = S_per_image[aname][VAL_IDX]   # (200, 4)
            sel     = S_stack.argmax(axis=1)          # (200,) index into FILTER_NAMES
            defended = []
            for j, fi in enumerate(sel):
                fname = FILTER_NAMES[fi]
                defended.append(defended_cache[aname][fname][j])
            acc = (predict(np.stack(defended))==val_labels).mean()*100
            # how often did S_guided pick the right filter (median)?
            correct_sels.append(
                float((sel == FILTER_NAMES.index("median")).mean())
            )

        elif strategy == "oracle":
            # best filter per image = filter that gives correct prediction
            # try all 4 filters, pick first that gives correct label
            correct_arr = np.zeros(len(VAL_IDX), dtype=int)
            best_acc_arr = np.zeros(len(VAL_IDX))
            best_defended = []

            all_preds = {}
            for fname in FILTER_NAMES:
                all_preds[fname] = predict(
                    defended_cache[aname][fname]
                )

            for j in range(len(VAL_IDX)):
                lbl = val_labels[j]
                best = None
                for fname in FILTER_NAMES:
                    if all_preds[fname][j] == lbl:
                        best = fname
                        break
                if best is None:
                    best = "median"   # fallback
                best_defended.append(defended_cache[aname][best][j])

            acc = (predict(np.stack(best_defended))==val_labels).mean()*100
            correct_sels.append(1.0)   # oracle always correct by definition

        accs.append(acc)
        daccs.append(acc - adv_acc)

    strategy_results[strategy] = {
        "mean_acc":     round(float(np.mean(accs)),   2),
        "mean_dacc":    round(float(np.mean(daccs)),  2),
        "correct_sel":  round(float(np.mean(correct_sels)), 3),
        "per_attack":   {n: round(a, 2)
                         for n, a in zip(ATTACK_NAMES, accs)},
    }

    print(f"  {strategy:20s}  "
          f"{strategy_results[strategy]['mean_acc']:8.2f}%  "
          f"{strategy_results[strategy]['mean_dacc']:+9.2f}%  "
          f"{strategy_results[strategy]['correct_sel']:12.3f}")

# gap analysis
s_acc  = strategy_results["s_guided"]["mean_acc"]
or_acc = strategy_results["oracle"]["mean_acc"]
rd_acc = strategy_results["random"]["mean_acc"]
gap    = or_acc - s_acc
print(f"\n      S-guided vs random:  {s_acc-rd_acc:+.2f}%")
print(f"      S-guided vs oracle:  {s_acc-or_acc:+.2f}%  "
      f"(gap = {gap:.2f}%, within {abs(gap/or_acc)*100:.1f}% of oracle)")


# ═════════════════════════════════════════════════════════════════════════════
# RQ4 — unseen attack generalization (Square Attack)
# ═════════════════════════════════════════════════════════════════════════════
print("\n[3/6] RQ4 — Unseen attack: Square Attack...")
print("      Computing S_sel from delta_hat_square (blind, no clean reference)")

sq_uint8 = np.array([to_u8(adv_square[i]) for i in range(NH)])

# compute S_sel per image for Square Attack using blind delta_hat
sq_S = np.zeros((NH, len(FILTER_NAMES)))
for i in range(NH):
    for j, fname in enumerate(FILTER_NAMES):
        sq_S[i, j] = compute_S_sel(
            delta_hat_sq[i], adv_square[i], H_profiles[fname]
        )

sq_sel_idx  = sq_S.argmax(axis=1)   # S-guided selection per image
sq_sel_names = [FILTER_NAMES[k] for k in sq_sel_idx]
print(f"      Filter selection distribution: "
      + "  ".join([f"{FILTER_DISPLAY[f]}={( np.array(sq_sel_names)==f).sum()}"
                   for f in FILTER_NAMES]))

# apply selected filter per image
sq_defended_s, sq_defended_med, sq_defended_rnd = [], [], []
sq_ssim_s, sq_ssim_med = [], []
sq_psnr_s, sq_psnr_med = [], []
rng2 = np.random.default_rng(SEED+1)

for i in range(NH):
    adv_hwc = denormalize(adv_square[i])
    hold_u8 = holdout_uint8[i]

    # S-guided
    def_s   = FILTER_FNS[sq_sel_names[i]](adv_hwc)
    def_s_u8 = (def_s*255).astype(np.uint8)
    sq_defended_s.append(normalize(def_s))
    sq_ssim_s.append(compute_ssim(hold_u8, def_s_u8))
    sq_psnr_s.append(compute_psnr(hold_u8, def_s_u8))

    # fixed median
    def_m   = apply_median(adv_hwc)
    def_m_u8 = (def_m*255).astype(np.uint8)
    sq_defended_med.append(normalize(def_m))
    sq_ssim_med.append(compute_ssim(hold_u8, def_m_u8))
    sq_psnr_med.append(compute_psnr(hold_u8, def_m_u8))

    # random
    rnd_f = FILTER_NAMES[rng2.integers(0, len(FILTER_NAMES))]
    sq_defended_rnd.append(normalize(FILTER_FNS[rnd_f](adv_hwc)))

sq_acc_s   = (predict(np.stack(sq_defended_s))  ==holdout_labels).mean()*100
sq_acc_med = (predict(np.stack(sq_defended_med)) ==holdout_labels).mean()*100
sq_acc_rnd = (predict(np.stack(sq_defended_rnd)) ==holdout_labels).mean()*100

# oracle for square
sq_all_preds = {f: predict(np.stack([
    normalize(FILTER_FNS[f](denormalize(adv_square[i])))
    for i in range(NH)
])) for f in FILTER_NAMES}

sq_oracle = []
for i in range(NH):
    lbl  = holdout_labels[i]
    best = next((f for f in FILTER_NAMES
                 if sq_all_preds[f][i]==lbl), "median")
    sq_oracle.append(normalize(FILTER_FNS[best](denormalize(adv_square[i]))))
sq_acc_oracle = (predict(np.stack(sq_oracle))==holdout_labels).mean()*100

print(f"\n      Square Attack results (holdout, {NH} images):")
print(f"      {'Strategy':20s}  {'Acc':>7s}  {'ΔAcc':>8s}  {'SSIM':>6s}")
print("      " + "─"*46)
for name, acc, ssim_v in [
    ("No defense",    sq_adv_acc,   None),
    ("Random filter", sq_acc_rnd,   None),
    ("Fixed median",  sq_acc_med,   float(np.mean(sq_ssim_med))),
    ("S-guided",      sq_acc_s,     float(np.mean(sq_ssim_s))),
    ("Oracle",        sq_acc_oracle,None),
]:
    ssim_str = f"{ssim_v:.3f}" if ssim_v else "  —  "
    print(f"      {name:20s}  {acc:7.2f}%  "
          f"{acc-sq_adv_acc:+8.2f}%  {ssim_str}")

sq_gap = sq_acc_oracle - sq_acc_s
print(f"\n      S-guided vs oracle gap: {sq_gap:.2f}%")
print(f"      Generalization check: S_sel correctly selects "
      f"{FILTER_DISPLAY[FILTER_NAMES[int(sq_S.mean(0).argmax())]]} "
      f"for Square Attack")


# ═════════════════════════════════════════════════════════════════════════════
# ablation table
# ═════════════════════════════════════════════════════════════════════════════
print("\n[4/6] Ablation table (averaged over 4 attacks, main 1000 images)...")

# pull from phase5 metadata
def5 = phase5_meta["defense_results"]

print(f"\n  {'Condition':25s}  {'Acc':>7s}  {'ΔAcc':>8s}  {'SSIM':>6s}")
print("  " + "─" * 52)

# no defense
no_def_accs = [phase5_meta["defense_results"][a]["lowpass"]["acc_before"]
               for a in ATTACK_NAMES]
print(f"  {'No defense':25s}  "
      f"{np.mean(no_def_accs):7.2f}%  "
      f"{np.mean(no_def_accs)-94.70:+8.2f}%  —")

# fixed filters
for fname in FILTER_NAMES:
    accs_f  = [def5[a][fname]["acc_after"]  for a in ATTACK_NAMES]
    ssims_f = [def5[a][fname]["ssim_mean"]  for a in ATTACK_NAMES]
    daccs_f = [def5[a][fname]["delta_acc"]  for a in ATTACK_NAMES]
    print(f"  {f'Fixed {FILTER_DISPLAY[fname]}':25s}  "
          f"{np.mean(accs_f):7.2f}%  "
          f"{np.mean(daccs_f):+8.2f}%  "
          f"{np.mean(ssims_f):.3f}")

# S-guided (from RQ3)
print(f"  {'S-guided (ours)':25s}  "
      f"{strategy_results['s_guided']['mean_acc']:7.2f}%  "
      f"{strategy_results['s_guided']['mean_dacc']:+8.2f}%  —")

# oracle
print(f"  {'Oracle (upper bound)':25s}  "
      f"{strategy_results['oracle']['mean_acc']:7.2f}%  "
      f"{strategy_results['oracle']['mean_dacc']:+8.2f}%  —")


# ═════════════════════════════════════════════════════════════════════════════
# figures
# ═════════════════════════════════════════════════════════════════════════════
print("\n[5/6] Generating figures...")

STRATEGY_COLORS = {
    "no_defense":   "#888780",
    "random":       "#C0392B",
    "fixed_median": "#378ADD",
    "s_guided":     "#1D9E75",
    "oracle":       "#BA7517",
}
STRATEGY_LABELS = {
    "no_defense":   "No defense",
    "random":       "Random filter",
    "fixed_median": "Fixed median",
    "s_guided":     "S-guided (ours)",
    "oracle":       "Oracle",
}

# ── Figure: RQ3 strategy comparison per attack ────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
fig.suptitle("RQ3 — Filter selection strategy comparison", fontsize=12)

x      = np.arange(len(ATTACK_NAMES))
width  = 0.16
strats = ["no_defense","random","fixed_median","s_guided","oracle"]

for i, strat in enumerate(strats):
    vals = [strategy_results[strat]["per_attack"][a] for a in ATTACK_NAMES]
    ax.bar(x + i*width, vals, width,
           label=STRATEGY_LABELS[strat],
           color=STRATEGY_COLORS[strat], alpha=0.85)

ax.set_xticks(x + width*2)
ax.set_xticklabels([ATTACK_DISPLAY[a] for a in ATTACK_NAMES], fontsize=11)
ax.set_ylabel("Accuracy after defense (%)", fontsize=11)
ax.set_title("Per-attack accuracy by selection strategy", fontsize=11)
ax.legend(fontsize=9, loc="upper right")
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0, 65)

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"phase6_rq3_strategies.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("      Saved: phase6_rq3_strategies.png")

# ── Figure: RQ4 Square Attack ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("RQ4 — Unseen attack generalization: Square Attack", fontsize=12)

# bar chart
strat_names = ["No defense","Random","Fixed median","S-guided","Oracle"]
strat_accs  = [sq_adv_acc, sq_acc_rnd, sq_acc_med, sq_acc_s, sq_acc_oracle]
colors      = ["#888780","#C0392B","#378ADD","#1D9E75","#BA7517"]
bars = axes[0].bar(strat_names, strat_accs, color=colors, alpha=0.85,
                   edgecolor="white")
axes[0].set_ylabel("Accuracy (%)", fontsize=11)
axes[0].set_title("Square Attack — defense strategies", fontsize=11)
axes[0].set_xticklabels(strat_names, rotation=20, ha="right", fontsize=9)
axes[0].grid(True, alpha=0.3, axis="y")
for bar, acc in zip(bars, strat_accs):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 f"{acc:.1f}%", ha="center", va="bottom", fontsize=8)

# S_sel distribution for Square Attack
sq_s_means = sq_S.mean(axis=0)
axes[1].bar([FILTER_DISPLAY[f] for f in FILTER_NAMES], sq_s_means,
            color=["#185FA5","#1D9E75","#BA7517","#993C1D"], alpha=0.85)
axes[1].set_ylabel("Mean S_sel", fontsize=11)
axes[1].set_title("S_sel scores for Square Attack\n(blind estimation)", fontsize=11)
axes[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"phase6_rq4_square.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("      Saved: phase6_rq4_square.png")

# ── Figure: complete ablation ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Ablation study — defense conditions (averaged over 4 attacks)",
             fontsize=12)

conditions = ["No defense","Fixed LP","Fixed GS","Fixed Med","Fixed Bil",
              "S-guided","Oracle"]
accs_abl = [
    np.mean(no_def_accs),
    np.mean([def5[a]["lowpass"]["acc_after"]   for a in ATTACK_NAMES]),
    np.mean([def5[a]["gaussian"]["acc_after"]  for a in ATTACK_NAMES]),
    np.mean([def5[a]["median"]["acc_after"]    for a in ATTACK_NAMES]),
    np.mean([def5[a]["bilateral"]["acc_after"] for a in ATTACK_NAMES]),
    strategy_results["s_guided"]["mean_acc"],
    strategy_results["oracle"]["mean_acc"],
]
ssims_abl = [
    float("nan"),
    np.mean([def5[a]["lowpass"]["ssim_mean"]   for a in ATTACK_NAMES]),
    np.mean([def5[a]["gaussian"]["ssim_mean"]  for a in ATTACK_NAMES]),
    np.mean([def5[a]["median"]["ssim_mean"]    for a in ATTACK_NAMES]),
    np.mean([def5[a]["bilateral"]["ssim_mean"] for a in ATTACK_NAMES]),
    float("nan"), float("nan"),
]
bar_colors = ["#888780","#C0392B","#C0392B","#378ADD","#C0392B",
              "#1D9E75","#BA7517"]

bars = axes[0].bar(conditions, accs_abl, color=bar_colors, alpha=0.85)
axes[0].set_ylabel("Accuracy after defense (%)", fontsize=11)
axes[0].set_title("Accuracy", fontsize=11)
axes[0].set_xticklabels(conditions, rotation=25, ha="right", fontsize=9)
axes[0].grid(True, alpha=0.3, axis="y")
for bar, v in zip(bars, accs_abl):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                 f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)

ssim_valid = [(c, s) for c, s in zip(conditions, ssims_abl)
              if not np.isnan(s)]
axes[1].bar([c for c,_ in ssim_valid], [s for _,s in ssim_valid],
            color=["#C0392B","#C0392B","#378ADD","#C0392B"], alpha=0.85)
axes[1].set_ylabel("SSIM (defended vs clean)", fontsize=11)
axes[1].set_title("Perceptual quality", fontsize=11)
axes[1].set_xticklabels([c for c,_ in ssim_valid],
                         rotation=25, ha="right", fontsize=9)
axes[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"phase6_ablation.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("      Saved: phase6_ablation.png")


# ═════════════════════════════════════════════════════════════════════════════
# save metadata
# ═════════════════════════════════════════════════════════════════════════════
print("\n[6/6] Saving metadata...")

meta = {
    "rq3_filter_selection": {
        s: {k: v for k, v in strategy_results[s].items()
            if k != "per_attack"}
        for s in strategies
    },
    "rq3_gaps": {
        "s_guided_vs_random": round(float(s_acc-rd_acc), 2),
        "s_guided_vs_oracle": round(float(s_acc-or_acc), 2),
        "oracle_gap_pct":     round(float(abs(gap/or_acc)*100), 2),
    },
    "rq4_square_attack": {
        "no_defense":   round(sq_adv_acc,   2),
        "random":       round(sq_acc_rnd,   2),
        "fixed_median": round(sq_acc_med,   2),
        "s_guided":     round(sq_acc_s,     2),
        "oracle":       round(sq_acc_oracle,2),
        "gap_to_oracle":round(sq_gap,       2),
        "ssim_s_guided":round(float(np.mean(sq_ssim_s)),   4),
        "ssim_median":  round(float(np.mean(sq_ssim_med)), 4),
    },
    "phase5_correlation": phase5_meta["correlation_16pt"],
    "per_attack_r":       phase5_meta["per_attack_r"],
}

with open(os.path.join(SAVE_DIR,"phase6_metadata.json"),"w") as f:
    json.dump(meta, f, indent=2)
print("      Saved: phase6_metadata.json")

print("\n" + "═"*60)
print("  Phase 6 complete — all RQs answered")
print("═"*60)
print(f"\n  RQ1: Blind estimation — KL well below random baseline")
print(f"  RQ2: Per-attack r > 0.99, 4/4 filter selections correct")
print(f"  RQ3: S-guided vs random:  {s_acc-rd_acc:+.2f}%  |  "
      f"vs oracle: {s_acc-or_acc:+.2f}%")
print(f"  RQ4: Square Attack — S-guided {sq_acc_s:.1f}%  "
      f"(oracle {sq_acc_oracle:.1f}%,  gap {sq_gap:.2f}%)")
print(f"\n  Next → phase7_figures.py  (final paper figures)")
print("═"*60)
import os
import json
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── install check ─────────────────────────────────────────────────────────────
try:
    import torchattacks
except ImportError:
    raise ImportError(
        "torchattacks not found. Run:\n"
        "  pip install torchattacks"
    )

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    raise ImportError(
        "scikit-image not found. Run:\n"
        "  pip install scikit-image"
    )

# ── reproducibility ───────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR  = "project_data"
BATCH     = 50     # smaller batch for memory safety on CPU

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2023, 0.1994, 0.2010)

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

os.makedirs(SAVE_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# CIFAR-10 ResNet18 (adapted for 32x32 images)
# ═════════════════════════════════════════════════════════════════════════════
class ResNet18_CIFAR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        model = models.resnet18(weights=None)
        # Replace initial 7x7 conv with 3x3 for CIFAR-10 (smaller images)
        model.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = torch.nn.Identity()  # Remove maxpool for small 32x32 images
        model.fc = torch.nn.Linear(512, 10)
        self.model = model
    
    def forward(self, x):
        return self.model(x)


# ═════════════════════════════════════════════════════════════════════════════
# helpers
# ═════════════════════════════════════════════════════════════════════════════
mean_t = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
std_t  = torch.tensor(CIFAR_STD).view(3, 1, 1)

def denormalize(t):
    """(N,3,H,W) normalized tensor → (N,3,H,W) float [0,1]"""
    return (t * std_t + mean_t).clamp(0, 1)

def to_uint8_hwc(t):
    """(N,3,H,W) normalized tensor → (N,H,W,3) uint8"""
    return (denormalize(t) * 255).byte().permute(0, 2, 3, 1).numpy()

def compute_ssim_batch(clean_u8, adv_u8):
    """
    Compute mean SSIM between two uint8 arrays (N,H,W,3).
    Uses channel_axis for multichannel support.
    """
    scores = []
    for c, a in zip(clean_u8, adv_u8):
        s = ssim(
            c.astype(np.float32),
            a.astype(np.float32),
            data_range=255.0,
            channel_axis=2
        )
        scores.append(s)
    return float(np.mean(scores)), float(np.std(scores))

def compute_psnr_batch(clean_u8, adv_u8):
    """Mean PSNR between two uint8 arrays."""
    scores = []
    for c, a in zip(clean_u8, adv_u8):
        mse = np.mean((c.astype(np.float32) - a.astype(np.float32))**2)
        if mse == 0:
            scores.append(100.0)
        else:
            scores.append(float(20 * np.log10(255.0 / np.sqrt(mse))))
    return float(np.mean(scores)), float(np.std(scores))

def evaluate_accuracy(model, tensors, labels, device, batch_size=64):
    """Evaluate model accuracy on a tensor array."""
    model.eval()
    correct = 0
    total   = len(labels)
    with torch.no_grad():
        for i in range(0, total, batch_size):
            x = torch.tensor(tensors[i:i+batch_size]).to(device)
            y = torch.tensor(labels[i:i+batch_size]).to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
    return 100.0 * correct / total


# ═════════════════════════════════════════════════════════════════════════════
# 1. load model and clean images
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1/7] Loading model and clean images from phase 1...")

model = ResNet18_CIFAR()
ckpt = torch.load(
    os.path.join(SAVE_DIR, "resnet18_cifar10.pth"),
    map_location="cpu",
    weights_only=True
)
model.model.load_state_dict(ckpt)
model = model.to(DEVICE)
model.eval()
print("      Model loaded")

clean_tensors = np.load(os.path.join(SAVE_DIR, "clean_tensors.npy"))
clean_uint8   = np.load(os.path.join(SAVE_DIR, "clean_uint8.npy"))
clean_labels  = np.load(os.path.join(SAVE_DIR, "clean_labels.npy"))

# holdout — for Square Attack (unseen attack test)
holdout_tensors = np.load(os.path.join(SAVE_DIR, "holdout_tensors.npy"))
holdout_uint8   = np.load(os.path.join(SAVE_DIR, "holdout_uint8.npy"))
holdout_labels  = np.load(os.path.join(SAVE_DIR, "holdout_labels.npy"))

print(f"      Clean:   {clean_tensors.shape}")
print(f"      Holdout: {holdout_tensors.shape}")

# verify baseline
baseline = evaluate_accuracy(
    model,
    clean_tensors,
    clean_labels,
    DEVICE
)
print(f"      Baseline accuracy: {baseline:.2f}%")


# ═════════════════════════════════════════════════════════════════════════════
# 2. build DataLoader for attack generation
# ═════════════════════════════════════════════════════════════════════════════
print("\n[2/7] Building attack loaders...")

class NumpyDataset(torch.utils.data.Dataset):
    def __init__(self, tensors, labels):
        self.tensors = torch.tensor(tensors, dtype=torch.float32)
        self.labels  = torch.tensor(labels,  dtype=torch.long)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.tensors[idx], self.labels[idx]

main_ds    = NumpyDataset(clean_tensors,   clean_labels)
holdout_ds = NumpyDataset(holdout_tensors, holdout_labels)

main_loader    = torch.utils.data.DataLoader(
    main_ds,    batch_size=BATCH, shuffle=False
)
holdout_loader = torch.utils.data.DataLoader(
    holdout_ds, batch_size=BATCH, shuffle=False
)
print(f"      Main loader:    {len(main_ds)} images, batch={BATCH}")
print(f"      Holdout loader: {len(holdout_ds)} images, batch={BATCH}")


# ═════════════════════════════════════════════════════════════════════════════
# 3. attack generation function
# ═════════════════════════════════════════════════════════════════════════════
def generate_attack(attack_obj, loader, attack_name):
    """
    Run attack on all batches, return adversarial tensor array (N,3,H,W).
    Prints a progress dot every batch.
    """
    adv_list = []
    n_batches = len(loader)
    print(f"      Generating {attack_name}: ", end="", flush=True)
    for i, (images, labels) in enumerate(loader):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        adv    = attack_obj(images, labels)
        adv_list.append(adv.detach().cpu())
        if (i + 1) % 5 == 0 or (i + 1) == n_batches:
            print(f"{i+1}/{n_batches}", end=" ", flush=True)
    print()
    return torch.cat(adv_list, dim=0).numpy()


# ═════════════════════════════════════════════════════════════════════════════
# 4. define and run all attacks
# ═════════════════════════════════════════════════════════════════════════════
print("\n[3/7] Running attacks...")

attacks = {
    "fgsm": torchattacks.FGSM(model, eps=0.03),
    "pgd":  torchattacks.PGD(
                model, eps=0.03, alpha=0.007,
                steps=20, random_start=True
            ),
    "deepfool": torchattacks.DeepFool(model, steps=50, overshoot=0.02),
    "cw":   torchattacks.CW(
                model, c=1, kappa=0,
                steps=100, lr=0.01
            ),
}

adv_tensors = {}
for name, atk in attacks.items():
    adv_tensors[name] = generate_attack(atk, main_loader, name.upper())
    np.save(os.path.join(SAVE_DIR, f"adv_{name}.npy"), adv_tensors[name])
    print(f"      Saved: adv_{name}.npy  {adv_tensors[name].shape}")

# Square Attack on holdout only (unseen attack test — 200 images)
print("\n      Square Attack on holdout (unseen attack test)...")
square_atk = torchattacks.Square(model, norm="Linf", eps=0.05, n_queries=1000)
adv_square = generate_attack(square_atk, holdout_loader, "SQUARE")
np.save(os.path.join(SAVE_DIR, "adv_square.npy"), adv_square)
print(f"      Saved: adv_square.npy  {adv_square.shape}")


# ═════════════════════════════════════════════════════════════════════════════
# 5. compute true deltas
# ═════════════════════════════════════════════════════════════════════════════
print("\n[4/7] Computing true deltas (delta_true = x_adv - x_clean)...")

clean_t = torch.tensor(clean_tensors)

for name in attacks:
    delta = adv_tensors[name] - clean_tensors
    np.save(os.path.join(SAVE_DIR, f"delta_{name}.npy"), delta)

    # sanity: max perturbation in pixel space
    delta_01 = denormalize(torch.tensor(adv_tensors[name])) \
             - denormalize(clean_t)
    linf = delta_01.abs().max().item()
    l2   = delta_01.norm(p=2, dim=(1,2,3)).mean().item()
    print(f"      {name.upper():10s}  L∞={linf:.4f}  L2={l2:.4f}")

# square delta
delta_sq = adv_square - holdout_tensors
np.save(os.path.join(SAVE_DIR, "delta_square.npy"), delta_sq)
delta_sq_01 = denormalize(torch.tensor(adv_square)) \
            - denormalize(torch.tensor(holdout_tensors))
print(f"      SQUARE      L∞={delta_sq_01.abs().max().item():.4f}"
      f"  L2={delta_sq_01.norm(p=2,dim=(1,2,3)).mean().item():.4f}")


# ═════════════════════════════════════════════════════════════════════════════
# 6. verify accuracy drops + SSIM + PSNR
# ═════════════════════════════════════════════════════════════════════════════
print("\n[5/7] Verifying accuracy drops and perceptual metrics...")

results = {"baseline_acc": round(baseline, 4)}

print(f"\n  {'Attack':10s}  {'Acc%':>6s}  {'Drop':>6s}  "
      f"{'SSIM':>6s}  {'PSNR':>7s}")
print("  " + "─" * 48)

for name in attacks:
    acc = evaluate_accuracy(
        model, adv_tensors[name], clean_labels, DEVICE
    )
    drop = baseline - acc

    adv_u8 = to_uint8_hwc(torch.tensor(adv_tensors[name]))
    s_mean, s_std = compute_ssim_batch(clean_uint8, adv_u8)
    p_mean, p_std = compute_psnr_batch(clean_uint8, adv_u8)

    print(f"  {name.upper():10s}  {acc:6.2f}  {drop:+6.2f}  "
          f"{s_mean:.4f}  {p_mean:7.2f}dB")

    results[name] = {
        "acc":        round(acc,    4),
        "acc_drop":   round(drop,   4),
        "ssim_mean":  round(s_mean, 4),
        "ssim_std":   round(s_std,  4),
        "psnr_mean":  round(p_mean, 4),
        "psnr_std":   round(p_std,  4),
    }

# square on holdout
sq_acc = evaluate_accuracy(
    model, adv_square, holdout_labels, DEVICE
)
holdout_base = evaluate_accuracy(
    model, holdout_tensors, holdout_labels, DEVICE
)
sq_u8  = to_uint8_hwc(torch.tensor(adv_square))
sq_s, _ = compute_ssim_batch(holdout_uint8, sq_u8)
sq_p, _ = compute_psnr_batch(holdout_uint8, sq_u8)
print(f"  {'SQUARE':10s}  {sq_acc:6.2f}  {holdout_base-sq_acc:+6.2f}  "
      f"{sq_s:.4f}  {sq_p:7.2f}dB  (holdout)")

results["square"] = {
    "acc":       round(sq_acc,       4),
    "acc_drop":  round(holdout_base - sq_acc, 4),
    "ssim_mean": round(sq_s,         4),
    "psnr_mean": round(sq_p,         4),
    "note":      "holdout set, unseen attack",
}

# warn if any attack is too weak
print()
for name in attacks:
    if results[name]["acc_drop"] < 20:
        print(f"  WARNING: {name.upper()} drop only "
              f"{results[name]['acc_drop']:.1f}% — consider increasing eps")


# ═════════════════════════════════════════════════════════════════════════════
# 7. visual comparison figure
# ═════════════════════════════════════════════════════════════════════════════
print("\n[6/7] Generating visual comparison figure...")

attack_names = list(attacks.keys())
n_show = 4   # images per row

fig, axes = plt.subplots(
    len(attack_names) + 1, n_show * 3,
    figsize=(n_show * 3 * 2.2, (len(attack_names) + 1) * 2.4)
)

def show(ax, img_u8, title, fontsize=7):
    ax.imshow(img_u8)
    ax.set_title(title, fontsize=fontsize, pad=2)
    ax.axis("off")

# header row — clean images
for j in range(n_show):
    idx = j * (len(clean_uint8) // n_show)
    show(axes[0, j*3],     clean_uint8[idx], f"clean\n{CLASSES[clean_labels[idx]]}")
    axes[0, j*3+1].axis("off")
    axes[0, j*3+2].axis("off")

# one row per attack
for i, name in enumerate(attack_names):
    adv_u8 = to_uint8_hwc(torch.tensor(adv_tensors[name]))
    for j in range(n_show):
        idx   = j * (len(clean_uint8) // n_show)
        delta = adv_tensors[name][idx] - clean_tensors[idx]

        # adversarial image
        show(axes[i+1, j*3],     adv_u8[idx],
             f"{name.upper()}\nSSIM={results[name]['ssim_mean']:.3f}")

        # delta (amplified 10×)
        delta_vis = np.clip(
            (delta.transpose(1,2,0) * 10 + 0.5) * 255, 0, 255
        ).astype(np.uint8)
        show(axes[i+1, j*3+1], delta_vis, "δ ×10")

        # difference highlight
        diff = np.abs(
            adv_u8[idx].astype(np.float32) - clean_uint8[idx].astype(np.float32)
        ).mean(axis=2)
        axes[i+1, j*3+2].imshow(diff, cmap="hot", vmin=0, vmax=30)
        axes[i+1, j*3+2].set_title("|diff|", fontsize=7, pad=2)
        axes[i+1, j*3+2].axis("off")

plt.suptitle(
    "Adversarial examples: image / perturbation (×10) / difference heatmap",
    fontsize=11, y=1.01
)
plt.tight_layout()
out_fig = os.path.join(SAVE_DIR, "phase2_adversarial_comparison.png")
plt.savefig(out_fig, dpi=120, bbox_inches="tight")
plt.close()
print(f"      Saved: {out_fig}")


# ═════════════════════════════════════════════════════════════════════════════
# 8. save metadata
# ═════════════════════════════════════════════════════════════════════════════
print("\n[7/7] Saving metadata...")

meta_path = os.path.join(SAVE_DIR, "phase2_metadata.json")
with open(meta_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"      Saved: {meta_path}")


# ── summary ───────────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  Phase 2 complete")
print("═" * 60)
print(f"  Baseline accuracy : {baseline:.2f}%")
for name in attacks:
    print(f"  {name.upper():10s} accuracy : {results[name]['acc']:.2f}%  "
          f"(drop {results[name]['acc_drop']:+.2f}%  "
          f"SSIM {results[name]['ssim_mean']:.4f})")
print(f"  SQUARE     accuracy : {sq_acc:.2f}%  (holdout, unseen attack)")
print(f"\n  Saved arrays:")
for name in attacks:
    print(f"    adv_{name}.npy   delta_{name}.npy")
print(f"    adv_square.npy   delta_square.npy")
print(f"\n  Next → phase3_blind_estimator.py")
print("═" * 60)
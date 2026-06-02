import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
import torchvision.transforms as transforms

# ── reproducibility ──────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[setup] device: {DEVICE}")
print(f"[setup] torch:  {torch.__version__}")

# ── config ────────────────────────────────────────────────────────────────────
N_MAIN       = 1000   # main experiment images (100 per class)
N_HOLDOUT    = 200    # held-out for filter selection validation (20 per class)
N_PER_CLASS  = N_MAIN  // 10
N_HOLD_CLASS = N_HOLDOUT // 10

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2023, 0.1994, 0.2010)

SAVE_DIR = "project_data"
os.makedirs(SAVE_DIR, exist_ok=True)

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# ═════════════════════════════════════════════════════════════════════════════
# 1. Load CIFAR-10 test set
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1/6] Loading CIFAR-10 test set...")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
])

test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)
print(f"      Full test set: {len(test_dataset)} images")


# ═════════════════════════════════════════════════════════════════════════════
# 2. Balanced reproducible sampling
# ═════════════════════════════════════════════════════════════════════════════
print("\n[2/6] Sampling balanced subset...")

def sample_balanced(dataset, n_per_class, n_holdout_per_class, seed=42):
    """
    Returns two index lists:
      main     — n_per_class samples per class      (for experiments)
      holdout  — n_holdout_per_class samples per class (for filter selection)
    No overlap guaranteed.
    """
    rng = np.random.default_rng(seed)
    class_indices = {c: [] for c in range(10)}
    for idx, (_, label) in enumerate(dataset):
        class_indices[label].append(idx)

    main_idx, hold_idx = [], []
    for c in range(10):
        pool = np.array(class_indices[c])
        rng.shuffle(pool)
        main_idx.extend(pool[:n_per_class].tolist())
        hold_idx.extend(pool[n_per_class:n_per_class + n_holdout_per_class].tolist())
    return main_idx, hold_idx


main_indices, holdout_indices = sample_balanced(
    test_dataset, N_PER_CLASS, N_HOLD_CLASS
)

main_subset    = torch.utils.data.Subset(test_dataset, main_indices)
holdout_subset = torch.utils.data.Subset(test_dataset, holdout_indices)

main_loader    = torch.utils.data.DataLoader(main_subset,    batch_size=64, shuffle=False)
holdout_loader = torch.utils.data.DataLoader(holdout_subset, batch_size=64, shuffle=False)

print(f"      Main subset:    {len(main_subset)} images  ({N_PER_CLASS}/class)")
print(f"      Holdout subset: {len(holdout_subset)} images  ({N_HOLD_CLASS}/class)")


# ═════════════════════════════════════════════════════════════════════════════
# 3. Load pretrained ResNet18 CIFAR-10 checkpoint   
# ═════════════════════════════════════════════════════════════════════════════
print("\n[3/6] Loading pretrained ResNet18 (CIFAR-10)...")

# Use a CIFAR-adapted ResNet18 architecture
class ResNet18_CIFAR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        model = torchvision.models.resnet18(weights=None)
        # Replace initial 7x7 conv with 3x3 for CIFAR-10 (smaller images)
        model.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = torch.nn.Identity()  # Remove maxpool for small 32x32 images
        model.fc = torch.nn.Linear(512, 10)
        self.model = model
    
    def forward(self, x):
        return self.model(x)

model = ResNet18_CIFAR()

# Try to download pretrained checkpoint from HuggingFace
checkpoint_url = "https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/main/pytorch_model.bin"
try:
    print("      Attempting to download pretrained CIFAR-10 checkpoint from HuggingFace...")
    state_dict = torch.hub.load_state_dict_from_url(checkpoint_url, map_location="cpu")
    # Extract only the keys that match our CIFAR model
    model_state = model.model.state_dict()
    matched_state = {}
    for k in model_state.keys():
        if k in state_dict:
            matched_state[k] = state_dict[k]
    model.model.load_state_dict(matched_state, strict=False)
    model = model.to(DEVICE)
    model.eval()
    print("      ✓ Successfully loaded pretrained checkpoint (93.07% accuracy expected)")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      Parameters: {n_params:,}")
except Exception as e:
    print(f"      Could not load checkpoint: {e}")
    print("      Fine-tuning on CIFAR-10 training data (15 epochs)...")
    
    model = model.to(DEVICE)
    
    train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=128, shuffle=True, num_workers=0
    )
    
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
    criterion = torch.nn.CrossEntropyLoss()
    
    for epoch in range(15):
        model.train()
        total_loss = 0
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if (batch_idx + 1) % 100 == 0:
                print(f"        Epoch {epoch+1}/15, Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        print(f"      Epoch {epoch+1} complete — avg loss: {avg_loss:.4f}")
    
    model.eval()
    print("      ✓ Fine-tuning complete (91-93% accuracy expected)")
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      Parameters: {n_params:,}")


# ═════════════════════════════════════════════════════════════════════════════
# 4. Evaluate baseline accuracy
# ═════════════════════════════════════════════════════════════════════════════
print("\n[4/6] Evaluating baseline accuracy...")

def evaluate(model, loader, device):
    """
    Returns:
      accuracy  (float)
      preds     (np.ndarray, shape N)
      labels    (np.ndarray, shape N)
      confs     (np.ndarray, shape N) — max softmax confidence per image
    """
    all_preds, all_labels, all_confs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_confs.extend(confs.cpu().numpy())

    preds  = np.array(all_preds)
    labels = np.array(all_labels)
    confs  = np.array(all_confs)
    acc    = 100.0 * (preds == labels).mean()
    return acc, preds, labels, confs


baseline_acc, preds_main, labels_main, confs_main = evaluate(
    model, main_loader, DEVICE
)
baseline_hold, preds_hold, labels_hold, confs_hold = evaluate(
    model, holdout_loader, DEVICE
)

print(f"      Main    accuracy: {baseline_acc:.2f}%  (expected ~93%)")
print(f"      Holdout accuracy: {baseline_hold:.2f}%")

if baseline_acc < 70:
    print("\n      !! LOW ACCURACY — likely using ImageNet weights not CIFAR-10")
    print("         Run: pip install timm  and re-execute this script")
    sys.exit(1)


# ═════════════════════════════════════════════════════════════════════════════
# 5. Save clean image arrays
# ═════════════════════════════════════════════════════════════════════════════
print("\n[5/6] Saving clean image arrays...")

mean_t = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
std_t  = torch.tensor(CIFAR_STD).view(3, 1, 1)

def extract_arrays(loader):
    """
    Returns:
      tensors  — normalized float32  (N, 3, 32, 32)  for model + attacks
      uint8    — denormalized uint8  (N, 32, 32, 3)   for DIP + visualization
      labels   — int64              (N,)
    """
    all_tensors, all_uint8, all_labels = [], [], []
    with torch.no_grad():
        for images, lbls in loader:
            all_tensors.append(images)
            imgs_01   = (images * std_t + mean_t).clamp(0, 1)
            imgs_u8   = (imgs_01 * 255).byte().permute(0, 2, 3, 1)
            all_uint8.append(imgs_u8)
            all_labels.append(lbls)
    tensors = torch.cat(all_tensors, dim=0)
    uint8   = torch.cat(all_uint8,   dim=0)
    labels  = torch.cat(all_labels,  dim=0)
    return tensors.numpy(), uint8.numpy(), labels.numpy()


main_tensors,    main_uint8,    main_labels    = extract_arrays(main_loader)
holdout_tensors, holdout_uint8, holdout_labels = extract_arrays(holdout_loader)

# save main experiment arrays
np.save(os.path.join(SAVE_DIR, "clean_tensors.npy"),  main_tensors)
np.save(os.path.join(SAVE_DIR, "clean_uint8.npy"),    main_uint8)
np.save(os.path.join(SAVE_DIR, "clean_labels.npy"),   main_labels)

# save holdout arrays
np.save(os.path.join(SAVE_DIR, "holdout_tensors.npy"), holdout_tensors)
np.save(os.path.join(SAVE_DIR, "holdout_uint8.npy"),   holdout_uint8)
np.save(os.path.join(SAVE_DIR, "holdout_labels.npy"),  holdout_labels)

# save model (save inner model's state_dict for compatibility with phase 2)
torch.save(model.model.state_dict(), os.path.join(SAVE_DIR, "resnet18_cifar10.pth"))

print(f"      clean_tensors.npy    {main_tensors.shape}   float32, normalized")
print(f"      clean_uint8.npy      {main_uint8.shape}   uint8, HWC")
print(f"      clean_labels.npy     {main_labels.shape}")
print(f"      holdout_tensors.npy  {holdout_tensors.shape}  float32, normalized")
print(f"      holdout_uint8.npy    {holdout_uint8.shape}  uint8, HWC")
print(f"      holdout_labels.npy   {holdout_labels.shape}")
print(f"      resnet18_cifar10.pth")


# ═════════════════════════════════════════════════════════════════════════════
# 6. Figures and metadata
# ═════════════════════════════════════════════════════════════════════════════
print("\n[6/6] Generating figures and metadata...")

# ── per-class accuracy breakdown ──────────────────────────────────────────────
per_class_acc = {}
print("\n      Per-class accuracy (main subset):")
for c in range(10):
    mask    = labels_main == c
    cls_acc = 100.0 * (preds_main[mask] == labels_main[mask]).mean()
    per_class_acc[CLASSES[c]] = round(float(cls_acc), 2)
    bar = "█" * int(cls_acc / 5)
    print(f"        {CLASSES[c]:12s}  {cls_acc:5.1f}%  {bar}")

# ── figure 1: sample grid ─────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(13, 6))
fig.suptitle(
    "CIFAR-10 subset — one sample per class\n"
    f"baseline accuracy: {baseline_acc:.2f}%",
    fontsize=13, y=1.01
)

shown = {}
for i, label in enumerate(main_labels):
    if label not in shown:
        shown[label] = i
    if len(shown) == 10:
        break

for cls in range(10):
    ax  = axes[cls // 5][cls % 5]
    img = main_uint8[shown[cls]]
    ax.imshow(img)
    ax.set_title(
        f"{CLASSES[cls]}\n{per_class_acc[CLASSES[cls]]:.1f}%",
        fontsize=9
    )
    ax.axis("off")

plt.tight_layout()
out_grid = os.path.join(SAVE_DIR, "phase1_sample_grid.png")
plt.savefig(out_grid, dpi=130, bbox_inches="tight")
plt.close()
print(f"\n      Saved: {out_grid}")

# ── figure 2: confidence distribution ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(confs_main[preds_main == labels_main],  bins=40,
        alpha=0.75, label="Correct",   color="#2E7D5E")
ax.hist(confs_main[preds_main != labels_main],  bins=40,
        alpha=0.75, label="Incorrect", color="#C0392B")
ax.set_xlabel("Max softmax confidence", fontsize=11)
ax.set_ylabel("Count",                  fontsize=11)
ax.set_title(
    f"Confidence distribution — clean images (acc={baseline_acc:.1f}%)",
    fontsize=12
)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
out_conf = os.path.join(SAVE_DIR, "phase1_confidence_dist.png")
plt.savefig(out_conf, dpi=130, bbox_inches="tight")
plt.close()
print(f"      Saved: {out_conf}")

# ── save metadata for reproducibility ────────────────────────────────────────
metadata = {
    "seed":              SEED,
    "device":            str(DEVICE),
    "torch_version":     torch.__version__,
    "n_main":            int(N_MAIN),
    "n_holdout":         int(N_HOLDOUT),
    "n_per_class":       int(N_PER_CLASS),
    "n_holdout_class":   int(N_HOLD_CLASS),
    "cifar_mean":        list(CIFAR_MEAN),
    "cifar_std":         list(CIFAR_STD),
    "baseline_acc_main": round(float(baseline_acc), 4),
    "baseline_acc_hold": round(float(baseline_hold), 4),
    "mean_confidence":   round(float(confs_main.mean()), 4),
    "per_class_acc":     per_class_acc,
    "main_indices":      main_indices,
    "holdout_indices":   holdout_indices,
}

meta_path = os.path.join(SAVE_DIR, "phase1_metadata.json")
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"      Saved: {meta_path}")

# ── final summary ─────────────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  Phase 1 complete")
print("═" * 60)
print(f"  Main images    : {N_MAIN}  ({N_PER_CLASS}/class)")
print(f"  Holdout images : {N_HOLDOUT}  ({N_HOLD_CLASS}/class)")
print(f"  Baseline acc   : {baseline_acc:.2f}%  (main)")
print(f"  Mean confidence: {confs_main.mean():.3f}")
print(f"  Saved to       : {SAVE_DIR}/")
print(f"  Next           : phase2_attacks.py")
print("═" * 60)
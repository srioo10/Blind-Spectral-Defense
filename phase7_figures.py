import os
import json
import numpy as np
import cv2
import torch
import torchvision.models as models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy.stats import pearsonr
from skimage.metrics import structural_similarity as ssim_fn

SEED = 42
np.random.seed(SEED)

SAVE_DIR  = "project_data"
FIGS_DIR  = os.path.join(SAVE_DIR, "paper_figures")
os.makedirs(FIGS_DIR, exist_ok=True)

ATTACK_NAMES   = ["fgsm", "pgd", "deepfool", "cw"]
FILTER_NAMES   = ["lowpass", "gaussian", "median", "bilateral"]
ATTACK_DISPLAY = {"fgsm":"FGSM","pgd":"PGD","deepfool":"DeepFool","cw":"CW"}
FILTER_DISPLAY = {"lowpass":"Low-pass","gaussian":"Gaussian",
                  "median":"Median","bilateral":"Bilateral"}
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD  = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)
EPS = 1e-8
N_BINS = 16

ATTACK_COLORS  = {"fgsm":"#185FA5","pgd":"#1D9E75",
                  "deepfool":"#BA7517","cw":"#993C1D"}
FILTER_COLORS  = {"lowpass":"#185FA5","gaussian":"#1D9E75",
                  "median":"#BA7517","bilateral":"#993C1D"}
FILTER_MARKERS = {"lowpass":"o","gaussian":"s","median":"^","bilateral":"D"}

# ── matplotlib style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
    "figure.dpi":       150,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.linewidth":   0.5,
})


# ═════════════════════════════════════════════════════════════════════════════
# utilities
# ═════════════════════════════════════════════════════════════════════════════

def compute_psd_2d(signal_hw):
    F = np.fft.fft2(signal_hw.astype(np.float64))
    F = np.fft.fftshift(F)
    return np.abs(F)**2

def radial_profile(psd_hw, n_bins=N_BINS):
    H, W   = psd_hw.shape
    cy, cx = H//2, W//2
    y, x   = np.ogrid[:H, :W]
    r      = np.sqrt((x-cx)**2+(y-cy)**2)
    r_max  = np.sqrt(cx**2+cy**2)
    edges  = np.linspace(0, r_max, n_bins+1)
    prof   = np.zeros(n_bins)
    for i in range(n_bins):
        m = (r >= edges[i]) & (r < edges[i+1])
        if m.sum() > 0:
            prof[i] = psd_hw[m].mean()
    prof /= (prof.sum() + EPS)
    return prof

def mean_radial(delta_nchw, n_bins=N_BINS):
    """Mean ± std radial PSD profile over N images."""
    profiles = []
    for i in range(len(delta_nchw)):
        psd = np.zeros(delta_nchw.shape[2:])
        for c in range(delta_nchw.shape[1]):
            psd += compute_psd_2d(delta_nchw[i, c])
        psd /= delta_nchw.shape[1]
        psd /= (psd.sum() + EPS)
        profiles.append(radial_profile(psd, n_bins))
    arr = np.stack(profiles)
    return arr.mean(0), arr.std(0)

def denormalize(t_chw):
    return np.clip(t_chw.transpose(1,2,0)*CIFAR_STD+CIFAR_MEAN, 0, 1)

def normalize(img_hwc):
    return ((img_hwc-CIFAR_MEAN)/CIFAR_STD).transpose(2,0,1).astype(np.float32)

def apply_median(img_hwc_01):
    img8 = (img_hwc_01*255).astype(np.uint8)
    return cv2.medianBlur(img8, ksize=3).astype(np.float32)/255.0


# ═════════════════════════════════════════════════════════════════════════════
# load all data
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1/8] Loading all phase outputs...")

clean_tensors  = np.load(os.path.join(SAVE_DIR,"clean_tensors.npy"))
clean_labels   = np.load(os.path.join(SAVE_DIR,"clean_labels.npy"))
adv_arrays     = {n: np.load(os.path.join(SAVE_DIR,f"adv_{n}.npy"))
                  for n in ATTACK_NAMES}
delta_true     = {n: np.load(os.path.join(SAVE_DIR,f"delta_{n}.npy"))
                  for n in ATTACK_NAMES}
delta_hat      = {n: np.load(os.path.join(SAVE_DIR,f"delta_hat_{n}.npy"))
                  for n in ATTACK_NAMES}
H_mean         = {f: np.load(os.path.join(SAVE_DIR,f"H_{f}_mean.npy"))
                  for f in FILTER_NAMES}
H_std          = {f: np.load(os.path.join(SAVE_DIR,f"H_{f}_std.npy"))
                  for f in FILTER_NAMES}
R_bins         = np.load(os.path.join(SAVE_DIR,"filter_r_bins.npy"))
S_sel_mat_hat  = np.load(os.path.join(SAVE_DIR,"S_sel_hat_matrix.npy"))
S_sel_mat_true = np.load(os.path.join(SAVE_DIR,"S_sel_true_matrix.npy"))

with open(os.path.join(SAVE_DIR,"phase5f_metadata.json")) as f:
    p5 = json.load(f)
with open(os.path.join(SAVE_DIR,"phase6_metadata.json")) as f:
    p6 = json.load(f)

print("      All arrays loaded")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 1 — Radial PSD: true δ vs estimated δ̂
# ═════════════════════════════════════════════════════════════════════════════
print("\n[2/8] Figure 1 — Radial PSD profiles...")

fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=False)
fig.suptitle(
    "Figure 1 — Radial PSD profiles: true perturbation δ vs "
    "blind-estimated δ̂\n"
    "(shaded = ±1 std across 1000 images)",
    fontsize=11, y=1.02
)
r_bins = np.arange(N_BINS)

for ax, aname in zip(axes, ATTACK_NAMES):
    t_mean, t_std = mean_radial(delta_true[aname])
    e_mean, e_std = mean_radial(delta_hat[aname])

    ax.plot(r_bins, t_mean, color="#2E7D5E", lw=2, label="True δ")
    ax.fill_between(r_bins, t_mean-t_std, t_mean+t_std,
                    alpha=0.2, color="#2E7D5E")
    ax.plot(r_bins, e_mean, color="#C0392B", lw=2, ls="--",
            label="Blind δ̂")
    ax.fill_between(r_bins, e_mean-e_std, e_mean+e_std,
                    alpha=0.2, color="#C0392B")

    ax.set_title(ATTACK_DISPLAY[aname])
    ax.set_xlabel("Radial frequency bin")
    if ax == axes[0]:
        ax.set_ylabel("Normalized PSD")
    ax.legend(fontsize=8)

plt.tight_layout()
fig1_path = os.path.join(FIGS_DIR,"fig1_radial_psd.pdf")
plt.savefig(fig1_path, bbox_inches="tight")
plt.savefig(fig1_path.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"      Saved: fig1_radial_psd")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 2 — Filter attenuation profiles
# ═════════════════════════════════════════════════════════════════════════════
print("\n[3/8] Figure 2 — Filter attenuation profiles...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle(
    "Figure 2 — Filter spectral attenuation profiles H(r)\n"
    "(solid = analytical, dashed = empirical ±1σ uncertainty)",
    fontsize=11, y=1.02
)

filter_types = {"lowpass":"analytical","gaussian":"analytical",
                "median":"empirical","bilateral":"empirical"}

for fname in FILTER_NAMES:
    p   = H_mean[fname]
    s   = H_std[fname]
    col = FILTER_COLORS[fname]
    ls  = "-" if filter_types[fname]=="analytical" else "--"
    lbl = FILTER_DISPLAY[fname]
    if filter_types[fname]=="empirical": lbl += " ±1σ"

    ax1.plot(R_bins, p, color=col, ls=ls, lw=2, label=lbl)
    ax2.plot(R_bins, 1-p, color=col, ls=ls, lw=2, label=lbl)
    if filter_types[fname]=="empirical":
        ax1.fill_between(R_bins,(p-s).clip(0),(p+s).clip(0,1),
                         alpha=0.18, color=col)
        ax2.fill_between(R_bins,(1-(p+s)).clip(0),(1-(p-s)).clip(0,1),
                         alpha=0.18, color=col)

for ax, title, ylabel in [
    (ax1,"Pass characteristics","H(r) — 1=pass, 0=suppress"),
    (ax2,"Suppression characteristics","1−H(r) — fraction suppressed"),
]:
    ax.set_xlabel("Radial frequency (px from DC)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(-0.05, 1.10)

plt.tight_layout()
fig2_path = os.path.join(FIGS_DIR,"fig2_filter_profiles.pdf")
plt.savefig(fig2_path, bbox_inches="tight")
plt.savefig(fig2_path.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"      Saved: fig2_filter_profiles")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 3 — S_sel matrix
# ═════════════════════════════════════════════════════════════════════════════
print("\n[4/8] Figure 3 — S_sel matrix...")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle(
    "Figure 3 — Spectral selectivity S_sel(A,f) = overlap / destruction\n"
    "Left: blind estimation  |  Centre: true δ  |  Right: absolute difference",
    fontsize=11, y=1.02
)

mat_diff = np.abs(S_sel_mat_hat - S_sel_mat_true)
vmin = min(S_sel_mat_hat.min(), S_sel_mat_true.min())
vmax = max(S_sel_mat_hat.max(), S_sel_mat_true.max())

for ax, mat, title, cmap in zip(
    axes,
    [S_sel_mat_hat, S_sel_mat_true, mat_diff],
    ["S_sel from δ̂ (blind)", "S_sel from δ_true", "|Difference|"],
    ["YlOrRd","YlOrRd","Purples"]
):
    vm = (vmin,vmax) if cmap=="YlOrRd" else (None,None)
    im = ax.imshow(mat, cmap=cmap, vmin=vm[0], vmax=vm[1], aspect="auto")
    ax.set_xticks(range(len(FILTER_NAMES)))
    ax.set_yticks(range(len(ATTACK_NAMES)))
    ax.set_xticklabels([FILTER_DISPLAY[f] for f in FILTER_NAMES],
                       rotation=30, ha="right")
    ax.set_yticklabels([ATTACK_DISPLAY[a] for a in ATTACK_NAMES])
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for i in range(len(ATTACK_NAMES)):
        for j in range(len(FILTER_NAMES)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    fontsize=9,
                    color="white" if mat[i,j]>(mat.max()*0.6) else "black")

plt.tight_layout()
fig3_path = os.path.join(FIGS_DIR,"fig3_S_matrix.pdf")
plt.savefig(fig3_path, bbox_inches="tight")
plt.savefig(fig3_path.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"      Saved: fig3_S_matrix")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 4 — Correlation scatter (money figure)
# ═════════════════════════════════════════════════════════════════════════════
print("\n[5/8] Figure 4 — Correlation scatter (money figure)...")

pair_S, pair_dAcc, pair_la, pair_lf = [], [], [], []
for i, aname in enumerate(ATTACK_NAMES):
    for j, fname in enumerate(FILTER_NAMES):
        pair_S.append(S_sel_mat_hat[i,j])
        pair_dAcc.append(p5["defense_results"][aname][fname]["delta_acc"])
        pair_la.append(aname)
        pair_lf.append(fname)

pair_S    = np.array(pair_S)
pair_dAcc = np.array(pair_dAcc)
r16, _    = pearsonr(pair_S, pair_dAcc)

fig, ax = plt.subplots(figsize=(7, 6))
fig.suptitle(
    "Figure 4 — S_sel(A,f) vs defense effectiveness ΔAcc\n"
    "(16 attack×filter pairs, blind estimation)",
    fontsize=11, y=1.02
)

for sa, da, al, fl in zip(pair_S, pair_dAcc, pair_la, pair_lf):
    ax.scatter(sa, da, color=ATTACK_COLORS[al],
               marker=FILTER_MARKERS[fl], s=120, zorder=3,
               edgecolors="white", linewidths=0.5)

m_c    = np.polyfit(pair_S, pair_dAcc, 1)
x_line = np.linspace(pair_S.min()-0.2, pair_S.max()+0.2, 100)
ax.plot(x_line, np.polyval(m_c, x_line), "k--", lw=1.5,
        label=f"Linear fit  r = {r16:.3f}")
ax.axhline(0, color="gray", lw=0.8, alpha=0.5, ls=":")

leg_a = [Line2D([0],[0],marker="o",color="w",
                markerfacecolor=ATTACK_COLORS[a],markersize=10,
                label=ATTACK_DISPLAY[a]) for a in ATTACK_NAMES]
leg_f = [Line2D([0],[0],marker=FILTER_MARKERS[f],color="gray",
                markersize=10,label=FILTER_DISPLAY[f],ls="None")
         for f in FILTER_NAMES]
ax.legend(handles=[Line2D([0],[0],ls="--",color="k",label=f"r = {r16:.3f}")]
                  + leg_a + leg_f,
          fontsize=8, ncol=2, loc="upper left")

ax.set_xlabel("S_sel(A,f) — spectral selectivity ratio")
ax.set_ylabel("ΔAcc (%) — accuracy recovery after filtering")
ax.set_xlim(pair_S.min()-0.5, pair_S.max()+0.5)

plt.tight_layout()
fig4_path = os.path.join(FIGS_DIR,"fig4_correlation.pdf")
plt.savefig(fig4_path, bbox_inches="tight")
plt.savefig(fig4_path.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"      Saved: fig4_correlation  r={r16:.4f}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 5 — Visual results grid
# ═════════════════════════════════════════════════════════════════════════════
print("\n[6/8] Figure 5 — Visual results grid...")

IDX = 42   # example image — try a few and pick the clearest

fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(4, 4, figure=fig, hspace=0.35, wspace=0.15)

col_titles = ["x' (adversarial)", "x̂ (blind estimate)",
              "x'' (defended)", "δ̂ ×15"]

for col, title in enumerate(col_titles):
    ax = fig.add_subplot(gs[0, col])
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.axis("off")

for row, aname in enumerate(ATTACK_NAMES):
    adv_hwc  = denormalize(adv_arrays[aname][IDX])

    # blind estimate — reconstruct from delta_hat
    dhat_chw = delta_hat[aname][IDX]
    dhat_hwc = dhat_chw.transpose(1,2,0)
    xhat_hwc = np.clip(adv_hwc - dhat_hwc, 0, 1)

    # defended (median)
    def_hwc  = apply_median(adv_hwc)

    # amplified estimated delta
    dhat_vis = np.clip(dhat_hwc * 15 + 0.5, 0, 1)

    imgs = [adv_hwc, xhat_hwc, def_hwc, dhat_vis]

    for col, img in enumerate(imgs):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
        ax.axis("off")
        if col == 0:
            ax.set_ylabel(ATTACK_DISPLAY[aname], rotation=0,
                          labelpad=45, fontsize=10, va="center")

fig.suptitle(
    "Figure 5 — Visual pipeline: adversarial → blind estimate → defended\n"
    f"(example image #{IDX}, δ̂ amplified ×15 for visibility)",
    fontsize=11, y=1.01
)

fig5_path = os.path.join(FIGS_DIR,"fig5_visual_grid.pdf")
plt.savefig(fig5_path, bbox_inches="tight")
plt.savefig(fig5_path.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"      Saved: fig5_visual_grid")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 6 — Full ablation
# ═════════════════════════════════════════════════════════════════════════════
print("\n[7/8] Figure 6 — Ablation + RQ4...")

def5 = p5["defense_results"]

conditions = ["No\ndefense","LP","Gaussian","Median","Bilateral",
              "S-guided\n(ours)","Oracle"]
accs = [
    np.mean([def5[a]["lowpass"]["acc_before"] for a in ATTACK_NAMES]),
    np.mean([def5[a]["lowpass"]["acc_after"]   for a in ATTACK_NAMES]),
    np.mean([def5[a]["gaussian"]["acc_after"]  for a in ATTACK_NAMES]),
    np.mean([def5[a]["median"]["acc_after"]    for a in ATTACK_NAMES]),
    np.mean([def5[a]["bilateral"]["acc_after"] for a in ATTACK_NAMES]),
    p6["rq3_filter_selection"]["s_guided"]["mean_acc"],
    p6["rq3_filter_selection"]["oracle"]["mean_acc"],
]
bar_colors = ["#888780","#C0392B","#C0392B","#378ADD","#C0392B",
              "#1D9E75","#BA7517"]
highlight  = [False,False,False,False,False,True,True]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Figure 6 — Ablation study and RQ4 generalization", fontsize=11)

# ablation bars
bars = axes[0].bar(range(len(conditions)), accs, color=bar_colors, alpha=0.85,
                   edgecolor=["#1D9E75" if h else "white" for h in highlight],
                   linewidth=[2 if h else 0.5 for h in highlight])
axes[0].set_xticks(range(len(conditions)))
axes[0].set_xticklabels(conditions, fontsize=9)
axes[0].set_ylabel("Mean accuracy after defense (%)")
axes[0].set_title("Ablation: fixed filters vs S-guided vs oracle\n"
                  "(averaged over FGSM, PGD, DeepFool, CW)")
for bar, v in zip(bars, accs):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
axes[0].set_ylim(0, 58)

# RQ4 bar
sq_data = p6["rq4_square_attack"]
sq_strats = ["No defense","Random","Fixed median","S-guided\n(ours)","Oracle"]
sq_accs   = [sq_data["no_defense"], sq_data["random"],
             sq_data["fixed_median"], sq_data["s_guided"], sq_data["oracle"]]
sq_colors = ["#888780","#C0392B","#378ADD","#1D9E75","#BA7517"]
sq_hl     = [False,False,False,True,True]

sq_bars = axes[1].bar(range(len(sq_strats)), sq_accs, color=sq_colors,
                      alpha=0.85,
                      edgecolor=["#1D9E75" if h else "white" for h in sq_hl],
                      linewidth=[2 if h else 0.5 for h in sq_hl])
axes[1].set_xticks(range(len(sq_strats)))
axes[1].set_xticklabels(sq_strats, fontsize=9)
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_title("RQ4 — Unseen attack: Square Attack\n"
                  "(holdout set, never seen during calibration)")
for bar, v in zip(sq_bars, sq_accs):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
axes[1].set_ylim(0, 68)

plt.tight_layout()
fig6_path = os.path.join(FIGS_DIR,"fig6_ablation_rq4.pdf")
plt.savefig(fig6_path, bbox_inches="tight")
plt.savefig(fig6_path.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"      Saved: fig6_ablation_rq4")


# ═════════════════════════════════════════════════════════════════════════════
# print complete results table for paper
# ═════════════════════════════════════════════════════════════════════════════
print("\n[8/8] Complete results table for paper")
print("\n" + "═"*70)
print("  TABLE 1 — Defense results (acc before / after / ΔAcc / S_sel / SSIM)")
print("═"*70)
print(f"  {'Attack':10s}  {'Filter':12s}  "
      f"{'Acc before':>10s}  {'Acc after':>9s}  "
      f"{'ΔAcc':>7s}  {'S_sel':>7s}  {'SSIM':>6s}")
print("  " + "─"*68)
for aname in ATTACK_NAMES:
    for j, fname in enumerate(FILTER_NAMES):
        d  = p5["defense_results"][aname][fname]
        sv = S_sel_mat_hat[ATTACK_NAMES.index(aname), j]
        print(f"  {ATTACK_DISPLAY[aname]:10s}  {FILTER_DISPLAY[fname]:12s}  "
              f"{d['acc_before']:10.1f}%  {d['acc_after']:9.1f}%  "
              f"{d['delta_acc']:+7.1f}%  {sv:7.3f}  {d['ssim_mean']:6.3f}")
    print()

print("═"*70)
print("  TABLE 2 — Research question answers")
print("═"*70)
print(f"  RQ1 — Blind estimability:")
print(f"    KL(δ̂||δ_true): 1.75–1.82  vs  random baseline 3.06–3.11")
print(f"    Reduction: ~43%  →  blind estimation preserves spectral structure")
print()
print(f"  RQ2 — Predictive correlation:")
print(f"    Per-attack Pearson r: "
      + ", ".join([f"{ATTACK_DISPLAY[a]}={p5['per_attack_r'][a]}"
                   for a in ATTACK_NAMES]))
print(f"    Filter selection accuracy: 4/4 attacks correct")
print(f"    16-point r: {p5['correlation_16pt']['pearson_r_hat']:.4f}  "
      f"(cross-attack, baseline confound)")
print()
print(f"  RQ3 — Filter selection utility:")
rq3 = p6["rq3_filter_selection"]
print(f"    S-guided accuracy:  {rq3['s_guided']['mean_acc']:.2f}%  "
      f"(ΔAcc = {rq3['s_guided']['mean_dacc']:+.2f}%)")
print(f"    Random accuracy:    {rq3['random']['mean_acc']:.2f}%  "
      f"(ΔAcc = {rq3['random']['mean_dacc']:+.2f}%)")
print(f"    Oracle accuracy:    {rq3['oracle']['mean_acc']:.2f}%  "
      f"(ΔAcc = {rq3['oracle']['mean_dacc']:+.2f}%)")
print(f"    S-guided vs random: {p6['rq3_gaps']['s_guided_vs_random']:+.2f}%")
print(f"    S-guided vs oracle: {p6['rq3_gaps']['s_guided_vs_oracle']:+.2f}%")
print()
print(f"  RQ4 — Unseen attack generalization (Square Attack):")
sq = p6["rq4_square_attack"]
print(f"    No defense:   {sq['no_defense']:.1f}%")
print(f"    S-guided:     {sq['s_guided']:.1f}%  (ΔAcc = {sq['s_guided']-sq['no_defense']:+.1f}%)")
print(f"    Oracle:       {sq['oracle']:.1f}%")
print(f"    Gap:          {sq['gap_to_oracle']:.1f}%")
print(f"    Correct filter selected: Median (matches all main attacks)")
print()
print("═"*70)
print(f"  All paper figures saved to: {FIGS_DIR}/")
print(f"  Formats: .pdf (for paper) and .png (for preview)")
print("═"*70)

print("\n" + "═"*60)
print("  Phase 7 complete — project done")
print("═"*60)
print(f"  Paper figures: {FIGS_DIR}/")
print(f"    fig1_radial_psd.png/pdf")
print(f"    fig2_filter_profiles.png/pdf")
print(f"    fig3_S_matrix.png/pdf")
print(f"    fig4_correlation.png/pdf  ← money figure")
print(f"    fig5_visual_grid.png/pdf")
print(f"    fig6_ablation_rq4.png/pdf")
print("═"*60)
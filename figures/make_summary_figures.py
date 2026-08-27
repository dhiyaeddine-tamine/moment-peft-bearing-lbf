"""Regenerate the summary figures whose content is fully determined by the
numbers reported in the manuscript tables (vector PDF, journal styling).
Run:  python make_summary_figures.py   (from the figures/ directory)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})
CLASSES5 = ["Healthy", "InnerRace", "OuterRace", "RollerElement", "Mass"]
CLASSES4 = CLASSES5[:4]

# ---- recordings per condition (five-class working set) ----------------------
counts = [18, 12, 4, 12, 36]
fig, ax = plt.subplots(figsize=(5.2, 2.9))
bars = ax.bar(CLASSES5, counts, color="#4c72b0", width=0.65)
for b, c in zip(bars, counts):
    ax.text(b.get_x() + b.get_width() / 2, c + 0.5, str(c), ha="center", va="bottom", fontsize=8)
ax.set_ylabel("Number of recordings")
ax.set_ylim(0, 40)
fig.tight_layout()
fig.savefig("01_files_per_condition.pdf", bbox_inches="tight")
plt.close(fig)

# ---- accuracy vs trainable parameters --------------------------------------
modes = ["Linear head", "RMSNorm gains", "LoRA-8", "Last-2 blocks"]
params = [2565, 11269, 117253, 4723205]
acc = [79.6, 81.7, 75.3, 71.9]
sd = [7.5, 7.4, 7.3, 6.8]
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.errorbar(params, acc, yerr=sd, fmt="o-", color="#4c72b0", ecolor="#7f7f7f",
            capsize=3, markersize=6, linewidth=1.2)
offsets = [(0, -14), (0, 10), (0, 10), (0, 10)]
for p, a, m, off in zip(params, acc, modes, offsets):
    ax.annotate(m, (p, a), textcoords="offset points", xytext=off, ha="center", fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Trainable parameters")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(60, 92)
ax.grid(True, which="major", alpha=0.3)
fig.tight_layout()
fig.savefig("05_peft_ranking.pdf", bbox_inches="tight")
plt.close(fig)

# ---- confusion matrices -----------------------------------------------------
def confusion(cm, labels, fname, size):
    cm = np.asarray(cm)
    row = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=size)
    im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right"); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{100 * row[i, j]:.0f}%", ha="center", va="center",
                    fontsize=7.5, color="white" if row[i, j] > 0.55 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Row-normalized fraction")
    fig.tight_layout()
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)

cm5 = [[9212, 406, 2, 253, 899],
       [0, 6299, 430, 453, 2],
       [0, 426, 1303, 659, 6],
       [23, 1749, 58, 5341, 13],
       [2227, 286, 52, 960, 18020]]
assert sum(map(sum, cm5)) == 49079
confusion(cm5, CLASSES5, "05_confusion_5fold.pdf", (5.0, 4.4))

cm4 = [[10056, 415, 5, 296],
       [2, 6252, 425, 505],
       [1, 394, 1336, 663],
       [22, 1921, 79, 5162]]
assert sum(map(sum, cm4)) == 27534
confusion(cm4, CLASSES4, "05_confusion_loro.pdf", (4.6, 4.0))

# ---- conformal summary ------------------------------------------------------
cov = [0.881, 0.881, 0.817, 0.873, 0.854]
cov_sd = [0.122, 0.091, 0.186, 0.067, 0.090]
scores = ["LAC", "APS", "RAPS"]
setsize = [1.40, 2.97, 2.74]; setsize_sd = [0.34, 0.20, 0.34]; marg = [0.879, 0.997, 0.982]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [1.4, 1]})
a1.bar(CLASSES5, cov, yerr=cov_sd, capsize=3, color="#4c72b0", width=0.65)
a1.axhline(0.90, color="#c44e52", linestyle="--", linewidth=1, label="Target 0.90")
a1.set_ylim(0, 1.05); a1.set_ylabel("Empirical coverage (Mondrian LAC)")
a1.set_xticks(range(5)); a1.set_xticklabels(CLASSES5, rotation=35, ha="right")
a1.legend(loc="lower right", frameon=False)
a2.bar(scores, setsize, yerr=setsize_sd, capsize=3, color="#4c72b0", width=0.6)
for i, (s, m) in enumerate(zip(setsize, marg)):
    a2.text(i, s + 0.42, f"cov. {m:.3f}", ha="center", fontsize=7.5)
a2.set_ylim(0, 3.8); a2.set_ylabel("Average set size")
fig.tight_layout()
fig.savefig("05_conformal_summary.pdf", bbox_inches="tight")
plt.close(fig)

# ---- MC-dropout variance ----------------------------------------------------
fig, ax = plt.subplots(figsize=(3.4, 2.6))
vals = [4.31e-3, 9.12e-3]
bars = ax.bar(["Correct", "Misclassified"], vals, color=["#55a868", "#c44e52"], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5e-4, f"{v:.2e}", ha="center", fontsize=8)
ax.set_ylabel("Mean variance of top-class probability")
ax.set_ylim(0, 0.0105)
fig.tight_layout()
fig.savefig("05_mc_dropout_variance.pdf", bbox_inches="tight")
plt.close(fig)
print("done")

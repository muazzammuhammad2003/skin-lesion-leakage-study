#!/usr/bin/env python3
"""
make_figures.py - regenerate Figures 1-8 of
"Beyond Model Architecture: The Effects of Data Leakage, Multi-Image Lesion
Diagnosis and Cross-Dataset Training on Skin Lesion Classification"
(Muazzam & Ali).

Usage
-----
    python make_figures.py                       # writes figures/ next to this script
    python make_figures.py --out my_figures      # choose the output folder
    python make_figures.py --format svg          # svg or pdf instead of png
    python make_figures.py --seeds seeds.csv     # Figure 5 with one dot per seed
    python make_figures.py --predictions preds.csv   # Figure 8 from your predictions

Requirements: Python 3.8+, numpy, matplotlib  (pip install numpy matplotlib)

Where the numbers come from
---------------------------
Every number below is copied from the manuscript's tables, so the figures and
tables cannot disagree. If you change a table, change it here too.
  Figure 3  <- Table 8          Figure 6  <- Tables 13, 15 and 17
  Figure 4  <- Table 10         Figure 7  <- Table 16
  Figure 5  <- Supplementary Table S1 (mean +/- seed SD), or --seeds
  Figure 8  <- values read from the published Figure 8 (rounded %), checked
               against Table 19 recall, or computed exactly from --predictions

Optional input files
--------------------
--seeds CSV columns:  test,arm,seed,accuracy
    test in {HAM10000, BCN20000, ISIC 2018}
    arm  in {single_one, single_avg, multi_avg, multi_attn}
    accuracy in % (lesion level), one row per seed.
--predictions CSV columns:  test,seed,true,pred
    one row per test lesion and seed of the final model (multi-photo, simple
    average); true/pred are class codes akiec,bcc,bkl,df,mel,nv,vasc.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------
# Style: full page width 7.2 in; type sizes 9 / 8 / 7 pt (titles / labels /
# ticks); 400 dpi; open frame.
# --------------------------------------------------------------------------
PAGE_W = 7.2
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "normal",
    "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

BLUE = "#2B6CC4"        # random split / focal
GREY = "#A9A59C"        # lesion split
DARK = "#5E5B55"
INK = "#222222"
TEST_COL = {"HAM10000": "#7FA6D9", "BCN20000": "#C2501F", "ISIC 2018": "#1F5FB3"}
TESTS = ["HAM10000", "BCN20000", "ISIC 2018"]
N_LES = {"HAM10000": 1067, "BCN20000": 679, "ISIC 2018": 1222}
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# ==========================================================================
# DATA (from the manuscript)
# ==========================================================================
# Table 8: photo-level accuracy (%), mean of 3 seeds
TABLE8 = {  # model: (random own test, random ISIC, lesion own test, lesion ISIC)
    "ResNet-50":          (88.40, 83.12, 85.01, 82.97),
    "DenseNet-121":       (91.44, 84.89, 86.32, 85.64),
    "EfficientNet-B3":    (91.62, 86.10, 85.66, 86.06),
    "EfficientNetV2-S":   (92.64, 84.91, 86.49, 86.39),
    "ConvNeXt-S":         (91.95, 85.93, 85.35, 86.34),
    "Swin-S":             (91.70, 86.59, 86.74, 86.63),
    "FM6":                (91.33, 83.48, 84.71, 84.42),
    "GCAF-DermNet":       (91.17, 85.55, 86.19, 85.77),
    "PanDerm-B (224 px)": (90.37, 85.00, 85.22, 84.96),
}

# Table 10: photo-level accuracy (%) by stratum, six models
TABLE10 = {  # model: (A2 single, B single, A2 multi not leaked, B multi, A2 multi leaked)
    "ResNet-50":          (92.8, 91.8, 72.0, 77.2, 86.1),
    "EfficientNet-B3":    (94.2, 93.2, 78.8, 77.0, 91.2),
    "EfficientNetV2-S":   (94.6, 94.2, 84.2, 77.6, 91.9),
    "Swin-S":             (94.2, 93.2, 81.6, 79.3, 90.5),
    "GCAF-DermNet":       (93.4, 93.1, 80.7, 78.3, 90.5),
    "PanDerm-B (224 px)": (93.4, 92.1, 79.7, 77.3, 88.6),
}
STRATUM_N = {"A2": (817, 143, 543), "B": (773, 670)}

# Supplementary Table S1: lesion-level accuracy (%) mean, seed SD; 5 seeds
S1 = {  # (test, arm): (mean, sd)
    ("HAM10000", "single_one"): (89.13, 0.32), ("BCN20000", "single_one"): (73.11, 0.68), ("ISIC 2018", "single_one"): (90.08, 0.30),
    ("HAM10000", "single_avg"): (89.82, 0.44), ("BCN20000", "single_avg"): (74.52, 0.43), ("ISIC 2018", "single_avg"): (90.18, 0.25),
    ("HAM10000", "multi_avg"):  (89.71, 0.28), ("BCN20000", "multi_avg"):  (75.32, 0.54), ("ISIC 2018", "multi_avg"):  (90.75, 0.46),
    ("HAM10000", "multi_attn"): (89.65, 0.44), ("BCN20000", "multi_attn"): (74.85, 0.55), ("ISIC 2018", "multi_attn"): (90.88, 0.64),
}
ARMS = ["single_one", "single_avg", "multi_avg", "multi_attn"]
ARM_LABEL = {"single_one": "1 photo", "single_avg": "Avg", "multi_avg": "Avg", "multi_attn": "Attn"}
ARM_COL = {"single_one": "#CFCBC2", "single_avg": DARK, "multi_avg": "#8FB3E3", "multi_attn": BLUE}

# Figure 6: paired differences (points) [95% CI] - Tables 13, 15, 17
FIG6_ROWS = [  # label, {test: (diff, lo, hi)}
    ("All photos vs one photo\n(single-photo model)",
     {"HAM10000": (0.69, 0.11, 1.29), "BCN20000": (1.41, -0.03, 2.98), "ISIC 2018": (0.10, -0.33, 0.54)}),
    ("Multi-photo vs single-photo\ntraining (average)",
     {"HAM10000": (-0.11, -0.62, 0.43), "BCN20000": (0.80, -0.12, 1.77), "ISIC 2018": (0.57, 0.07, 1.08)}),
    ("Attention vs average\n(multi-photo model)",
     {"HAM10000": (-0.06, -0.26, 0.15), "BCN20000": (-0.47, -1.06, 0.09), "ISIC 2018": (0.13, -0.10, 0.38)}),
    ("With vs without\nconsistency loss",
     {"HAM10000": (-0.23, -0.94, 0.47), "BCN20000": (-0.74, -1.99, 0.52), "ISIC 2018": (0.37, -0.33, 1.06)}),
    ("With vs without\nphoto dropout",
     {"HAM10000": (-0.09, -0.98, 0.75), "BCN20000": (-0.88, -2.43, 0.66), "ISIC 2018": (-0.08, -0.94, 0.78)}),
]
FIG6_TRAIN = ("HAM+BCN vs HAM-only\ntraining",
              {"HAM10000": (0.62, -0.40, 1.62), "BCN20000": (15.54, 12.28, 18.88), "ISIC 2018": (2.56, 1.52, 3.60)})

# Table 16: lesion-level accuracy (%) / macro F1, attention read-out
TABLE16 = {  # train: [(acc, f1) for HAM, BCN, ISIC]
    "HAM10000 only\n(3 seeds)":       [(89.03, 0.816), (59.30, 0.444), (88.33, 0.808)],
    "BCN20000 only\n(3 seeds)":       [(82.97, 0.624), (73.64, 0.614), (82.92, 0.675)],
    "HAM10000 + BCN20000\n(5 seeds)": [(89.65, 0.821), (74.85, 0.666), (90.88, 0.853)],
}
UNSEEN = [(0, 1), (1, 0)]  # (row, col) cells tested on the dataset not used in training

# Figure 8: row-normalised confusion matrices (% of true-class lesions), final
# model, mean over 5 seeds. Read from the published Figure 8 (whole %; blank
# cells = 0); diagonals equal Table 19 recall. Use --predictions for exact values.
CM_PUBLISHED = {
    "HAM10000": [[66, 6, 26, 0, 2, 0, 0], [3, 87, 6, 0, 3, 0, 0], [6, 0, 81, 0, 6, 6, 0],
                 [0, 0, 0, 89, 0, 11, 0], [0, 0, 9, 0, 68, 20, 1], [0, 0, 1, 0, 3, 95, 0],
                 [0, 0, 0, 0, 0, 7, 93]],
    "BCN20000": [[60, 28, 6, 0, 5, 0, 0], [3, 91, 1, 0, 2, 3, 0], [19, 10, 47, 0, 15, 9, 0],
                 [17, 17, 0, 67, 0, 0, 0], [3, 3, 2, 0, 66, 24, 0], [1, 4, 3, 0, 10, 81, 0],
                 [4, 24, 7, 9, 11, 0, 44]],
    "ISIC 2018": [[74, 4, 10, 0, 11, 0, 0], [4, 85, 4, 1, 5, 0, 0], [2, 0, 83, 0, 7, 7, 0],
                  [1, 0, 5, 78, 0, 16, 0], [0, 0, 5, 0, 80, 12, 0], [0, 0, 0, 0, 3, 96, 0],
                  [0, 1, 0, 0, 0, 3, 95]],
}
CLASS_N = {"HAM10000": [32, 40, 103, 11, 107, 759, 15],   # Table 4 / Table 19
           "BCN20000": [75, 177, 63, 6, 88, 261, 9],
           "ISIC 2018": [31, 73, 169, 40, 109, 770, 30]}


# ==========================================================================
# helpers
# ==========================================================================
def box(ax, x, y, w, h, title, body="", fc="#E8F0FA", ec=BLUE, tsize=8, bsize=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fc, ec=ec, lw=1.2, transform=ax.transAxes, zorder=2))
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=tsize,
                weight="bold", color=INK, transform=ax.transAxes, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=bsize,
                color="#444", transform=ax.transAxes, zorder=3, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize,
                weight="bold", color=INK, transform=ax.transAxes, zorder=3)


def arrow(ax, x0, y0, x1, y1, color="#555", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=9))


def save(fig, out, name, fmt):
    path = out / f"{name}.{fmt}"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


# ==========================================================================
# Figure 1 - study design
# ==========================================================================
def figure1(out, fmt):
    fig = plt.figure(figsize=(PAGE_W, 4.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    W, H, G = 0.30, 0.135, 0.035
    xs = [0.02, 0.35, 0.68]
    blue = dict(fc="#E8F0FA", ec=BLUE)
    org = dict(fc="#FBE7DE", ec="#D9622B")
    grn = dict(fc="#E5F5EE", ec="#2E9E6E")
    neu = dict(fc="#F1EFEA", ec="#B9B4AA")
    y0 = 0.82
    box(ax, xs[0], y0, W, H, "HAM10000", "10,015 photos, 7,470 lesions\nVienna + Queensland", **blue)
    box(ax, xs[1], y0, W, H, "BCN20000 (subset used)", "16,843 photos, 4,752 lesions\nHospital Clínic Barcelona", **org)
    box(ax, xs[2], y0, W, H, "ISIC 2018 Task 3 test", "1,511 photos, 1,222 lesions\nheld-out; 79% HAM sources", **grn)
    for x, t in zip(xs, ["A. Leakage benchmark", "B. Lesion-level diagnosis", "C. Cross-dataset"]):
        ax.text(x + 0.02, 0.765, t, fontsize=8, weight="bold", va="center", color=INK,
                bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    rows = [0.57, 0.38, 0.19]
    colA = [("Two splits of HAM10000", "A2: random by photo\nB: by lesion"),
            ("9 models", "shared recipe for 6; own settings\nfor FM6, GCAF, PanDerm"),
            ("Result", "random − lesion test accuracy;\nstratified by leaked photos")]
    colB = [("Swin-S 384, HAM + BCN", "single- vs multi-photo model;\nimage only"),
            ("Read-outs per lesion", "1 photo | average | attention"),
            ("Ablations", "no consistency loss\nno photo dropout")]
    colC = [("Training source", "HAM | BCN | both"),
            ("Test on all three sets", "HAM, BCN, ISIC 2018 by source"),
            ("Result", "3 × 3 train/test matrix")]
    for col, x, sty in [(colA, xs[0], blue), (colB, xs[1], neu), (colC, xs[2], org)]:
        for (t, b), y in zip(col, rows):
            box(ax, x, y, W, H, t, b, **sty)
        for ya, yb in zip(rows[:-1], rows[1:]):
            arrow(ax, x + W / 2, ya, x + W / 2, yb + H)
    # data flow from sources
    arrow(ax, xs[0] + 0.08, y0, xs[0] + 0.08, rows[0] + H)
    arrow(ax, xs[0] + W * 0.85, y0, xs[1] + 0.05, rows[0] + H)
    arrow(ax, xs[1] + W / 2, y0, xs[1] + W / 2, rows[0] + H)
    arrow(ax, xs[1] + W * 0.85, y0, xs[2] + 0.05, rows[0] + H)
    arrow(ax, xs[2] + W * 0.83, y0, xs[2] + W * 0.83, rows[0] + H, color="#2E9E6E", ls="--")
    ax.text(0.5, 0.10, "Same rules throughout: model choice and early stopping on validation data only;\n"
            "test labels never used for tuning; every run reported.",
            ha="center", va="center", fontsize=7, color="#555")
    save(fig, out, "figure1_study_design", fmt)


# ==========================================================================
# Figure 2 - multi-photo lesion model
# ==========================================================================
def figure2(out, fmt):
    fig = plt.figure(figsize=(PAGE_W, 3.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    blue = dict(fc="#E8F0FA", ec=BLUE)
    neu = dict(fc="#F1EFEA", ec="#B9B4AA")
    for y, t in [(0.66, "Photo 1"), (0.47, "Photo 2"), (0.19, "Photo n")]:
        box(ax, 0.05, y, 0.13, 0.12, t, **blue)
        arrow(ax, 0.18, y + 0.06, 0.255, y + 0.06)
    ax.text(0.115, 0.37, "⋮", ha="center", va="center", fontsize=12)
    box(ax, 0.255, 0.16, 0.17, 0.66, "", **neu)
    ax.text(0.34, 0.66, "Swin-S encoder", ha="center", fontsize=8, weight="bold")
    ax.text(0.34, 0.47, "shared weights\n384 × 384 px\nImageNet-22k\npre-trained",
            ha="center", va="center", fontsize=7, color="#444", linespacing=1.4)
    ax.text(0.465, 0.49, "feature\n$f_i$", ha="center", va="center", fontsize=7, color="#444")
    box(ax, 0.52, 0.64, 0.17, 0.17, "Photo head", "$p_1 \\ldots p_n$", **neu)
    box(ax, 0.52, 0.18, 0.17, 0.20, "Gated attention", "weights $a_1 \\ldots a_n$\n$z = \\sum a_i f_i$", **neu)
    box(ax, 0.75, 0.64, 0.20, 0.17, "Mean of photos", "$\\bar{p}$ = average of $p_i$", **neu)
    box(ax, 0.75, 0.18, 0.20, 0.20, "Lesion head", "lesion prediction\n(7 classes)", **blue)
    arrow(ax, 0.425, 0.62, 0.52, 0.72); arrow(ax, 0.425, 0.36, 0.52, 0.28)
    arrow(ax, 0.69, 0.725, 0.75, 0.725); arrow(ax, 0.69, 0.28, 0.75, 0.28)
    ax.text(0.02, 0.92, "Training: 1–min(n, 4) random photos\nTest: all n photos", fontsize=7,
            color="#444", va="center")
    ax.text(0.97, 0.92, "Loss = CE(lesion) + 0.5 CE(photo) + 0.5 KL($p_i$ ‖ $\\bar{p}$)", fontsize=7,
            color="#C2501F", ha="right", va="center")
    ax.text(0.5, 0.05, "Read-outs at test time: one random photo (fixed seed)  |  simple average $\\bar{p}$  |  "
            "attention head", ha="center", fontsize=7, color="#555")
    save(fig, out, "figure2_multiphoto_model", fmt)


# ==========================================================================
# Figure 3 - random vs lesion split, nine models
# ==========================================================================
def figure3(out, fmt):
    order = sorted(TABLE8, key=lambda m: TABLE8[m][0] - TABLE8[m][2])
    fig, ax = plt.subplots(figsize=(PAGE_W, 3.4))
    for i, m in enumerate(order):
        r, ri, l, li = TABLE8[m]
        ax.plot([l, r], [i, i], color=GREY, lw=2.2, zorder=1, solid_capstyle="round")
        ax.scatter(r, i, s=34, color=BLUE, zorder=3)
        ax.scatter(l, i, s=34, color=GREY, zorder=3)
        ax.scatter(li, i, s=34, facecolor="white", edgecolor=DARK, lw=1.1, zorder=4)
        ax.text(1.005, i, f"+{r - l:.1f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.text(1.005, len(order) - 0.35, "Gap", transform=ax.get_yaxis_transform(), fontsize=7, color="#555")
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    ax.set_xlabel("Photo-level accuracy (%)")
    ax.set_xlim(82, 94); ax.margins(y=0.04)
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=DARK, label="Lesion split, ISIC 2018 (held-out)"),
               Line2D([], [], marker="o", ls="", color=GREY, label="Lesion split, own test"),
               Line2D([], [], marker="o", ls="", color=BLUE, label="Random split, own test (36% leaked)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3)
    save(fig, out, "figure3_random_vs_lesion_split", fmt)


# ==========================================================================
# Figure 4 - accuracy by stratum, six models
# ==========================================================================
def figure4(out, fmt):
    fig, ax = plt.subplots(figsize=(PAGE_W, 3.2))
    rng = np.random.default_rng(1)
    groups = [  # (x, column index in TABLE10, colour)
        (0.0, 0, BLUE), (0.42, 1, DARK),
        (1.0, 2, BLUE), (1.42, 3, DARK),
        (2.2, 4, BLUE)]
    for x, col, c in groups:
        vals = np.array([v[col] for v in TABLE10.values()])
        ax.scatter(x + rng.uniform(-0.09, 0.09, len(vals)), vals, s=16, color=c, zorder=3)
        m = vals.mean()
        ax.plot([x - 0.15, x + 0.15], [m, m], color=INK, lw=1.8, zorder=4)
        ax.text(x + 0.18, m, f"{m:.1f}", va="center", fontsize=7)
    ax.set_xticks([0.21, 1.21, 2.2])
    ax.set_xticklabels(["Photos of single-photo\nlesions\nA2: 817 | B: 773",
                        "Multi-photo lesions,\nno photo of the lesion in training\nA2: 143 | B: 670",
                        "Multi-photo lesions,\nanother photo in training (A2 only)\nA2: 543"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Photo-level test accuracy (%)")
    ax.set_xlim(-0.35, 2.65); ax.margins(y=0.06)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="Random photo split (A2)"),
                       Line2D([], [], marker="o", ls="", color=DARK, label="Lesion split (B)")],
              loc="lower right")
    save(fig, out, "figure4_accuracy_by_stratum", fmt)


# ==========================================================================
# Figure 5 - four read-outs on three test sets
# ==========================================================================
def load_seeds(path):
    d = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[(row["test"].strip(), row["arm"].strip())].append(float(row["accuracy"]))
    return d


def figure5(out, fmt, seeds_csv=None):
    seeds = load_seeds(seeds_csv) if seeds_csv else None
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.6))
    rng = np.random.default_rng(2)
    for k, (ax, t) in enumerate(zip(axes, TESTS)):
        for i, arm in enumerate(ARMS):
            if seeds:
                v = np.array(seeds[(t, arm)])
                ax.scatter(i + rng.uniform(-0.1, 0.1, len(v)), v, s=14, color=ARM_COL[arm], zorder=3)
                m = v.mean()
            else:
                m, sd = S1[(t, arm)]
                ax.errorbar(i, m, yerr=sd, fmt="none", ecolor=ARM_COL[arm], elinewidth=1.4, capsize=2.5, zorder=2)
            ax.plot([i - 0.2, i + 0.2], [m, m], color=INK, lw=1.8, zorder=4)
        ax.axvline(1.5, color="#DDDDDD", lw=0.8, zorder=0)
        ax.set_xticks(range(4)); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS])
        ax.set_xlim(-0.5, 3.5); ax.margins(y=0.1)
        ax.set_title(f"{t} test ({N_LES[t]:,} lesions)" if t != "ISIC 2018" else f"ISIC 2018 ({N_LES[t]:,} lesions)",
                     fontsize=8)
        ax.text(0.5, -0.17, "single-photo", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color="#777")
        ax.text(2.5, -0.17, "multi-photo", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color="#777")
        ax.text(-0.2, 1.08, "abc"[k], transform=ax.transAxes, fontsize=10, weight="bold")
    axes[0].set_ylabel("Lesion-level accuracy (%)")
    if not seeds:
        fig.text(0.5, -0.06, "Black tick: mean of 5 seeds; bar: ± seed SD (Supplementary Table S1). "
                 "Use --seeds to plot individual seeds.", ha="center", fontsize=7, color="#777")
    fig.subplots_adjust(wspace=0.42, bottom=0.2)
    save(fig, out, "figure5_readouts", fmt)


# ==========================================================================
# Figure 6 - paired differences with 95% CIs
# ==========================================================================
def figure6(out, fmt):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(PAGE_W, 3.6), sharey=True,
                                  gridspec_kw={"width_ratios": [3.2, 1], "wspace": 0.06})
    rows = FIG6_ROWS + [FIG6_TRAIN]
    off = {"HAM10000": 0.22, "BCN20000": 0.0, "ISIC 2018": -0.22}  # HAM on top, as in the legend
    for i, (lab, d) in enumerate(rows):
        y = len(rows) - 1 - i
        target = ax2 if (lab, d) == FIG6_TRAIN else ax
        for t in TESTS:
            m, lo, hi = d[t]
            target.plot([lo, hi], [y + off[t]] * 2, color=TEST_COL[t], lw=1.4)
            target.scatter(m, y + off[t], s=16, color=TEST_COL[t], zorder=3)
    for a in (ax, ax2):
        a.axvline(0, color="#777", lw=0.8, zorder=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(-3, 4); ax2.set_xlim(-2, 20)
    ax.set_xlabel("Difference in lesion accuracy (points)"); ax2.set_xlabel("Difference (points)")
    ax2.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], color=TEST_COL[t], marker="o", label=t if t == "ISIC 2018" else f"{t} test")
                       for t in TESTS], loc="lower right")
    ax.margins(y=0.04)
    save(fig, out, "figure6_paired_differences", fmt)


# ==========================================================================
# Figure 7 - cross-dataset train/test matrix
# ==========================================================================
def figure7(out, fmt):
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    rows = list(TABLE16)
    acc = np.array([[c[0] for c in TABLE16[r]] for r in rows])
    im = ax.imshow(acc, cmap="Blues", vmin=55, vmax=95, aspect="auto")
    for i in range(3):
        for j in range(3):
            a, f1 = TABLE16[rows[i]][j]
            col = "white" if a > 80 else INK
            ax.text(j, i - 0.12, f"{a:.2f}", ha="center", va="center", fontsize=9, color=col)
            ax.text(j, i + 0.22, f"F1 {f1:.3f}", ha="center", va="center", fontsize=7, color=col)
    for (i, j) in UNSEEN:
        ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec="#C2501F", lw=2.2))
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}\n({N_LES[t]:,} lesions)" for t in TESTS])
    ax.xaxis.set_ticks_position("top"); ax.xaxis.set_label_position("top")
    ax.set_yticks(range(3)); ax.set_yticklabels(rows)
    ax.set_xlabel("Tested on"); ax.set_ylabel("Trained on")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Lesion-level accuracy (%)")
    fig.text(0.02, 0.05, "Orange outline: test on the dataset not used in training", fontsize=7, color="#777")
    save(fig, out, "figure7_train_test_matrix", fmt)


# ==========================================================================
# Figure 8 - confusion matrices of the final model
# ==========================================================================
def confusion_from_predictions(path):
    """Row-normalised % confusion per test set, averaged over seeds."""
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros((7, 7))))
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t, s = row["test"].strip(), row["seed"].strip()
            counts[t][s][CLASSES.index(row["true"].strip()), CLASSES.index(row["pred"].strip())] += 1
    cms = {}
    for t in TESTS:
        per_seed = [c / np.maximum(c.sum(1, keepdims=True), 1) * 100 for c in counts[t].values()]
        cms[t] = np.mean(per_seed, axis=0)
    return cms


def figure8(out, fmt, predictions=None):
    cms = confusion_from_predictions(predictions) if predictions else \
        {t: np.array(v, float) for t, v in CM_PUBLISHED.items()}
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.8), gridspec_kw={"wspace": 0.55})
    for ax, t in zip(axes, TESTS):
        cm = cms[t]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(7):
            for j in range(7):
                v = cm[i, j]
                if round(v) >= 1:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if v > 55 else INK)
        ax.set_xticks(range(7)); ax.set_xticklabels(CLASSES, rotation=90)
        ax.set_yticks(range(7)); ax.set_yticklabels([f"{c} ({n})" for c, n in zip(CLASSES, CLASS_N[t])])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{t} test" if t != "ISIC 2018" else t, fontsize=8)
    axes[0].set_ylabel("True class (lesions)")
    axes[1].set_xlabel("Predicted class")
    save(fig, out, "figure8_confusion_matrices", fmt)


# ==========================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None, help="output folder (default: figures/ next to this script)")
    p.add_argument("--format", default="png", choices=["png", "svg", "pdf"])
    p.add_argument("--seeds", default=None, help="CSV of per-seed accuracies for Figure 5")
    p.add_argument("--predictions", default=None, help="CSV of per-lesion predictions for Figure 8")
    a = p.parse_args()
    out = Path(a.out) if a.out else Path(__file__).resolve().parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figure1(out, a.format); figure2(out, a.format); figure3(out, a.format); figure4(out, a.format)
    figure5(out, a.format, a.seeds); figure6(out, a.format); figure7(out, a.format)
    figure8(out, a.format, a.predictions)


if __name__ == "__main__":
    main()

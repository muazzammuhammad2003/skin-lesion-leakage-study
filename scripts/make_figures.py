#!/usr/bin/env python3
"""
Draw Figures 1-8 of the paper from the saved predictions and result files.

    python scripts/make_figures.py [--root .] [--out figures] [--format png|svg|pdf] [--only 4 6]

Figures 1 and 2 are schematics. The data come from:
  Figure 3   paper_results/stats/partA_metrics_per_model.csv
  Figure 4   paper_results/stats/partA_gap_decomposition.csv
  Figure 5   paper_results/stats/partB_seed_sd.csv
  Figure 6   paper_results/stats/partB_paired_comparisons.csv
  Figure 7   paper_results/stats/partB_bootstrap_CI_per_arm.csv
  Figure 8   paper_results/predictions/main_s*_*.npz
Run partA_lesion_bootstrap.py and partB_bootstrap_stats.py first if the files in paper_results/stats/ are missing.
Requirements: numpy, pandas, matplotlib. Widths are 6.5 in (the text width of the manuscript), text is at least 7 pt.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

W = 6.5
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False,
                     'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
BLUE, GREY, DARK, INK, ORANGE, GREEN = '#2B6CC4', '#A9A59C', '#5E5B55', '#222222', '#C2501F', '#2E8B63'
SETS = [('ham_test', 'HAM10000 test', 1067), ('bcn_test', 'BCN20000 test', 679), ('isic2018', 'ISIC 2018', 1222)]
TEST_COL = {'ham_test': '#7FA6D9', 'bcn_test': ORANGE, 'isic2018': '#1F4E9C'}
TEST_MARK = {'ham_test': 's', 'bcn_test': '^', 'isic2018': 'o'}
CL = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
ST = 'paper_results/stats/'


def box(ax, x, y, w, h, title, body='', fc='#E8F0FA', ec=BLUE, ts=8, bs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.05', fc=fc, ec=ec, lw=1.1, zorder=2))
    if body:
        n = body.count('\n') + 1
        ax.text(x + w / 2, y + h / 2 + 0.065 * n + 0.01, title, ha='center', va='center', fontsize=ts, weight='bold', color=INK, zorder=3)
        ax.text(x + w / 2, y + h / 2 - 0.085, body, ha='center', va='center', fontsize=bs, color='#444444', zorder=3, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=ts, weight='bold', color=INK, zorder=3)


def arrow(ax, x0, y0, x1, y1, color='#555555', ls='-'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=color, lw=1.1, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=9))


def canvas(h):
    fig = plt.figure(figsize=(W, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, h); ax.axis('off'); return fig, ax


def figure1():
    """study design: which data train and test each part"""
    fig, ax = canvas(4.55)
    blue, org, grn, neu = dict(fc='#E8F0FA', ec=BLUE), dict(fc='#FBE7DE', ec='#D9622B'), dict(fc='#E5F5EE', ec=GREEN), dict(fc='#F5F3EF', ec='#B9B4AA')
    X, w = [0.08, 2.24, 4.40], 2.02
    box(ax, 0.08, 4.02, 6.34, 0.45, 'HAM10000', '10,015 photos, 7,470 lesions; Vienna and Queensland', **blue)
    box(ax, 2.62, 3.42, 3.42, 0.45, 'BCN20000 (subset used)', '16,843 photos, 4,752 lesions; Barcelona', **org)
    rows = [(2.20, 0.56), (1.48, 0.56), (0.84, 0.48)]; top = 3.10
    text = [[('Training', 'HAM10000, split by photo\nor split by lesion'), ('Models', 'nine models,\nphoto and metadata'), ('Test', 'HAM10000 test set\nof the same split')],
            [('Training', 'both datasets; one photo or\nseveral photos per lesion'), ('Model', 'Swin-S, photos only; read by one\nphoto, average or attention'), ('Test', 'HAM10000 and BCN20000\ntest sets')],
            [('Training', 'HAM10000, BCN20000\nor both'), ('Model', 'Swin-S, photos only;\nseveral photos per lesion'), ('Test', 'HAM10000 and BCN20000\ntest sets')]]
    for x, head, col in zip(X, ['A. Split by photo or by lesion', 'B. One photo or all photos', 'C. One dataset or both'], text):
        box(ax, x, top - 0.28, w, 0.28, head, fc='#E3DFD6', ec='#B9B4AA')
        for (t, b), (y, h) in zip(col, rows): box(ax, x, y, w, h, t, b, **neu)
        arrow(ax, x + w / 2, rows[0][0], x + w / 2, rows[1][0] + rows[1][1]); arrow(ax, x + w / 2, rows[1][0], x + w / 2, rows[2][0] + rows[2][1])
        arrow(ax, x + w / 2, 0.55, x + w / 2, rows[2][0], color=GREEN, ls='--')
    for x in (1.09, 2.43, 6.23): arrow(ax, x, 4.02, x, top, color=BLUE)
    for x in (3.45, 5.20): arrow(ax, x, 3.42, x, top, color='#D9622B')
    box(ax, 0.08, 0.05, 6.34, 0.50, 'ISIC 2018 Task 3 test set (testing only)', '1,222 lesions: 906 from the HAM10000 sources, 316 from centres in Turkey, New Zealand, Sweden and Argentina', **grn)
    return fig


def figure2():
    """multi-photo lesion model"""
    fig, ax = canvas(2.75)
    blue, neu = dict(fc='#E8F0FA', ec=BLUE), dict(fc='#F5F3EF', ec='#B9B4AA')
    for y, t in ((1.78, 'Photo 1'), (1.30, 'Photo 2'), (0.55, 'Photo n')):
        box(ax, 0.15, y, 0.85, 0.32, t, **blue); arrow(ax, 1.00, y + 0.16, 1.45, y + 0.16)
    ax.text(0.575, 1.08, '⋮', ha='center', va='center', fontsize=12)
    box(ax, 1.45, 0.45, 1.20, 1.75, '', **neu)
    ax.text(2.05, 1.72, 'Swin-S encoder', ha='center', va='center', fontsize=8, weight='bold', zorder=3)
    ax.text(2.05, 1.24, 'shared weights\n384 × 384 px\nImageNet-22k\npre-trained', ha='center', va='center', fontsize=7, color='#444444', linespacing=1.4, zorder=3)
    ax.text(3.00, 1.33, 'features\n$f_1 \\ldots f_n$', ha='center', va='center', fontsize=7, color='#444444')
    box(ax, 3.35, 1.68, 1.25, 0.50, 'Photo head', '$p_1 \\ldots p_n$', **neu); box(ax, 3.35, 0.42, 1.25, 0.62, 'Gated attention', 'weights $a_1 \\ldots a_n$\n$z = \\sum a_i f_i$', **neu)
    box(ax, 5.05, 1.68, 1.32, 0.50, 'Mean of photos', '$\\bar{p}$ = average of $p_i$', **neu); box(ax, 5.05, 0.42, 1.32, 0.62, 'Lesion head', 'lesion prediction\n(7 classes)', **blue)
    arrow(ax, 2.65, 1.62, 3.35, 1.93); arrow(ax, 2.65, 1.02, 3.35, 0.73); arrow(ax, 4.60, 1.93, 5.05, 1.93); arrow(ax, 4.60, 0.73, 5.05, 0.73)
    ax.text(0.15, 2.52, 'Training: 1 to min(n, 4) random photos per lesion. Test: all n photos.', fontsize=7, color='#444444', va='center')
    ax.text(6.37, 2.52, 'Loss = CE(lesion) + 0.5 CE(photo) + 0.5 KL($p_i$ ‖ $\\bar{p}$)', fontsize=7, color=ORANGE, ha='right', va='center')
    ax.text(W / 2, 0.14, 'Read-outs at test time: one photo (expected over all photos of the lesion)  |  simple average $\\bar{p}$  |  attention', ha='center', va='center', fontsize=7, color='#444444')
    return fig


def figure3():
    """random photo split against lesion split, nine models"""
    M = pd.read_csv(ST + 'partA_metrics_per_model.csv'); M = M[M.model != 'PanDerm-B (384 px)']
    v = lambda m, s, t: M[(M.model == m) & (M.split == s) & (M.test == t)].acc.iloc[0]
    ms = sorted(M.model.unique(), key=lambda m: v(m, 'A2', 'own test') - v(m, 'B', 'own test')); fig, ax = plt.subplots(figsize=(W, 3.1))
    for i, m in enumerate(ms):
        r, l, li = v(m, 'A2', 'own test'), v(m, 'B', 'own test'), v(m, 'B', 'ISIC 2018')
        ax.plot([l, r], [i, i], color='#D5D2CB', lw=2.2, zorder=1, solid_capstyle='round')
        ax.scatter(r, i, s=32, color=BLUE, zorder=3); ax.scatter(l, i, s=30, color=DARK, marker='s', zorder=3); ax.scatter(li, i, s=34, facecolor='white', edgecolor=INK, lw=1.1, marker='D', zorder=4)
        ax.text(1.01, i, f'+{r - l:.1f}', transform=ax.get_yaxis_transform(), va='center', fontsize=7)
    ax.text(1.01, len(ms) - 0.3, 'Gap', transform=ax.get_yaxis_transform(), fontsize=7, color='#555555')
    ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms); ax.set_xlabel('Photo-level accuracy (%)'); ax.set_xlim(82, 94); ax.margins(y=0.06); ax.grid(axis='x', color='#ECEAE5', lw=0.6, zorder=0); ax.set_axisbelow(True)
    h = [Line2D([], [], marker='D', ls='', mfc='white', mec=INK, label='Lesion split, ISIC 2018'), Line2D([], [], marker='s', ls='', color=DARK, label='Lesion split, own test'), Line2D([], [], marker='o', ls='', color=BLUE, label='Random photo split, own test')]
    ax.legend(handles=h, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=3, handletextpad=0.3)
    return fig


def figure4():
    """accuracy by leakage stratum: six models and their mean with a lesion-level 95% CI"""
    D = pd.read_csv(ST + 'partA_gap_decomposition.csv'); fig, ax = plt.subplots(figsize=(W, 2.9)); fig.subplots_adjust(left=0.085, right=0.995, top=0.9, bottom=0.19)
    six = ['ResNet-50', 'EfficientNet-B3', 'EfficientNetV2-S', 'Swin-S', 'GCAF-DermNet', 'PanDerm-B (224 px)']; Q = lambda m, q: D[(D.models == m) & (D.quantity == q)].iloc[0]
    for x, q, c, mk in ((0.0, 'random split: single-photo lesions', BLUE, 'o'), (0.6, 'lesion split: single-photo lesions', DARK, 's'), (1.45, 'random split: multi-photo, not leaked', BLUE, 'o'),
                        (2.05, 'lesion split: multi-photo', DARK, 's'), (2.95, 'random split: multi-photo, leaked', BLUE, 'o')):
        v = np.sort([Q(m, q).estimate for m in six]); ax.scatter(x + np.linspace(-0.24, -0.04, 6), v, s=13, color=c, marker=mk, alpha=0.45, lw=0, zorder=3)
        r = Q('mean of six models', q); ax.errorbar(x + 0.07, r.estimate, yerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt=mk, ms=5.5, color=c, elinewidth=1.4, capsize=3, zorder=4)
        ax.text(x + 0.135, r.estimate, f'{r.estimate:.1f}', va='center', fontsize=7, color=INK, bbox=dict(fc='white', ec='none', pad=0.6), zorder=2)
    ax.set_xticks([0.3, 1.75, 2.95]); ax.set_xticklabels(['Single-photo lesions\n817 | 773 photos', 'Multi-photo lesions, no other photo in training\n143 | 670 photos', 'Multi-photo lesions, another\nphoto in training; 543 photos'])
    ax.tick_params(axis='x', length=0); ax.set_ylabel('Photo-level test accuracy (%)'); ax.set_xlim(-0.4, 3.35); ax.set_ylim(69, 98); ax.set_yticks(range(70, 100, 5)); ax.grid(axis='y', color='#ECEAE5', lw=0.6, zorder=0); ax.set_axisbelow(True)
    h = [Line2D([], [], marker='o', ls='-', color=BLUE, label='Random photo split'), Line2D([], [], marker='s', ls='-', color=DARK, label='Lesion split'), Line2D([], [], marker='o', ls='', color='#777777', alpha=0.5, ms=3.5, mew=0, label='single models')]
    ax.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.4)
    return fig


def figure5():
    """read-outs of the single-photo and the multi-photo model on three test sets"""
    S = pd.read_csv(ST + 'partB_seed_sd.csv'); fig, axes = plt.subplots(1, 3, figsize=(W, 2.55)); fig.subplots_adjust(wspace=0.36, bottom=0.27, top=0.9, left=0.08, right=0.995)
    arms = [('One photo (single-photo model)', '#9A958B', 'o'), ('Average (single-photo model)', DARK, 's'), ('One photo (multi-photo model)', '#8FB3E3', 'o'), ('Average (multi-photo model)', BLUE, 's'), ('Attention (multi-photo model)', '#123F7E', '^')]
    for k, (ax, (s, lab, n)) in enumerate(zip(axes, SETS)):
        for i, (a, c, mk) in enumerate(arms):
            x = i + (0.35 if i > 1 else 0); r = S[(S.arm == a) & (S.test_set == s)].iloc[0]; v = np.sort([float(t) for t in r.per_seed.split()])
            ax.scatter(x + np.linspace(-0.2, 0.2, len(v)), v, s=11, color=c, marker=mk, lw=0, zorder=3); ax.plot([x - 0.34, x + 0.34], [r.acc_mean] * 2, color=INK, lw=1.2, zorder=2)
        ax.set_xticks([0, 1, 2.35, 3.35, 4.35]); ax.set_xticklabels(['One', 'Avg.', 'One', 'Avg.', 'Att.']); ax.set_xlim(-0.55, 4.9); ax.margins(y=0.1); ax.tick_params(axis='x', length=0)
        ax.set_title(f'{lab} (n = {n:,})', fontsize=8); ax.axvline(1.675, color='#DDDDDD', lw=0.8, zorder=0); ax.set_yticks(((89, 89.5, 90, 90.5), (72, 73, 74, 75, 76), (89.5, 90, 90.5, 91, 91.5))[k])
        for x, t in ((0.5, 'single-photo\nmodel'), (3.35, 'multi-photo\nmodel')): ax.text(x, -0.15, t, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7, color='#444444')
        ax.text(-0.06, 1.045, 'abc'[k], transform=ax.transAxes, fontsize=9, weight='bold', ha='right')
    axes[0].set_ylabel('Lesion-level accuracy (%)')
    return fig


def figure6():
    """all 39 paired comparisons with lesion-level 95% CIs"""
    C = pd.read_csv(ST + 'partB_paired_comparisons.csv'); C = C[(C.lesions == 'all') & (C.metric == 'acc')]
    top = [('A. All vs one photo (single-photo model)', 'All photos vs one photo,\nsingle-photo model'), ('A. All vs one photo (multi-photo model)', 'All photos vs one photo,\nmulti-photo model'),
           ('B. Multi- vs single-photo training (average)', 'Multi- vs single-photo\ntraining, average'), ('B. Multi-photo attention vs single-photo average', 'Multi-photo attention vs\nsingle-photo average'), ('C. Attention vs average (same model)', 'Attention vs average,\nmulti-photo model')]
    mid = [('E. Consistency loss (attention)', 'Consistency loss, attention'), ('E. Consistency loss (average)', 'Consistency loss, average'), ('E. Photo dropout (attention)', 'Photo dropout, attention'), ('E. Photo dropout (average)', 'Photo dropout, average')]
    low = [('D. Both vs HAM-only (attention)', 'Both vs HAM10000 only,\nattention'), ('D. Both vs HAM-only (average)', 'Both vs HAM10000 only,\naverage'), ('D. Both vs BCN-only (attention)', 'Both vs BCN20000 only,\nattention'), ('D. Both vs BCN-only (average)', 'Both vs BCN20000 only,\naverage')]
    fig, axes = plt.subplots(3, 1, figsize=(W, 6.0), gridspec_kw=dict(height_ratios=[5, 4, 4], hspace=0.4)); fig.subplots_adjust(left=0.25, right=0.985, top=0.935, bottom=0.07)
    for k, (ax, rows, lim, t) in enumerate(zip(axes, (top, mid, low), ((-3, 4), (-3, 4), (-2, 20)), ('Read-outs and training mode (5 seeds per arm)', 'Ablations (2 seeds per arm)', 'Training data (5 seeds vs 3 seeds)'))):
        n = len(rows)
        for i, (key, _) in enumerate(rows):
            for j, (s, _, _) in enumerate(SETS):
                r = C[(C.comparison == key) & (C.test_set == s)].iloc[0]; y = n - 1 - i + (0.27, 0, -0.27)[j]; c = TEST_COL[s]
                ax.hlines(y, r.ci_lo, r.ci_hi, color=c, lw=1.4); ax.plot(r['diff'], y, TEST_MARK[s], ms=4.6, mfc=c if r.p_holm < 0.05 else 'white', mec=c, mew=1.2, zorder=3)
        ax.axvline(0, color='#6f6e69', lw=0.8, zorder=0); ax.set_yticks(range(n)); ax.set_yticklabels([l for _, l in rows][::-1]); ax.set_ylim(-0.55, n - 0.45); ax.set_xlim(*lim); ax.tick_params(axis='y', length=0); ax.set_title(t, fontsize=8)
        ax.grid(axis='x', color='#ECEAE5', lw=0.6); ax.set_axisbelow(True); ax.text(-0.31, 1.04, 'abc'[k], transform=ax.transAxes, fontsize=9, weight='bold')
    axes[2].set_xlabel('Difference in lesion-level accuracy, first arm minus second arm (points)')
    h = [Line2D([], [], color=TEST_COL[s], marker=TEST_MARK[s], lw=1.5, ms=5, label=l) for s, l, _ in SETS] + [Line2D([], [], color='#6f6e69', marker='o', lw=0, ms=5, label='significant after Holm'), Line2D([], [], color='#6f6e69', marker='o', mfc='white', lw=0, ms=5, label='not significant')]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 1.005), ncol=5, handletextpad=0.4, columnspacing=1.2)
    return fig


def figure7():
    """train/test matrix, simple average"""
    C = pd.read_csv(ST + 'partB_bootstrap_CI_per_arm.csv'); fig, ax = plt.subplots(figsize=(W, 2.75))
    rows = [('HAM-only, average', 'HAM10000 only\n(3 seeds)'), ('BCN-only, average', 'BCN20000 only\n(3 seeds)'), ('Average (multi-photo model)', 'HAM10000 and\nBCN20000 (5 seeds)')]
    cols = [('ham_test', 'all', 'HAM10000 test\n(1,067 lesions)'), ('bcn_test', 'all', 'BCN20000 test\n(679 lesions)'), ('isic2018', 'HAM10000 sources', 'ISIC 2018, HAM10000\nsources (906 lesions)'), ('isic2018', 'external', 'ISIC 2018, external\n(316 lesions)')]
    A = np.array([[C[(C.arm == a) & (C.test_set == t) & (C.lesions == l)][['acc', 'f1']].iloc[0].values for t, l, _ in cols] for a, _ in rows]); im = ax.imshow(A[:, :, 0], cmap='Blues', vmin=55, vmax=95, aspect='auto')
    for i in range(3):
        for j in range(4):
            c = 'white' if A[i, j, 0] > 80 else INK; ax.text(j, i - 0.12, f'{A[i, j, 0]:.1f}', ha='center', va='center', fontsize=9, color=c); ax.text(j, i + 0.22, f'F1 {A[i, j, 1]:.2f}', ha='center', va='center', fontsize=7, color=c)
    for i, j in ((0, 1), (0, 3), (1, 0), (1, 2), (1, 3), (2, 3)): ax.add_patch(Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, fill=False, ec=ORANGE, lw=2.0))
    ax.set_xticks(range(4)); ax.set_xticklabels([c for _, _, c in cols]); ax.xaxis.set_ticks_position('top'); ax.xaxis.set_label_position('top'); ax.set_yticks(range(3)); ax.set_yticklabels([r for _, r in rows]); ax.set_xlabel('Tested on'); ax.set_ylabel('Trained on'); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[60, 70, 80, 90]); cb.set_label('Lesion-level accuracy (%)'); cb.outline.set_visible(False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, ec=ORANGE, lw=2.0, label='test centre contributed no training data')], loc='upper center', bbox_to_anchor=(0.5, -0.02))
    return fig


def figure8():
    """row-normalised confusion matrices of the final model, mean over five seeds"""
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), gridspec_kw={'wspace': 0.62})
    for k, (ax, (s, lab, _)) in enumerate(zip(axes, SETS)):
        cms = []
        for sd in range(5):
            z = np.load(f'paper_results/predictions/main_s{sd}_{s}.npz', allow_pickle=True); y, p = z['y'], z['P_avg'].argmax(1); cm = np.zeros((7, 7)); np.add.at(cm, (y, p), 1); cms.append(cm / cm.sum(1, keepdims=True) * 100)
        cm = np.mean(cms, 0); n = np.bincount(y, minlength=7); ax.imshow(cm, cmap='Blues', vmin=0, vmax=100)
        for i in range(7):
            for j in range(7):
                if round(cm[i, j]) >= 1: ax.text(j, i, f'{cm[i, j]:.0f}', ha='center', va='center', fontsize=7, color='white' if cm[i, j] > 55 else INK)
        ax.set_xticks(range(7)); ax.set_xticklabels(CL, rotation=90); ax.set_yticks(range(7)); ax.set_yticklabels([f'{c} ({m})' for c, m in zip(CL, n)]); ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(lab, fontsize=8); ax.text(-0.52, 1.04, 'abc'[k], transform=ax.transAxes, fontsize=9, weight='bold')
    axes[0].set_ylabel('True class (lesions)'); axes[1].set_xlabel('Predicted class')
    return fig


FIGS = {1: (figure1, 'figure1_study_design'), 2: (figure2, 'figure2_multiphoto_model'), 3: (figure3, 'figure3_random_vs_lesion_split'), 4: (figure4, 'figure4_accuracy_by_stratum'),
        5: (figure5, 'figure5_readouts'), 6: (figure6, 'figure6_paired_comparisons'), 7: (figure7, 'figure7_train_test_matrix'), 8: (figure8, 'figure8_confusion_matrices')}

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default='.'); p.add_argument('--out', default='figures'); p.add_argument('--format', default='png', choices=['png', 'svg', 'pdf']); p.add_argument('--only', type=int, nargs='*')
    a = p.parse_args(); os.chdir(a.root); os.makedirs(a.out, exist_ok=True)
    for k in a.only or FIGS:
        f, name = FIGS[k]; fig = f(); path = os.path.join(a.out, f'{name}.{a.format}'); fig.savefig(path); plt.close(fig); print('wrote', path)

"""
Figure 6: all 36 paired comparisons of Tables 13, 15 and 17 (lesion-level accuracy differences, 95% CI from
10,000 lesion resamples; filled points = significant after Holm correction).
Input : ROOT/paper_results/stats/partB_paired_comparisons.csv (from partB_bootstrap_stats.py)
Output: ROOT/docs/fig6_paired_comparisons.png
Usage : python scripts/make_fig6_paired_comparisons.py [ROOT]
"""
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.chdir(ROOT)
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'axes.titlelocation': 'left', 'legend.frameon': False})
C = pd.read_csv('paper_results/stats/partB_paired_comparisons.csv')
C = C[(C.lesions=='all')&(C.metric=='acc')]
ROWS_L = [('A. All vs one photo (single-photo model)', 'All vs one photo\n(single-photo model)'),
          ('A. All vs one photo (multi-photo model)', 'All vs one photo\n(multi-photo model)'),
          ('B. Multi- vs single-photo training (average)', 'Multi- vs single-photo\ntraining (average)'),
          ('B. Multi-photo attention vs single-photo average', 'Multi-photo attention vs\nsingle-photo average'),
          ('C. Attention vs average (same model)', 'Attention vs average\n(same model)'),
          ('E. Consistency loss (attention)', 'Consistency loss\n(attention read-out)'),
          ('E. Consistency loss (average)', 'Consistency loss\n(average read-out)'),
          ('E. Photo dropout (attention)', 'Photo dropout\n(attention read-out)'),
          ('E. Photo dropout (average)', 'Photo dropout\n(average read-out)')]
ROWS_R = [('D. Both vs HAM-only (attention)', 'Both datasets vs HAM10000\nonly (attention)'),
          ('D. Both vs HAM-only (average)', 'Both datasets vs HAM10000\nonly (average)'),
          ('D. Both vs BCN-only (attention)', 'Both datasets vs BCN20000\nonly (attention)')]
SETS = [('ham_test','HAM10000 test','#7f9cc9'), ('bcn_test','BCN20000 test','#c2410c'), ('isic2018','ISIC 2018','#2a78d6')]
OFF = {'ham_test':-0.25, 'bcn_test':0.0, 'isic2018':0.25}
# Methods: fig6_paired_comparisons.png
# 1. Lesion-level predictions of all Part B and C runs (Swin-S 384, image only), seed-averaged within each arm.
# 2. Each point: difference in lesion-level accuracy (arm A minus arm B) on all test lesions; bar: 95% percentile CI from 10,000 lesion resamples.
# 3. All 36 comparisons of Tables 13, 15 and 17; filled points are significant after Holm correction over these 36 tests, open points are not.
# 4. Ablation rows (consistency loss, photo dropout) use seeds 0-1 of both arms, paired by seed.
def draw(ax, rows):
    n = len(rows)
    for i, (key, _) in enumerate(rows):
        y0 = n - 1 - i
        for s, lab, col in SETS:
            r = C[(C.comparison==key)&(C.test_set==s)].iloc[0]; y = y0 - OFF[s]
            sig = r.p_holm < 0.05
            ax.hlines(y, r.ci_lo, r.ci_hi, color=col, lw=1.4)
            ax.plot(r['diff'], y, 'o', ms=4.5, mfc=col if sig else 'white', mec=col, mew=1.2, zorder=3)
    ax.axvline(0, color='#6f6e69', lw=0.8, zorder=0)
    ax.set_yticks(range(n)); ax.set_yticklabels([l for _, l in rows][::-1], fontsize=7); ax.set_ylim(-0.6, n-0.4)
    ax.tick_params(axis='y', length=0)
fig, (axA, axB, axC) = plt.subplots(3, 1, figsize=(7.2, 7.4), gridspec_kw=dict(height_ratios=[5, 4, 3], hspace=0.55))
draw(axA, ROWS_L[:5]); draw(axB, ROWS_L[5:]); draw(axC, ROWS_R)
axA.set_xlim(-3, 4); axB.set_xlim(-3, 4); axC.set_xlim(-2, 20)
axA.set_title('Read-outs and training mode (Table 13; 5 seeds per arm)', fontsize=8, loc='left')
axB.set_title('Ablations (Table 15; 2 seeds per arm, paired by seed)', fontsize=8, loc='left')
axC.set_title('Training data (Table 17; 3 vs 5 seeds)', fontsize=8, loc='left')
axC.set_xlabel('Difference in lesion-level accuracy, arm A minus arm B (points)')
for ax in (axA, axB): ax.set_xlabel('')
h = [Line2D([], [], color=c, marker='o', mfc=c, mec=c, lw=1.4, ms=4.5, label=l) for _, l, c in SETS]
h += [Line2D([], [], color='#6f6e69', marker='o', mfc='#6f6e69', lw=0, ms=4.5, label='significant after Holm'),
      Line2D([], [], color='#6f6e69', marker='o', mfc='white', lw=0, ms=4.5, label='not significant')]
fig.legend(handles=h, loc='upper left', bbox_to_anchor=(0.01, 0.955), ncol=5, fontsize=7, frameon=False, handletextpad=0.3, columnspacing=1.0)
fig.suptitle('Only changes in training data survive Holm correction; other differences are small and inconclusive', x=0.01, y=0.995, ha='left', fontsize=9)
fig.subplots_adjust(top=0.89, bottom=0.07, left=0.27, right=0.98)
os.makedirs('docs', exist_ok=True)
fig.savefig('docs/fig6_paired_comparisons.png')
plt.close(fig)
print('wrote docs/fig6_paired_comparisons.png')

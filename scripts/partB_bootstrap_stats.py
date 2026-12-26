"""
Part B and C: lesion-level statistics with 10,000 lesion resamples (main tables).

Inputs (relative to ROOT):
    paper_results/predictions/{arm}_s{seed}_{ham_test|bcn_test|isic2018}.npz   per-lesion and per-photo predictions
    splits/isic2018_test_images.csv              lesion, diagnosis and source of every ISIC 2018 test photo
Outputs (in ROOT/paper_results/stats/):
    partB_bootstrap_CI_per_arm.csv    accuracy, macro F1, balanced accuracy, melanoma recall, false-positive rate and AUC [95% CI]
    partB_paired_comparisons.csv      paired differences [95% CI], bootstrap p and Holm-adjusted p (accuracy and macro F1)
    partB_perclass_metrics.csv        per-class precision, recall and F1 [95% CI]
    partB_seed_sd.csv                 accuracy per arm: mean and SD over training seeds, also for the pooling rules 'maximum' and 'majority vote'

One-photo baseline ('One photo'): the EXPECTED accuracy of one randomly chosen photo, that is, for every lesion the share of
its photos that are classified correctly. No random draw is involved. The confusion matrix used for macro F1 is built the
same way (each lesion has weight 1, divided equally over its photos). 'One fixed photo' is the read-out of one photo per
lesion drawn once with a fixed generator (seed 0); it is kept as a sensitivity analysis, outside the Holm family.

Method: lesion-level bootstrap, B = 10,000, rng seed 20261209; inside every resample each arm is averaged over its own seeds;
two-sided p = 2*min(r_le+1, r_ge+1)/(B+1). Holm correction over the 39 accuracy comparisons on all lesions (15 read-out and
training-mode comparisons, 12 ablations, 12 training-data comparisons); macro F1 is a separate family of the same 39.
Usage: python scripts/partB_bootstrap_stats.py [ROOT]
"""
import os, sys, time, warnings
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.chdir(ROOT)
import numpy as np, pandas as pd
t0 = time.time(); OUT = 'paper_results/stats'; os.makedirs(OUT, exist_ok=True)
K = 7; B = 10000; SETS = ['ham_test', 'bcn_test', 'isic2018']
CL = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']; MEL = CL.index('mel')
SEEDS = {'main': [0,1,2,3,4], 'base': [0,1,2,3,4], 'hamonly': [0,1,2], 'bcnonly': [0,1,2], 'nocons': [0,1], 'nodrop': [0,1]}
RK = {'fixed': 'P_first', 'avg': 'P_avg', 'attn': 'P_attn'}

# ---------- predictions as lesion x class weights (one-hot for a read-out, photo shares for the expected one photo)
D = {}
for s in SETS:
    ref = None
    for r, seeds in SEEDS.items():
        for sd in seeds:
            z = np.load(f'paper_results/predictions/{r}_s{sd}_{s}.npz', allow_pickle=True)
            if ref is None: ref = (z['keys'], z['y'], z['n_photos'])
            assert (z['keys'] == ref[0]).all() and (z['y'] == ref[1]).all()
            n = len(ref[1])
            for k, key in RK.items():
                Q = np.zeros((n, K), np.float32); Q[np.arange(n), z[key].argmax(1)] = 1
                D[(s, r, sd, k)] = Q; D[(s, r, sd, k, 'mel')] = z[key][:, MEL]
            Q = np.zeros((n, K), np.float64); np.add.at(Q, (z['photo_lesion'], z['P_photo'].argmax(1)), 1.0)
            D[(s, r, sd, 'one')] = (Q / ref[2][:, None]).astype(np.float32)
    D[(s, 'keys')], D[(s, 'y')], D[(s, 'n')] = ref

# ---------- ISIC 2018 image source: the four HAM10000 sources or 'external'
src = pd.read_csv('splits/isic2018_test_images.csv').groupby('lesion').source.agg(lambda s: '/'.join(sorted(set(s)))).to_dict()
ISRC = np.array(['external' if src.get(k, 'NA') == 'external' else 'HAM10000 sources' for k in D[('isic2018', 'keys')]])
print('ISIC 2018 lesions by source:', pd.Series(ISRC).value_counts().to_dict())

# ---------- lesion resamples (one weight matrix per set of lesions)
rng = np.random.default_rng(20261209); SUBS = {}
for s in SETS:
    SUBS[(s, 'all')] = np.ones(len(D[(s, 'y')]), bool); SUBS[(s, 'multi')] = D[(s, 'n')] >= 2
SUBS[('isic2018', 'HAM10000 sources')] = ISRC == 'HAM10000 sources'; SUBS[('isic2018', 'external')] = ISRC == 'external'
WB = {}
for key, sub in SUBS.items():
    n = int(sub.sum()); idx = rng.integers(0, n, (B, n)); w = np.zeros((B, n), np.float32)
    np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1); WB[key] = w
print('resamples drawn', round(time.time() - t0, 1), 's')

def cms(s, subname, arm, w):
    """one confusion matrix per resample (len(w) x K x K) for every seed of arm = (run, read-out, seeds)"""
    r, k, seeds = arm; sub = SUBS[(s, subname)]; y = D[(s, 'y')][sub]; out = []
    for sd in seeds:
        Q = D[(s, r, sd, k)][sub]; M = np.zeros((len(y), K * K), np.float32)
        for c in range(K): M[np.arange(len(y)), y * K + c] = Q[:, c]
        out.append((w @ M).reshape(-1, K, K))
    return out


def summary(cmlist):
    """accuracy, macro F1, balanced accuracy, melanoma recall and melanoma false-positive rate, mean over seeds"""
    acc = f1 = bal = rec = fpr = 0
    for cm in cmlist:
        cm = cm.astype(np.float64); tp = np.diagonal(cm, axis1=1, axis2=2); pr = cm.sum(1); gt = cm.sum(2); tot = cm.sum((1, 2)); present = gt > 0
        f = np.where(pr + gt > 0, 2 * tp / np.maximum(pr + gt, 1e-12), 0); R = np.where(present, tp / np.maximum(gt, 1e-12), 0)
        acc = acc + tp.sum(1) / tot; f1 = f1 + (f * present).sum(1) / present.sum(1); bal = bal + R.sum(1) / present.sum(1)
        rec = rec + np.where(present[:, MEL], R[:, MEL], np.nan); fpr = fpr + (pr[:, MEL] - tp[:, MEL]) / np.maximum(tot - gt[:, MEL], 1e-12)
    n = len(cmlist); return acc / n, f1 / n, bal / n, rec / n, fpr / n


def mel_auc(s, subname, arm, w):
    """area under the ROC curve for melanoma against all other classes (weighted Mann-Whitney), mean over seeds"""
    r, k, seeds = arm; sub = SUBS[(s, subname)]; pos = D[(s, 'y')][sub] == MEL; out = 0
    for sd in seeds:
        o = np.argsort(D[(s, r, sd, k, 'mel')][sub], kind='stable'); W = w[:, o]; p = pos[o]
        cn = np.cumsum(W * ~p, 1, dtype=np.float64)
        out = out + (W * p * cn).sum(1) / np.maximum((W * p).sum(1, dtype=np.float64) * cn[:, -1], 1e-12)
    return out / len(seeds)

M5, B5, S3, S2 = SEEDS['main'], SEEDS['base'], SEEDS['hamonly'], [0, 1]
ARMS = {'One photo (single-photo model)': ('base', 'one', B5), 'One fixed photo (single-photo model)': ('base', 'fixed', B5),
        'Average (single-photo model)': ('base', 'avg', B5), 'Attention (single-photo model)': ('base', 'attn', B5),
        'One photo (multi-photo model)': ('main', 'one', M5), 'One fixed photo (multi-photo model)': ('main', 'fixed', M5),
        'Average (multi-photo model)': ('main', 'avg', M5), 'Attention (multi-photo model)': ('main', 'attn', M5)}
for lab, r in (('HAM-only', 'hamonly'), ('BCN-only', 'bcnonly')):
    for rl, k in (('one photo', 'one'), ('average', 'avg'), ('attention', 'attn')): ARMS[f'{lab}, {rl}'] = (r, k, S3)
for lab, r in (('Main seeds 0-1', 'main'), ('No consistency', 'nocons'), ('No photo dropout', 'nodrop')):
    for rl, k in (('one photo', 'one'), ('average', 'avg'), ('attention', 'attn')): ARMS[f'{lab}, {rl}'] = (r, k, S2)
cache, rows = {}, []
for (s, subname), sub in SUBS.items():
    w = WB[(s, subname)]; w1 = np.ones((1, w.shape[1]), np.float32)
    for name, arm in ARMS.items():
        P, R = summary(cms(s, subname, arm, w1)), summary(cms(s, subname, arm, w)); cache[(s, subname, name)] = (P[0][0], P[1][0], R[0], R[1])
        row = dict(test_set=s, lesions=subname, arm=name, seeds=len(arm[2]), n_lesions=int(sub.sum()))
        for m, sc, pt, bt in zip(('acc', 'f1', 'balacc', 'mel_recall', 'mel_fpr'), (100, 1, 100, 100, 100), P, R):
            row.update({m: sc * pt[0], m + '_lo': sc * np.nanpercentile(bt, 2.5), m + '_hi': sc * np.nanpercentile(bt, 97.5)})
        if arm[1] != 'one':
            a, b = mel_auc(s, subname, arm, w1)[0], mel_auc(s, subname, arm, w)
            row.update(mel_auc=a, mel_auc_lo=np.percentile(b, 2.5), mel_auc_hi=np.percentile(b, 97.5))
        rows.append(row)
CI = pd.DataFrame(rows); CI.round(6).to_csv(f'{OUT}/partB_bootstrap_CI_per_arm.csv', index=False)
print('arms done', round(time.time() - t0, 1), 's')

# ---------- paired comparisons
COMP = [('A. All vs one photo (single-photo model)', 'Average (single-photo model)', 'One photo (single-photo model)'),
        ('A. All vs one photo (multi-photo model)', 'Average (multi-photo model)', 'One photo (multi-photo model)'),
        ('B. Multi- vs single-photo training (average)', 'Average (multi-photo model)', 'Average (single-photo model)'),
        ('B. Multi-photo attention vs single-photo average', 'Attention (multi-photo model)', 'Average (single-photo model)'),
        ('C. Attention vs average (same model)', 'Attention (multi-photo model)', 'Average (multi-photo model)'),
        ('D. Both vs HAM-only (attention)', 'Attention (multi-photo model)', 'HAM-only, attention'),
        ('D. Both vs HAM-only (average)', 'Average (multi-photo model)', 'HAM-only, average'),
        ('D. Both vs BCN-only (attention)', 'Attention (multi-photo model)', 'BCN-only, attention'),
        ('D. Both vs BCN-only (average)', 'Average (multi-photo model)', 'BCN-only, average'),
        ('E. Consistency loss (attention)', 'Main seeds 0-1, attention', 'No consistency, attention'),
        ('E. Consistency loss (average)', 'Main seeds 0-1, average', 'No consistency, average'),
        ('E. Photo dropout (attention)', 'Main seeds 0-1, attention', 'No photo dropout, attention'),
        ('E. Photo dropout (average)', 'Main seeds 0-1, average', 'No photo dropout, average')]
SENS = [('S. All vs one fixed photo (single-photo model)', 'Average (single-photo model)', 'One fixed photo (single-photo model)'),
        ('S. All vs one fixed photo (multi-photo model)', 'Average (multi-photo model)', 'One fixed photo (multi-photo model)')]


def pval(db): return min(1.0, 2 * min(int((db <= 0).sum()) + 1, int((db >= 0).sum()) + 1) / (B + 1))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps, kind='stable'); adj = np.empty_like(ps); run = 0
    for rank, i in enumerate(o): run = max(run, min(1, ps[i] * (len(ps) - rank))); adj[i] = run
    return adj

crows = []
for fam, a, b in COMP + SENS:
    for (s, subname) in SUBS:
        if subname == 'multi' and not fam.startswith(('A', 'B', 'C', 'S')): continue
        if subname in ('HAM10000 sources', 'external') and not fam.startswith('D'): continue
        A, Bm = cache[(s, subname, a)], cache[(s, subname, b)]
        for met, d0, db in (('acc', 100 * (A[0] - Bm[0]), 100 * (A[2] - Bm[2])), ('macro_f1', A[1] - Bm[1], A[3] - Bm[3])):
            crows.append(dict(comparison=fam, arm_A=a, arm_B=b, test_set=s, lesions=subname, metric=met, diff=d0,
                              ci_lo=np.percentile(db, 2.5), ci_hi=np.percentile(db, 97.5), p_boot=pval(db)))
C = pd.DataFrame(crows); FAM = [c for c, _, _ in COMP]
for met in ('acc', 'macro_f1'):
    m = (C.metric == met) & (C.lesions == 'all') & (C.comparison.isin(FAM))
    C.loc[m, 'p_holm'] = holm(C.loc[m, 'p_boot'].values); print(met, 'Holm family size', int(m.sum()))
C.round(6).to_csv(f'{OUT}/partB_paired_comparisons.csv', index=False)
print('smallest possible p:', round(2 / (B + 1), 5), '| smallest Holm-adjusted p with 39 tests:', round(39 * 2 / (B + 1), 4))

# ---------- per-class metrics
def perclass(s, arm, w):
    out = []
    for cm in cms(s, 'all', arm, w):
        tp = np.diagonal(cm, axis1=1, axis2=2); pr = cm.sum(1); gt = cm.sum(2)
        out.append(np.stack([np.where(pr > 0, tp / np.maximum(pr, 1e-12), np.nan), np.where(gt > 0, tp / np.maximum(gt, 1e-12), np.nan),
                             np.where(pr + gt > 0, 2 * tp / np.maximum(pr + gt, 1e-12), np.nan)]))
    with warnings.catch_warnings():                      # a rare class can be absent from a resample: NaN, ignored below
        warnings.simplefilter('ignore', RuntimeWarning); return np.nanmean(np.stack(out), 0)

rows = []
for s in SETS:
    w = WB[(s, 'all')]; w1 = np.ones((1, w.shape[1]), np.float32); y = D[(s, 'y')]
    for name in ('Average (multi-photo model)', 'Attention (multi-photo model)', 'Average (single-photo model)',
                 'HAM-only, average', 'HAM-only, attention', 'BCN-only, average', 'BCN-only, attention'):
        pt = perclass(s, ARMS[name], w1)[:, 0]; bt = perclass(s, ARMS[name], w)
        for c in range(K):
            r = dict(test_set=s, model=name, cls=CL[c], support_lesions=int((y == c).sum()))
            for i, m in enumerate(('precision', 'recall', 'f1')):
                r.update({m: pt[i, c], m + '_lo': np.nanpercentile(bt[i, :, c], 2.5), m + '_hi': np.nanpercentile(bt[i, :, c], 97.5)})
            rows.append(r)
pd.DataFrame(rows).round(6).to_csv(f'{OUT}/partB_perclass_metrics.csv', index=False)

# ---------- mean and SD over training seeds
rows = []
for name, (r, k, seeds) in ARMS.items():
    for s in SETS:
        y = D[(s, 'y')]; v = np.array([D[(s, r, sd, k)][np.arange(len(y)), y].mean(dtype=np.float64) * 100 for sd in seeds])
        rows.append(dict(arm=name, test_set=s, seeds=len(seeds), acc_mean=v.mean(), acc_sd=v.std(ddof=1), per_seed=' '.join(f'{x:.2f}' for x in v)))
# two other pooling rules stored with the predictions: the maximum photo probability per class, and a majority vote (ties: mean probability)
for r, lab in (('base', '{} (single-photo model)'), ('main', '{} (multi-photo model)'), ('nocons', 'No consistency, {}'), ('nodrop', 'No photo dropout, {}'),
               ('hamonly', 'HAM-only, {}'), ('bcnonly', 'BCN-only, {}')):
    for rl, key in (('maximum', 'P_max'), ('majority vote', 'P_vote')):
        for s in SETS:
            v = np.array([(np.load(f'paper_results/predictions/{r}_s{sd}_{s}.npz', allow_pickle=True)[key].argmax(1) == D[(s, 'y')]).mean() * 100 for sd in SEEDS[r]])
            rows.append(dict(arm=lab.format(rl.capitalize() if lab.startswith('{') else rl), test_set=s, seeds=len(v), acc_mean=v.mean(), acc_sd=v.std(ddof=1), per_seed=' '.join(f'{x:.2f}' for x in v)))
pd.DataFrame(rows).round(6).to_csv(f'{OUT}/partB_seed_sd.csv', index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
show = C[(C.lesions == 'all') & (C.metric == 'acc')]
print(show[['comparison', 'test_set', 'diff', 'ci_lo', 'ci_hi', 'p_boot', 'p_holm']].round(4).to_string(index=False))
print(round(time.time() - t0, 1), 's')

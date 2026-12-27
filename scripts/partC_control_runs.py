"""
Part C: the two control settings, both trained on HAM10000 and BCN20000 with seeds 0-2.

size    training set as large as that of HAM10000 (5,336 lesions, 7,149 photos): half of the lesions from each dataset, class mix of
        each dataset kept, a new subset for every seed (splits/size_matched_train_s{seed}.csv)
noscc   full training set without squamous cell carcinoma (SCC) in training and validation (SCC photos: splits/bcn20000_akiec_subtypes.csv)

They are compared with the models trained on HAM10000 only, on BCN20000 only and on both full training sets. The comparisons are
exploratory and outside the Holm family of partB_bootstrap_stats.py.
Lesion-level bootstrap, B = 10,000, rng seed 20261209. A second bootstrap resamples lesions and training seeds together; the seeds are
resampled independently in the two arms.

Inputs (relative to ROOT): paper_results/predictions/*.npz, splits/isic2018_test_images.csv, splits/bcn20000_akiec_subtypes.csv
Outputs (in ROOT/paper_results/stats/): partC_control_arms.csv, partC_control_differences.csv
Usage: python scripts/partC_control_runs.py [ROOT]
"""
import os, sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.chdir(ROOT)
import numpy as np, pandas as pd
OUT = 'paper_results/stats'; K = 7; B = 10000; MEL = 4; SETS = ['ham_test', 'bcn_test', 'isic2018']
SEEDS = {'hamonly': [0, 1, 2], 'bcnonly': [0, 1, 2], 'size': [0, 1, 2], 'noscc': [0, 1, 2], 'main': [0, 1, 2, 3, 4], 'main_s012': [0, 1, 2]}
PAIRS = [('size', 'hamonly'), ('main', 'size'), ('size', 'bcnonly'), ('noscc', 'main'), ('noscc', 'main_s012'), ('noscc', 'hamonly')]
src = pd.read_csv('splits/isic2018_test_images.csv').groupby('lesion').source.first().to_dict()
sub = pd.read_csv('splits/bcn20000_akiec_subtypes.csv').drop_duplicates('lesion').set_index('lesion').subtype.to_dict()


def pval(d): return min(1.0, 2 * min(int((d <= 0).sum()) + 1, int((d >= 0).sum()) + 1) / (len(d) + 1))


def metrics(y, pred, w):
    """accuracy, macro F1, balanced accuracy and melanoma recall: resamples x metrics, for one trained model"""
    M = np.zeros((len(y), K * K), np.float32); M[np.arange(len(y)), y * K + pred] = 1; cm = (w @ M).reshape(-1, K, K).astype(np.float64)
    tp = np.diagonal(cm, axis1=1, axis2=2); pr = cm.sum(1); gt = cm.sum(2); on = gt > 0
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(on, 2 * tp / (pr + gt), 0).sum(1) / on.sum(1); rec = np.where(on, tp / gt, 0)
        return np.stack([100 * tp.sum(1) / gt.sum(1), f, 100 * rec.sum(1) / on.sum(1), np.where(on[:, MEL], 100 * rec[:, MEL], np.nan)], 1)

arms, difs = [], []; NM = ('acc', 'macro_f1', 'balacc', 'mel_recall')
for s in SETS:
    Z = {(a, sd): np.load(f"paper_results/predictions/{'main' if a == 'main_s012' else a}_s{sd}_{s}.npz", allow_pickle=True) for a in SEEDS for sd in SEEDS[a]}
    y, keys = Z[('main', 0)]['y'], Z[('main', 0)]['keys']; assert all((z['y'] == y).all() and (z['keys'] == keys).all() for z in Z.values())
    G = {'all': np.ones(len(y), bool)}
    if s == 'bcn_test': t = np.array([sub.get(k, '') if v == 0 else '' for k, v in zip(keys, y)]); assert (t[y == 0] != '').all(); G.update({'without SCC': t != 'SCC', 'without akiec': y != 0, 'AK lesions': t == 'AK', 'SCC lesions': t == 'SCC'})
    if s == 'isic2018': e = np.array([src[k] == 'external' for k in keys]); G.update({'HAM10000 sources': ~e, 'external': e})
    for g, m in G.items():
        n = int(m.sum()); rng = np.random.default_rng(20261209); w = rng.multinomial(n, np.full(n, 1 / n), B).astype(np.float32); w1 = np.ones((1, n), np.float32)
        for ro, key in (('average', 'P_avg'), ('attention', 'P_attn')):
            P = {a: np.stack([metrics(y[m], Z[(a, sd)][key].argmax(1)[m], w1)[0] for sd in SEEDS[a]]) for a in SEEDS}
            R = {a: np.stack([metrics(y[m], Z[(a, sd)][key].argmax(1)[m], w) for sd in SEEDS[a]]) for a in SEEDS}            # seeds x resamples x metrics
            for a in SEEDS:
                r = dict(arm=a, test_set=s, lesions=g, n=n, read_out=ro, seeds=len(SEEDS[a])); b = R[a].mean(0)
                for i, k in enumerate(NM): r.update({k: P[a][:, i].mean(), k + '_lo': np.nanpercentile(b[:, i], 2.5), k + '_hi': np.nanpercentile(b[:, i], 97.5)})
                arms.append({**r, 'acc_per_seed': ' '.join(f'{v:.2f}' for v in P[a][:, 0])})
            for a, c in PAIRS:
                ia, ic = (rng.integers(0, len(SEEDS[k]), (B, len(SEEDS[k]))) for k in (a, c)); j = np.arange(B)[:, None]
                d1 = R[a].mean(0) - R[c].mean(0); d2 = R[a].transpose(1, 0, 2)[j, ia].mean(1) - R[c].transpose(1, 0, 2)[j, ic].mean(1)
                for i, k in enumerate(NM):
                    if k == 'mel_recall' and g in ('AK lesions', 'SCC lesions'): continue
                    x, x2 = d1[:, i][~np.isnan(d1[:, i])], d2[:, i][~np.isnan(d2[:, i])]
                    difs.append(dict(arm_A=a, arm_B=c, test_set=s, lesions=g, n=n, read_out=ro, metric=k, diff=P[a][:, i].mean() - P[c][:, i].mean(), ci_lo=np.percentile(x, 2.5), ci_hi=np.percentile(x, 97.5), p_boot=pval(x),
                                     seeds_lesions_lo=np.percentile(x2, 2.5), seeds_lesions_hi=np.percentile(x2, 97.5)))
A, D = pd.DataFrame(arms), pd.DataFrame(difs); A.round(6).to_csv(f'{OUT}/partC_control_arms.csv', index=False); D.round(6).to_csv(f'{OUT}/partC_control_differences.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 400); q = D[(D.read_out == 'average') & D.metric.isin(['acc', 'mel_recall'])]
print(q.drop(columns=['read_out', 'n']).round(2).to_string(index=False))

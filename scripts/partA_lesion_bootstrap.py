"""
Part A: lesion-level uncertainty of the random-split advantage, its decomposition, and balanced metrics per model.

1. Gap between the random photo split (A2) and the lesion split (B) and its decomposition by stratum, with 95% CIs from
   10,000 resamples of the lesions that appear in either test set (all photos of a drawn lesion stay together, and a lesion
   in both test sets is drawn for both). Six models with their own shared set of runs, FM6 added as a sensitivity analysis.
2. Direct comparison on the photos that are in the test sets of BOTH splits: the same photos scored by models trained on A2
   (for which some of these lesions are in training) and by models trained on B (for which none is).
3. Accuracy, macro F1, balanced accuracy, melanoma recall and melanoma AUC of every Part A model on each test set.
4. Range between backbones on the lesion split and on ISIC 2018.

Inputs (relative to ROOT):
    paper_results/predictions_partA/{model}_{A2|B}_s{seed}.npz   arrays P_test and P_isic2018 (photos x 7 classes)
    paper_results/predictions_partA/row_order.csv                photo, lesion and diagnosis of every row
    paper_results/predictions_partA/logged_metrics.csv           metrics printed in the training log for the runs without
                                                                 saved per-photo files (DenseNet-121; ConvNeXt-S on A2)
    splits/ham10000_splits_A2_B.csv
Outputs (in ROOT/paper_results/stats/): partA_gap_decomposition.csv, partA_photos_in_both_tests.csv, partA_metrics_per_model.csv,
    partA_backbone_range.csv, leakage_per_seed.csv
Usage: python scripts/partA_lesion_bootstrap.py [ROOT]
"""
import os, sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.chdir(ROOT)
import numpy as np, pandas as pd
OUT = 'paper_results/stats'; PD = 'paper_results/predictions_partA'; B = 10000; K = 7
CL = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']; CI = {c: i for i, c in enumerate(CL)}; MEL = CI['mel']
NAME = {'resnet50': 'ResNet-50', 'densenet121': 'DenseNet-121', 'effb3': 'EfficientNet-B3', 'effv2s': 'EfficientNetV2-S', 'convnext_s': 'ConvNeXt-S',
        'swin_s': 'Swin-S', 'fm6': 'FM6', 'gcaf': 'GCAF-DermNet', 'panderm224': 'PanDerm-B (224 px)', 'panderm384': 'PanDerm-B (384 px)'}
SIX = ['resnet50', 'effb3', 'effv2s', 'swin_s', 'gcaf', 'panderm224']; SEVEN = SIX + ['fm6']
O = pd.read_csv(f'{PD}/row_order.csv'); H = pd.read_csv('splits/ham10000_splits_A2_B.csv')
ROW = {k: d.reset_index(drop=True) for k, d in O.groupby('set')}; YY = {k: d.dx.map(CI).values for k, d in ROW.items()}
P = {}
for f in os.listdir(PD):
    if f.endswith('.npz'):
        m, sp, sd = f[:-4].rsplit('_', 2); z = np.load(f'{PD}/{f}'); P[(m, sp, int(sd[1:]))] = {'own': z['P_test'], 'isic2018': z['P_isic2018']}
own = {'A2': 'A2_test', 'B': 'B_test'}
C = lambda m, sp, t='own': np.mean([P[(m, sp, s)][t].argmax(1) == YY[own[sp] if t == 'own' else t] for s in (0, 1, 2)], 0)


def pval(d): d = d[~np.isnan(d)]; return min(1.0, 2 * min(int((d <= 0).sum()) + 1, int((d >= 0).sum()) + 1) / (len(d) + 1))


def weights(n, seed=20261209):
    rng = np.random.default_rng(seed); idx = rng.integers(0, n, (B, n)); w = np.zeros((B, n), np.float32); np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1); return w

# ---------- 1. gap and decomposition
nph = H.groupby('lesion_id').size(); tr = set(H[H.splitA2 == 'train'].lesion_id); va = set(H[H.splitA2 == 'val'].lesion_id)
TA, TB = ROW['A2_test'].copy(), ROW['B_test'].copy()
TA['multi'] = TA.lesion_id.map(nph) > 1; TB['multi'] = TB.lesion_id.map(nph) > 1; TA['leaked'] = TA.lesion_id.isin(tr); TA['in_val'] = TA.lesion_id.isin(va)
clean = TA.multi & ~TA.leaked
print('A2 test photos: single-photo lesions', int((~TA.multi).sum()), '| multi-photo, leaked', int(TA.leaked.sum()), '| multi-photo, not leaked', int(clean.sum()), 'from', TA[clean].lesion_id.nunique(), 'lesions,', int((clean & TA.in_val).sum()), 'with another photo in A2 validation')
LES = {l: i for i, l in enumerate(sorted(set(TA.lesion_id) | set(TB.lesion_id)))}; nL = len(LES); la, lb = TA.lesion_id.map(LES).values, TB.lesion_id.map(LES).values
print('lesions in either test set', nL, '| in both', len(set(TA.lesion_id) & set(TB.lesion_id)))
W, W1 = weights(nL), np.ones((1, nL), np.float32)


def decompose(models, w):
    a, b = np.mean([C(m, 'A2') for m in models], 0), np.mean([C(m, 'B') for m in models], 0)
    def S(c, l, m): s, n = np.zeros(nL), np.zeros(nL); np.add.at(s, l[m], c[m]); np.add.at(n, l[m], 1); return w @ s, w @ n
    acc = lambda *x: sum(i[0] for i in x) / sum(i[1] for i in x)
    As, Al, Ac = S(a, la, (~TA.multi).values), S(a, la, TA.leaked.values), S(a, la, clean.values); Bs, Bm = S(b, lb, (~TB.multi).values), S(b, lb, TB.multi.values)
    ws = Bs[1] / (Bs[1] + Bm[1]); wm = 1 - ws; r = {}
    r['accuracy, random split'], r['accuracy, lesion split'] = acc(As, Al, Ac), acc(Bs, Bm); r['gap'] = r['accuracy, random split'] - r['accuracy, lesion split']
    r['random split: single-photo lesions'], r['random split: multi-photo, leaked'], r['random split: multi-photo, not leaked'] = acc(As), acc(Al), acc(Ac)
    r['lesion split: single-photo lesions'], r['lesion split: multi-photo'] = acc(Bs), acc(Bm)
    r['leaked minus lesion-split multi-photo'] = acc(Al) - acc(Bm); r['gap part: single-photo lesions'] = ws * (acc(As) - acc(Bs)); r['gap part: multi-photo lesions'] = wm * (acc(Al, Ac) - acc(Bm))
    r['gap part associated with leaked photos'] = wm * (acc(Al, Ac) - acc(Ac)); r['share of gap associated with leaked photos'] = r['gap part associated with leaked photos'] / r['gap']
    return {k: 100 * v for k, v in r.items()}

rows = []
for lab, ms in [('mean of six models', SIX), ('mean of seven models (with FM6)', SEVEN)] + [(NAME[m], [m]) for m in SEVEN]:
    p, b = decompose(ms, W1), decompose(ms, W); rows += [dict(models=lab, quantity=k, estimate=p[k][0], ci_lo=np.percentile(b[k], 2.5), ci_hi=np.percentile(b[k], 97.5)) for k in p]
D = pd.DataFrame(rows)
# lesions, seeds and models resampled together (six-model mean gap)
rng = np.random.default_rng(20261209); cs = {}
for sp, l in (('A2', la), ('B', lb)):
    for m in SIX:
        for s in (0, 1, 2): cs[(m, sp, s)] = np.bincount(l, weights=(P[(m, sp, s)]['own'].argmax(1) == YY[own[sp]]).astype(float), minlength=nL)
NA, NB = np.bincount(la, minlength=nL), np.bincount(lb, minlength=nL)
wa = {k: (W @ v) for k, v in cs.items()}; na, nb = W @ NA, W @ NB; g1, g2 = np.empty(B), np.empty(B)
for i in range(B):
    for g, ms in ((g1, SIX), (g2, [SIX[j] for j in rng.integers(0, 6, 6)])):
        g[i] = np.mean([wa[(m, 'A2', s)][i] for m in ms for s in rng.integers(0, 3, 3)]) / na[i] - np.mean([wa[(m, 'B', s)][i] for m in ms for s in rng.integers(0, 3, 3)]) / nb[i]
gap = D[(D.models == 'mean of six models') & (D.quantity == 'gap')].estimate.iloc[0]
for lab, g in (('gap (lesions and seeds resampled)', g1), ('gap (lesions, seeds and models resampled)', g2)): D.loc[len(D)] = ['mean of six models', lab, gap, 100 * np.percentile(g, 2.5), 100 * np.percentile(g, 97.5)]
D.round(6).to_csv(f'{OUT}/partA_gap_decomposition.csv', index=False); print('\n1. gap and decomposition'); print(D[D.models.str.startswith('mean')].round(2).to_string(index=False)); print(D[D.quantity.isin(['gap', 'gap part associated with leaked photos', 'share of gap associated with leaked photos']) & ~D.models.str.startswith('mean')].round(2).to_string(index=False))

# ---------- 2. photos in both test sets
J = TA.reset_index().merge(TB.reset_index()[['index', 'image_id']], on='image_id', suffixes=('_a', '_b')); fl = pd.factorize(J.lesion_id)[0]; nJ = fl.max() + 1; WJ = weights(nJ); rows = []
print('\n2. photos in both test sets:', len(J), 'from', nJ, 'lesions')
for lab, ms in [('mean of six models', SIX), ('mean of seven models (with FM6)', SEVEN)] + [(NAME[m], [m]) for m in SEVEN]:
    a, b = np.mean([C(m, 'A2') for m in ms], 0)[J.index_a.values], np.mean([C(m, 'B') for m in ms], 0)[J.index_b.values]; d = 100 * (a - b); bd = {}
    for k, m in (('all', np.ones(len(J), bool)), ('lesion in A2 training (leaked)', J.leaked.values), ('lesion not in A2 training', ~J.leaked.values)):
        s, n = np.bincount(fl[m], weights=d[m], minlength=nJ), np.bincount(fl[m], minlength=nJ); den = WJ @ n; bd[k] = (WJ @ s) / np.where(den > 0, den, np.nan)
        rows.append(dict(models=lab, photos=k, n_photos=int(m.sum()), n_lesions=len(set(fl[m])), acc_trained_on_random_split=100 * a[m].mean(), acc_trained_on_lesion_split=100 * b[m].mean(), diff=d[m].mean(), ci_lo=np.nanpercentile(bd[k], 2.5), ci_hi=np.nanpercentile(bd[k], 97.5), p_boot=pval(bd[k])))
    di = bd['lesion in A2 training (leaked)'] - bd['lesion not in A2 training']; rows.append(dict(models=lab, photos='leaked minus not leaked', diff=rows[-2]['diff'] - rows[-1]['diff'], ci_lo=np.nanpercentile(di, 2.5), ci_hi=np.nanpercentile(di, 97.5), p_boot=pval(di)))
E = pd.DataFrame(rows); E.round(6).to_csv(f'{OUT}/partA_photos_in_both_tests.csv', index=False); print(E[E.models.str.startswith('mean')].round(3).to_string(index=False))

# ---------- 3. metrics per model
def auc(p, pos): r = pd.Series(p).rank().values; n1 = pos.sum(); return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(pos) - n1))
def metrics(p, y):
    q = p.argmax(1); rec = np.array([(q[y == c] == c).mean() for c in range(K)]); f = np.array([2 * ((q == c) & (y == c)).sum() / max((q == c).sum() + (y == c).sum(), 1) for c in range(K)])
    return dict(acc=100 * (q == y).mean(), macro_f1=f.mean(), balanced_acc=100 * rec.mean(), mel_recall=100 * rec[MEL], mel_auc=auc(p[:, MEL], y == MEL))
rows = []
for (m, sp) in sorted({k[:2] for k in P}, key=lambda k: (list(NAME).index(k[0]), k[1])):
    sds = sorted(k[2] for k in P if k[:2] == (m, sp)); use = sds[:3]
    for t in ('own', 'isic2018'):
        y = YY[own[sp] if t == 'own' else t]; v = pd.DataFrame([metrics(P[(m, sp, s)][t], y) for s in use]); rows.append(dict(model=NAME[m], split=sp, test='own test' if t == 'own' else 'ISIC 2018', seeds=len(use), source='per-photo predictions', **v.mean()))
L = pd.read_csv(f'{PD}/logged_metrics.csv')
for (m, sp, t), d in L.groupby(['model', 'split', 'test'], sort=False): rows.append(dict(model=NAME[m], split=sp, test=t, seeds=len(d), source='training log', **{k: d[k].mean() * (1 if k == 'macro_f1' else 100) for k in ('acc', 'macro_f1', 'balanced_acc', 'mel_recall') if d[k].notna().all()}))
M = pd.DataFrame(rows); M['o'] = M.model.map({v: i for i, v in enumerate(NAME.values())}); M = M.sort_values(['o', 'split', 'test'], ascending=[True, True, False]).drop(columns='o'); M.round(6).to_csv(f'{OUT}/partA_metrics_per_model.csv', index=False); print('\n3. metrics per model'); print(M.round(3).to_string(index=False))

# ---------- accuracy and macro F1 on leaked and non-leaked A2 test photos, per seed
rows = []
for m in [k for k in NAME if k in SEVEN]:
    for s in (0, 1, 2):
        lk = TA.leaked.values; r = {k: metrics(P[(m, 'A2', s)]['own'][i], YY['A2_test'][i]) for k, i in (('all', np.ones(len(lk), bool)), ('leaked', lk), ('nonleaked', ~lk))}
        rows.append(dict(model=m, seed=s, n=len(lk), **{f'acc_{k}': v['acc'] / 100 for k, v in r.items()}, **{f'f1_{k}': v['macro_f1'] for k, v in r.items()}))
pd.DataFrame(rows).round(6).to_csv(f'{OUT}/leakage_per_seed.csv', index=False)

# ---------- 4. range between backbones (lesion split); best minus worst model, chosen on the same data, so descriptive
rows = []
for t, col in (('own', 'B_test'), ('isic2018', 'isic2018')):
    le = pd.factorize(ROW[col].lesion_id)[0]; n = np.bincount(le); w = weights(len(n)); ms = [m for m in NAME if (m, 'B', 0) in P and m != 'panderm384']; ac = {m: 100 * C(m, 'B', t) for m in ms}
    hi, lo = max(ms, key=lambda m: ac[m].mean()), min(ms, key=lambda m: ac[m].mean()); d = np.bincount(le, weights=ac[hi] - ac[lo]); b = (w @ d) / (w @ n)
    rows.append(dict(test='lesion split, own test' if t == 'own' else 'ISIC 2018', best=NAME[hi], best_acc=ac[hi].mean(), worst=NAME[lo], worst_acc=ac[lo].mean(), range_points=(ac[hi] - ac[lo]).mean(), ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5)))
G = pd.DataFrame(rows); G.round(6).to_csv(f'{OUT}/partA_backbone_range.csv', index=False); print('\n4. backbone range (eight models with per-photo files; DenseNet-121 lies inside the range)'); print(G.round(2).to_string(index=False))

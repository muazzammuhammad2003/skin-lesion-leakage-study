"""
Part B and C: robustness checks of the main lesion-level comparisons.

1. Seeds and lesions resampled together (one bootstrap that covers both sources of uncertainty) for all 39 comparisons.
2. Holm correction in smaller families (the six one-photo tests alone; one family per table; without the ablations).
3. The one-photo baseline over 2,000 random draws of one photo per lesion.
4. Attention weights: how far they are from uniform, and how often attention and simple average give the same class.
5. Training volume of every run: photos, lesions, optimiser steps per epoch and in total (the lesion sampler is replayed).

Inputs (relative to ROOT):
    paper_results/predictions/*.npz, paper_results/stats/partB_paired_comparisons.csv (from partB_bootstrap_stats.py),
    paper_results/run_metrics/*.json (epochs run, best epoch, minutes), splits/partB_splits.csv
Outputs (in ROOT/paper_results/stats/):
    partB_seed_lesion_bootstrap.csv, partB_holm_families.csv, partB_one_photo_draws.csv, partB_attention_weights.csv,
    partBC_training_volume.csv
Usage: python scripts/partB_robustness.py [ROOT]
"""
import glob, json, os, sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.chdir(ROOT)
import numpy as np, pandas as pd
OUT = 'paper_results/stats'; K = 7; B = 10000; SETS = ['ham_test', 'bcn_test', 'isic2018']
CL = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']; CI = {c: i for i, c in enumerate(CL)}
SEEDS = {'main': [0,1,2,3,4], 'base': [0,1,2,3,4], 'hamonly': [0,1,2], 'bcnonly': [0,1,2], 'nocons': [0,1], 'nodrop': [0,1]}
Z = {(r, sd, s): dict(np.load(f'paper_results/predictions/{r}_s{sd}_{s}.npz', allow_pickle=True)) for r in SEEDS for sd in SEEDS[r] for s in SETS}


def correct(r, k, sd, s):
    """1/0 per lesion; for 'one' the share of the lesion's photos classified correctly"""
    z = Z[(r, sd, s)]; y = z['y']
    if k == 'one':
        c = (z['P_photo'].argmax(1) == y[z['photo_lesion']]).astype(float); e = np.zeros(len(y)); np.add.at(e, z['photo_lesion'], c); return e / z['n_photos']
    return (z[{'avg': 'P_avg', 'attn': 'P_attn', 'fixed': 'P_first'}[k]].argmax(1) == y).astype(float)


def pval(d): return min(1.0, 2 * min(int((d <= 0).sum()) + 1, int((d >= 0).sum()) + 1) / (len(d) + 1))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps, kind='stable'); adj = np.empty_like(ps); run = 0
    for rank, i in enumerate(o): run = max(run, min(1, ps[i] * (len(ps) - rank))); adj[i] = run
    return adj

M5, B5, S3, S2 = SEEDS['main'], SEEDS['base'], [0, 1, 2], [0, 1]
COMP = [('A. All vs one photo (single-photo model)', ('base', 'avg', B5), ('base', 'one', B5)),
        ('A. All vs one photo (multi-photo model)', ('main', 'avg', M5), ('main', 'one', M5)),
        ('B. Multi- vs single-photo training (average)', ('main', 'avg', M5), ('base', 'avg', B5)),
        ('B. Multi-photo attention vs single-photo average', ('main', 'attn', M5), ('base', 'avg', B5)),
        ('C. Attention vs average (same model)', ('main', 'attn', M5), ('main', 'avg', M5)),
        ('D. Both vs HAM-only (attention)', ('main', 'attn', M5), ('hamonly', 'attn', S3)),
        ('D. Both vs HAM-only (average)', ('main', 'avg', M5), ('hamonly', 'avg', S3)),
        ('D. Both vs BCN-only (attention)', ('main', 'attn', M5), ('bcnonly', 'attn', S3)),
        ('D. Both vs BCN-only (average)', ('main', 'avg', M5), ('bcnonly', 'avg', S3)),
        ('E. Consistency loss (attention)', ('main', 'attn', S2), ('nocons', 'attn', S2)),
        ('E. Consistency loss (average)', ('main', 'avg', S2), ('nocons', 'avg', S2)),
        ('E. Photo dropout (attention)', ('main', 'attn', S2), ('nodrop', 'attn', S2)),
        ('E. Photo dropout (average)', ('main', 'avg', S2), ('nodrop', 'avg', S2))]

# ---------- 1. seeds and lesions resampled together
# Read-outs of one trained model (A, C): the same resampled seeds in both arms. Separately trained models (B, D, E): seeds
# are resampled independently in each arm.
rng = np.random.default_rng(20261209); rows = []
for s in SETS:
    n = len(Z[('main', 0, s)]['y']); idx = rng.integers(0, n, (B, n)); W = np.zeros((B, n), np.float32)
    np.add.at(W, (np.repeat(np.arange(B), n), idx.ravel()), 1); W /= n
    pick = lambda S: rng.integers(0, S, (B, S))
    for name, a, b in COMP:
        A = np.stack([correct(a[0], a[1], sd, s) for sd in a[2]]); C = np.stack([correct(b[0], b[1], sd, s) for sd in b[2]])
        ba = W @ A.T.astype(np.float32); bb = W @ C.T.astype(np.float32); ia = pick(len(a[2])); ib = ia if a[0] == b[0] else pick(len(b[2]))
        d = 100 * (np.take_along_axis(ba, ia, 1).mean(1, dtype=np.float64) - np.take_along_axis(bb, ib, 1).mean(1, dtype=np.float64))
        rows.append(dict(comparison=name, test_set=s, seeds_A=len(a[2]), seeds_B=len(b[2]), diff=100 * (A.mean() - C.mean()),
                         ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), p_boot=pval(d)))
SL = pd.DataFrame(rows); SL['p_holm_39'] = holm(SL.p_boot); SL.round(6).to_csv(f'{OUT}/partB_seed_lesion_bootstrap.csv', index=False)
print('1. seeds + lesions bootstrap'); print(SL.round(4).to_string(index=False))

# ---------- 2. Holm correction in smaller families
C = pd.read_csv(f'{OUT}/partB_paired_comparisons.csv'); C = C[(C.lesions == 'all') & (C.metric == 'acc') & ~C.comparison.str.startswith('S.')].copy()
C['p_holm_39'] = holm(C.p_boot); f = C.comparison.str[0]
for col, m in (('p_holm_one_photo_tests_6', f == 'A'), ('p_holm_without_ablations_27', f != 'E'), ('p_holm_readout_table_15', f.isin(['A', 'B', 'C'])),
               ('p_holm_training_data_table_12', f == 'D'), ('p_holm_ablation_table_12', f == 'E')): C.loc[m, col] = holm(C.loc[m, 'p_boot'])
C.drop(columns=['arm_A', 'arm_B', 'lesions', 'metric', 'p_holm']).round(6).to_csv(f'{OUT}/partB_holm_families.csv', index=False)
sig = lambda c: set(C.index[C[c] < 0.05]); full = sig('p_holm_39')
print('\n2. significant after Holm, 39 tests:', len(full), '| without ablations (27):', len(sig('p_holm_without_ablations_27')),
      '| one family per table:', len(sig('p_holm_readout_table_15') | sig('p_holm_training_data_table_12') | sig('p_holm_ablation_table_12')))
print('   same comparisons in every choice of family:', full == sig('p_holm_without_ablations_27') == (sig('p_holm_readout_table_15') | sig('p_holm_training_data_table_12') | sig('p_holm_ablation_table_12')),
      '| six one-photo tests alone:', C.loc[f == 'A', ['comparison', 'test_set', 'p_holm_one_photo_tests_6']].round(4).values.tolist())

# ---------- 3. random draws of one photo per lesion (the same draw for all seeds)
rng = np.random.default_rng(1); rows = []
for r in ('base', 'main'):
    for s in SETS:
        z = Z[(r, 0, s)]; n = z['n_photos']; start = np.concatenate([[0], np.cumsum(n)[:-1]]); y = z['y'][z['photo_lesion']]
        pc = np.mean([Z[(r, sd, s)]['P_photo'].argmax(1) == y for sd in SEEDS[r]], 0); avg = np.mean([correct(r, 'avg', sd, s) for sd in SEEDS[r]])
        g = 100 * np.array([avg - pc[start + (rng.random(len(n)) * n).astype(int)].mean() for _ in range(2000)]); fixed = 100 * (avg - np.mean([correct(r, 'fixed', sd, s) for sd in SEEDS[r]]))
        rows.append(dict(model=r, test_set=s, gain_fixed_draw=fixed, gain_expected=100 * (avg - np.mean([correct(r, 'one', sd, s) for sd in SEEDS[r]])),
                         gain_draws_2_5=np.percentile(g, 2.5), gain_draws_97_5=np.percentile(g, 97.5), share_of_draws_with_larger_gain=(g > fixed).mean()))
D = pd.DataFrame(rows); D.round(6).to_csv(f'{OUT}/partB_one_photo_draws.csv', index=False); print('\n3. one photo, 2,000 random draws'); print(D.round(3).to_string(index=False))

# ---------- 4. attention weights
rows = []
for s in SETS:
    ent, mx, same = [], [], []
    for sd in SEEDS['main']:
        z = Z[('main', sd, s)]; n = z['n_photos']; b = z['photo_lesion']; w = np.clip(z['attn_weight'].astype(float), 1e-12, 1); m = n >= 2
        H = np.zeros(len(n)); np.add.at(H, b, -w * np.log(w)); X = np.zeros(len(n)); np.maximum.at(X, b, w)
        ent.append((H[m] / np.log(n[m]))); mx.append(X[m] * n[m]); same.append((z['P_attn'].argmax(1) == z['P_avg'].argmax(1))[m])
    ent, mx, same = map(np.concatenate, (ent, mx, same))
    rows.append(dict(test_set=s, multi_photo_lesions=int(m.sum()), normalised_entropy_mean=ent.mean(), normalised_entropy_p5=np.percentile(ent, 5),
                     max_weight_over_uniform_median=np.median(mx), max_weight_over_uniform_p95=np.percentile(mx, 95), same_class_as_average=100 * same.mean()))
A = pd.DataFrame(rows); A.round(6).to_csv(f'{OUT}/partB_attention_weights.csv', index=False); print('\n4. attention weights (1 = uniform)'); print(A.round(3).to_string(index=False))

# ---------- 5. training volume: replay of the lesion sampler used in training
S = pd.read_csv('splits/partB_splits.csv'); BS = 16


def plan(groups, labels, seed, epoch, p_max, dropout):
    rng = np.random.RandomState(seed * 1000 + epoch); cnt = np.bincount(labels, minlength=K).astype(float); w = cnt[labels] ** -0.5; w /= w.sum()
    steps = photos = used = lesions = 0
    for L in rng.choice(len(groups), size=len(groups), replace=True, p=w):
        ph = groups[L]; kmax = min(len(ph), p_max); k = rng.randint(1, kmax + 1) if (dropout and kmax > 1) else kmax; rng.choice(ph, size=k, replace=False)
        if used + k > BS and lesions: steps += 1; photos += used; used = lesions = 0
        used += k; lesions += 1
    if used >= 2: steps += 1; photos += used
    return steps, photos

GR = {}
for src in ('ham+bcn', 'ham', 'bcn'):
    d = S[S.src.isin(src.split('+')) & (S.split == 'train')]; g = d.groupby('lesion', sort=True).indices; keys = sorted(g)
    GR[src] = ([d.index.values[g[k]] for k in keys], np.array([CI[d.dx.iat[g[k][0]]] for k in keys]), len(d))
CTRL = {}                                                                 # training lists of the two control settings
for sd in (0, 1, 2):
    d = pd.read_csv(f'splits/size_matched_train_s{sd}.csv'); g = d.groupby('lesion', sort=True).indices; keys = sorted(g); CTRL[('size', sd)] = ([g[k] for k in keys], np.array([CI[d.dx.iat[g[k][0]]] for k in keys]), len(d))
q = pd.read_csv('splits/bcn20000_akiec_subtypes.csv'); d = S[S.src.isin(['ham', 'bcn']) & (S.split == 'train') & ~S.image_id.isin(q[q.subtype == 'SCC'].image_id)]
g = d.groupby('lesion', sort=True).indices; keys = sorted(g)
for sd in (0, 1, 2): CTRL[('noscc', sd)] = ([d.index.values[g[k]] for k in keys], np.array([CI[d.dx.iat[g[k][0]]] for k in keys]), len(d))
LAB = {'size': 'Both datasets, size-matched', 'noscc': 'Both datasets, no SCC in training', 'main': 'Multi-photo model (main)', 'base': 'Single-photo model', 'nocons': 'No consistency loss', 'nodrop': 'No photo dropout', 'hamonly': 'HAM10000 only', 'bcnonly': 'BCN20000 only'}
rows = []
for f in sorted(glob.glob('paper_results/run_metrics/*.json')):
    j = json.load(open(f)); arm, sd = os.path.basename(f)[:-5].rsplit('_s', 1); groups, labels, nph = CTRL.get((arm, int(sd))) or GR[j['train_on']]
    P = np.array([plan(groups, labels, int(sd), e, j['p_max'], j['photo_drop']) for e in range(j['epochs_run'])])
    rows.append(dict(arm=LAB[arm], seed=int(sd), train_on=j['train_on'], training_photos=nph, training_lesions=len(groups), checkpoint_rule='validation macro F1, ' + {'avg': 'simple average', 'attn': 'attention'}[j['selected_on']],
                     epochs_run=j['epochs_run'], best_epoch=j['best_epoch'], steps_per_epoch=P[:, 0].mean(), photos_per_epoch=P[:, 1].mean(), steps_to_best=int(P[:j['best_epoch'], 0].sum()), steps_run=int(P[:, 0].sum()), minutes=j['train_minutes']))
T = pd.DataFrame(rows); T.round(6).to_csv(f'{OUT}/partBC_training_volume.csv', index=False); print('\n5. training volume'); print(T.round(1).to_string(index=False))
print(T.groupby('arm')[['training_photos', 'training_lesions', 'epochs_run', 'best_epoch', 'steps_per_epoch', 'photos_per_epoch', 'steps_to_best', 'steps_run', 'minutes']].mean().round(0).to_string())
print('minutes: min', T.minutes.min(), 'max', T.minutes.max())

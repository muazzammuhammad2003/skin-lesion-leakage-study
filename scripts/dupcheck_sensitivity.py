"""
ISIC 2018 sensitivity analysis without lesions that have a near-duplicate candidate in training.

Inputs:
    --pairs  candidate_pairs.csv from near_duplicate_check.py
             (default paper_results/near_duplicate_check/kaggle_output/candidate_pairs.csv)
    --root   folder holding paper_results/predictions/*.npz (per-lesion predictions), splits/isic2018_test_images.csv
             (image_id, lesion, dx, source) and splits/partB_splits.csv (Part B/C split file: src, image_id, lesion, dx, split); default: repository root
    --out    output folder (default paper_results/near_duplicate_check/analysis)
Outputs:
    dup_check_pairs_annotated.csv          candidate pairs + split, lesion and diagnosis of the matched training photo
    dup_check_per_isic_image.csv           per flagged ISIC photo: number of pairs, distinct training lesions, best distance
    isic2018_accuracy_by_dupcheck_subset.csv   accuracy [95% CI] per arm: all lesions / without flagged / flagged only
    isic2018_paired_by_dupcheck_subset.csv     paired differences [95% CI] and bootstrap p per subset
    isic2018_by_source_dupcheck.csv            HAM10000-source vs external lesions, with and without flagged lesions
A lesion is flagged when any of its photos has a candidate pair with a photo in the training or validation partition.
'One photo' is the expected accuracy of one randomly chosen photo of the lesion.
Lesion-level bootstrap, B = 10,000, rng seed 20261209; p = 2*min(r_le+1, r_ge+1)/(B+1). Sensitivity analysis: no Holm correction.
Usage: python scripts/dupcheck_sensitivity.py [--pairs PAIRS_CSV] [--root ROOT] [--out OUT_DIR]
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--pairs', default='paper_results/near_duplicate_check/kaggle_output/candidate_pairs.csv'); ap.add_argument('--root', default='.'); ap.add_argument('--out', default='paper_results/near_duplicate_check/analysis')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
J = lambda *p: os.path.join(a.root, *p)

# ---- 1. annotate candidate pairs ----
R = pd.read_csv(a.pairs)
S = pd.read_csv(J('splits', 'partB_splits.csv'))
GT = pd.read_csv(J('splits', 'isic2018_test_images.csv'))
tr = S[S.src.isin(['ham', 'bcn'])].set_index('image_id')
R['train_split'] = R.train_image.map(tr.split); R['train_lesion'] = R.train_image.map(tr.lesion); R['train_dx'] = R.train_image.map(tr.dx)
R['isic_dx'] = R.isic_image.map(GT.set_index('image_id').dx); R['isic_lesion'] = R.isic_image.map(GT.set_index('image_id').lesion.str[5:])
R['same_dx'] = R.isic_dx == R.train_dx
pi = GT.dx.value_counts(normalize=True); pt = S[S.src == 'ham'].dx.value_counts(normalize=True)
qi, qt = R.isic_dx.value_counts(normalize=True), R.train_dx.value_counts(normalize=True)
print(f'pairs {len(R)}; diagnosis agreement {R.same_dx.mean():.3f}; expected from the class mix of the paired photos {float((qi * qt.reindex(qi.index).fillna(0)).sum()):.3f}, '
      f'from the class frequencies of ISIC 2018 and HAM10000 {float((pi * pt.reindex(pi.index).fillna(0)).sum()):.3f}')
g = R.groupby('isic_image').agg(n_pairs=('train_image', 'size'), n_train_lesions=('train_lesion', 'nunique'),
        best=('phash_dist', 'min'), any_same_dx=('same_dx', 'any'), all_same_dx=('same_dx', 'all'), isic_dx=('isic_dx', 'first'))
R.to_csv(os.path.join(a.out, 'dup_check_pairs_annotated.csv'), index=False); g.to_csv(os.path.join(a.out, 'dup_check_per_isic_image.csv'))

# ---- 2. load ISIC 2018 predictions ----
K, B, s = 7, 10000, 'isic2018'
SEEDS = {'main': [0,1,2,3,4], 'base': [0,1,2,3,4], 'hamonly': [0,1,2], 'bcnonly': [0,1,2]}
D = {}
for r, seeds in SEEDS.items():
    for sd in seeds:
        z = np.load(J('paper_results', 'predictions', f'{r}_s{sd}_{s}.npz')); keys, y = z['keys'], z['y']
        for k, kk in {'avg': 'P_avg', 'attn': 'P_attn'}.items(): D[(r, sd, k)] = (z[kk].argmax(1) == y).astype(np.float32)
        e = np.zeros(len(y)); np.add.at(e, z['photo_lesion'], (z['P_photo'].argmax(1) == y[z['photo_lesion']]).astype(float))
        D[(r, sd, 'one')] = (e / z['n_photos']).astype(np.float32)        # expected accuracy of one random photo
lesion_of_img = dict(zip(GT.image_id, GT.lesion))
seen = R[R.train_split.isin(['train', 'val'])]
fl = lambda df: set(df.isic_image.map(lesion_of_img))
TIERS = {'all candidates (pHash<=8, dHash<=10)': fl(seen),
         'closer candidates (pHash<=6)': fl(seen[seen.phash_dist <= 6]),
         'candidates with same diagnosis': fl(seen[seen.isic_dx == seen.train_dx])}
for t, L in TIERS.items(): print(f'{t}: {len(L)} lesions flagged')
ARMS = {'Single-photo model, average': ('base','avg',SEEDS['base']), 'Single-photo model, one photo': ('base','one',SEEDS['base']),
        'Multi-photo model, average': ('main','avg',SEEDS['main']), 'Multi-photo model, attention': ('main','attn',SEEDS['main']),
        'Multi-photo model, one photo': ('main','one',SEEDS['main']),
        'HAM10000 only, attention': ('hamonly','attn',SEEDS['hamonly']), 'HAM10000 only, average': ('hamonly','avg',SEEDS['hamonly']),
        'BCN20000 only, attention': ('bcnonly','attn',SEEDS['bcnonly']), 'BCN20000 only, average': ('bcnonly','avg',SEEDS['bcnonly'])}
def acc_vec(arm, sub, W):
    r, k, seeds = arm
    return np.mean([W @ D[(r, sd, k)][sub] / W.sum(1) for sd in seeds], 0)
rng = np.random.default_rng(20261209)
def weights(n):
    idx = rng.integers(0, n, (B, n)); w = np.zeros((B, n), np.float32); np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1); return w

# ---- 3. accuracy and paired differences by subset ----
SUBS = {'all lesions': np.ones(len(y), bool)}
for t, L in TIERS.items():
    f = np.isin(keys, list(L)); SUBS[f'without flagged: {t}'] = ~f; SUBS[f'flagged only: {t}'] = f
rows, W = [], {}
for sn, sub in SUBS.items():
    n = int(sub.sum()); W[sn] = weights(n); w1 = np.ones((1, n), np.float32)
    for an, arm in ARMS.items():
        pt_ = acc_vec(arm, sub, w1)[0]*100; bt = acc_vec(arm, sub, W[sn])*100
        rows.append(dict(lesions=sn, n_lesions=n, arm=an, acc=pt_, lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5)))
pd.DataFrame(rows).round(6).to_csv(os.path.join(a.out, 'isic2018_accuracy_by_dupcheck_subset.csv'), index=False)
COMP = [('Both vs HAM10000 only (attention)','Multi-photo model, attention','HAM10000 only, attention'),
        ('Both vs HAM10000 only (average)','Multi-photo model, average','HAM10000 only, average'),
        ('Both vs BCN20000 only (attention)','Multi-photo model, attention','BCN20000 only, attention'),
        ('Both vs BCN20000 only (average)','Multi-photo model, average','BCN20000 only, average'),
        ('Multi- vs single-photo training (average)','Multi-photo model, average','Single-photo model, average'),
        ('Attention vs single-photo average','Multi-photo model, attention','Single-photo model, average'),
        ('All photos vs one photo (single-photo model)','Single-photo model, average','Single-photo model, one photo'),
        ('All photos vs one photo (multi-photo model)','Multi-photo model, average','Multi-photo model, one photo')]
crow = []
for sn, sub in SUBS.items():
    if sn.startswith('flagged only'): continue
    w = W[sn]; w1 = np.ones((1, int(sub.sum())), np.float32)
    for cn, x, z_ in COMP:
        d = (acc_vec(ARMS[x], sub, w1) - acc_vec(ARMS[z_], sub, w1))[0]*100; bd = (acc_vec(ARMS[x], sub, w) - acc_vec(ARMS[z_], sub, w))*100
        p = 2*min((bd <= 0).sum()+1, (bd >= 0).sum()+1)/(B+1)
        crow.append(dict(lesions=sn, comparison=cn, diff=d, lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), p_boot=min(p, 1.0)))
pd.DataFrame(crow).round(6).to_csv(os.path.join(a.out, 'isic2018_paired_by_dupcheck_subset.csv'), index=False)

# ---- 4. by ISIC source (HAM10000 sources vs external) ----
flag = np.isin(keys, list(TIERS['all candidates (pHash<=8, dHash<=10)']))
g2 = GT.groupby('lesion').source.agg(lambda s_: '/'.join(sorted(set(s_))))
ISRC = np.where(np.array([g2.get(k, 'NA') for k in keys]) == 'external', 'external', 'HAM10000 sources')
print('flagged lesions by source:', pd.Series(ISRC[flag]).value_counts().to_dict())
rng = np.random.default_rng(20261209); out = []
for grp in ('HAM10000 sources', 'external'):
    for nm, sub in (('all', ISRC == grp), ('without flagged', (ISRC == grp) & ~flag)):
        n = int(sub.sum()); w = weights(n); w1 = np.ones((1, n), np.float32)
        for an in ('HAM10000 only, attention','Multi-photo model, attention','Multi-photo model, average','HAM10000 only, average','BCN20000 only, attention','BCN20000 only, average'):
            out.append(dict(group=grp, lesions=nm, n=n, arm=an, acc=acc_vec(ARMS[an], sub, w1)[0]*100))
        for x, z_ in (('Multi-photo model, attention','HAM10000 only, attention'), ('Multi-photo model, average','HAM10000 only, average')):
            bd = (acc_vec(ARMS[x], sub, w) - acc_vec(ARMS[z_], sub, w))*100; d = (acc_vec(ARMS[x], sub, w1) - acc_vec(ARMS[z_], sub, w1))[0]*100
            out.append(dict(group=grp, lesions=nm, n=n, arm=f'DIFF {x} - {z_}', acc=d, lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5)))
pd.DataFrame(out).round(6).to_csv(os.path.join(a.out, 'isic2018_by_source_dupcheck.csv'), index=False)
print('wrote 5 files to', a.out)

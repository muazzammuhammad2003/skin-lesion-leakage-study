#!/usr/bin/env python3
"""Part A: split comparison across models (Section 6, Tables 8-10) from saved per-photo predictions.

Reads predictions/part_a/<model>/split_<a2|b>/seed<k>/<ham_test|isic2018>.csv (written by train_part_a.py; predictions
of other models, such as FM6, can be added in the same format: image_id, lesion_id, y, p_akiec ... p_vasc).

Writes to --out:
    table8_part_a.csv        photo-level accuracy / macro F1 (mean over seeds) per model and the gap (Table 8)
    table9_split_summary.csv mean, smallest and largest differences over models (Table 9)
    split_gap_tests.csv      across-model mean, SD, t-interval and two-sided sign test of the gaps (Section 6.1)
    table11_gcaf_ablation.csv  GCAF with the gate fixed or cross-attention replaced by a mean (Table 11)
    table10_strata.csv       accuracy by stratum for models with per-photo predictions on both splits (Table 10)
    leakage_decomposition.csv  the descriptive split of the gap (Section 6.2); no uncertainty interval, no test
Models are the units of analysis (nine models in the paper); lesion-level bootstrap CIs are not computed for Part A.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from skinlesion.config import CLASSES  # noqa: E402
from skinlesion.stats import across_models  # noqa: E402

ORDER = ['resnet50', 'densenet121', 'efficientnet_b3', 'efficientnetv2_s', 'convnext_s', 'swin_s', 'fm6', 'gcaf', 'panderm_b_224']
PCOLS = [f'p_{c}' for c in CLASSES]


def seed_files(pred_dir, model, split, name):
    d = os.path.join(pred_dir, model, f'split_{split}')
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, s, f'{name}.csv') for s in sorted(os.listdir(d)) if os.path.exists(os.path.join(d, s, f'{name}.csv'))]


def seed_scores(files):
    """Photo-level accuracy and macro F1 of every seed."""
    acc, f1 = [], []
    for f in files:
        d = pd.read_csv(f)
        pred = d[PCOLS].values.argmax(1)
        acc.append((pred == d['y'].values).mean())
        f1.append(f1_score(d['y'].values, pred, average='macro'))
    return np.array(acc) * 100, np.array(f1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred-dir', default='predictions/part_a')
    ap.add_argument('--splits', default='splits/ham10000_splits.csv', help='written by scripts/make_splits.py')
    ap.add_argument('--out', default='results/part_a')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    models = [m for m in ORDER if os.path.isdir(os.path.join(a.pred_dir, m))] + \
             sorted(m for m in os.listdir(a.pred_dir) if m not in ORDER and os.path.isdir(os.path.join(a.pred_dir, m)))

    rows, raw = [], {}
    for m in models:
        r = {'model': m}
        for key, (split, name) in {'a2_test': ('a2', 'ham_test'), 'b_test': ('b', 'ham_test'),
                                   'isic_a2': ('a2', 'isic2018'), 'isic_b': ('b', 'isic2018')}.items():
            files = seed_files(a.pred_dir, m, split, name)
            if files:
                acc, f1 = seed_scores(files)
                raw[(m, key)] = (acc.mean(), f1.mean())
                r[key] = f'{acc.mean():.2f} / {f1.mean():.3f}'
                r[f'{key}_seeds'] = len(files)
        if ('a2_test' in [k[1] for k in raw if k[0] == m]) and ('b_test' in [k[1] for k in raw if k[0] == m]):
            r['gap'] = round(raw[(m, 'a2_test')][0] - raw[(m, 'b_test')][0], 2)
        rows.append(r)
    t8 = pd.DataFrame(rows)
    t8.to_csv(os.path.join(a.out, 'table8_part_a.csv'), index=False)
    print(t8.to_string(index=False))

    # ---------------------------------------------------------------- GCAF ablation on split B (Table 11, Section 6.3)
    abl = []
    for m, label in (('gcaf', 'Full GCAF (learned gate + cross-attention)'), ('gcaf_fixed_gate', 'Gate fixed at 50/50'),
                     ('gcaf_mean_attention', 'No cross-attention (mean of tokens)')):
        fh, fi = seed_files(a.pred_dir, m, 'b', 'ham_test'), seed_files(a.pred_dir, m, 'b', 'isic2018')
        if fh and fi:
            (ah, hh), (ai, hi) = seed_scores(fh), seed_scores(fi)
            sd = lambda v: v.std(ddof=1) if len(v) > 1 else float('nan')
            abl.append({'version (lesion split)': label, 'seeds': len(fh),
                        'test acc +/- SD / F1': f'{ah.mean():.2f} +/- {sd(ah):.2f} / {hh.mean():.3f}',
                        'ISIC 2018 acc +/- SD / F1': f'{ai.mean():.2f} +/- {sd(ai):.2f} / {hi.mean():.3f}'})
    if abl:
        pd.DataFrame(abl).to_csv(os.path.join(a.out, 'table11_gcaf_ablation.csv'), index=False)
        print(pd.DataFrame(abl).to_string(index=False))

    # ---------------------------------------------------------------- Table 9 and across-model tests
    full = [m for m in models if all((m, k) in raw for k in ('a2_test', 'b_test', 'isic_a2', 'isic_b'))]
    if len(full) >= 2:
        d = lambda x, y, i=0: np.array([raw[(m, x)][i] - raw[(m, y)][i] for m in full])
        diffs = {'Random-split test minus lesion-split test (accuracy)': d('a2_test', 'b_test'),
                 'Random-split test minus its own ISIC 2018 result': d('a2_test', 'isic_a2'),
                 'Lesion-split test minus its own ISIC 2018 result': d('b_test', 'isic_b'),
                 'ISIC 2018: trained on random minus trained on lesion split': d('isic_a2', 'isic_b'),
                 'Macro F1: random minus lesion test': d('a2_test', 'b_test', 1)}
        t9, tests = [], []
        for k, v in diffs.items():
            t9.append({'difference (9 models in the paper)': k, 'n_models': len(v), 'mean': v.mean(), 'smallest': v.min(), 'largest': v.max()})
            tests.append({'difference': k, **across_models(v)})
        pd.DataFrame(t9).round(3).to_csv(os.path.join(a.out, 'table9_split_summary.csv'), index=False)
        pd.DataFrame(tests).round(4).to_csv(os.path.join(a.out, 'split_gap_tests.csv'), index=False)
        print(pd.DataFrame(tests).round(4).to_string(index=False))
    else:
        print('fewer than two models with all four result sets: skipping Tables 9 and the across-model tests')

    # ---------------------------------------------------------------- strata (Table 10)
    if not os.path.exists(a.splits):
        print(f'{a.splits} not found: run scripts/make_splits.py first for the stratified analysis')
        return
    sp = pd.read_csv(a.splits).set_index('image_id')
    strata = {
        'A2 all': ('a2', lambda d: np.ones(len(d), bool)),
        'B all': ('b', lambda d: np.ones(len(d), bool)),
        'A2 single-photo lesions': ('a2', lambda d: d['n_photos'].values == 1),
        'B single-photo lesions': ('b', lambda d: d['n_photos'].values == 1),
        'A2 multi-photo, not leaked': ('a2', lambda d: (d['n_photos'].values > 1) & ~d['a2_leaked'].values),
        'B multi-photo': ('b', lambda d: d['n_photos'].values > 1),
        'A2 multi-photo, leaked': ('a2', lambda d: d['a2_leaked'].values),
    }
    rows, counts = [], {}
    for m in models:
        fa, fb = seed_files(a.pred_dir, m, 'a2', 'ham_test'), seed_files(a.pred_dir, m, 'b', 'ham_test')
        if not fa or not fb:
            continue
        r = {'model': m}
        for name, (split, sel) in strata.items():
            accs = []
            for f in (fa if split == 'a2' else fb):
                d = pd.read_csv(f)
                d = d.join(sp[['n_photos', 'a2_leaked']], on='image_id')
                mask = sel(d)
                counts[name] = int(mask.sum())
                accs.append((d[PCOLS].values.argmax(1)[mask] == d['y'].values[mask]).mean() * 100)
            r[name] = np.mean(accs)
        rows.append(r)
    if not rows:
        print('no model has per-photo predictions on both splits: skipping Table 10')
        return
    t10 = pd.DataFrame(rows)
    mean = t10.drop(columns='model').mean()
    t10 = pd.concat([t10, pd.DataFrame([{'model': f'Mean ({len(rows)} models)', **mean.to_dict()}]),
                     pd.DataFrame([{'model': 'Test photos', **counts}])], ignore_index=True)
    t10.round(1).to_csv(os.path.join(a.out, 'table10_strata.csv'), index=False)
    print(t10.round(1).to_string(index=False))

    # ---------------------------------------------------------------- descriptive decomposition of the gap (Section 6.2)
    nB, nBs, nBm = counts['B all'], counts['B single-photo lesions'], counts['B multi-photo']
    wS, wM = nBs / nB, nBm / nB
    A2_multi = (mean['A2 multi-photo, not leaked'] * counts['A2 multi-photo, not leaked']
                + mean['A2 multi-photo, leaked'] * counts['A2 multi-photo, leaked']) / (
                counts['A2 multi-photo, not leaked'] + counts['A2 multi-photo, leaked'])
    single = wS * (mean['A2 single-photo lesions'] - mean['B single-photo lesions'])
    multi = wM * (A2_multi - mean['B multi-photo'])
    counter = wM * (mean['A2 multi-photo, not leaked'] - mean['B multi-photo'])
    dec = pd.DataFrame([
        dict(quantity='gap in the models, A2 all minus B all (points)', value=mean['A2 all'] - mean['B all']),
        dict(quantity='from single-photo lesions (B-test weights)', value=single),
        dict(quantity='from multi-photo lesions (B-test weights)', value=multi),
        dict(quantity='multi-photo contribution if leaked photos scored like non-leaked multi-photo photos', value=counter),
        dict(quantity='associated with test photos whose lesion has another photo in training', value=multi - counter),
        dict(quantity='share of the gap associated with same-lesion overlap', value=(multi - counter) / (mean['A2 all'] - mean['B all'])),
    ]).round(3)
    dec.to_csv(os.path.join(a.out, 'leakage_decomposition.csv'), index=False)
    print(dec.to_string(index=False))
    print('Descriptive only: seed-averaged point estimates, no uncertainty interval, not tested (Section 6.2).')


if __name__ == '__main__':
    main()

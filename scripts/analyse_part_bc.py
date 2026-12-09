#!/usr/bin/env python3
"""Parts B and C: lesion-level tables and paired statistics from the saved prediction files.

Reads predictions/part_bc/<arm>/seed<k>/<test>.csv (written by train_multiphoto.py) and writes, to --out:

    table12_readouts.csv          lesion-level accuracy [95% CI] and macro F1 of the five read-outs (Table 12)
    table13_paired_readouts.csv   paired differences between read-outs, Holm over the 36-comparison family (Table 13)
    table14_multiphoto_lesions.csv   lesions with >= 2 photos only, exploratory (Table 14)
    table15_ablations.csv         consistency loss and photo dropout, seeds 0-1 (Table 15)
    table16_cross_dataset.csv     train/test matrix, attention read-out (Table 16)
    table17_training_data.csv     paired training-data comparisons (Table 17)
    table18_isic_by_source.csv    ISIC 2018 by image source (Table 18)
    table19_per_class_final.csv   per-class recall / precision / F1 of the final model with CIs (Tables 19, S3)
    suppS1_seed_sd.csv            seed mean and SD of lesion accuracy (Supplementary Table S1)
    suppS2_macro_f1_paired.csv    the same paired comparisons for macro F1, own Holm family (Supplementary Table S2)
    welch_seed_level.csv          Welch tests across training seeds from S1 (Section 8.1)
    photo_level_accuracy.csv      photo-level accuracy per arm (Section 8.1 / 7.1)
    seeds.csv, final_model_predictions.csv, confusion_final.csv   inputs of scripts/make_figures.py
    analysis_summary.md           all tables as text

Resampling unit: the test lesion (10,000 bootstrap samples); each arm's metric is the mean over its own seeds inside every
sample. Holm correction over one family of 36 accuracy comparisons (Tables 13, 15, 17); macro F1 corrected separately.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', category=RuntimeWarning)       # classes absent from a resample give NaN, skipped
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from skinlesion.config import CLASSES, STATS, TEST_SETS  # noqa: E402
from skinlesion.stats import ArmEval, LesionBootstrap, holm, paired_difference, welch_from_summary  # noqa: E402

TEST_LABEL = {'ham': 'HAM10000 test', 'bcn': 'BCN20000 test', 'isic2018': 'ISIC 2018'}
FIG_TEST = {'ham': 'HAM10000', 'bcn': 'BCN20000', 'isic2018': 'ISIC 2018'}


class Arms:
    """Loads and caches the lesion-level predictions of every arm."""

    def __init__(self, pred_dir):
        self.dir, self.cache = pred_dir, {}
        self.arms = sorted(d for d in os.listdir(pred_dir) if os.path.isdir(os.path.join(pred_dir, d)))

    def seeds(self, arm):
        return sorted(int(d[4:]) for d in os.listdir(os.path.join(self.dir, arm)) if d.startswith('seed'))

    def load(self, arm, test):
        key = (arm, test)
        if key not in self.cache:
            seeds = self.seeds(arm)
            dfs = {s: pd.read_csv(os.path.join(self.dir, arm, f'seed{s}', f'{test}.csv')) for s in seeds
                   if os.path.exists(os.path.join(self.dir, arm, f'seed{s}', f'{test}.csv'))}
            first = next(iter(dfs.values()))
            for s, d in dfs.items():
                assert (d['lesion_id'].values == first['lesion_id'].values).all(), f'{arm} seed {s}: lesion order differs'
            probs = {r: np.stack([d[[f'p_{r}_{c}' for c in CLASSES]].values for d in dfs.values()]) for r in ('one', 'avg', 'att')}
            self.cache[key] = dict(seeds=list(dfs), lesion_ids=first['lesion_id'].values, y=first['y'].values,
                                   n_photos=first['n_photos'].values, probs=probs,
                                   external=first['external'].values if 'external' in first else None)
        return self.cache[key]

    def has(self, arm, readout, test):
        if arm not in self.arms:
            return False
        return not np.isnan(self.load(arm, test)['probs'][readout]).any()


class Analysis:
    def __init__(self, pred_dir, n_boot, seed):
        self.arms = Arms(pred_dir)
        self.n_boot, self.seed = n_boot, seed
        self.bs, self.evals = {}, {}
        self.lines = []

    def bootstrap(self, test, subset=None):
        key = (test, None if subset is None else subset[0])
        if key not in self.bs:
            n = len(self.arms.load(next(a for a in self.arms.arms if self.arms.has(a, 'avg', test)), test)['y'])
            n = n if subset is None else int(subset[1].sum())
            self.bs[key] = LesionBootstrap(n, self.n_boot, self.seed)
        return self.bs[key]

    def eval(self, arm, readout, test, seeds=None, subset=None):
        """ArmEval of one arm and read-out. seeds: restrict to these training seeds; subset: (name, boolean mask)."""
        a = self.arms.load(arm, test)
        idx = [i for i, s in enumerate(a['seeds']) if seeds is None or s in seeds]
        key = (arm, readout, test, tuple(idx), None if subset is None else subset[0])
        if key not in self.evals:
            pred = a['probs'][readout][idx].argmax(-1)
            y = a['y']
            if subset is not None:
                pred, y = pred[:, subset[1]], y[subset[1]]
            self.evals[key] = ArmEval(self.bootstrap(test, subset), pred, y)
        return self.evals[key]

    def ok(self, arm, readout, test, seeds=None):
        if not self.arms.has(arm, readout, test):
            return False
        return seeds is None or all(s in self.arms.load(arm, test)['seeds'] for s in seeds)


def fmt(pt, lo, hi, scale=100, digits=2, sign=False):
    f = f'{{:+.{digits}f}}' if sign else f'{{:.{digits}f}}'
    return f'{f.format(pt * scale)} [{f.format(lo * scale)}, {f.format(hi * scale)}]'


def run(args):
    A = Analysis(args.pred_dir, STATS['n_boot'], STATS['boot_seed'])
    os.makedirs(args.out, exist_ok=True)
    out = lambda name, df: (df.to_csv(os.path.join(args.out, name), index=False), A.lines.append(f'\n## {name}\n\n' + df.to_markdown(index=False)))
    tests = [t for t in TEST_SETS if any(os.path.exists(os.path.join(args.pred_dir, a, 'seed0', f'{t}.csv')) for a in A.arms.arms)]

    # ------------------------------------------------------------------ Table 12: read-outs
    readouts = [('Single-photo model, one photo', 'single_main', 'one'), ('Single-photo model, simple average', 'single_main', 'avg'),
                ('Multi-photo model, one photo', 'multi_main', 'one'),
                ('Multi-photo model, simple average (final model)', 'multi_main', 'avg'),
                ('Multi-photo model, attention', 'multi_main', 'att')]
    rows = []
    for name, arm, ro in readouts:
        row = {'read-out (HAM10000 + BCN20000)': name}
        for t in tests:
            if A.ok(arm, ro, t):
                e = A.eval(arm, ro, t)
                lo, hi = e.ci('acc')
                row[TEST_LABEL[t]] = f"{fmt(e.point('acc'), lo, hi)} / {e.point('macro_f1'):.3f}"
        rows.append(row)
    out('table12_readouts.csv', pd.DataFrame(rows))

    # ------------------------------------------------------------------ paired comparisons
    comps = {   # id: (table, label, (armA, roA, seedsA), (armB, roB, seedsB))
        't13': [('All photos vs one photo, single-photo model', ('single_main', 'avg', None), ('single_main', 'one', None)),
                ('All photos vs one photo, multi-photo model', ('multi_main', 'avg', None), ('multi_main', 'one', None)),
                ('Multi- vs single-photo training (both averaged)', ('multi_main', 'avg', None), ('single_main', 'avg', None)),
                ('Multi-photo attention vs single-photo average', ('multi_main', 'att', None), ('single_main', 'avg', None)),
                ('Attention vs average (same model)', ('multi_main', 'att', None), ('multi_main', 'avg', None))],
        't15': [('Consistency loss (attention read-out)', ('multi_main', 'att', (0, 1)), ('no_consistency', 'att', (0, 1))),
                ('Consistency loss (average read-out)', ('multi_main', 'avg', (0, 1)), ('no_consistency', 'avg', (0, 1))),
                ('Photo dropout (attention read-out)', ('multi_main', 'att', (0, 1)), ('no_dropout', 'att', (0, 1))),
                ('Photo dropout (average read-out)', ('multi_main', 'avg', (0, 1)), ('no_dropout', 'avg', (0, 1)))],
        't17': [('Both vs HAM10000 only, attention', ('multi_main', 'att', None), ('ham_only', 'att', None)),
                ('Both vs HAM10000 only, average', ('multi_main', 'avg', None), ('ham_only', 'avg', None)),
                ('Both vs BCN20000 only, attention', ('multi_main', 'att', None), ('bcn_only', 'att', None))],
    }
    results = {m: [] for m in ('acc', 'macro_f1')}
    for tab, items in comps.items():
        for label, (a1, r1, s1), (a2, r2, s2) in items:
            for t in tests:
                if A.ok(a1, r1, t, s1) and A.ok(a2, r2, t, s2):
                    ea, eb = A.eval(a1, r1, t, s1), A.eval(a2, r2, t, s2)
                    for m in results:
                        results[m].append(dict(table=tab, comparison=label, test=t, **paired_difference(ea, eb, m)))
    fam = {}
    for m, lst in results.items():
        df = pd.DataFrame(lst)
        if len(df):
            df['p_holm'] = holm(df['p'].values)
            if m == 'acc' and len(df) != STATS['holm_family_size']:
                print(f'WARNING: the accuracy family has {len(df)} comparisons, the paper has {STATS["holm_family_size"]}; '
                      'Holm-adjusted p-values use the available comparisons only')
        fam[m] = df

    def table_from(df, tab, scale=100, digits=2):
        if not len(df):
            return pd.DataFrame()
        d = df[df['table'] == tab]
        rows = []
        for label in dict.fromkeys(d['comparison']):
            row = {'comparison (A minus B)': label}
            for t in tests:
                r = d[(d['comparison'] == label) & (d['test'] == t)]
                if len(r):
                    r = r.iloc[0]
                    row[TEST_LABEL[t]] = f"{fmt(r['diff'], r['lo'], r['hi'], scale, digits, True)}; p = {r['p']:.3f}; Holm {r['p_holm']:.3f}"
            rows.append(row)
        return pd.DataFrame(rows)
    out('table13_paired_readouts.csv', table_from(fam['acc'], 't13'))
    out('table15_ablations.csv', table_from(fam['acc'], 't15'))
    out('table17_training_data.csv', table_from(fam['acc'], 't17'))
    if len(fam['acc']):
        fam['acc'].to_csv(os.path.join(args.out, 'holm_family_accuracy.csv'), index=False)
    if len(fam['macro_f1']):
        out('suppS2_macro_f1_paired.csv', pd.concat([table_from(fam['macro_f1'], t, 1, 3) for t in comps], ignore_index=True))

    # ------------------------------------------------------------------ Table 14: lesions with >= 2 photos (exploratory)
    rows = []
    sub_rows = [('Single-photo model, one photo', 'single_main', 'one'), ('Single-photo model, simple average', 'single_main', 'avg'),
                ('Multi-photo model, simple average', 'multi_main', 'avg'), ('Multi-photo model, attention', 'multi_main', 'att')]
    diffs = [('Average minus one photo, single-photo model', ('single_main', 'avg'), ('single_main', 'one')),
             ('Average minus one photo, multi-photo model', ('multi_main', 'avg'), ('multi_main', 'one'))]
    for name, arm, ro in sub_rows:
        row = {'lesions with >= 2 photos': name}
        for t in tests:
            if A.ok(arm, ro, t):
                mask = A.arms.load(arm, t)['n_photos'] >= 2
                e = A.eval(arm, ro, t, subset=('multi', mask))
                row[f'{TEST_LABEL[t]} ({int(mask.sum())})'] = f"{e.point('acc') * 100:.2f} / {e.point('macro_f1'):.3f}"
        rows.append(row)
    for name, (a1, r1), (a2, r2) in diffs:
        row = {'lesions with >= 2 photos': name}
        for t in tests:
            if A.ok(a1, r1, t) and A.ok(a2, r2, t):
                mask = A.arms.load(a1, t)['n_photos'] >= 2
                d = paired_difference(A.eval(a1, r1, t, subset=('multi', mask)), A.eval(a2, r2, t, subset=('multi', mask)), 'acc')
                row[f'{TEST_LABEL[t]} ({int(mask.sum())})'] = fmt(d['diff'], d['lo'], d['hi'], sign=True)
        rows.append(row)
    out('table14_multiphoto_lesions.csv', pd.DataFrame(rows))

    # ------------------------------------------------------------------ Table 16: cross-dataset matrix
    rows = []
    for label, arm in (('HAM10000 only', 'ham_only'), ('BCN20000 only', 'bcn_only'), ('HAM10000 + BCN20000', 'multi_main')):
        if arm not in A.arms.arms:
            continue
        row = {'trained on': f"{label} ({len(A.arms.load(arm, tests[0])['seeds'])} seeds)"}
        for t in tests:
            if A.ok(arm, 'att', t):
                e = A.eval(arm, 'att', t)
                lo, hi = e.ci('acc')
                row[TEST_LABEL[t]] = f"{fmt(e.point('acc'), lo, hi)} / {e.point('macro_f1'):.3f}"
        rows.append(row)
    out('table16_cross_dataset.csv', pd.DataFrame(rows))

    # ------------------------------------------------------------------ Supplementary Table S1 and Welch tests
    rows = []
    for arm in A.arms.arms:
        for ro in ('one', 'avg', 'att'):
            row = {'arm': arm, 'read-out': ro}
            for t in tests:
                if A.ok(arm, ro, t):
                    e = A.eval(arm, ro, t)
                    v = e.per_seed('acc') * 100
                    row[TEST_LABEL[t]] = f'{v.mean():.2f} +/- {v.std(ddof=1) if len(v) > 1 else float("nan"):.2f} (n={len(v)})'
                    row[f'{t}_mean'], row[f'{t}_sd'], row[f'{t}_n'] = v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan, len(v)
            if len(row) > 2:
                rows.append(row)
    s1 = pd.DataFrame(rows)
    s1.drop(columns=[c for c in s1.columns if c.endswith(('_mean', '_sd', '_n'))]).to_csv(os.path.join(args.out, 'suppS1_seed_sd.csv'), index=False)
    A.lines.append('\n## suppS1_seed_sd.csv\n\n' + s1.drop(columns=[c for c in s1.columns if c.endswith(('_mean', '_sd', '_n'))]).to_markdown(index=False))
    welch = []
    for t in tests:
        a = s1[(s1['arm'] == 'multi_main') & (s1['read-out'] == 'att')]
        b = s1[(s1['arm'] == 'ham_only') & (s1['read-out'] == 'att')]
        if len(a) and len(b) and f'{t}_mean' in s1:
            r = welch_from_summary(a[f'{t}_mean'].iloc[0], a[f'{t}_sd'].iloc[0], a[f'{t}_n'].iloc[0],
                                   b[f'{t}_mean'].iloc[0], b[f'{t}_sd'].iloc[0], b[f'{t}_n'].iloc[0])
            welch.append(dict(test=t, comparison='Both minus HAM10000 only (attention), Welch across seeds', **r))
    if welch:
        out('welch_seed_level.csv', pd.DataFrame(welch))

    # ------------------------------------------------------------------ Table 18: ISIC 2018 by source
    if 'isic2018' in tests and A.arms.load('multi_main', 'isic2018')['external'] is not None:
        ext = A.arms.load('multi_main', 'isic2018')['external'].astype(bool)
        groups = {f'HAM10000-source lesions ({int((~ext).sum())})': ('src', ~ext), f'External lesions ({int(ext.sum())})': ('ext', ext)}
        rows = []
        for label, arm, ro in (('HAM10000 only, attention', 'ham_only', 'att'), ('BCN20000 only, attention', 'bcn_only', 'att'),
                               ('HAM10000 + BCN20000, attention', 'multi_main', 'att'),
                               ('HAM10000 + BCN20000, average (final model)', 'multi_main', 'avg'),
                               ('Single-photo model, average', 'single_main', 'avg')):
            if A.ok(arm, ro, 'isic2018'):
                row = {'model': label}
                for g, sub in groups.items():
                    e = A.eval(arm, ro, 'isic2018', subset=sub)
                    lo, hi = e.ci('acc')
                    row[g] = fmt(e.point('acc'), lo, hi)
                rows.append(row)
        if A.ok('multi_main', 'att', 'isic2018') and A.ok('ham_only', 'att', 'isic2018'):
            row = {'model': 'Both minus HAM10000 only (attention)'}
            for g, sub in groups.items():
                d = paired_difference(A.eval('multi_main', 'att', 'isic2018', subset=sub), A.eval('ham_only', 'att', 'isic2018', subset=sub), 'acc')
                row[g] = fmt(d['diff'], d['lo'], d['hi'], sign=True)
            rows.append(row)
        out('table18_isic_by_source.csv', pd.DataFrame(rows))

    # ------------------------------------------------------------------ Table 19 / S3: per-class results of the final model
    if 'multi_main' in A.arms.arms:
        rows = []
        for t in tests:
            if not A.ok('multi_main', 'avg', t):
                continue
            e = A.eval('multi_main', 'avg', t)
            y = A.arms.load('multi_main', t)['y']
            for j, c in enumerate(CLASSES):
                r = dict(test=TEST_LABEL[t], cls=c, lesions=int((y == j).sum()))
                for m in ('recall', 'precision', 'f1'):
                    b = e.boot(f'{m}_{j}')
                    pt = e.point(f'{m}_{j}')
                    r[m], r[f'{m}_lo'], r[f'{m}_hi'] = pt, np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)
                rows.append(r)
        out('table19_per_class_final.csv', pd.DataFrame(rows).round(3))

    # ------------------------------------------------------------------ photo-level accuracy
    rows = []
    for arm in A.arms.arms:
        for t in tests:
            accs = []
            for s in A.arms.seeds(arm):
                f = os.path.join(args.pred_dir, arm, f'seed{s}', f'{t}_photos.csv')
                if os.path.exists(f):
                    d = pd.read_csv(f)
                    accs.append((d[[f'p_{c}' for c in CLASSES]].values.argmax(1) == d['y'].values).mean())
            if accs:
                rows.append(dict(arm=arm, test=t, photo_accuracy=100 * np.mean(accs), seeds=len(accs)))
    if rows:
        out('photo_level_accuracy.csv', pd.DataFrame(rows).round(2))

    # ------------------------------------------------------------------ inputs of make_figures.py
    seed_rows, pred_rows, conf_rows = [], [], []
    arm_map = {('single_main', 'one'): 'single_one', ('single_main', 'avg'): 'single_avg',
               ('multi_main', 'avg'): 'multi_avg', ('multi_main', 'att'): 'multi_attn'}
    for (arm, ro), name in arm_map.items():
        for t in tests:
            if A.ok(arm, ro, t):
                e = A.eval(arm, ro, t)
                for s, v in zip(A.arms.load(arm, t)['seeds'], e.per_seed('acc')):
                    seed_rows.append(dict(test=FIG_TEST[t], arm=name, seed=s, accuracy=round(100 * v, 4)))
    for t in tests:
        if A.ok('multi_main', 'avg', t):
            d = A.arms.load('multi_main', t)
            pred = d['probs']['avg'].argmax(-1)
            for k, s in enumerate(d['seeds']):
                pred_rows += [dict(test=FIG_TEST[t], seed=s, true=CLASSES[yy], pred=CLASSES[pp]) for yy, pp in zip(d['y'], pred[k])]
            conf = A.eval('multi_main', 'avg', t).conf_pt.mean(0)
            for i, ci in enumerate(CLASSES):
                for j, cj in enumerate(CLASSES):
                    conf_rows.append(dict(test=FIG_TEST[t], true=ci, pred=cj, mean_count=conf[i, j]))
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out, 'seeds.csv'), index=False)
    pd.DataFrame(pred_rows).to_csv(os.path.join(args.out, 'final_model_predictions.csv'), index=False)
    pd.DataFrame(conf_rows).to_csv(os.path.join(args.out, 'confusion_final.csv'), index=False)
    open(os.path.join(args.out, 'analysis_summary.md'), 'w').write('# Parts B and C: analysis output\n' + '\n'.join(A.lines) + '\n')
    print('tables written to', args.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred-dir', default='predictions/part_bc')
    ap.add_argument('--out', default='results/part_bc')
    run(ap.parse_args())

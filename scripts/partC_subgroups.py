"""
Part C: who gains from the second training dataset, the squamous cell carcinoma (SCC) mapping, and melanoma operating points.

1. ISIC 2018 lesions by image source: per-class recall, and a direct test of whether the gain from adding BCN20000 is larger
   on the 316 external lesions (centres in Turkey, New Zealand, Sweden and Argentina) than on the HAM10000-source lesions.
2. BCN20000 test: exact contribution of every true class to the accuracy gap between the HAM10000-only and combined models.
3. BCN20000 test without SCC. The subtype (AK or SCC) of akiec photos is known for the photos in the published ISIC 2019
   training partition (splits/bcn20000_akiec_subtypes.csv); lesions with no photo there have an unknown subtype.
4. Melanoma sensitivity and specificity at a threshold fixed on validation lesions (90% validation sensitivity).
5. How much of a drop in accuracy between two groups of lesions follows from their class mix: the per-class recall on the first
   group is averaged with the class shares of the second group.

Inputs (relative to ROOT): paper_results/predictions/*.npz, paper_results/predictions_val/*.npz,
    splits/isic2018_test_images.csv (lesion, diagnosis and source of each test photo), splits/bcn20000_akiec_subtypes.csv
Outputs (in ROOT/paper_results/stats/): isic2018_gain_by_source.csv, isic2018_recall_by_source.csv, bcn_gap_by_class.csv,
    bcn_scc_sensitivity.csv, bcn_akiec_subtype_predictions.csv, melanoma_operating_points.csv, class_mix_standardised.csv
Lesion-level bootstrap, B = 10,000, rng seed 20261209.
Usage: python scripts/partC_subgroups.py [ROOT]
"""
import os, sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.chdir(ROOT)
import numpy as np, pandas as pd
OUT = 'paper_results/stats'; K = 7; B = 10000; SETS = ['ham_test', 'bcn_test', 'isic2018']
CL = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']; CI = {c: i for i, c in enumerate(CL)}; MEL = CI['mel']
SEEDS = {'main': [0,1,2,3,4], 'base': [0,1,2,3,4], 'hamonly': [0,1,2], 'bcnonly': [0,1,2]}
NAME = {'main': 'Multi-photo model, both datasets', 'base': 'Single-photo model, both datasets', 'hamonly': 'HAM10000 only', 'bcnonly': 'BCN20000 only'}
RD = {'attention': 'P_attn', 'average': 'P_avg'}
Z = {(r, sd, s): dict(np.load(f'paper_results/predictions/{r}_s{sd}_{s}.npz', allow_pickle=True)) for r in SEEDS for sd in SEEDS[r] for s in SETS}
Y = {s: Z[('main', 0, s)]['y'] for s in SETS}; KEYS = {s: Z[('main', 0, s)]['keys'] for s in SETS}
pred = {(r, rd, sd, s): Z[(r, sd, s)][RD[rd]].argmax(1) for r in SEEDS for sd in SEEDS[r] for rd in RD for s in SETS}
corr = {(r, rd, s): np.mean([pred[(r, rd, sd, s)] == Y[s] for sd in SEEDS[r]], 0) for r in SEEDS for rd in RD for s in SETS}


def weights(n, rng):
    idx = rng.integers(0, n, (B, n)); w = np.zeros((B, n), np.float32); np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1); return w


def pval(d): return min(1.0, 2 * min(int((d <= 0).sum()) + 1, int((d >= 0).sum()) + 1) / (len(d) + 1))


def ci(b): return np.percentile(b, 2.5), np.percentile(b, 97.5)

# ---------- 1. ISIC 2018 by source
src = pd.read_csv('splits/isic2018_test_images.csv').groupby('lesion').source.agg(lambda s: '/'.join(sorted(set(s)))).to_dict()
EXT = np.array([src.get(k) == 'external' for k in KEYS['isic2018']]); rng = np.random.default_rng(20261209)
W = {'HAM10000 sources': (~EXT, weights(int((~EXT).sum()), rng)), 'external': (EXT, weights(int(EXT.sum()), rng))}; rows = []
for rd in RD:
    for other in ('hamonly', 'bcnonly'):
        d = 100 * (corr[('main', rd, 'isic2018')] - corr[(other, rd, 'isic2018')]); b = {}
        for k, (m, w) in W.items():
            b[k] = (w @ d[m]) / w.sum(1); lo, hi = ci(b[k]); rows.append(dict(read_out=rd, comparison=f'both minus {NAME[other]}', lesions=k, n=int(m.sum()), diff=d[m].mean(), ci_lo=lo, ci_hi=hi, p_boot=pval(b[k])))
        di = b['external'] - b['HAM10000 sources']; lo, hi = ci(di)
        rows.append(dict(read_out=rd, comparison=f'both minus {NAME[other]}', lesions='external minus HAM10000 sources', n=len(d), diff=d[EXT].mean() - d[~EXT].mean(), ci_lo=lo, ci_hi=hi, p_boot=pval(di), share_of_total_gain_from_external=100 * d[EXT].sum() / d.sum()))
T = pd.DataFrame(rows); T.round(6).to_csv(f'{OUT}/isic2018_gain_by_source.csv', index=False); print('1. gain by image source'); print(T.round(3).to_string(index=False))
rows = []
for r in ('hamonly', 'bcnonly', 'main', 'base'):
    for rd in RD:
        for k, (m, w) in W.items():
            y = Y['isic2018'][m]
            for c in range(K):
                hit = np.mean([pred[(r, rd, sd, 'isic2018')][m] == c for sd in SEEDS[r]], 0) * (y == c); b = (w @ hit) / np.maximum(w @ (y == c).astype(np.float32), 1e-9); lo, hi = ci(b)
                rows.append(dict(model=NAME[r], read_out=rd, lesions=k, cls=CL[c], support=int((y == c).sum()), recall=100 * hit.sum() / (y == c).sum(), ci_lo=100 * lo, ci_hi=100 * hi))
R = pd.DataFrame(rows); R.round(6).to_csv(f'{OUT}/isic2018_recall_by_source.csv', index=False)
print(R[(R.lesions == 'external') & (R.read_out == 'attention')].pivot_table(index='cls', columns='model', values='recall', sort=False).round(1).to_string())

# ---------- 2. BCN20000 gap by true class
s = 'bcn_test'; y = Y[s]; n = len(y); w = weights(n, np.random.default_rng(20261209)); rows = []
for rd in RD:
    d = 100 * (corr[('main', rd, s)] - corr[('hamonly', rd, s)])
    for c in range(K):
        m = y == c; b = (w @ (d * m)) / n; lo, hi = ci(b); rows.append(dict(read_out=rd, cls=CL[c], lesions=int(m.sum()), recall_ham_only=100 * corr[('hamonly', rd, s)][m].mean(), recall_both=100 * corr[('main', rd, s)][m].mean(), contribution_points=(d * m).sum() / n, ci_lo=lo, ci_hi=hi))
    rows.append(dict(read_out=rd, cls='all', lesions=n, recall_ham_only=100 * corr[('hamonly', rd, s)].mean(), recall_both=100 * corr[('main', rd, s)].mean(), contribution_points=d.mean(), ci_lo=ci((w @ d) / n)[0], ci_hi=ci((w @ d) / n)[1]))
G = pd.DataFrame(rows); G.round(6).to_csv(f'{OUT}/bcn_gap_by_class.csv', index=False); print('\n2. BCN20000 gap by true class (points of accuracy)'); print(G.round(2).to_string(index=False))

# ---------- 3. SCC
sub = pd.read_csv('splits/bcn20000_akiec_subtypes.csv'); les = sub.groupby('lesion').subtype.agg(lambda v: 'SCC' if (v == 'SCC').any() else 'AK' if (v == 'AK').any() else 'unknown')
print('\n3. akiec photos by subtype and split'); print(pd.crosstab(sub.split, sub.subtype, margins=True)); st = sub.drop_duplicates('lesion').set_index('lesion').split; print(pd.crosstab(st, les.reindex(st.index), margins=True))
t = np.array([les.get(k, '') if yy == CI['akiec'] else '' for k, yy in zip(KEYS[s], y)])
CASES = {'all lesions': np.ones(n, bool), 'without known SCC lesions': t != 'SCC', 'without SCC and unknown-subtype lesions': ~np.isin(t, ['SCC', 'unknown']), 'without all akiec lesions': y != CI['akiec']}; rows = []
for nm, m in CASES.items():
    w = weights(int(m.sum()), np.random.default_rng(20261209))
    for rd in RD:
        row = dict(lesions=nm, n=int(m.sum()), read_out=rd)
        for r in ('hamonly', 'bcnonly', 'main'):
            c = 100 * corr[(r, rd, s)][m]; lo, hi = ci((w @ c) / w.sum(1)); row.update({f'acc_{r}': c.mean(), f'acc_{r}_lo': lo, f'acc_{r}_hi': hi})
        d = 100 * (corr[('main', rd, s)] - corr[('hamonly', rd, s)])[m]; b = (w @ d) / w.sum(1); row.update(both_minus_ham=d.mean(), ci_lo=ci(b)[0], ci_hi=ci(b)[1], p_boot=pval(b)); rows.append(row)
S = pd.DataFrame(rows); S.round(6).to_csv(f'{OUT}/bcn_scc_sensitivity.csv', index=False); print(S.round(2).to_string(index=False))
rows = []
for r in ('main', 'hamonly', 'bcnonly'):
    for rd in RD:
        for g_ in ('AK', 'SCC', 'unknown'):
            m = t == g_; q = np.mean([np.bincount(pred[(r, rd, sd, s)][m], minlength=K) for sd in SEEDS[r]], 0) / m.sum() * 100; rows.append(dict(model=NAME[r], read_out=rd, subtype=g_, lesions=int(m.sum()), **{f'called_{c}': q[i] for i, c in enumerate(CL)}))
P = pd.DataFrame(rows); P.round(6).to_csv(f'{OUT}/bcn_akiec_subtype_predictions.csv', index=False); print(P[P.read_out == 'average'].round(1).to_string(index=False))

# ---------- 4. melanoma operating point fixed on validation lesions of the training dataset(s)
rows = []
for r in ('main', 'base', 'hamonly', 'bcnonly'):
    for rd, key in RD.items():
        TH = {}
        for sd in SEEDS[r]:
            v = np.load(f'paper_results/predictions_val/{r}_s{sd}_val.npz', allow_pickle=True); p = np.sort(v[key][v['y'] == MEL, MEL])[::-1]
            TH[sd] = p[int(np.ceil(0.90 * len(p))) - 1]                       # highest threshold with validation sensitivity >= 90%
        for s in SETS:
            y = Y[s]; pos = y == MEL; w = weights(len(y), np.random.default_rng(20261209)); call = np.mean([Z[(r, sd, s)][key][:, MEL] >= TH[sd] for sd in SEEDS[r]], 0)
            for m, lab, v in ((pos, 'sensitivity', call), (~pos, 'specificity', 1 - call)):
                lo, hi = ci((w @ (v * m)) / (w @ m.astype(np.float32))); rows.append(dict(model=NAME[r], read_out=rd, test_set=s, melanomas=int(pos.sum()), measure=lab, value=100 * v[m].mean(), ci_lo=100 * lo, ci_hi=100 * hi, thresholds=' '.join(f'{x:.3f}' for x in TH.values())))
O = pd.DataFrame(rows); O.round(6).to_csv(f'{OUT}/melanoma_operating_points.csv', index=False); print('\n4. melanoma threshold with 90% sensitivity on validation')
O['v'] = O.apply(lambda q: f'{q.value:.1f} [{q.ci_lo:.1f}, {q.ci_hi:.1f}]', axis=1); print(O[O.read_out == 'average'].pivot_table(index='model', columns=['test_set', 'measure'], values='v', aggfunc='first', sort=False).to_string())

# ---------- 5. drop between two groups of lesions and the part that follows from the class mix
rows = []; E = EXT
GROUPS = [('HAM10000 test', 'BCN20000 test', ('ham_test', None), ('bcn_test', None)), ('ISIC 2018, HAM10000 sources', 'ISIC 2018, external', ('isic2018', ~E), ('isic2018', E))]


def pick(v, spec): return v if spec[1] is None else v[spec[1]]


def recall(w, hit, y):
    num = np.stack([w @ (hit * (y == c)).astype(np.float32) for c in range(K)], 1); den = np.stack([w @ (y == c).astype(np.float32) for c in range(K)], 1); return num, den


for a, b, sa, sb in GROUPS:
    ya, yb = pick(Y[sa[0]], sa), pick(Y[sb[0]], sb); rng = np.random.default_rng(20261209); wa, wb = weights(len(ya), rng), weights(len(yb), rng); oa, ob = np.ones((1, len(ya)), np.float32), np.ones((1, len(yb)), np.float32)
    for r in ('hamonly', 'bcnonly', 'main', 'base'):
        for rd in RD:
            ha, hb = pick(corr[(r, rd, sa[0])], sa), pick(corr[(r, rd, sb[0])], sb); res = []
            for w1, w2 in ((oa, ob), (wa, wb)):
                na, da = recall(w1, ha, ya); nb, db = recall(w2, hb, yb); share = np.where(da > 0, db, 0); share = share / share.sum(1, keepdims=True)      # a class missing from a resample of the first group is left out
                std = (share * na / np.maximum(da, 1e-9)).sum(1); A, B_ = na.sum(1) / da.sum(1), nb.sum(1) / db.sum(1); res.append(100 * np.stack([A, B_, std, A - B_, A - std, std - B_], 1))
            q = dict(read_out=rd, model=NAME[r], first_group=a, second_group=b)
            for j, k in enumerate(('acc_first', 'acc_second', 'acc_first_with_second_class_mix', 'drop', 'drop_from_class_mix', 'drop_remaining')): lo, hi = ci(res[1][:, j]); q.update({k: res[0][0, j], k + '_lo': lo, k + '_hi': hi})
            rows.append(q)
M = pd.DataFrame(rows); M.round(6).to_csv(f'{OUT}/class_mix_standardised.csv', index=False); print('\n5. drop in accuracy and the part that follows from the class mix (simple average)')
print(M[M.read_out == 'average'].drop(columns='read_out').round(1).T.to_string())

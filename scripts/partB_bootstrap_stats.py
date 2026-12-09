"""
Recompute all Part B/C lesion-level statistics with 10,000 lesion resamples.

Inputs (relative to ROOT):
    paper_results/predictions/{arm}_s{seed}_{ham_test|bcn_test|isic2018}.npz   per-lesion prediction files
    audit/ISIC2018_Task3_Test_GroundTruth.csv              ISIC 2018 Task 3 test ground truth (with 'dataset' source column)
    paper_results/stats/leakage_per_seed.csv               Part A per-seed leaked/non-leaked accuracies (for the 6-model naive comparison)
Outputs (in ROOT/paper_results/stats/):
    partB_bootstrap_CI_per_arm.csv, partB_paired_comparisons.csv, partB_perclass_metrics.csv
Method: lesion-level bootstrap, B = 10,000, rng seed 20261209; two-sided p = 2*min(r_le+1, r_ge+1)/(B+1);
Holm correction over the 36 accuracy comparisons on all lesions (Tables 13, 15, 17); macro F1 is a separate family.
Usage: python scripts/partB_bootstrap_stats.py [ROOT]
"""
import sys, os
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.chdir(ROOT)
import numpy as np, pandas as pd, os, time
t0 = time.time()
os.makedirs('paper_results/stats', exist_ok=True)
K = 7; B = 10000; SETS = ['ham_test','bcn_test','isic2018']
CL = ['akiec','bcc','bkl','df','mel','nv','vasc']
SEEDS = {'main':[0,1,2,3,4],'base':[0,1,2,3,4],'hamonly':[0,1,2],'bcnonly':[0,1,2],'nocons':[0,1],'nodrop':[0,1]}
RK = {'first':'P_first','avg':'P_avg','attn':'P_attn'}
D = {}
for s in SETS:
    ref = None
    for r, seeds in SEEDS.items():
        for sd in seeds:
            z = np.load(f'paper_results/predictions/{r}_s{sd}_{s}.npz', allow_pickle=True)
            if ref is None: ref = (z['keys'], z['y'], z['n_photos'])
            assert (z['keys'] == ref[0]).all() and (z['y'] == ref[1]).all()
            for k, key in RK.items(): D[(s, r, sd, k)] = z[key].argmax(1)
    D[(s,'y')], D[(s,'n')], D[(s,'keys')] = ref[1], ref[2], ref[0]

# ISIC source groups
g = pd.read_csv('audit/ISIC2018_Task3_Test_GroundTruth.csv'); g['lesion'] = 'isic_' + g.lesion_id.astype(str)
src = g.groupby('lesion').dataset.agg(lambda s: '/'.join(sorted(set(s.dropna())))).to_dict()
lsrc = np.array([src.get(k, 'NA') for k in D[('isic2018','keys')]])
ISRC = np.where(lsrc == 'external', 'external', 'HAM10000 sources')
print('ISIC lesions by source:', pd.Series(ISRC).value_counts().to_dict())

rng = np.random.default_rng(20261209)
SUBS = {}
for s in SETS:
    n_all = len(D[(s,'y')])
    SUBS[(s,'all')] = np.ones(n_all, bool)
    SUBS[(s,'multi')] = D[(s,'n')] >= 2
SUBS[('isic2018','HAM10000 sources')] = ISRC == 'HAM10000 sources'
SUBS[('isic2018','external')] = ISRC == 'external'
WB = {}
for key, sub in SUBS.items():
    n = int(sub.sum()); idx = rng.integers(0, n, (B, n))
    w = np.zeros((B, n), np.float32)
    np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1)
    WB[key] = w
print('weights built', round(time.time()-t0,1), 's')

def cms(s, subname, arm, w):
    """confusion matrices (len(w) x K x K) per seed for arm=(run, readout, seeds)"""
    r, k, seeds = arm; sub = SUBS[(s, subname)]; y = D[(s,'y')][sub]; out = []
    for sd in seeds:
        p = D[(s, r, sd, k)][sub]
        M = np.zeros((len(y), K*K), np.float32); M[np.arange(len(y)), y*K+p] = 1
        out.append((w @ M).reshape(-1, K, K))
    return out
def acc_f1(cmlist):
    accs, f1s = 0, 0
    for cm in cmlist:
        tp = np.diagonal(cm, axis1=1, axis2=2); pr = cm.sum(1); gt = cm.sum(2)
        f1 = np.where(pr+gt > 0, 2*tp/np.maximum(pr+gt, 1e-12), 0); present = gt > 0
        accs = accs + tp.sum(1)/cm.sum((1,2)); f1s = f1s + (f1*present).sum(1)/present.sum(1)
    return accs/len(cmlist), f1s/len(cmlist)

ARMS = {'One photo (single-photo model)':('base','first',SEEDS['base']), 'Average (single-photo model)':('base','avg',SEEDS['base']),
        'One photo (multi-photo model)':('main','first',SEEDS['main']), 'Average (multi-photo model)':('main','avg',SEEDS['main']),
        'Attention (multi-photo model)':('main','attn',SEEDS['main']),
        'HAM-only, attention':('hamonly','attn',SEEDS['hamonly']), 'BCN-only, attention':('bcnonly','attn',SEEDS['bcnonly']),
        'HAM-only, average':('hamonly','avg',SEEDS['hamonly']), 'BCN-only, average':('bcnonly','avg',SEEDS['bcnonly']),
        'Main seeds 0-1, attention':('main','attn',[0,1]), 'Main seeds 0-1, average':('main','avg',[0,1]),
        'No consistency, attention':('nocons','attn',[0,1]), 'No consistency, average':('nocons','avg',[0,1]),
        'No photo dropout, attention':('nodrop','attn',[0,1]), 'No photo dropout, average':('nodrop','avg',[0,1])}
cache = {}
for (s, subname) in SUBS:
    w = WB[(s, subname)]; w1 = np.ones((1, w.shape[1]), np.float32)
    for name, arm in ARMS.items():
        pa, pf = acc_f1(cms(s, subname, arm, w1)); ba, bf = acc_f1(cms(s, subname, arm, w))
        cache[(s, subname, name)] = (pa[0], pf[0], ba, bf)
print('arms done', round(time.time()-t0,1), 's')
rows = []
for (s, subname, name), (pa, pf, ba, bf) in cache.items():
    rows.append(dict(test_set=s, lesions=subname, arm=name, seeds=len(ARMS[name][2]), n_lesions=int(SUBS[(s,subname)].sum()),
                     acc=100*pa, acc_lo=100*np.percentile(ba,2.5), acc_hi=100*np.percentile(ba,97.5),
                     f1=pf, f1_lo=np.percentile(bf,2.5), f1_hi=np.percentile(bf,97.5)))
CI = pd.DataFrame(rows); CI.round(4).to_csv('paper_results/stats/partB_bootstrap_CI_per_arm.csv', index=False)

COMP = [('A. All vs one photo (single-photo model)','Average (single-photo model)','One photo (single-photo model)'),
        ('A. All vs one photo (multi-photo model)','Average (multi-photo model)','One photo (multi-photo model)'),
        ('B. Multi- vs single-photo training (average)','Average (multi-photo model)','Average (single-photo model)'),
        ('B. Multi-photo attention vs single-photo average','Attention (multi-photo model)','Average (single-photo model)'),
        ('C. Attention vs average (same model)','Attention (multi-photo model)','Average (multi-photo model)'),
        ('D. Both vs HAM-only (attention)','Attention (multi-photo model)','HAM-only, attention'),
        ('D. Both vs HAM-only (average)','Average (multi-photo model)','HAM-only, average'),
        ('D. Both vs BCN-only (attention)','Attention (multi-photo model)','BCN-only, attention'),
        ('D. Both vs BCN-only (average)','Average (multi-photo model)','BCN-only, average'),
        ('E. Consistency loss (attention)','Main seeds 0-1, attention','No consistency, attention'),
        ('E. Consistency loss (average)','Main seeds 0-1, average','No consistency, average'),
        ('E. Photo dropout (attention)','Main seeds 0-1, attention','No photo dropout, attention'),
        ('E. Photo dropout (average)','Main seeds 0-1, average','No photo dropout, average')]
crows = []
for fam, a, b in COMP:
    for (s, subname) in SUBS:
        if subname == 'multi' and not fam.startswith(('A','B','C')): continue
        if subname in ('HAM10000 sources','external') and not fam.startswith('D'): continue
        pa_a, pf_a, ba_a, bf_a = cache[(s, subname, a)]; pa_b, pf_b, ba_b, bf_b = cache[(s, subname, b)]
        for met, d0, db in (('acc', 100*(pa_a-pa_b), 100*(ba_a-ba_b)), ('macro_f1', pf_a-pf_b, bf_a-bf_b)):
            r_le, r_ge = int((db <= 0).sum()), int((db >= 0).sum())
            p = min(1.0, 2*min(r_le+1, r_ge+1)/(B+1))
            crows.append(dict(comparison=fam, arm_A=a, arm_B=b, test_set=s, lesions=subname, metric=met,
                              diff=d0, ci_lo=np.percentile(db,2.5), ci_hi=np.percentile(db,97.5), p_boot=p))
C = pd.DataFrame(crows)
# Holm family: 36 accuracy comparisons on all lesions as in the manuscript (Tables 13, 15, 17) = all COMP except 'D. Both vs BCN-only (average)'
FAM = [c for c,_,_ in COMP if c != 'D. Both vs BCN-only (average)']
for met in ('acc','macro_f1'):
    m = (C.metric==met)&(C.lesions=='all')&(C.comparison.isin(FAM)); ps = C.loc[m,'p_boot'].values; o = np.argsort(ps, kind='stable'); adj = np.empty_like(ps)
    print(met, 'family size', m.sum())
    run = 0
    for rank, i in enumerate(o): run = max(run, min(1, ps[i]*(len(ps)-rank))); adj[i] = run
    C.loc[m,'p_holm'] = adj
C.round(5).to_csv('paper_results/stats/partB_paired_comparisons.csv', index=False)
print('smallest possible p:', 2/(B+1), '| Holm floor (36 tests):', round(36*2/(B+1),4))
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
show = C[(C.lesions=='all')&(C.metric=='acc')]
print(show[['comparison','test_set','diff','ci_lo','ci_hi','p_boot','p_holm']].round(4).to_string(index=False))
print(round(time.time()-t0,1), 's')

def perclass(s, arm, w):
    r, k, seeds = arm; out = []
    for cm in cms(s, 'all', arm, w):
        tp = np.diagonal(cm, axis1=1, axis2=2); pr = cm.sum(1); gt = cm.sum(2)
        prec = np.where(pr>0, tp/np.maximum(pr,1e-12), np.nan); rec = np.where(gt>0, tp/np.maximum(gt,1e-12), np.nan)
        f1 = np.where(pr+gt>0, 2*tp/np.maximum(pr+gt,1e-12), np.nan)
        out.append(np.stack([prec, rec, f1]))
    return np.nanmean(np.stack(out), 0)
rows = []
for s in SETS:
    w = WB[(s,'all')]; w1 = np.ones((1, w.shape[1]), np.float32); y = D[(s,'y')]
    for name in ('Average (multi-photo model)', 'Attention (multi-photo model)', 'Average (single-photo model)'):
        arm = ARMS[name]; pt = perclass(s, arm, w1)[:, 0]; bt = perclass(s, arm, w)
        for c in range(K):
            rows.append(dict(test_set=s, model=name, cls=CL[c], support_lesions=int((y==c).sum()),
                precision=pt[0,c], prec_lo=np.nanpercentile(bt[0,:,c],2.5), prec_hi=np.nanpercentile(bt[0,:,c],97.5),
                recall=pt[1,c], rec_lo=np.nanpercentile(bt[1,:,c],2.5), rec_hi=np.nanpercentile(bt[1,:,c],97.5),
                f1=pt[2,c], f1_lo=np.nanpercentile(bt[2,:,c],2.5), f1_hi=np.nanpercentile(bt[2,:,c],97.5)))
PC = pd.DataFrame(rows); PC.round(4).to_csv('paper_results/stats/partB_perclass_metrics.csv', index=False)
v = PC[PC.model=='Average (multi-photo model)']
for s in SETS:
    print(s, '; '.join(f"{r.cls} {r.support_lesions} / {r.recall:.2f} [{r.rec_lo:.2f}, {r.rec_hi:.2f}] / {r.f1:.2f}" for r in v[v.test_set==s].itertuples()))

# Tables in manuscript format
def fa(s, sub, a): r = CI[(CI.test_set==s)&(CI.lesions==sub)&(CI.arm==a)].iloc[0]; return f"{r.acc:.2f} [{r.acc_lo:.2f}, {r.acc_hi:.2f}] / {r.f1:.3f}"
print('\nTable 12/16 (all lesions)')
for a in ['One photo (single-photo model)','Average (single-photo model)','One photo (multi-photo model)','Average (multi-photo model)','Attention (multi-photo model)','HAM-only, attention','HAM-only, average','BCN-only, attention','BCN-only, average']:
    print(a, ' | '.join(fa(s,'all',a) for s in SETS))
print('\nISIC by source')
for a in ['HAM-only, attention','BCN-only, attention','Attention (multi-photo model)','Average (multi-photo model)','Average (single-photo model)','HAM-only, average']:
    print(a, ' | '.join(f"{CI[(CI.test_set=='isic2018')&(CI.lesions==g)&(CI.arm==a)].iloc[0][['acc','acc_lo','acc_hi']].round(2).tolist()}" for g in ('HAM10000 sources','external')))
def fd(r): return f"{r['diff']:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]"
print('\nPaired, by source / multi-photo subsets')
for _, r in C[(C.metric=='acc')&(C.lesions.isin(['multi','HAM10000 sources','external']))].iterrows():
    print(r.comparison, r.test_set, r.lesions, fd(r), round(r.p_boot,4))
print('\nmacro F1 paired (all)')
for _, r in C[(C.metric=='macro_f1')&(C.lesions=='all')].iterrows():
    print(r.comparison, r.test_set, f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", round(r.p_boot,4), round(r.p_holm,4) if r.p_holm==r.p_holm else '')

# naive leaked vs non-leaked, six models with per-photo predictions
L = pd.read_csv('paper_results/stats/leakage_per_seed.csv')
six = ['resnet50','effb3','effv2s','swin_s','gcaf','panderm224']
m6 = L[L.model.isin(six)].groupby('model')[['acc_leaked','acc_nonleaked']].mean().mean()*100
m7 = L.groupby('model')[['acc_leaked','acc_nonleaked']].mean().mean()*100
print('\nnaive leaked vs non-leaked, 6 models:', m6.round(1).to_dict(), '| 7 models:', m7.round(1).to_dict())

"""Statistics for saved lesion-level predictions (Section 3.6): a small library with the same rules as the analysis scripts.

The published tables come from scripts/partB_bootstrap_stats.py and the other analysis scripts; tests/test_core.py checks
that this independent implementation gives the same numbers.

* Resampling unit: the test lesion. Each of 10,000 bootstrap samples draws test lesions with replacement.
* Seeds: inside every bootstrap sample the metric of an arm is the mean over its training seeds.
* Paired comparisons: both arms are evaluated on the same resampled lesions; percentile interval of the difference;
  two-sided p = 2(r + 1)/(B + 1), where r is the smaller number of resampled differences <= 0 or >= 0.
* Multiple testing: Holm correction over one family (39 accuracy comparisons; the 39 macro-F1 comparisons separately).
"""
import numpy as np

from .config import N_CLASSES


# ----------------------------------------------------------------------------- bootstrap over lesions
class LesionBootstrap:
    """Bootstrap counts for ``n`` lesions: counts[b, i] = how often lesion i is drawn in sample b."""

    def __init__(self, n, n_boot=10000, seed=20261209):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        self.counts = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float32)
        self.n, self.n_boot = n, n_boot


def _conf(counts, pred, y, C=N_CLASSES):
    """Confusion matrices of every seed for the given lesion counts: S x B x C x C (true x predicted)."""
    S, L = pred.shape
    out = []
    for s in range(S):
        oh = np.zeros((L, C * C), np.float32)
        oh[np.arange(L), y * C + pred[s]] = 1.0
        out.append((counts @ oh).reshape(counts.shape[0], C, C))
    return np.stack(out)


def _metric(conf, name):
    """conf: ... x C x C. Names: acc, macro_f1, recall_<c>, precision_<c>, f1_<c> (c = class index)."""
    tp = np.einsum('...ii->...i', conf)
    support, predicted = conf.sum(-1), conf.sum(-2)
    if name == 'acc':
        return tp.sum(-1) / conf.sum((-1, -2))
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = np.where(support + predicted > 0, 2 * tp / (support + predicted), np.nan)
        rec = np.where(support > 0, tp / support, np.nan)
        prec = np.where(predicted > 0, tp / predicted, np.nan)
    if name == 'macro_f1':                       # classes with no lesion in the (re)sample are skipped
        return np.nanmean(np.where(support > 0, f1, np.nan), -1)
    kind, c = name.split('_')
    return {'recall': rec, 'precision': prec, 'f1': f1}[kind][..., int(c)]


class ArmEval:
    """Seed-averaged metrics of one arm (and read-out) on one test set, with bootstrap replicates."""

    def __init__(self, bs, pred, y, C=N_CLASSES):
        """pred: S x L predicted classes (one row per seed); y: L labels; bs: LesionBootstrap over the same L lesions."""
        pred = np.atleast_2d(pred)
        self.n_seeds, self.y = pred.shape[0], y
        self.conf_pt = _conf(np.ones((1, len(y)), np.float32), pred, y, C)[:, 0]        # S x C x C
        self.conf_bs = _conf(bs.counts, pred, y, C)                                       # S x B x C x C

    def point(self, name):
        return float(np.nanmean(_metric(self.conf_pt, name)))              # mean over seeds

    def boot(self, name):
        return np.nanmean(_metric(self.conf_bs, name), axis=0)             # B (mean over seeds)

    def per_seed(self, name):
        return _metric(self.conf_pt, name)                                  # S

    def ci(self, name):
        return tuple(np.nanpercentile(self.boot(name), [2.5, 97.5]))


def paired_difference(a, b, name):
    """a, b: ArmEval on the same lesions and the same bootstrap. Returns dict(diff, lo, hi, p) (A minus B)."""
    d = a.boot(name) - b.boot(name)
    B = len(d)
    p = float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (B + 1)))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(diff=a.point(name) - b.point(name), lo=float(lo), hi=float(hi), p=p)


def holm(pvals):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj

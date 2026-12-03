"""Statistical analysis of Section 5, computed from saved predictions only (no model is retrained).

* Resampling unit: the test lesion. Each of 2,000 bootstrap samples draws test lesions with replacement;
  all photos of a drawn lesion stay together (predictions are already per lesion).
* Seeds: inside every bootstrap sample each arm's metric is the mean over its own training seeds, so the
  95% CI (2.5th-97.5th percentile) describes test-lesion sampling uncertainty for a seed-averaged model.
* Paired comparisons: both arms are evaluated on the same resampled lesions; the CI is the percentile interval
  of the difference. Two-sided p = 2 x the smaller share of differences <= 0 or >= 0; when no resampled
  difference falls on the other side of zero p is set to 1 / n_boot.
* Multiple testing: Holm correction over one family (36 accuracy comparisons: Tables 13, 15 and 17); macro-F1
  comparisons form their own family.
* Part A: t-interval and two-sided sign test across models.
"""
import numpy as np
from scipy import stats as sps

from .config import N_CLASSES, STATS


# ----------------------------------------------------------------------------- bootstrap over lesions
class LesionBootstrap:
    """Bootstrap counts for ``n`` lesions: counts[b, i] = how often lesion i is drawn in sample b."""

    def __init__(self, n, n_boot=STATS['n_boot'], seed=STATS['boot_seed']):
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


def _metric(conf, name, present=None):
    """conf: ... x C x C. Names: acc, macro_f1, recall_<c>, precision_<c>, f1_<c> (c = class index)."""
    tp = np.einsum('...ii->...i', conf)
    support, predicted = conf.sum(-1), conf.sum(-2)
    if name == 'acc':
        return tp.sum(-1) / conf.sum((-1, -2))
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = np.where(support + predicted > 0, 2 * tp / (support + predicted), np.nan)
        rec = np.where(support > 0, tp / support, np.nan)
        prec = np.where(predicted > 0, tp / predicted, np.nan)
    if name == 'macro_f1':                       # classes present in the full test set; classes absent from a resample are skipped
        f1 = f1[..., present] if present is not None else f1
        return np.nanmean(f1, -1)
    kind, c = name.split('_')
    return {'recall': rec, 'precision': prec, 'f1': f1}[kind][..., int(c)]


class ArmEval:
    """Seed-averaged metrics of one arm (and read-out) on one test set, with bootstrap replicates."""

    def __init__(self, bs, pred, y, C=N_CLASSES):
        """pred: S x L predicted classes (one row per seed); y: L labels; bs: LesionBootstrap over the same L lesions."""
        pred = np.atleast_2d(pred)
        self.n_seeds, self.y = pred.shape[0], y
        self.present = np.bincount(y, minlength=C) > 0
        self.conf_pt = _conf(np.ones((1, len(y)), np.float32), pred, y, C)[:, 0]        # S x C x C
        self.conf_bs = _conf(bs.counts, pred, y, C)                                       # S x B x C x C

    def point(self, name):
        return float(np.nanmean(_metric(self.conf_pt, name, self.present)))              # mean over seeds

    def boot(self, name):
        return np.nanmean(_metric(self.conf_bs, name, self.present), axis=0)             # B (mean over seeds)

    def per_seed(self, name):
        return _metric(self.conf_pt, name, self.present)                                  # S

    def ci(self, name):
        return tuple(np.nanpercentile(self.boot(name), [2.5, 97.5]))


def paired_difference(a, b, name):
    """a, b: ArmEval on the same lesions and the same bootstrap. Returns dict(diff, lo, hi, p) (A minus B)."""
    d = a.boot(name) - b.boot(name)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    p = float(min(1.0, max(p, 1.0 / len(d))))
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


# ----------------------------------------------------------------------------- seed-level and across-model tests
def welch_from_summary(m1, s1, n1, m2, s2, n2, alpha=0.05):
    """Welch t-test from seed means and SDs (Section 8.1). Returns difference, CI and two-sided p."""
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    se = np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    t = (m1 - m2) / se
    tcrit = sps.t.ppf(1 - alpha / 2, df)
    return dict(diff=m1 - m2, lo=m1 - m2 - tcrit * se, hi=m1 - m2 + tcrit * se, df=df,
                p=float(2 * sps.t.sf(abs(t), df)))


def across_models(diffs, alpha=0.05):
    """Part A: mean, SD, t-interval (models as units) and two-sided sign test of the per-model differences."""
    d = np.asarray(diffs, float)
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    h = sps.t.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n)
    pos = int((d > 0).sum())
    nonzero = int((d != 0).sum())
    return dict(n=n, mean=mean, sd=sd, lo=mean - h, hi=mean + h, n_positive=pos,
                sign_p=float(sps.binomtest(pos, nonzero, 0.5).pvalue) if nonzero else 1.0,
                smallest=d.min(), largest=d.max())

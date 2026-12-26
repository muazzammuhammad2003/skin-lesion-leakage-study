"""Unit tests of the data mapping, samplers, models, losses and statistics. Run with:  python -m pytest tests -q"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
os.environ.setdefault('SKINLESION_STRICT_SPLITS', '1')
from skinlesion.config import ARMS, CLASSES, PART_B_RECIPE, SPLIT_A2  # noqa: E402
from skinlesion.data import LesionSet, LesionStepSampler, MetaEncoder, bcn_class, split_a2  # noqa: E402
from skinlesion.metrics import lesion_readouts  # noqa: E402
from skinlesion.models import MultiPhotoModel, group_softmax, multiphoto_loss  # noqa: E402
from skinlesion.stats import ArmEval, LesionBootstrap, holm, paired_difference  # noqa: E402

PRED = os.path.join(ROOT, 'paper_results', 'predictions')
STATS = os.path.join(ROOT, 'paper_results', 'stats')
published = pytest.mark.skipif(not os.path.isdir(PRED) or not os.path.isdir(STATS), reason='needs the result files of the paper')


# ----------------------------------------------------------------------------- statistics
def test_holm_known_values():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_smallest_possible_holm_p_in_the_paper_family():
    p = [2 / 10001] + [1.0] * 38                      # 39 comparisons, one with no resample on the other side of zero
    assert holm(p)[0] == pytest.approx(39 * 2 / 10001)


def test_arm_eval_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 7, 300)
    pred = np.where(rng.random((3, 300)) < 0.7, y, rng.integers(0, 7, (3, 300)))
    e = ArmEval(LesionBootstrap(300, n_boot=200, seed=0), pred, y)
    assert e.point('acc') == pytest.approx(np.mean([accuracy_score(y, p) for p in pred]))
    assert e.point('macro_f1') == pytest.approx(np.mean([f1_score(y, p, average='macro') for p in pred]))
    lo, hi = e.ci('acc')
    assert lo < e.point('acc') < hi


def test_paired_difference_of_identical_arms_is_zero():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 7, 200)
    e = ArmEval(LesionBootstrap(200, n_boot=200, seed=0), np.where(rng.random((2, 200)) < 0.8, y, 0), y)
    d = paired_difference(e, e, 'acc')
    assert d['diff'] == 0 and d['lo'] == 0 and d['hi'] == 0 and d['p'] == 1.0


@published
@pytest.mark.parametrize('comparison, a, b', [('D. Both vs HAM-only (average)', ('main', 'P_avg', 5), ('hamonly', 'P_avg', 3)),
                                              ('C. Attention vs average (same model)', ('main', 'P_attn', 5), ('main', 'P_avg', 5))])
@pytest.mark.parametrize('test', ['ham_test', 'bcn_test', 'isic2018'])
def test_published_comparisons(comparison, a, b, test):
    """This library and scripts/partB_bootstrap_stats.py are separate implementations: they must agree."""
    def arm(run, key, seeds, bs):
        z = [np.load(os.path.join(PRED, f'{run}_s{s}_{test}.npz'), allow_pickle=True) for s in range(seeds)]
        return ArmEval(bs or LesionBootstrap(len(z[0]['y'])), np.stack([q[key].argmax(1) for q in z]), z[0]['y'])
    n = len(np.load(os.path.join(PRED, f'main_s0_{test}.npz'), allow_pickle=True)['y'])
    bs = LesionBootstrap(n)
    ea, eb = arm(*a, bs), arm(*b, bs)
    c = pd.read_csv(os.path.join(STATS, 'partB_paired_comparisons.csv'))
    for name, scale in (('acc', 100), ('macro_f1', 1)):
        r = c[(c.comparison == comparison) & (c.test_set == test) & (c.lesions == 'all') & (c.metric == name)].iloc[0]
        d = paired_difference(ea, eb, name)
        assert d['diff'] * scale == pytest.approx(r['diff'], abs=1e-4 * scale)
        assert d['lo'] * scale == pytest.approx(r.ci_lo, abs=2e-3 * scale) and d['hi'] * scale == pytest.approx(r.ci_hi, abs=2e-3 * scale)


# ----------------------------------------------------------------------------- data
def test_split_a2_sizes_match_table_2():
    counts = dict(nv=6705, mel=1113, bkl=1099, bcc=514, akiec=327, vasc=142, df=115)
    dx = np.repeat(list(counts), list(counts.values()))
    out = split_a2(pd.DataFrame({'dx': dx, 'image_id': np.arange(len(dx))}))              # asserts 7,010 / 1,502 / 1,503
    assert out.value_counts().to_dict() == SPLIT_A2['sizes']


def test_bcn_label_mapping():
    cases = {('Malignant', '', 'Melanoma, NOS'): 'mel', ('Benign', '', 'Nevus'): 'nv', ('Malignant', '', 'Basal cell carcinoma'): 'bcc',
             ('Benign', '', 'Seborrheic keratosis'): 'bkl', ('Benign', '', 'Solar lentigo'): 'bkl', ('Indeterminate', '', 'Solar or actinic keratosis'): 'akiec',
             ('Malignant', '', 'Squamous cell carcinoma, NOS'): 'akiec', ('Benign', '', 'Dermatofibroma'): 'df',
             ('Benign', 'Benign soft tissue proliferations - Vascular', np.nan): 'vasc', ('Malignant', '', 'Melanoma metastasis'): None,
             ('Benign', '', 'Scar'): None, (np.nan, np.nan, np.nan): None}
    for fields, dx in cases.items():
        assert bcn_class(*fields) == dx, fields


def test_metadata_encoding():
    ham = pd.DataFrame(dict(sex=['male', 'female', 'unknown', 'male'], localization=['back', 'face', 'unknown', 'back'], age=[40.0, 60.0, np.nan, 50.0]))
    e = MetaEncoder(ham)
    assert e.age_median == 50.0 and e.dim == 3 + 3 + 2
    m = e(pd.DataFrame(dict(sex=[np.nan], localization=['acral'], age=[np.nan])))          # an unseen site has no column: all zeros
    assert m.shape == (1, e.dim) and m[0, -2:] == pytest.approx([0.5, 1.0]) and m[0, e.columns.index('sex_unknown')] == 1


def _lesions():
    n = np.random.default_rng(0).integers(1, 9, 40)
    return LesionSet(pd.DataFrame([dict(lesion_id=f'L{i:03d}', dx=CLASSES[i % 7]) for i, k in enumerate(n) for _ in range(k)]))


@pytest.mark.parametrize('mode', ['1-4', '1', 'all4'])
def test_step_sampler(mode):
    L = _lesions()
    steps = LesionStepSampler(L, mode, 16, 4, 0.5, seed=3).epoch(0)
    assert sum(len(s) for s in steps) in (len(L), len(L) - 1)                              # one epoch: one draw per training lesion
    for step in steps:
        assert sum(len(r) for _, r in step) <= 16
        for li, rows in step:
            top = min(L.n_photos[li], 4)
            assert len(set(rows)) == len(rows) and set(rows) <= set(L.groups[li])
            assert {'1': len(rows) == 1, 'all4': len(rows) == top, '1-4': 1 <= len(rows) <= top}[mode]


@published
@pytest.mark.parametrize('arm, name', [('main', 'Multi-photo model (main)'), ('base', 'Single-photo model'), ('nodrop', 'No photo dropout'),
                                       ('hamonly', 'HAM10000 only'), ('bcnonly', 'BCN20000 only')])
def test_steps_per_epoch_of_the_training_runs(arm, name):
    """The sampler gives the same steps as the original training script."""
    s = pd.read_csv(os.path.join(ROOT, 'splits', 'partB_splits.csv'))
    s = s[(s.split == 'train') & s.src.isin(ARMS[arm]['datasets'])].rename(columns={'lesion': 'lesion_id'})
    v = pd.read_csv(os.path.join(STATS, 'partBC_training_volume.csv')).query('arm == @name and seed == 0').iloc[0]
    L = LesionSet(s)
    assert len(L) == v.training_lesions and len(s) == v.training_photos
    q = LesionStepSampler(L, ARMS[arm]['k'], PART_B_RECIPE['photos_per_step'], PART_B_RECIPE['max_photos_per_lesion'], 0.5, seed=0)
    steps = [len(q.epoch(e)) for e in range(int(v.epochs_run))]
    assert np.mean(steps) == pytest.approx(v.steps_per_epoch, abs=0.6)


# ----------------------------------------------------------------------------- models and loss
def test_group_softmax_sums_to_one():
    g = torch.tensor([0, 0, 1, 1, 1, 2, 2])
    a = group_softmax(torch.randn(7), g, 3)
    assert torch.allclose(torch.zeros(3).index_add_(0, g, a), torch.ones(3))


def test_loss_terms():
    g, y = torch.tensor([0, 0, 1]), torch.tensor([1, 2])
    ce = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    ll, ph = torch.randn(2, 7), torch.randn(3, 7)
    base = multiphoto_loss(ph, ll, y, g, 0.0)
    assert base.item() == pytest.approx((ce(ll, y) + 0.5 * ce(ph, y[g])).item(), abs=1e-6)          # lesions and photos averaged separately
    assert multiphoto_loss(ph, ll, y, g, 0.5).item() > base.item()                                   # different photo predictions: KL > 0
    same = ph[:1].repeat(3, 1)
    assert multiphoto_loss(same, ll, y, g, 0.5).item() == pytest.approx(multiphoto_loss(same, ll, y, g, 0.0).item(), abs=1e-6)
    one = torch.tensor([0, 1, 2])                                                                    # one photo per lesion: no consistency term
    y3, l3 = torch.tensor([1, 2, 0]), torch.randn(3, 7)
    assert multiphoto_loss(ph, l3, y3, one, 0.5).item() == pytest.approx(multiphoto_loss(ph, l3, y3, one, 0.0).item(), abs=1e-6)


def test_multiphoto_model_shapes():
    m = MultiPhotoModel(pretrained=False, backbone='resnet10t', size=64).eval()
    assert m.att_V.out_features == 128
    g = torch.tensor([0, 0, 0, 1])
    photo, lesion, w = m(torch.rand(4, 3, 64, 64), g, 2)
    assert photo.shape == (4, 7) and lesion.shape == (2, 7) and w[3].item() == pytest.approx(1.0)


@published
def test_lesion_readouts_equal_the_published_files():
    """The read-outs computed from the published photo predictions are those of the published files."""
    z = np.load(os.path.join(PRED, 'main_s0_bcn_test.npz'), allow_pickle=True)
    L = LesionSet(pd.DataFrame(dict(lesion_id=[f'{i:05d}' for i in z['photo_lesion']], dx=[CLASSES[c] for c in z['y_photo']])))

    class Heads(torch.nn.Module):
        def heads(self, f, group, n):                                                                # f holds the published photo probabilities
            return f.log(), torch.zeros(n, 7), torch.ones(len(f))

    r = lesion_readouts(Heads(), torch.from_numpy(z['P_photo']), L, 'cpu')
    for k in ('P_avg', 'P_max', 'P_vote', 'P_first'):
        assert np.allclose(r[k], z[k], atol=1e-5), k

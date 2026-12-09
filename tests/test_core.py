"""Unit tests of the statistics, losses, samplers and split sizes. Run with:  python -m pytest tests -q"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.environ.setdefault('SKINLESION_STRICT_SPLITS', '1')
from skinlesion.config import CLASSES, SPLIT_A2  # noqa: E402
from skinlesion.data import LesionSet, LesionStepSampler, split_a2  # noqa: E402
from skinlesion.models import group_softmax, multiphoto_loss  # noqa: E402
from skinlesion.stats import ArmEval, LesionBootstrap, across_models, holm, paired_difference, welch_from_summary  # noqa: E402


def test_holm_known_values():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_smallest_possible_holm_p_in_the_paper_family():
    p = [2 / 10001] + [1.0] * 35                      # 36 comparisons, one with no resample on the other side of zero
    assert holm(p)[0] == pytest.approx(36 * 2 / 10001)


def test_sign_test_nine_of_nine():
    r = across_models([3.4, 4, 5, 5.5, 5.2, 6, 6.2, 6.6, 5.0])
    assert r['n_positive'] == 9 and r['sign_p'] == pytest.approx(0.0039, abs=1e-4)


def test_welch_matches_scipy():
    from scipy.stats import ttest_ind_from_stats
    r = welch_from_summary(90.88, 0.5, 5, 88.33, 0.8, 3)
    t = ttest_ind_from_stats(90.88, 0.5, 5, 88.33, 0.8, 3, equal_var=False)
    assert r['p'] == pytest.approx(t.pvalue)


def test_arm_eval_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 7, 300)
    pred = np.where(rng.random((3, 300)) < 0.7, y, rng.integers(0, 7, (3, 300)))
    bs = LesionBootstrap(300, n_boot=200, seed=0)
    e = ArmEval(bs, pred, y)
    assert e.point('acc') == pytest.approx(np.mean([accuracy_score(y, p) for p in pred]))
    assert e.point('macro_f1') == pytest.approx(np.mean([f1_score(y, p, average='macro') for p in pred]))
    lo, hi = e.ci('acc')
    assert lo < e.point('acc') < hi


def test_paired_difference_of_identical_arms_is_zero():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 7, 200)
    pred = np.where(rng.random((2, 200)) < 0.8, y, 0)
    bs = LesionBootstrap(200, n_boot=200, seed=0)
    e = ArmEval(bs, pred, y)
    d = paired_difference(e, e, 'acc')
    assert d['diff'] == 0 and d['lo'] == 0 and d['hi'] == 0 and d['p'] == 1.0


def test_group_softmax_sums_to_one():
    s = torch.randn(7)
    g = torch.tensor([0, 0, 1, 1, 1, 2, 2])
    a = group_softmax(s, g, 3)
    assert torch.allclose(torch.zeros(3).index_add_(0, g, a), torch.ones(3))


def test_loss_consistency_term():
    g = torch.tensor([0, 0, 1])
    y = torch.tensor([1, 2])
    same = torch.tensor([[2.0, 0, 0, 0, 0, 0, 0]] * 3)        # identical photo predictions: KL = 0
    ll = torch.randn(2, 7)
    assert multiphoto_loss(same, ll, y, g, 0.5).item() == pytest.approx(multiphoto_loss(same, ll, y, g, 0.0).item(), abs=1e-6)
    diff = torch.randn(3, 7)
    assert multiphoto_loss(diff, ll, y, g, 0.5).item() > multiphoto_loss(diff, ll, y, g, 0.0).item()


def _lesions():
    rng = np.random.default_rng(0)
    n = rng.integers(1, 9, 40)
    rows = [dict(lesion_id=f'L{i:03d}', dx=CLASSES[i % 7]) for i, k in enumerate(n) for _ in range(k)]
    return LesionSet(pd.DataFrame(rows))


@pytest.mark.parametrize('mode', ['1-4', '1', 'all4'])
def test_step_sampler(mode):
    L = _lesions()
    s = LesionStepSampler(L, mode, 16, 4, 0.5)
    steps = s.epoch(np.random.default_rng(0))
    assert len(steps) == s.steps_per_epoch
    for step in steps:
        assert sum(len(r) for _, r in step) <= 16
        for li, rows in step:
            assert len(set(rows)) == len(rows) and set(rows) <= set(L.groups[li])
            if mode == '1':
                assert len(rows) == 1
            if mode == 'all4':
                assert len(rows) == min(L.n_photos[li], 4)
            if mode == '1-4':
                assert 1 <= len(rows) <= min(L.n_photos[li], 4)


def test_one_photo_choice_is_fixed():
    L = _lesions()
    assert (L.one_photo_rows(0) == L.one_photo_rows(0)).all()
    assert all(r in g for r, g in zip(L.one_photo_rows(0), L.groups))


def test_split_a2_sizes_match_table_2():
    counts = dict(nv=6705, mel=1113, bkl=1099, bcc=514, akiec=327, vasc=142, df=115)
    dx = np.repeat(list(counts), list(counts.values()))
    ham = pd.DataFrame({'dx': dx, 'image_id': np.arange(len(dx))})
    out = split_a2(ham)                                 # asserts 7,010 / 1,502 / 1,503
    assert out.value_counts().to_dict() == SPLIT_A2['sizes']

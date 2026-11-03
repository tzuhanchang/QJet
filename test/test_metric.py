import numpy as np

from source.utils.metric import auc, rejection


def test_auc_limits():
    y = np.array([0, 0, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert abs(auc(y, np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-12


def test_auc_weights():
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.9, 0.8, 0.2])
    assert abs(auc(y, s) - 0.5) < 1e-12
    assert auc(y, s, w=np.array([1.0, 0.0, 1.0, 0.0])) == 1.0


def test_rejection():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(10_000, int), np.ones(10_000, int)]
    s = np.r_[rng.normal(0, 1, 10_000), rng.normal(2, 1, 10_000)]
    r50 = rejection(y, s, eff=0.5)
    # threshold at the signal median (2): background fraction above it is 1 - Phi(2) = 0.02275 -> 1/eps_b ~ 44
    assert 35 < r50 < 55
    assert rejection(y, s, eff=0.9) < r50

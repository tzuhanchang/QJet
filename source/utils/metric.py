import numpy as np

from sklearn.metrics import roc_auc_score, roc_curve


def auc(y, s, w=None) -> float:
    r"""Compute the area under the ROC curve.

    Args:
        y: binary labels, shape (B,).
        s: scores, shape (B,).
        w: optional sample weights, shape (B,).
    """
    return float(roc_auc_score(np.asarray(y), np.asarray(s, np.float64), sample_weight=w))


def rejection(y, s, eff: float = 0.5, w=None) -> float:
    r"""Compute the background rejection at a signal efficiency.

    Args:
        y: binary labels, shape (B,).
        s: scores, shape (B,).
        eff: signal efficiency.
        w: optional sample weights, shape (B,).
    """
    fpr, tpr, _ = roc_curve(np.asarray(y), np.asarray(s, np.float64), sample_weight=w)
    return float(1.0 / max(np.interp(eff, tpr, fpr), 1e-12))
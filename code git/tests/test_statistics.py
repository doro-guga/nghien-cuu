import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint

from tepvote.frozen_stats import (
    MODEL_NAMES, _metric_row, _ordered_groups, _paired_bootstrap,
    _roc_sensitivity, _weighted_statistics, _wilson,
)


def test_balanced_accuracy_uses_unrounded_rates():
    y = np.array([0] * 7 + [1] * 13)
    p = np.array([0.1] * 6 + [0.8] + [0.8] * 10 + [0.2] * 3)
    result = _metric_row(y, p, 0.5, "model", "fixed")
    assert result["BalAcc"] == pytest.approx(50 * (6 / 7 + 10 / 13))
    assert result["TN"] == 6 and result["TP"] == 10


@pytest.mark.parametrize("tn,n", [(210, 304), (35, 69), (0, 7), (7, 7)])
def test_wilson_matches_independent_implementation(tn, n):
    assert _wilson(tn, n) == pytest.approx(np.asarray(proportion_confint(tn, n, method="wilson")) * 100)


def test_integer_bootstrap_weights_preserve_tied_score_roc():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.5, 0.5, 0.5, 0.8, 0.8])
    indices = np.array([0, 0, 2, 3, 5, 5])
    weights = np.bincount(indices, minlength=len(y))[None, :]
    auc, sensitivity = _weighted_statistics(weights, _ordered_groups(y, p), 3, 3)
    assert auc[0] == pytest.approx(roc_auc_score(y[indices], p[indices]))
    for j, specificity in enumerate((0.90, 0.95)):
        assert sensitivity[0, j] == pytest.approx(_roc_sensitivity(y[indices], p[indices], specificity))


def test_bootstrap_uses_same_samples_for_all_models():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.5, 0.5, 0.5, 0.8, 0.8])
    auc, sensitivity = _paired_bootstrap(y, {name: p.copy() for name in MODEL_NAMES}, 23, 31, 42, None)
    assert auc.shape == (23, 4) and sensitivity.shape == (31, 4, 2)
    assert np.array_equal(auc, np.repeat(auc[:, :1], 4, axis=1))
    assert np.array_equal(sensitivity, np.repeat(sensitivity[:, :1, :], 4, axis=1))

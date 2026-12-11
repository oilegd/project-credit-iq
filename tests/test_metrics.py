"""Credit-risk metrics: Gini, KS, PSI, calibration slope/intercept, grouped bootstrap."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

from creditiq.models.evaluate import (
    bootstrap_ci,
    calibration_slope_intercept,
    gini,
    grouped_bootstrap_ci,
    ks_statistic,
    population_stability_index,
    risk_metrics,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def test_gini_reference_values():
    y = np.array([0, 0, 0, 1, 1])
    assert gini(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9])) == pytest.approx(1.0)
    assert gini(y, np.array([0.9, 0.8, 0.7, 0.2, 0.1])) == pytest.approx(-1.0)
    assert gini(y, np.full(5, 0.3)) == pytest.approx(0.0)
    # Hand count: 6 pairs, 5 concordant, 1 discordant -> AUC 5/6 -> Gini 2/3.
    assert gini(y, np.array([0.1, 0.2, 0.6, 0.5, 0.9])) == pytest.approx(2 / 3)


def test_ks_matches_two_sample_statistic():
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=5000) < 0.15).astype(int)
    p = _sigmoid(rng.normal(-2 + 1.2 * y, 1.0))
    reference = ks_2samp(p[y == 1], p[y == 0]).statistic
    assert ks_statistic(y, p) == pytest.approx(reference, abs=1e-9)
    assert ks_statistic(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1)


def test_psi_zero_for_same_sample_and_grows_with_shift():
    rng = np.random.default_rng(1)
    base = rng.normal(size=20000)
    assert population_stability_index(base, base) == pytest.approx(0.0, abs=1e-12)
    small = population_stability_index(base, rng.normal(0.1, 1, size=20000))
    large = population_stability_index(base, rng.normal(1.0, 1, size=20000))
    assert 0 < small < 0.1 < large


def test_psi_matches_hand_calculation():
    expected = np.array([1.0] * 50 + [2.0] * 50)
    actual = np.array([1.0] * 80 + [2.0] * 20)
    # Two bins split at the median: shares 0.5/0.5 against 0.8/0.2.
    by_hand = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert population_stability_index(expected, actual, n_bins=2) == pytest.approx(by_hand)


def test_psi_counts_missing_values_as_a_bin():
    rng = np.random.default_rng(2)
    base = rng.normal(size=10000)
    with_missing = base.copy()
    with_missing[:3000] = np.nan
    assert population_stability_index(base, with_missing) > 0.25
    assert np.isfinite(population_stability_index(base, with_missing))


@pytest.mark.parametrize(("intercept", "slope"), [(0.0, 1.0), (0.4, 0.6), (-0.3, 1.5)])
def test_calibration_regression_recovers_planted_values(intercept, slope):
    """Planted truth: outcomes drawn with a known recalibration of the model's log-odds."""
    rng = np.random.default_rng(3)
    logit_p = rng.normal(-2.5, 1.0, size=200_000)
    y = (rng.uniform(size=len(logit_p)) < _sigmoid(intercept + slope * logit_p)).astype(int)
    fit = calibration_slope_intercept(y, _sigmoid(logit_p))
    assert fit["slope"] == pytest.approx(slope, abs=0.03)
    assert fit["intercept"] == pytest.approx(intercept, abs=0.08)


def test_calibration_regression_matches_sklearn():
    rng = np.random.default_rng(4)
    logit_p = rng.normal(-2, 1.2, size=20000)
    y = (rng.uniform(size=len(logit_p)) < _sigmoid(0.2 + 0.8 * logit_p)).astype(int)
    fit = calibration_slope_intercept(y, _sigmoid(logit_p))
    ref = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(logit_p.reshape(-1, 1), y)
    assert fit["slope"] == pytest.approx(ref.coef_[0, 0], abs=1e-4)
    assert fit["intercept"] == pytest.approx(ref.intercept_[0], abs=1e-4)


def test_calibration_in_the_large_sign_and_degenerate_inputs():
    rng = np.random.default_rng(5)
    true_p = _sigmoid(rng.normal(-2, 1, size=100_000))
    y = (rng.uniform(size=len(true_p)) < true_p).astype(int)
    assert calibration_slope_intercept(y, true_p)["intercept_at_slope_1"] == pytest.approx(
        0, abs=0.03
    )
    # Halving the odds under-predicts, so the intercept correction is about +ln(2).
    halved = true_p / (2 - true_p)
    fit = calibration_slope_intercept(y, halved)
    assert fit["intercept_at_slope_1"] == pytest.approx(np.log(2), abs=0.03)
    assert fit["slope"] == pytest.approx(1.0, abs=0.03)
    constant = calibration_slope_intercept(y, np.full(len(y), 0.1))
    assert np.isnan(constant["slope"]) and np.isfinite(constant["intercept_at_slope_1"])
    assert np.isnan(calibration_slope_intercept(np.zeros(10), np.full(10, 0.2))["slope"])


def test_risk_metrics_keys_and_consistency():
    rng = np.random.default_rng(6)
    p = _sigmoid(rng.normal(-2, 1, size=20000))
    y = (rng.uniform(size=len(p)) < p).astype(int)
    m = risk_metrics(y, p)
    assert m["gini"] == pytest.approx(2 * m["roc_auc"] - 1)
    assert 0 < m["ks"] < 1 and m["n"] == len(y)
    assert m["calibration_slope"] == pytest.approx(1.0, abs=0.1)
    with pytest.raises(ValueError):
        risk_metrics(y, p * 2)


def test_grouped_bootstrap_is_wider_than_loan_bootstrap_under_a_month_effect():
    """Planted month effect: default odds shift by month, so months are not exchangeable."""
    rng = np.random.default_rng(7)
    n_groups, per_group = 12, 3000
    groups = np.repeat(np.arange(n_groups), per_group)
    month_effect = rng.normal(0, 0.5, size=n_groups)[groups]
    logit_p = rng.normal(-2.5, 1.0, size=len(groups))
    y = (rng.uniform(size=len(groups)) < _sigmoid(logit_p + month_effect)).astype(int)
    p = _sigmoid(logit_p)

    def brier(y_, p_):
        return float(np.mean((p_ - y_) ** 2))

    grouped = grouped_bootstrap_ci(y, p, groups, reps=200, seed=1, metrics={"brier": brier})
    by_loan = bootstrap_ci(y, p, reps=200, seed=1, metrics={"brier": brier})
    width_grouped = grouped["brier"]["upper"] - grouped["brier"]["lower"]
    width_loan = by_loan["brier"]["upper"] - by_loan["brier"]["lower"]
    assert width_grouped > 2 * width_loan
    assert grouped["brier"]["n_groups"] == n_groups
    assert grouped["brier"]["lower"] <= grouped["brier"]["point"] <= grouped["brier"]["upper"]
    again = grouped_bootstrap_ci(y, p, groups, reps=200, seed=1, metrics={"brier": brier})
    assert again == grouped
    with pytest.raises(ValueError):
        grouped_bootstrap_ci(y, p, groups[:-1])

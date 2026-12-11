"""Multinomial logit estimator: agreement with scikit-learn, standard errors, choice sets."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from creditiq.survival.mnlogit import fit_multinomial_logit

TRUE_COEF = np.array([[-1.0, 0.8, -0.5], [-2.0, -0.4, 0.9]])


def _draw(n: int, seed: int, available: np.ndarray | None = None):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    expo = np.exp(X @ TRUE_COEF.T)
    if available is not None:
        expo = expo * available
    probs = np.column_stack([np.ones(n), expo])
    probs = probs / probs.sum(axis=1, keepdims=True)
    y = (rng.uniform(size=n)[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)
    return X, y


def test_matches_sklearn_and_recovers_the_truth():
    X, y = _draw(40_000, seed=0)
    fit = fit_multinomial_logit(X, y)
    assert fit.converged
    ref = LogisticRegression(C=np.inf, tol=1e-10, max_iter=2000).fit(X[:, 1:], y)
    # scikit-learn uses a symmetric softmax; differences from class 0 are identified.
    ref_coef = np.column_stack([ref.intercept_, ref.coef_])
    assert np.allclose(fit.coef, ref_coef[1:] - ref_coef[0], atol=2e-4)
    assert (np.abs(fit.coef - TRUE_COEF) <= 4 * fit.se).all()
    assert np.allclose(fit.predict_proba(X).sum(axis=1), 1.0)
    assert np.allclose(fit.predict_proba(X), ref.predict_proba(X[:, 1:]), atol=1e-4)


def test_standard_errors_match_the_spread_across_samples():
    estimates = np.array([fit_multinomial_logit(*_draw(4000, seed=s)).coef for s in range(60)])
    reported = fit_multinomial_logit(*_draw(4000, seed=999)).se
    assert np.allclose(estimates.std(axis=0), reported, rtol=0.35)


def test_two_classes_reduce_to_logistic_regression():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(20_000), rng.normal(size=20_000)])
    y = (rng.uniform(size=len(X)) < 1 / (1 + np.exp(-(X @ np.array([-1.5, 0.7]))))).astype(int)
    fit = fit_multinomial_logit(X, y)
    ref = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(X[:, 1:], y)
    assert fit.coef[0] == pytest.approx([ref.intercept_[0], ref.coef_[0, 0]], abs=1e-4)


def test_choice_set_mask_removes_impossible_outcomes():
    n = 40_000
    rng = np.random.default_rng(2)
    available = np.column_stack([np.ones(n, dtype=bool), rng.uniform(size=n) < 0.6])
    X, y = _draw(n, seed=3, available=available)
    masked = fit_multinomial_logit(X, y, n_classes=3, available=available)
    assert (np.abs(masked.coef - TRUE_COEF) <= 4 * masked.se).all()
    assert (masked.predict_proba(X, available)[~available[:, 1], 2] == 0).all()
    # Without the mask the second class looks rarer than it is where it is possible.
    naive = fit_multinomial_logit(X, y, n_classes=3)
    assert naive.coef[1, 0] < TRUE_COEF[1, 0] - 4 * naive.se[1, 0]
    assert masked.loglik > naive.loglik


def test_a_fixed_coefficient_stays_zero_and_the_rest_reach_the_optimum():
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    X, y = _draw(30_000, seed=5)
    free = np.ones((2, 3), dtype=bool)
    free[1, 2] = False  # class 2 does not use the second covariate
    fit = fit_multinomial_logit(X, y, free=free)
    assert fit.converged and fit.coef[1, 2] == 0.0 and np.isnan(fit.se[1, 2])
    assert fit.cov.shape == (5, 5)

    def neg_loglik(theta: np.ndarray) -> float:
        coef = np.zeros((2, 3))
        coef[free] = theta
        logits = np.column_stack([np.zeros(len(X)), X @ coef.T])
        return float(-(logits[np.arange(len(y)), y] - logsumexp(logits, axis=1)).sum())

    direct = minimize(neg_loglik, np.zeros(5), method="BFGS", options={"gtol": 1e-6})
    assert np.allclose(fit.coef[free], direct.x, atol=1e-4)
    # A start at the optimum stays there.
    again = fit_multinomial_logit(X, y, free=free, init=fit.coef)
    assert np.allclose(again.coef, fit.coef, atol=1e-10) and again.n_iter <= 2


def test_an_offset_holds_a_column_at_a_known_coefficient():
    X, y = _draw(30_000, seed=7)
    whole = fit_multinomial_logit(X, y)
    # hold the second covariate at the full fit's coefficients through the offset: the other
    # coefficients stay at the full optimum, and the column itself is not estimated
    free = np.ones((2, 3), dtype=bool)
    free[:, 2] = False
    held = fit_multinomial_logit(X, y, free=free, offset=np.outer(X[:, 2], whole.coef[:, 2]))
    assert held.converged
    assert np.allclose(held.coef[:, :2], whole.coef[:, :2], atol=1e-6)
    assert (held.coef[:, 2] == 0.0).all() and np.isnan(held.se[:, 2]).all()
    assert held.loglik == pytest.approx(whole.loglik, abs=1e-6)
    with pytest.raises(ValueError, match="offset must have shape"):
        fit_multinomial_logit(X, y, offset=np.zeros((len(y), 3)))


def test_chunked_rows_give_the_same_fit(monkeypatch):
    import creditiq.survival.mnlogit as mn

    X, y = _draw(20_000, seed=6)
    whole = fit_multinomial_logit(X, y)
    monkeypatch.setattr(mn, "CHUNK_ROWS", 3_000)
    chunked = fit_multinomial_logit(X.astype("float32"), y)
    assert np.allclose(chunked.coef, whole.coef, atol=1e-5)
    assert np.allclose(chunked.se, whole.se, rtol=1e-4)


def test_invalid_inputs_raise():
    X, y = _draw(500, seed=4)
    with pytest.raises(ValueError, match="at least one observation"):
        fit_multinomial_logit(X, np.zeros(len(y), dtype=int), n_classes=3)
    with pytest.raises(ValueError, match="shape"):
        fit_multinomial_logit(X, y, available=np.ones((len(y), 3), dtype=bool))
    impossible = np.ones((len(y), 2), dtype=bool)
    impossible[y == 2, 1] = False
    with pytest.raises(ValueError, match="marked impossible"):
        fit_multinomial_logit(X, y, available=impossible)

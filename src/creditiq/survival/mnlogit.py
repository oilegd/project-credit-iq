"""Multinomial logit by maximum likelihood (Newton-Raphson), with standard errors.

Model for outcome ``y`` in ``{0, 1, ..., K-1}`` with class 0 as the reference:

    P(y = j | x) = exp(x . b_j) / (1 + sum_k exp(x . b_k)),   j = 1 .. K-1

On a loan-month panel with ``y`` = 0 (continue), 1 (default), 2 (prepayment) this is the
discrete-time competing-risks hazard model: the likelihood of the panel factorises into
one multinomial trial per loan-month, so an ordinary multinomial logit on the stacked
rows gives the maximum-likelihood estimate of the hazards.

Some outcomes are impossible in some rows: by definition a loan cannot prepay in its
last months (a payoff there counts as maturity). ``available`` removes such a class from
the choice set of a row, so its probability is exactly zero there. Leaving those rows
in as ordinary "did not prepay" observations biases the prepayment coefficients.

``free`` lets each class use its own subset of the columns of ``X`` (the other
coefficients are held at zero). Default and prepayment then get their own baseline
terms, each defined only in the months in which that outcome is possible. ``offset`` adds
a fixed part to each linear predictor, such as columns whose coefficients are known.

Rows are processed in chunks of ``CHUNK_ROWS`` so that a large panel never needs a
second full-size copy of ``X`` in memory; ``X`` may be stored as float32.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

CHUNK_ROWS = 1_000_000


@dataclass
class MultinomialLogitFit:
    coef: np.ndarray  # (K-1, p): row j-1 holds b_j; zero where the coefficient is not free
    se: np.ndarray  # (K-1, p): standard errors from the inverse observed information; NaN if fixed
    cov: np.ndarray  # covariance of the free coefficients, ordered class by class
    loglik: float
    n_obs: int
    n_iter: int
    converged: bool
    free: np.ndarray | None = None  # (K-1, p) mask of estimated coefficients; None = all

    def predict_proba(self, X: np.ndarray, available: np.ndarray | None = None) -> np.ndarray:
        """Class probabilities, shape ``(n, K)`` with the reference class first."""
        return _probabilities(X, self.coef, available)


def _chunks(n: int) -> Iterator[slice]:
    for start in range(0, n, CHUNK_ROWS):
        yield slice(start, min(n, start + CHUNK_ROWS))


def _rows(X: np.ndarray, s: slice) -> np.ndarray:
    return np.asarray(X[s], dtype="float64")


def _linear(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    eta = np.empty((X.shape[0], coef.shape[0]))
    for s in _chunks(X.shape[0]):
        eta[s] = _rows(X, s) @ coef.T
    return eta


def _probabilities(
    X: np.ndarray,
    coef: np.ndarray,
    available: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    eta = _linear(X, coef)
    if offset is not None:
        eta += offset
    if available is not None:
        # An impossible outcome must not set the shift: if its linear predictor were the
        # largest, every possible outcome would underflow to 0 / 0.
        eta = np.where(np.asarray(available) > 0, eta, -np.inf)
    shift = np.maximum(eta.max(axis=1, keepdims=True), 0.0)
    expo = np.exp(eta - shift)
    base = np.exp(-shift)
    denom = base + expo.sum(axis=1, keepdims=True)
    return np.concatenate([base / denom, expo / denom], axis=1)


def _gradient(X: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """``residual' X``, shape ``(K-1, p)``."""
    grad = np.zeros((residual.shape[1], X.shape[1]))
    for s in _chunks(X.shape[0]):
        grad += residual[s].T @ _rows(X, s)
    return grad


def _information(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Observed information: blocks ``X' diag(P_a (1[a=b] - P_b)) X``."""
    p, m = X.shape[1], P.shape[1] - 1
    info = np.zeros((m * p, m * p))
    for s in _chunks(X.shape[0]):
        Xs = _rows(X, s)
        for a in range(m):
            for b in range(a, m):
                w = P[s, a + 1] * ((a == b) - P[s, b + 1])
                info[a * p : (a + 1) * p, b * p : (b + 1) * p] += Xs.T @ (Xs * w[:, None])
    for a in range(m):
        for b in range(a, m):  # the diagonal blocks too, as the first version did
            info[b * p : (b + 1) * p, a * p : (a + 1) * p] = info[
                a * p : (a + 1) * p, b * p : (b + 1) * p
            ].T.copy()
    return info


def _loglik(P: np.ndarray, y: np.ndarray) -> float:
    return float(np.log(np.clip(P[np.arange(len(y)), y], 1e-300, None)).sum())


def fit_multinomial_logit(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int | None = None,
    available: np.ndarray | None = None,
    free: np.ndarray | None = None,
    init: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
    offset: np.ndarray | None = None,
) -> MultinomialLogitFit:
    """Fit by Newton-Raphson with step halving. ``X`` must contain its own intercept column
    (or a full set of baseline indicators).

    ``available`` is an optional boolean array of shape ``(n, K-1)``: entry ``[i, j-1]``
    says whether class ``j`` is possible in row ``i``. The reference class always is.
    ``free`` is an optional boolean array of shape ``(K-1, p)``: entry ``[j-1, c]`` says
    whether column ``c`` enters the linear predictor of class ``j``. ``init`` gives
    starting coefficients, shape ``(K-1, p)``. ``offset``, shape ``(n, K-1)``, is added to
    the linear predictors and not estimated. The fit's ``predict_proba`` does not add it.
    """
    X = np.asarray(X)
    if X.dtype not in (np.float32, np.float64):
        X = X.astype("float64")
    y = np.asarray(y).astype("int64")
    n, p = X.shape
    k = int(n_classes or (y.max() + 1))
    if y.min() < 0 or y.max() >= k:
        raise ValueError("y must take values in 0 .. n_classes - 1.")
    counts = np.bincount(y, minlength=k)
    if (counts == 0).any():
        raise ValueError(f"Every class needs at least one observation; counts: {counts}")

    onehot = np.zeros((n, k - 1))
    for j in range(1, k):
        onehot[:, j - 1] = y == j
    if available is not None:
        available = np.asarray(available, dtype=bool)
        if available.shape != (n, k - 1):
            raise ValueError(f"available must have shape {(n, k - 1)}.")
        if (onehot.astype(bool) & ~available).any():
            raise ValueError("An outcome was observed in a row where it is marked impossible.")
        available = available.astype("float64")
    mask = np.ones((k - 1, p), dtype=bool) if free is None else np.asarray(free, dtype=bool)
    if mask.shape != (k - 1, p):
        raise ValueError(f"free must have shape {(k - 1, p)}.")
    if offset is not None:
        offset = np.asarray(offset, dtype="float64")
        if offset.shape != (n, k - 1):
            raise ValueError(f"offset must have shape {(n, k - 1)}.")
    flat = mask.ravel()
    coef = np.zeros((k - 1, p)) if init is None else np.where(mask, init, 0.0).astype("float64")
    P = _probabilities(X, coef, available, offset)
    ll = _loglik(P, y)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007
        grad = _gradient(X, onehot - P[:, 1:]).ravel()[flat]
        info = _information(X, P)[np.ix_(flat, flat)]
        step = np.zeros(flat.size)
        step[flat] = np.linalg.solve(info, grad)
        step = step.reshape(k - 1, p)
        scale = 1.0
        while True:
            new_coef = coef + scale * step
            new_P = _probabilities(X, new_coef, available, offset)
            new_ll = _loglik(new_P, y)
            if new_ll >= ll - 1e-12 or scale < 1e-6:
                break
            scale /= 2.0
        done = abs(new_ll - ll) < tol * (1.0 + abs(ll)) and np.max(np.abs(scale * step)) < 1e-6
        coef, P, ll = new_coef, new_P, new_ll
        if done:
            converged = True
            break
    cov = np.linalg.inv(_information(X, P)[np.ix_(flat, flat)])
    se_free = np.sqrt(np.clip(np.diag(cov), 0, None))
    se = np.full(flat.size, np.nan)
    se[flat] = se_free
    return MultinomialLogitFit(
        coef=coef,
        se=se.reshape(k - 1, p),
        cov=cov,
        loglik=ll,
        n_obs=n,
        n_iter=it,
        converged=converged,
        free=None if free is None else mask,
    )

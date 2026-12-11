"""Gaussian copula for loans whose columns are of mixed types.

Each column ``X_j`` is a function of one standard normal variable, ``X_j = F_j^-1(Phi(Z_j))``,
where ``F_j`` is the column's marginal distribution and the vector ``Z`` is normal with unit
variances and correlation matrix ``R``. The marginals carry the shape of every column; ``R``
carries how the columns move together.

Two kinds of marginal:

* :class:`OrdinalMarginal` - a column of ordered levels, coded ``0 .. L-1``: counts, ordered
  categories, unordered categories put in an order, months. The levels cut the normal line at
  ``Phi^-1`` of their cumulative shares, so the share of every level is reproduced.
* :class:`ContinuousMarginal` - amounts and ratios: a grid of quantiles, read with linear
  interpolation and rounded to the column's unit. Values below the first quantile of the grid
  or above the last are not reproduced.

A missing value can be a level of its own at the bottom or the top of a column's order, for
example "nothing on file" above every number of months since a delinquency.

``R`` is estimated pair by pair. Both columns are cut into at most ``max_classes`` ordered
classes, and the correlation of the two normal variables behind them is the value that
maximises the likelihood of the two-way table of class counts, with the thresholds fixed at
those implied by the two margins: the two-step polychoric correlation (Olsson, 1979,
*Psychometrika* 44, 443-460). A continuous column cut into classes is an ordered column whose
thresholds are its quantiles, so the same estimator serves every pair. The cell probabilities
are rectangles of the bivariate normal distribution, computed with Owen's T function (Owen,
1956, *Annals of Mathematical Statistics* 27(4), 1075-1090). Pairwise estimates need not form
a positive definite matrix; eigenvalues below a floor are raised to it and the matrix is
rescaled to a unit diagonal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, ndtri, owens_t

RHO_BOUND = 0.999  # the likelihood is searched on [-RHO_BOUND, RHO_BOUND]
_TINY = 1e-300
_CELL_FLOOR = 1e-12  # cells of less mass are left out of a standard error (see polychoric)
_ZERO_SHIFT = 1e-12  # Owen's formula divides by the threshold; 0 is moved off by this much


# --- the bivariate normal distribution --------------------------------------------------------


def bvn_cdf(h: np.ndarray, k: np.ndarray, rho: float) -> np.ndarray:
    """``P(X <= h, Y <= k)`` for standard normals with correlation ``rho``, ``|rho| < 1``.

    Owen's formula: ``Phi2(h, k) = (Phi(h) + Phi(k)) / 2 - T(h, a_h) - T(k, a_k) - b``, with
    ``a_h = (k - rho h) / (h s)``, ``a_k = (h - rho k) / (k s)``, ``s = sqrt(1 - rho^2)`` and
    ``b = 1/2`` when ``h`` and ``k`` have opposite signs, else 0. ``h`` and ``k`` may be
    infinite.
    """
    h, k = np.broadcast_arrays(np.asarray(h, dtype="float64"), np.asarray(k, dtype="float64"))
    out = np.zeros(h.shape)
    low = (h == -np.inf) | (k == -np.inf)
    h_top = (h == np.inf) & ~low
    k_top = (k == np.inf) & ~low & ~h_top
    out[h_top] = ndtr(k[h_top])
    out[k_top] = ndtr(h[k_top])
    finite = ~(low | h_top | k_top)
    if finite.any():
        x = h[finite]
        y = k[finite]
        x = np.where(x == 0.0, _ZERO_SHIFT, x)
        y = np.where(y == 0.0, _ZERO_SHIFT, y)
        s = np.sqrt((1.0 - rho) * (1.0 + rho))
        value = (
            0.5 * (ndtr(x) + ndtr(y))
            - owens_t(x, (y - rho * x) / (x * s))
            - owens_t(y, (x - rho * y) / (y * s))
        )
        out[finite] = value - np.where(x * y < 0.0, 0.5, 0.0)
    return out


def bvn_pdf(h: np.ndarray, k: np.ndarray, rho: float) -> np.ndarray:
    """Density of the standard bivariate normal; zero where ``h`` or ``k`` is infinite."""
    h, k = np.broadcast_arrays(np.asarray(h, dtype="float64"), np.asarray(k, dtype="float64"))
    out = np.zeros(h.shape)
    finite = np.isfinite(h) & np.isfinite(k)
    det = (1.0 - rho) * (1.0 + rho)
    x, y = h[finite], k[finite]
    q = (x * x - 2.0 * rho * x * y + y * y) / det
    out[finite] = np.exp(-0.5 * q) / (2.0 * np.pi * np.sqrt(det))
    return out


def _rectangles(corner: np.ndarray) -> np.ndarray:
    """Cell masses from a function evaluated at every pair of thresholds."""
    return corner[1:, 1:] - corner[:-1, 1:] - corner[1:, :-1] + corner[:-1, :-1]


def cell_probabilities(tx: np.ndarray, ty: np.ndarray, rho: float) -> np.ndarray:
    """Probabilities of the cells between consecutive thresholds ``tx`` (rows) and ``ty``
    (columns); both run from ``-inf`` to ``+inf``."""
    return np.maximum(_rectangles(bvn_cdf(tx[:, None], ty[None, :], rho)), 0.0)


def thresholds(counts: np.ndarray) -> np.ndarray:
    """Normal thresholds of ordered classes with these counts, from ``-inf`` to ``+inf``."""
    counts = np.asarray(counts, dtype="float64")
    cum = np.cumsum(counts)[:-1] / counts.sum()
    return np.concatenate([[-np.inf], ndtri(cum), [np.inf]])


# --- the polychoric correlation ---------------------------------------------------------------


@dataclass(frozen=True)
class Polychoric:
    """Correlation of the normal variables behind a two-way table of ordered classes."""

    rho: float
    se: float  # from the Fisher information in rho, thresholds held fixed
    n: int


def polychoric(table: np.ndarray) -> Polychoric:
    """Two-step polychoric correlation of a two-way table of counts.

    The thresholds come from the margins; ``rho`` maximises the multinomial likelihood of the
    cells, whose probabilities are rectangles of the bivariate normal distribution. Its
    standard error is ``1 / sqrt(n sum_ij (d pi_ij / d rho)^2 / pi_ij)``; the derivative of a
    rectangle is the same combination of bivariate normal densities at its corners. A column
    with a single class has no correlation: ``rho`` is 0 and the standard error missing.
    """
    table = np.asarray(table, dtype="float64")
    n = int(round(table.sum()))
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    table = table[rows > 0][:, cols > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return Polychoric(0.0, float("nan"), n)
    tx, ty = thresholds(table.sum(axis=1)), thresholds(table.sum(axis=0))

    def negative_loglik(rho: float) -> float:
        return float(-(table * np.log(np.maximum(cell_probabilities(tx, ty, rho), _TINY))).sum())

    found = minimize_scalar(
        negative_loglik,
        bounds=(-RHO_BOUND, RHO_BOUND),
        method="bounded",
        options={"xatol": 1e-8},
    )
    rho = float(found.x)
    prob = cell_probabilities(tx, ty, rho)
    slope = _rectangles(bvn_pdf(tx[:, None], ty[None, :], rho))
    # A cell's mass is a difference of four probabilities near 1, so below _CELL_FLOOR it is
    # rounding: such a cell adds nothing it can be trusted for, and its tiny slope over a
    # mass of 0 would make the information unbounded.
    usable = prob > _CELL_FLOOR
    information = n * float((slope[usable] ** 2 / prob[usable]).sum())
    return Polychoric(rho, float(1.0 / np.sqrt(information)), n)


def ordered_classes(keys: np.ndarray, max_classes: int) -> np.ndarray:
    """Codes ``0 .. m-1`` (``m <= max_classes``) of ordered classes of about equal size.

    Equal keys share a class, so a value held by more than ``1 / max_classes`` of the loans is
    a class of its own. Keys must not be NaN: a missing value is placed at ``-inf`` or ``+inf``
    first.
    """
    keys = np.asarray(keys, dtype="float64")
    if np.isnan(keys).any():
        raise ValueError("Keys must not be NaN; place missing values at -inf or +inf.")
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    total = counts.sum()
    middle = (np.cumsum(counts) - counts / 2.0) / total
    cls = np.minimum((middle * max_classes).astype("int64"), max_classes - 1)
    _, cls = np.unique(cls, return_inverse=True)
    return cls[inverse]


def nearest_correlation(corr: np.ndarray, floor: float) -> tuple[np.ndarray, float]:
    """A positive definite correlation matrix near ``corr``, and ``corr``'s least eigenvalue.

    Eigenvalues below ``floor`` are raised to it and the matrix is rescaled to a unit
    diagonal. A matrix whose eigenvalues all reach the floor is returned unchanged.
    """
    corr = np.asarray(corr, dtype="float64")
    values, vectors = np.linalg.eigh(corr)
    least = float(values.min())
    if least >= floor:
        return corr.copy(), least
    fixed = (vectors * np.maximum(values, floor)) @ vectors.T
    scale = np.sqrt(np.diag(fixed))
    fixed = fixed / scale[:, None] / scale[None, :]
    np.fill_diagonal(fixed, 1.0)
    return fixed, least


# --- marginals --------------------------------------------------------------------------------


@dataclass
class OrdinalMarginal:
    """Shares of the levels ``0 .. L-1`` of an ordered column."""

    shares: np.ndarray

    @classmethod
    def fit(cls, codes: np.ndarray, n_levels: int) -> OrdinalMarginal:
        counts = np.bincount(np.asarray(codes, dtype="int64"), minlength=n_levels)
        return cls(counts / counts.sum())

    @property
    def n_levels(self) -> int:
        return len(self.shares)

    @property
    def cumulative(self) -> np.ndarray:
        return np.cumsum(self.shares)

    def from_uniform(self, u: np.ndarray) -> np.ndarray:
        """The level whose share of the unit interval holds each ``u``."""
        codes = np.searchsorted(self.cumulative, u, side="right")
        return np.minimum(codes, self.n_levels - 1)

    def bounds(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The part of the unit interval that maps to each level."""
        cum = self.cumulative
        upper = cum[codes]
        lower = np.concatenate([[0.0], cum[:-1]])[codes]
        return lower, upper

    def sort_keys(self, codes: np.ndarray) -> np.ndarray:
        return np.asarray(codes, dtype="float64")


@dataclass
class ContinuousMarginal:
    """Quantile grid of a continuous column, with missing values as a level at one end."""

    probs: np.ndarray
    quantiles: np.ndarray
    missing_share: float
    missing_at: str | None  # "bottom", "top" or None
    unit: float | None

    @classmethod
    def fit(
        cls,
        values: np.ndarray,
        points: int,
        missing_at: str | None = None,
        unit: float | None = None,
        min_tail: int = 0,
    ) -> ContinuousMarginal:
        """``points`` quantiles at probabilities ``(i - 0.5) / points``, ``i = 1 .. points``.

        With ``min_tail``, the quantiles are top- and bottom-coded at the ``min_tail``-th
        highest and lowest values, so at least ``min_tail`` loans lie at or beyond each end of
        what can be drawn (the middle value alone if there are too few loans for two ends)."""
        x = np.asarray(values, dtype="float64")
        missing = np.isnan(x)
        if missing.any() and missing_at not in ("bottom", "top"):
            raise ValueError("A column with missing values needs missing_at 'bottom' or 'top'.")
        present = np.sort(x[~missing])
        probs = (np.arange(points) + 0.5) / points
        quantiles = np.quantile(present, probs)
        if min_tail > 1 and present.size:
            k = min(min_tail, present.size)
            low, high = present[k - 1], present[-k]
            if present.size < min_tail or low > high:
                low = high = present[present.size // 2]
            quantiles = np.clip(quantiles, low, high)
        return cls(
            probs=probs,
            quantiles=quantiles,
            missing_share=float(missing.mean()),
            missing_at=missing_at,
            unit=unit,
        )

    def from_uniform(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype="float64")
        m = self.missing_share
        if self.missing_at == "bottom":
            missing, v = u < m, (u - m) / (1.0 - m)
        elif self.missing_at == "top":
            missing, v = u > 1.0 - m, u / (1.0 - m)
        else:
            missing, v = np.zeros(len(u), dtype=bool), u
        x = np.interp(v, self.probs, self.quantiles)
        if self.unit:
            decimals = max(0, int(-np.floor(np.log10(self.unit))))
            x = np.round(np.round(x / self.unit) * self.unit, decimals)
        return np.where(missing, np.nan, x)

    def sort_keys(self, values: np.ndarray) -> np.ndarray:
        """Values in the column's order: a missing value at ``-inf`` or ``+inf``."""
        x = np.asarray(values, dtype="float64")
        fill = -np.inf if self.missing_at == "bottom" else np.inf
        return np.where(np.isnan(x), fill, x)


Marginal = OrdinalMarginal | ContinuousMarginal


# --- the copula -------------------------------------------------------------------------------


@dataclass
class GaussianCopula:
    """Marginals and the correlation matrix of the normal variables behind them."""

    names: list[str]
    marginals: list[Marginal]
    corr: np.ndarray  # positive definite, used for sampling
    corr_pairwise: np.ndarray  # the pairwise estimates
    se: np.ndarray  # standard errors of the pairwise estimates (NaN on the diagonal)
    least_eigenvalue: float  # of the pairwise matrix
    n: int

    @classmethod
    def fit(
        cls,
        columns: Mapping[str, np.ndarray],
        marginals: Mapping[str, Marginal],
        max_classes: int,
        eigen_floor: float,
    ) -> GaussianCopula:
        """Correlations of every pair of ``columns`` (codes for an ordinal marginal, values for
        a continuous one), each cut into at most ``max_classes`` ordered classes."""
        names = list(columns)
        classes = [
            ordered_classes(marginals[name].sort_keys(columns[name]), max_classes) for name in names
        ]
        d = len(names)
        corr = np.eye(d)
        se = np.full((d, d), np.nan)
        for i in range(d):
            for j in range(i + 1, d):
                mi, mj = int(classes[i].max()) + 1, int(classes[j].max()) + 1
                table = np.bincount(classes[i] * mj + classes[j], minlength=mi * mj)
                est = polychoric(table.reshape(mi, mj))
                corr[i, j] = corr[j, i] = est.rho
                se[i, j] = se[j, i] = est.se
        fixed, least = nearest_correlation(corr, eigen_floor)
        return cls(
            names=names,
            marginals=[marginals[name] for name in names],
            corr=fixed,
            corr_pairwise=corr,
            se=se,
            least_eigenvalue=least,
            n=int(len(classes[0])),
        )

    def latent(
        self,
        rng: np.random.Generator,
        n: int | None = None,
        given: tuple[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Normal draws ``(rows, columns)``.

        With ``given = (name, codes)`` there is one row per code, and the ordinal column
        ``name`` takes exactly those levels: its normal variable is drawn within each level's
        interval and the others from their normal distribution given it.
        """
        d = len(self.names)
        if given is None:
            if n is None:
                raise ValueError("Give n or given.")
            return rng.standard_normal((n, d)) @ np.linalg.cholesky(self.corr).T
        name, codes = given
        g = self.names.index(name)
        marginal = self.marginals[g]
        if not isinstance(marginal, OrdinalMarginal):
            raise TypeError("Only an ordinal column can be given.")
        codes = np.asarray(codes, dtype="int64")
        lower, upper = marginal.bounds(codes)
        if (upper <= lower).any():
            raise ValueError(f"A level of '{name}' that is given has no share in the fit.")
        u = lower + rng.uniform(size=len(codes)) * (upper - lower)
        z_given = ndtri(np.clip(u, 1e-15, 1.0 - 1e-15))
        rest = [i for i in range(d) if i != g]
        load = self.corr[rest, g]
        cond = self.corr[np.ix_(rest, rest)] - np.outer(load, load)
        out = np.empty((len(codes), d))
        out[:, g] = z_given
        noise = rng.standard_normal((len(codes), d - 1)) @ np.linalg.cholesky(cond).T
        out[:, rest] = z_given[:, None] * load[None, :] + noise
        return out

    def transform(self, latent: np.ndarray) -> dict[str, np.ndarray]:
        """Column values (codes or numbers) of normal draws."""
        u = ndtr(latent)
        return {
            name: marginal.from_uniform(u[:, j])
            for j, (name, marginal) in enumerate(zip(self.names, self.marginals, strict=True))
        }

    def sample(
        self,
        rng: np.random.Generator,
        n: int | None = None,
        given: tuple[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        values = self.transform(self.latent(rng, n, given))
        if given is not None:
            values[given[0]] = np.asarray(given[1], dtype="int64")
        return values


def correlation_z(
    fitted: GaussianCopula, planted: np.ndarray, names: Sequence[str] | None = None
) -> np.ndarray:
    """``(estimate - planted) / standard error`` for every pair; NaN on the diagonal."""
    if names is not None and list(names) != fitted.names:
        raise ValueError("The two copulas hold different columns.")
    with np.errstate(invalid="ignore"):
        return (fitted.corr_pairwise - planted) / fitted.se


__all__ = [
    "RHO_BOUND",
    "ContinuousMarginal",
    "GaussianCopula",
    "Marginal",
    "OrdinalMarginal",
    "Polychoric",
    "bvn_cdf",
    "bvn_pdf",
    "cell_probabilities",
    "correlation_z",
    "nearest_correlation",
    "ordered_classes",
    "polychoric",
    "thresholds",
]

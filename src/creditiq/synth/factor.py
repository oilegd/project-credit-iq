"""Calendar factors (Stage 8): two ways to move every loan's monthly default hazard with the
calendar.

Stage 8 keeps the borrowers and changes the calendar. Each calendar month ``c`` gets one
number ``theta[c]``, and every loan's default hazard in that month is moved by it.
Prepayment, the loss given default and the borrower mix stay as they are.

``proportional``
    ``h' = theta * h``. Every loan's hazard is multiplied by the same number: the ranking of
    the loans never changes, and a riskier loan gains more default probability.

``one_factor``
    The single-factor model behind the Basel IRB risk weights (Vasicek, 2002; Basel
    Committee on Banking Supervision, 2005). A loan defaults within a year when a standard
    normal variable, partly common to all loans (the share is the asset correlation ``R``)
    and partly its own, falls below a threshold. Moving the common part by ``theta``
    standard deviations (positive: worse) moves each loan's one-year PD on the probit
    scale::

        G(PD') = G(PD) + sqrt(R / (1 - R)) * theta

    with ``G`` the inverse of the standard normal distribution function ``N``. The monthly
    hazard is turned into a one-year PD, ``1 - (1 - h)^12``, moved, and turned back. ``R``
    falls from 16% to 3% as the PD rises (the Basel function for other retail exposures),
    so the stress is spread differently over safe and risky loans than under the
    proportional rule.

``theta = 1`` (proportional) or ``0`` (one factor) leaves every hazard as it is
(:data:`NEUTRAL`).

:func:`fit_path` sets a path month by month: ``theta[c]`` is chosen so that the expected
default rate of the portfolio's exposure in month ``c`` is a target ratio times its rate with
the hazards unmoved. A loan's chance of still being on book depends on the months before, so
the months are solved in calendar order. :func:`estimate_path` recovers a path from observed
defaults instead; Stage 8 checks it on simulated loans with a planted path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

KINDS = ("proportional", "one_factor")
NEUTRAL = {"proportional": 1.0, "one_factor": 0.0}
# Search range of the one-factor theta, in standard deviations of the common factor.
THETA_RANGE = (-8.0, 8.0)


def retail_correlation(pd_one_year: np.ndarray) -> np.ndarray:
    """Asset correlation of "other retail exposures" in the Basel IRB formulas (Basel
    Committee on Banking Supervision, *An Explanatory Note on the Basel II IRB Risk Weight
    Functions*, July 2005, section 5.3)::

        R = 0.03 w + 0.16 (1 - w),   w = (1 - exp(-35 PD)) / (1 - exp(-35))
    """
    p = np.asarray(pd_one_year, dtype="float64")
    w = np.expm1(-35.0 * p) / np.expm1(-35.0)
    return 0.03 * w + 0.16 * (1.0 - w)


def shift_pd(pd_one_year: np.ndarray, theta: np.ndarray | float, correlation: np.ndarray):
    """One-year PD after the common factor moves by ``theta`` standard deviations::

        PD' = N( G(PD) + sqrt(R / (1 - R)) theta )

    If ``PD`` is the PD with the factor at its mean, ``N(G(p) / sqrt(1 - R))`` for an
    unconditional ``p``, this is Vasicek's conditional PD
    ``N((G(p) + sqrt(R) theta) / sqrt(1 - R))``, whose mean over a standard normal ``theta``
    is ``p``."""
    p = np.asarray(pd_one_year, dtype="float64")
    r = np.asarray(correlation, dtype="float64")
    with np.errstate(divide="ignore"):
        return ndtr(ndtri(p) + np.sqrt(r / (1.0 - r)) * theta)


def move(
    h: np.ndarray, theta: np.ndarray | float, kind: str, correlation: np.ndarray | None = None
) -> np.ndarray:
    """Monthly default hazards ``h`` moved by ``theta``; ``theta`` and ``correlation``
    broadcast against ``h``. The neutral ``theta`` returns ``h`` exactly."""
    h = np.asarray(h, dtype="float64")
    theta = np.asarray(theta, dtype="float64")
    if kind == "proportional":
        return np.where(theta == 1.0, h, h * theta)
    if kind != "one_factor":
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    if correlation is None:
        raise ValueError("The one-factor move needs each loan's asset correlation.")
    with np.errstate(divide="ignore"):
        year = -np.expm1(12.0 * np.log1p(-h))  # 1 - (1 - h)^12
        moved = shift_pd(year, theta, correlation)
        out = -np.expm1(np.log1p(-moved) / 12.0)  # 1 - (1 - PD')^(1/12)
    return np.where((theta == 0.0) | (h <= 0.0), h, out)


def calendar_index(issue_index: np.ndarray, months: int) -> np.ndarray:
    """Calendar month of each loan's months on book ``t = 1 .. months``: its issue month
    plus ``t``, counted from calendar month 0 (the simulator's convention)."""
    return np.asarray(issue_index, dtype="int64")[:, None] + np.arange(1, months + 1)[None, :]


def apply_path(
    h_d: np.ndarray,
    issue_index: np.ndarray,
    path: np.ndarray,
    kind: str,
    correlation: np.ndarray | None = None,
) -> np.ndarray:
    """Default hazards moved by ``path[c]`` in calendar month ``c``; months outside the path
    keep their hazards. ``correlation`` has one value per loan."""
    path = np.asarray(path, dtype="float64")
    cal = calendar_index(issue_index, h_d.shape[1])
    inside = (cal >= 0) & (cal < len(path))
    theta = np.where(inside, path[np.clip(cal, 0, len(path) - 1)], NEUTRAL[kind])
    corr = None if correlation is None else np.asarray(correlation, dtype="float64")[:, None]
    return move(h_d, theta, kind, corr)


@dataclass
class FittedPath:
    """A path set to target ratios, and the portfolio's rates per calendar month."""

    kind: str
    theta: np.ndarray  # per calendar month
    ratio: np.ndarray  # the target: the moved rate over the unmoved one
    base_rate: np.ndarray  # expected default rate of exposure, hazards unmoved
    rate: np.ndarray  # the same with the path
    base_exposure: np.ndarray  # expected balance on book at the start of the month, unmoved
    exposure: np.ndarray  # the same with the path


def _monthly_rates(
    h_d: np.ndarray,
    h_p: np.ndarray,
    balance: np.ndarray,
    ead: np.ndarray,
    cal: np.ndarray,
    n_cal: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Expected defaulted exposure and balance on book per calendar month."""
    after = np.cumprod(1.0 - h_d - h_p, axis=1)
    before = np.concatenate([np.ones((len(after), 1)), after[:, :-1]], axis=1)
    keep = (cal >= 0) & (cal < n_cal)
    defaulted = np.bincount(cal[keep], (before * h_d * ead)[keep], minlength=n_cal)
    on_book = np.bincount(cal[keep], (before * balance)[keep], minlength=n_cal)
    return defaulted, on_book


def fit_path(
    h_d: np.ndarray,
    h_p: np.ndarray,
    balance: np.ndarray,
    ead: np.ndarray,
    issue_index: np.ndarray,
    ratio: np.ndarray,
    kind: str,
    correlation: np.ndarray | None = None,
    xtol: float = 1e-12,
) -> FittedPath:
    """``theta[c]`` for calendar months ``c = 0 .. len(ratio) - 1``, solved in order, such that
    the expected default rate of exposure in month ``c``::

        rate(c) = sum S(t-1) h(t) EAD(t) / sum S(t-1) B(t-1)    over loans in month c

    is ``ratio[c]`` times its value with the hazards unmoved. ``S`` is the chance of still
    being on book under the hazards in force, ``B(t-1)`` the scheduled balance at the start of
    month ``t`` and ``EAD(t)`` the exposure of a default in month ``t``; ``h_d``, ``h_p``,
    ``balance`` and ``ead`` have one row per loan and one column per month on book. A month
    without any expected default keeps the neutral value."""
    ratio = np.asarray(ratio, dtype="float64")
    n, months = h_d.shape
    n_cal = len(ratio)
    cal = calendar_index(issue_index, months)
    base_def, base_book = _monthly_rates(h_d, h_p, balance, ead, cal, n_cal)
    with np.errstate(invalid="ignore", divide="ignore"):
        base_rate = np.where(base_book > 0, base_def / base_book, 0.0)
    corr = None if correlation is None else np.asarray(correlation, dtype="float64")
    theta = np.full(n_cal, NEUTRAL[kind])
    survival = np.ones(n)  # chance of being on book at the start of the current month
    rows = np.arange(n)
    issue = np.asarray(issue_index, dtype="int64")
    for c in range(n_cal):
        age = c - issue  # each loan's month on book in calendar month c (c = issue + t)
        live = (age >= 1) & (age <= months)
        if not live.any():
            continue
        col = age[live] - 1
        h = h_d[rows[live], col]
        s = survival[live]
        w = ead[rows[live], col]
        target = ratio[c] * base_rate[c] * float((s * balance[rows[live], col]).sum())
        weight = s * w
        if target > 0 and (weight * h).sum() > 0:
            if kind == "proportional":
                theta[c] = target / float((weight * h).sum())
            else:
                r = corr[live]

                def gap(x: float, h=h, r=r, weight=weight, target=target) -> float:
                    return float((weight * move(h, x, kind, r)).sum()) - target

                theta[c] = brentq(gap, *THETA_RANGE, xtol=xtol)
        moved = move(h, theta[c], kind, None if corr is None else corr[live])
        stay = 1.0 - moved - h_p[rows[live], col]
        if (stay < 0).any():
            raise ValueError(f"Calendar month {c}: the moved hazards leave no room for survival.")
        survival[live] = s * stay
    moved_all = apply_path(h_d, issue, theta, kind, corr)
    path_def, path_book = _monthly_rates(moved_all, h_p, balance, ead, cal, n_cal)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(path_book > 0, path_def / path_book, 0.0)
    return FittedPath(kind, theta, ratio, base_rate, rate, base_book, path_book)


@dataclass
class EstimatedPath:
    """A path recovered from observed defaults, per calendar month."""

    kind: str
    theta: np.ndarray
    se: np.ndarray  # standard error from the binomial variance of the defaults
    defaults: np.ndarray  # observed defaults
    expected_neutral: np.ndarray  # expected defaults with the hazards unmoved
    on_book: np.ndarray  # loans on book at the start of the month


def estimate_path(
    h_d: np.ndarray,
    issue_index: np.ndarray,
    on_book: np.ndarray,
    defaulted: np.ndarray,
    n_cal: int,
    kind: str,
    correlation: np.ndarray | None = None,
) -> EstimatedPath:
    """``theta[c]`` per calendar month from observed outcomes: the value at which the
    expected number of defaults of the loans on book in month ``c``, under the moved hazards,
    equals the number observed. ``on_book`` and ``defaulted`` are boolean, one row per loan
    and one column per month on book. The standard error is the binomial standard deviation of
    the defaults at the estimate over the slope of the expected defaults in ``theta``. A month
    without observed or expected defaults gets NaN."""
    months = h_d.shape[1]
    cal = calendar_index(issue_index, months)
    corr = None if correlation is None else np.asarray(correlation, dtype="float64")
    theta = np.full(n_cal, np.nan)
    se = np.full(n_cal, np.nan)
    keep = on_book & (cal >= 0) & (cal < n_cal)
    count = np.bincount(cal[keep], minlength=n_cal).astype("float64")
    observed = np.bincount(cal[keep & defaulted], minlength=n_cal).astype("float64")
    expected = np.bincount(cal[keep], h_d[keep], minlength=n_cal)
    loan = np.broadcast_to(np.arange(len(h_d))[:, None], h_d.shape)
    for c in range(n_cal):
        cell = keep & (cal == c)
        if observed[c] == 0 or expected[c] == 0:
            continue
        h = h_d[cell]
        r = None if corr is None else corr[loan[cell]]
        if kind == "proportional":
            theta[c] = observed[c] / expected[c]
            slope = expected[c]
        else:

            def gap(x: float, h=h, r=r, c=c) -> float:
                return float(move(h, x, kind, r).sum()) - observed[c]

            theta[c] = brentq(gap, *THETA_RANGE, xtol=1e-12)
            step = 1e-5
            slope = (
                float(move(h, theta[c] + step, kind, r).sum())
                - float(move(h, theta[c] - step, kind, r).sum())
            ) / (2 * step)
        p = move(h, theta[c], kind, r)
        se[c] = np.sqrt(float((p * (1.0 - p)).sum())) / slope
    return EstimatedPath(kind, theta, se, observed, expected, count)


__all__ = [
    "KINDS",
    "NEUTRAL",
    "EstimatedPath",
    "FittedPath",
    "apply_path",
    "calendar_index",
    "estimate_path",
    "fit_path",
    "move",
    "retail_correlation",
    "shift_pd",
]

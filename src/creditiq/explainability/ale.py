"""Accumulated local effects, partial dependence and ICE curves for any PD model.

Each function takes ``predict``, a function from a frame of raw inputs to probabilities,
so it applies to every model alike. Effects are measured on the log-odds of the
probability, the scale on which a logistic model is additive.

* Partial dependence sets one input to a value for every loan and averages the
  prediction. Where inputs are correlated it asks the model about loans that do not exist
  (an income of $20,000 with a revolving balance of $200,000).
* Individual conditional expectation (ICE) keeps the curve of each loan. If all centred
  curves have the same shape, the input acts additively; their spread measures how much
  its effect depends on the other inputs.
* Accumulated local effects (ALE) move each loan only within the small interval around
  its own value and add up the average local changes, so they never leave the data.
  Apley and Zhu (2020), "Visualizing the effects of predictor variables in black box
  supervised learning models", JRSS B 82(4).

A date input is handled on a monthly axis (months since year 0).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

Predict = Callable[[pd.DataFrame], np.ndarray]
EPS = 1e-9


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype="float64"), EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


def is_date(values: pd.Series) -> bool:
    return bool(pd.api.types.is_datetime64_any_dtype(values))


def to_axis(values: pd.Series) -> np.ndarray:
    """Numeric axis of an input: numbers as floats, dates as months since year 0."""
    if is_date(values):
        months = values.dt.year * 12 + values.dt.month - 1
        return months.astype("float64").to_numpy()
    return pd.to_numeric(values, errors="coerce").astype("float64").to_numpy()


def from_axis(template: pd.Series, axis: np.ndarray | float, index: pd.Index) -> pd.Series:
    """Axis values back in the input's own type (the first day of the month for dates)."""
    values = np.broadcast_to(np.asarray(axis, dtype="float64"), (len(index),))
    if is_date(template):
        months = np.round(values).astype("int64")
        stamps = pd.to_datetime(
            pd.DataFrame({"year": months // 12, "month": months % 12 + 1, "day": 1})
        )
        return pd.Series(stamps.to_numpy(), index=index).astype(template.dtype)
    return pd.Series(values.copy(), index=index, dtype="float64")


def set_column(frame: pd.DataFrame, column: str, value: np.ndarray | float | str) -> pd.DataFrame:
    """Copy of ``frame`` with ``column`` set to ``value`` (an axis value, or a level)."""
    out = frame.copy()
    template = frame[column]
    if isinstance(template.dtype, pd.CategoricalDtype):
        out[column] = pd.Categorical(
            np.full(len(frame), value, dtype=object), categories=template.cat.categories
        )
    elif template.dtype == object or pd.api.types.is_string_dtype(template.dtype):
        out[column] = pd.Series(np.full(len(frame), value, dtype=object), index=frame.index)
    else:
        out[column] = from_axis(template, value, frame.index)
    return out


def ale_edges(
    axis: np.ndarray, n_bins: int, upper_quantile: float = 1.0, lower_quantile: float = 0.0
) -> np.ndarray:
    """Bin edges between two quantiles: every value of an integer input with few values,
    otherwise quantiles (rounded to whole units for an integer input)."""
    v = axis[~np.isnan(axis)]
    lo, hi = np.quantile(v, [lower_quantile, upper_quantile])
    v = v[(v >= lo) & (v <= hi)]
    integral = bool(np.all(v == np.round(v)))
    values = np.unique(v)
    if integral and len(values) <= n_bins + 1:
        return values
    q = np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1))
    return np.unique(np.round(q)) if integral else np.unique(q)


@dataclass
class EffectCurve:
    """Centred effect of one input on the log-odds of the PD."""

    column: str
    kind: str  # "ale" or "pdp"
    grid: np.ndarray  # axis values (edges for ALE) or levels
    effect: np.ndarray  # centred log-odds at each grid point
    counts: np.ndarray  # loans per bin (ALE) or per level / nearest grid point (PDP)
    n_used: int
    n_missing: int

    @property
    def spread(self) -> float:
        """Largest minus smallest effect."""
        return float(self.effect.max() - self.effect.min())


def ale(predict: Predict, data: pd.DataFrame, column: str, edges: np.ndarray) -> EffectCurve:
    """First-order ALE of ``column`` on ``data``, with the given bin edges.

    A loan whose value lies in ``(edges[k-1], edges[k]]`` (the smallest value goes to the
    first bin) is moved to both edges; the bin's local effect is the mean difference in
    log-odds. Effects are accumulated from the lowest edge and centred so that their mean
    over the loans, each at the middle of its bin, is zero. Loans with a missing value or
    a value outside the edges are left out.
    """
    edges = np.asarray(edges, dtype="float64")
    if len(edges) < 2:
        raise ValueError(f"'{column}' needs at least two distinct edges.")
    axis = to_axis(data[column])
    ok = ~np.isnan(axis) & (axis >= edges[0]) & (axis <= edges[-1])
    part = data.loc[ok]
    k = np.clip(np.searchsorted(edges, axis[ok], side="left"), 1, len(edges) - 1)
    low = set_column(part, column, edges[k - 1])
    high = set_column(part, column, edges[k])
    scores = logit(predict(pd.concat([low, high], ignore_index=True)))
    diff = scores[len(part) :] - scores[: len(part)]
    n_bins = len(edges) - 1
    counts = np.bincount(k - 1, minlength=n_bins)
    sums = np.bincount(k - 1, weights=diff, minlength=n_bins)
    local = np.divide(sums, counts, out=np.zeros(n_bins), where=counts > 0)
    effect = np.concatenate([[0.0], np.cumsum(local)])
    middle = (effect[:-1] + effect[1:]) / 2.0
    effect -= float((middle * counts).sum() / counts.sum())
    return EffectCurve(
        column, "ale", edges, effect, counts, int(ok.sum()), int(np.isnan(axis).sum())
    )


@dataclass
class IceCurves:
    """Partial dependence with the individual curves it averages."""

    pdp: EffectCurve
    ice: np.ndarray  # (loans, grid points), log-odds, not centred

    def _centred(self) -> tuple[np.ndarray, np.ndarray]:
        """Each loan's curve minus its own mean over the grid, and their average."""
        centred = self.ice - self.ice.mean(axis=1, keepdims=True)
        return centred, centred.mean(axis=0)

    def average_size(self) -> float:
        """Root mean square of the centred average curve over the grid points (log-odds)."""
        _, average = self._centred()
        return float(np.sqrt(np.mean(average**2)))

    def spread(self) -> float:
        """Root mean square distance of the centred individual curves from their average
        (log-odds). Zero when the input acts additively on the log-odds.

        An absolute measure: a ratio to the average curve's size would blow up for an
        input the model barely uses."""
        centred, average = self._centred()
        return float(np.sqrt(np.mean((centred - average) ** 2)))


def partial_dependence(
    predict: Predict,
    data: pd.DataFrame,
    column: str,
    grid: Sequence[float] | Sequence[str],
) -> IceCurves:
    """Partial dependence and ICE of ``column`` at ``grid`` (axis values, or levels of a
    categorical input), centred on the loans' own distribution over the grid."""
    template = data[column]
    categorical = isinstance(template.dtype, pd.CategoricalDtype) or not (
        pd.api.types.is_numeric_dtype(template) or is_date(template)
    )
    n = len(data)
    frames = [set_column(data, column, g) for g in grid]
    scores = logit(predict(pd.concat(frames, ignore_index=True)))
    ice = scores.reshape(len(grid), n).T
    if categorical:
        own = template.astype("string")
        counts = np.array([int((own == str(g)).fillna(False).sum()) for g in grid])
        n_missing = int(template.isna().sum())
    else:
        axis = to_axis(template)
        known = ~np.isnan(axis)
        grid_axis = np.asarray(grid, dtype="float64")
        nearest = np.abs(axis[known][:, None] - grid_axis[None, :]).argmin(axis=1)
        counts = np.bincount(nearest, minlength=len(grid))
        n_missing = int((~known).sum())
    average = ice.mean(axis=0)
    weights = counts if counts.sum() > 0 else np.ones(len(grid))
    effect = average - float((average * weights).sum() / weights.sum())
    curve = EffectCurve(
        column,
        "pdp",
        np.asarray(grid, dtype=object if categorical else "float64"),
        effect,
        counts,
        n,
        n_missing,
    )
    return IceCurves(curve, ice)


def wrong_way_share(curve: EffectCurve, direction: int) -> float:
    """Share of steps between neighbouring grid points that move against ``direction``
    (+1: may not fall, -1: may not rise), weighted by loans per bin for an ALE curve."""
    steps = np.diff(curve.effect)
    wrong = steps < -1e-12 if direction > 0 else steps > 1e-12
    if curve.kind == "ale":
        return float((wrong * curve.counts).sum() / curve.counts.sum())
    return float(wrong.mean())


__all__ = [
    "EffectCurve",
    "IceCurves",
    "Predict",
    "ale",
    "ale_edges",
    "from_axis",
    "is_date",
    "logit",
    "partial_dependence",
    "set_column",
    "to_axis",
    "wrong_way_share",
]

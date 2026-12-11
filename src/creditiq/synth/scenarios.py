"""Volatile years (Stage 8): calendars anchored to published loss series.

A scenario keeps the loans of a portfolio and moves their issue months into another year.
Each calendar month then gets a target: the ratio of a published loss rate in its quarter to
the rate's mean over the calm base years (2012-2014). :mod:`creditiq.synth.factor` turns the
targets into moved default hazards.

Every figure produced from a scenario is SYNTHETIC: it is what the portfolio would have done
if these loans had met that year, under the assumptions of the generator.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    """One calendar for the portfolio: ``first_issue`` is where its first issue month goes."""

    name: str
    label: str
    first_issue: pd.Period  # monthly

    @classmethod
    def from_config(cls, name: str, entry: Mapping[str, Any]) -> Scenario:
        return cls(name, str(entry["label"]), pd.Period(str(entry["first_issue"]), freq="M"))


def read_quarterly_series(path: Path) -> pd.Series:
    """A quarterly series saved from FRED as CSV (``observation_date`` and one value column):
    values by quarter, missing values dropped."""
    frame = pd.read_csv(path, dtype=str)
    if frame.shape[1] != 2 or frame.columns[0] != "observation_date":
        raise ValueError(f"{path.name}: expected the columns observation_date and one series.")
    dates = pd.to_datetime(frame["observation_date"], format="%Y-%m-%d")
    values = pd.to_numeric(frame.iloc[:, 1], errors="coerce").to_numpy()
    out = pd.Series(values, index=pd.PeriodIndex(dates, freq="Q"), name=frame.columns[1])
    if out.index.has_duplicates:
        raise ValueError(f"{path.name}: a quarter appears twice.")
    return out.dropna().sort_index()


def ratio_to_base(series: pd.Series, base_years: tuple[int, int]) -> tuple[pd.Series, float]:
    """The series over its mean in the base years (all their quarters), and that mean."""
    first, last = base_years
    base = series[(series.index.year >= first) & (series.index.year <= last)]
    if len(base) != 4 * (last - first + 1):
        raise ValueError(f"{series.name}: base years {first}-{last} are not complete.")
    mean = float(base.mean())
    return series / mean, mean


def monthly_ratio(ratio: pd.Series, first: pd.Period, n_months: int) -> np.ndarray:
    """The ratio of the quarter of each calendar month ``first .. first + n_months - 1``."""
    quarters = pd.period_range(first, periods=n_months, freq="M").asfreq("Q")
    out = ratio.reindex(quarters)
    if out.isna().any():
        gap = sorted({str(q) for q in quarters[out.isna().to_numpy()]})
        raise ValueError(f"{ratio.name}: no value for quarters {gap}.")
    return out.to_numpy(dtype="float64")


def months_from_first(issue: pd.PeriodIndex) -> np.ndarray:
    """Each loan's issue month as months after the earliest one: its calendar index, from 0.
    A scenario puts calendar month 0 at its ``first_issue``."""
    start = issue.min()
    return np.asarray((issue.year - start.year) * 12 + (issue.month - start.month), dtype="int64")


def expected_gini(score: np.ndarray, prob: np.ndarray) -> float:
    """Gini of ``score`` against outcomes drawn as independent Bernoulli(``prob``): twice the
    ratio of the expected concordant pairs to the expected pairs of a default and a
    non-default, minus one (ties count one half)::

        AUC = sum_{i != j} p_i (1 - p_j) [s_i > s_j]  /  sum_{i != j} p_i (1 - p_j)

    With 0/1 probabilities it is the ordinary Gini of the score."""
    s = np.asarray(score, dtype="float64")
    p = np.asarray(prob, dtype="float64")
    if s.shape != p.shape or np.isnan(s).any() or np.isnan(p).any():
        raise ValueError("score and prob must be equal-length arrays without NaN.")
    order = np.argsort(s, kind="stable")
    s, p = s[order], p[order]
    q = 1.0 - p
    # Groups of tied scores: for each loan, the weight 1 - p of the loans scored below it and
    # of the other loans in its own group.
    start = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    group = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(s)]))
    q_group = np.bincount(group, q)
    below = np.r_[0.0, np.cumsum(q_group)[:-1]][group]
    tied = q_group[group] - q
    concordant = float((p * (below + 0.5 * tied)).sum())
    pairs = float(p.sum() * q.sum() - (p * q).sum())
    if pairs <= 0:
        raise ValueError("No pair of a default and a non-default can be expected.")
    return 2.0 * concordant / pairs - 1.0


__all__ = [
    "Scenario",
    "expected_gini",
    "monthly_ratio",
    "months_from_first",
    "ratio_to_base",
    "read_quarterly_series",
]

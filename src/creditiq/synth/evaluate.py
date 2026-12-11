"""How close the twin is to the real loans, and how far from any one of them.

Fidelity

* Column by column. A number: the Kolmogorov-Smirnov distance between the two distributions
  of the values present, or the gap between the shares missing if that is larger. A category:
  the total variation distance, half the sum of the absolute differences of the shares.
* Pairs of columns. Spearman's rank correlation of every pair, each column in its copula
  order (a missing value at its end); and, for the unordered columns with more than two
  levels, Cramer's V with every other column cut into ten classes, which needs no order.
* Missing values: the shares of the combinations of columns that are missing together.

Privacy

* Exact copies: twin loans equal to a fitting loan in every column the copula makes.
* Distance to the closest record. Each ordered column is put on the scale of its distribution
  among the fitting loans (the share of them below the value, ties counted as half); each
  unordered column becomes 0/1 indicators scaled so that a mismatch adds 1 to the squared
  distance. The distance of a loan to the fitting loans is the Euclidean distance to the
  nearest one. Real loans held out of the fit are the yardstick: their distances show how
  close a new real loan comes to the fitting loans without any copying.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

from creditiq.synth.copula import ordered_classes

MISSING = "<missing>"


# --- one column at a time ---------------------------------------------------------------------


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Largest gap between the two empirical distribution functions (values present)."""
    a = np.sort(a[~np.isnan(a)])
    b = np.sort(b[~np.isnan(b)])
    grid = np.union1d(a, b)
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.abs(fa - fb).max())


def _shares(values: pd.Series) -> pd.Series:
    s = values.astype(object).where(values.notna(), MISSING).astype(str)
    return s.value_counts(normalize=True)


def tv_distance(a: pd.Series, b: pd.Series) -> float:
    """Half the sum of the absolute differences of the shares of each level."""
    pa, pb = _shares(a), _shares(b)
    idx = pa.index.union(pb.index)
    return 0.5 * float(
        (pa.reindex(idx, fill_value=0.0) - pb.reindex(idx, fill_value=0.0)).abs().sum()
    )


def column_distance(real: pd.Series, twin: pd.Series, numeric: bool) -> dict[str, Any]:
    if not numeric:
        return {"distance": tv_distance(real, twin), "kind": "category"}
    a = pd.to_numeric(real, errors="coerce").to_numpy("float64")
    b = pd.to_numeric(twin, errors="coerce").to_numpy("float64")
    ks = ks_distance(a, b)
    gap = abs(float(np.isnan(a).mean() - np.isnan(b).mean()))
    return {
        "distance": max(ks, gap),
        "kind": "number",
        "ks": ks,
        "missing_gap": gap,
        "real_missing": float(np.isnan(a).mean()),
        "twin_missing": float(np.isnan(b).mean()),
        "real_median": float(np.nanmedian(a)),
        "twin_median": float(np.nanmedian(b)),
        "real_mean": float(np.nanmean(a)),
        "twin_mean": float(np.nanmean(b)),
    }


# --- pairs of columns -------------------------------------------------------------------------


def spearman(keys: np.ndarray) -> np.ndarray:
    """Spearman correlation matrix of the columns of ``keys`` (ties share their mean rank)."""
    ranks = rankdata(keys, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(ranks, rowvar=False)


def cramers_v(x: np.ndarray, y: np.ndarray) -> float:
    """Cramer's V of two coded columns: ``sqrt(chi2 / (n (min(r, c) - 1)))``."""
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    r, c = int(xi.max()) + 1, int(yi.max()) + 1
    k = min(r, c) - 1
    if k == 0:
        return 0.0
    table = np.bincount(xi * c + yi, minlength=r * c).reshape(r, c).astype("float64")
    n = table.sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    chi2 = float(((table - expected) ** 2 / expected).sum())
    return float(np.sqrt(chi2 / (n * k)))


def association_gaps(
    real: np.ndarray,
    twin: np.ndarray,
    names: Sequence[str],
    nominal: Sequence[str],
    classes: int,
    top: int = 10,
) -> dict[str, Any]:
    """Spearman correlations and Cramer's V of real and twin loans, pair by pair."""
    names = list(names)
    s_real, s_twin = spearman(real), spearman(twin)
    iu = np.triu_indices(len(names), 1)
    gaps = np.abs(s_real - s_twin)[iu]
    order = np.argsort(-np.nan_to_num(gaps, nan=-1.0))
    spearman_rows = [
        {
            "a": names[iu[0][k]],
            "b": names[iu[1][k]],
            "real": float(s_real[iu][k]),
            "twin": float(s_twin[iu][k]),
            "gap": float(gaps[k]),
        }
        for k in order[:top]
    ]

    def coded(keys: np.ndarray, j: int) -> np.ndarray:
        if names[j] in nominal:
            return keys[:, j]
        return ordered_classes(keys[:, j], classes)

    v_rows = []
    for i, name in enumerate(names):
        if name not in nominal:
            continue
        for j in range(len(names)):
            if j == i or (names[j] in nominal and j < i):
                continue
            v_real = cramers_v(real[:, i], coded(real, j))
            v_twin = cramers_v(twin[:, i], coded(twin, j))
            v_rows.append(
                {
                    "a": name,
                    "b": names[j],
                    "real": v_real,
                    "twin": v_twin,
                    "gap": abs(v_real - v_twin),
                }
            )
    v_rows.sort(key=lambda r: -r["gap"])
    return {
        "spearman_max_gap": float(np.nanmax(gaps)),
        "spearman_mean_gap": float(np.nanmean(gaps)),
        "spearman_worst": spearman_rows,
        "spearman_real": s_real.tolist(),
        "spearman_twin": s_twin.tolist(),
        "cramers_v_max_gap": float(max((r["gap"] for r in v_rows), default=0.0)),
        "cramers_v_mean_gap": float(np.mean([r["gap"] for r in v_rows])) if v_rows else 0.0,
        "cramers_v_worst": v_rows[:top],
    }


def missing_patterns(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Share of loans with each combination of missing columns ("none" if none)."""
    flags = frame[list(columns)].isna().to_numpy()
    code = (flags * (1 << np.arange(len(columns)))).sum(axis=1)
    shares = pd.Series(code).value_counts(normalize=True)
    labels = {
        c: " + ".join(name for k, name in enumerate(columns) if c >> k & 1) or "none"
        for c in shares.index
    }
    return shares.rename(index=labels)


def pattern_distance(real: pd.Series, twin: pd.Series) -> tuple[float, list[dict[str, Any]]]:
    idx = real.index.union(twin.index)
    a, b = real.reindex(idx, fill_value=0.0), twin.reindex(idx, fill_value=0.0)
    rows = [
        {"pattern": str(p), "real": float(a[p]), "twin": float(b[p])}
        for p in sorted(idx, key=lambda p: -float(a[p]))
    ]
    return 0.5 * float((a - b).abs().sum()), rows


# --- privacy ----------------------------------------------------------------------------------


@dataclass
class DistanceSpace:
    """Ordered columns on the scale of their distribution among the reference loans; unordered
    columns as indicators scaled so that a mismatch adds 1 to the squared distance."""

    ordered: list[str]
    sorted_reference: list[np.ndarray]
    missing_at: dict[str, str]
    categories: dict[str, list[str]]

    @classmethod
    def fit(
        cls,
        reference: pd.DataFrame,
        ordered: Sequence[str],
        unordered: Sequence[str],
        missing_at: Mapping[str, str],
    ) -> DistanceSpace:
        space = cls(list(ordered), [], dict(missing_at), {})
        space.sorted_reference = [np.sort(space._keys(reference, c)) for c in space.ordered]
        space.categories = {
            c: sorted(
                reference[c]
                .astype(object)
                .where(reference[c].notna(), MISSING)
                .astype(str)
                .unique()
            )
            for c in unordered
        }
        return space

    def _keys(self, frame: pd.DataFrame, column: str) -> np.ndarray:
        x = pd.to_numeric(frame[column], errors="coerce").to_numpy("float64")
        fill = -np.inf if self.missing_at.get(column) == "bottom" else np.inf
        return np.where(np.isnan(x), fill, x)

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        blocks = []
        for column, ref in zip(self.ordered, self.sorted_reference, strict=True):
            keys = self._keys(frame, column)
            below = np.searchsorted(ref, keys, side="left")
            at_or_below = np.searchsorted(ref, keys, side="right")
            blocks.append(((below + at_or_below) / (2.0 * len(ref)))[:, None])
        for column, levels in self.categories.items():
            s = frame[column].astype(object).where(frame[column].notna(), MISSING).astype(str)
            onehot = (s.to_numpy()[:, None] == np.array(levels)[None, :]).astype("float64")
            blocks.append(onehot / np.sqrt(2.0))
        return np.hstack(blocks)


def nearest_distances(query: np.ndarray, reference: np.ndarray, chunk: int = 128) -> np.ndarray:
    """Euclidean distance from each query row to its nearest reference row.

    The nearest row is found from |q|^2 + |r|^2 - 2 q.r, whose rounding can leave a small
    positive value where the distance is zero; the distance to that row is then computed
    directly, so a query equal to a reference row gets exactly 0.
    """
    reference = np.ascontiguousarray(reference, dtype="float64")
    ref_sq = (reference**2).sum(axis=1)
    out = np.empty(len(query))
    for start in range(0, len(query), chunk):
        q = np.asarray(query[start : start + chunk], dtype="float64")
        d2 = (q**2).sum(axis=1)[:, None] + ref_sq[None, :] - 2.0 * (q @ reference.T)
        nearest = reference[d2.argmin(axis=1)]
        out[start : start + chunk] = np.sqrt(((q - nearest) ** 2).sum(axis=1))
    return out


def exact_matches(query: pd.DataFrame, reference: pd.DataFrame) -> int:
    """Number of query rows equal to some reference row in every column (missing = missing)."""
    keys = list(query.columns)
    left = query.reset_index(drop=True).reset_index(names="_row")
    found = left.merge(reference[keys].drop_duplicates(), on=keys, how="inner")
    return int(found["_row"].nunique())


def family_z_limit(n_tests: int, family_error: float, floor: float) -> float:
    """Limit on the largest of ``n_tests`` distances in standard errors: the larger of
    ``floor`` and the Bonferroni bound, the ``z`` with ``2 n P(Z > z) = family_error``. If
    every estimate were right and normal, the largest would exceed the bound with
    probability ``family_error`` at most."""
    return max(float(floor), float(-ndtri(family_error / (2.0 * n_tests))))


__all__ = [
    "DistanceSpace",
    "association_gaps",
    "column_distance",
    "cramers_v",
    "exact_matches",
    "family_z_limit",
    "ks_distance",
    "missing_patterns",
    "nearest_distances",
    "pattern_distance",
    "spearman",
    "tv_distance",
]

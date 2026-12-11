"""Weight-of-evidence scorecard: monotone bins, information value, logit, points.

The scorecard is the simplest of the Stage 2 PD models and the one a credit committee
can read line by line:

1. Each feature is cut into a few bins whose default rate moves in one direction
   (pool-adjacent-violators on fine quantile bins). Missing values get a bin of their
   own when there are enough of them.
2. Each bin is replaced by its weight of evidence,
   ``WoE = ln(share of non-defaults in the bin / share of defaults in the bin)``,
   so a positive value means "safer than the portfolio".
3. A logistic regression of default on the WoE values is fitted with statsmodels, which
   gives standard errors and Wald tests. Every coefficient must be negative (a safer bin
   lowers the default odds); features that come out with the wrong sign or without
   significance are removed one at a time and the removal is recorded.
4. The fitted log-odds are rescaled into points: a fixed number of points doubles the
   odds of repayment.

Binning, WoE values and the regression use the training split only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from creditiq.features.build_features import (
    FeatureSpec,
    engineer_features,
    engineered_column_groups,
)

MISSING_LABEL = "missing"
OTHER_LABEL = "other levels"
# Added to the count of defaults and non-defaults of a bin before taking the logarithm,
# so a bin without defaults does not produce an infinite weight of evidence.
SMOOTHING = 0.5


def weight_of_evidence(
    good: np.ndarray, bad: np.ndarray, total_good: float, total_bad: float
) -> np.ndarray:
    """``ln(share of goods / share of bads)`` per bin, with half-count smoothing."""
    good = np.asarray(good, dtype="float64")
    bad = np.asarray(bad, dtype="float64")
    return np.log(((good + SMOOTHING) / total_good) / ((bad + SMOOTHING) / total_bad))


def information_value(
    good: np.ndarray, bad: np.ndarray, total_good: float, total_bad: float
) -> np.ndarray:
    """Contribution of each bin to the information value of a feature."""
    good = np.asarray(good, dtype="float64")
    bad = np.asarray(bad, dtype="float64")
    woe = weight_of_evidence(good, bad, total_good, total_bad)
    return (good / total_good - bad / total_bad) * woe


def _rate(block: list[Any]) -> float:
    return block[0] / block[1]


def _iv_of_blocks(blocks: list[list[Any]], total_good: float, total_bad: float) -> float:
    bad = np.array([b[0] for b in blocks], dtype="float64")
    n = np.array([b[1] for b in blocks], dtype="float64")
    return float(information_value(n - bad, bad, total_good, total_bad).sum())


def monotone_blocks(
    bad: np.ndarray,
    n: np.ndarray,
    direction: int,
    min_count: float,
    max_bins: int,
    total_good: float,
    total_bad: float,
) -> list[list[int]]:
    """Group ordered fine bins so the default rate is strictly monotone.

    ``direction`` +1 asks for a default rate that rises along the bins, -1 for one that
    falls. Returns the fine-bin positions of each final bin, in order.

    Three passes: pool adjacent violators; merge any bin smaller than ``min_count`` into
    the neighbour with the closer default rate; while more than ``max_bins`` remain,
    merge the adjacent pair whose merger loses the least information value. Merging
    neighbours of a monotone sequence keeps it monotone.
    """
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    blocks: list[list[Any]] = []
    for i, (b, m) in enumerate(zip(bad, n, strict=True)):
        if m <= 0:
            continue
        blocks.append([float(b), float(m), [i]])
        while len(blocks) > 1 and direction * (_rate(blocks[-1]) - _rate(blocks[-2])) <= 0:
            last = blocks.pop()
            prev = blocks.pop()
            blocks.append([prev[0] + last[0], prev[1] + last[1], prev[2] + last[2]])

    def merge(i: int) -> None:
        """Merge block i with block i + 1."""
        a, b = blocks[i], blocks[i + 1]
        blocks[i : i + 2] = [[a[0] + b[0], a[1] + b[1], a[2] + b[2]]]

    while len(blocks) > 1:
        sizes = [b[1] for b in blocks]
        i = int(np.argmin(sizes))
        if sizes[i] >= min_count:
            break
        if i == 0:
            merge(0)
        elif i == len(blocks) - 1:
            merge(i - 1)
        else:
            left = abs(_rate(blocks[i]) - _rate(blocks[i - 1]))
            right = abs(_rate(blocks[i]) - _rate(blocks[i + 1]))
            merge(i - 1 if left <= right else i)

    while len(blocks) > max_bins:
        base = _iv_of_blocks(blocks, total_good, total_bad)
        losses = []
        for i in range(len(blocks) - 1):
            a, b = blocks[i], blocks[i + 1]
            trial = blocks[:i] + [[a[0] + b[0], a[1] + b[1], a[2] + b[2]]] + blocks[i + 2 :]
            losses.append(base - _iv_of_blocks(trial, total_good, total_bad))
        merge(int(np.argmin(losses)))
    return [list(b[2]) for b in blocks]


def _format_edge(value: float) -> str:
    return f"{value:.4g}"


@dataclass
class FeatureBinning:
    """Bins of one feature with their weight of evidence."""

    name: str
    kind: str  # "numeric" | "categorical"
    cuts: np.ndarray  # numeric: upper edges of all bins but the last (bins are right-closed)
    levels: dict[str, int]  # categorical: level -> bin position
    woe: np.ndarray  # one value per regular bin
    missing_woe: float  # applied to missing values (0 when they have no bin of their own)
    other_position: int  # categorical: bin of pooled / unseen levels, -1 if none
    direction: int  # numeric: +1 default rate rises with the value, -1 falls; 0 otherwise
    table: pd.DataFrame
    iv: float

    def woe_values(self, values: pd.Series) -> np.ndarray:
        """Weight of evidence of each value (bins fixed on the training split)."""
        if self.kind == "numeric":
            x = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
            out = np.full(len(x), self.missing_woe)
            seen = ~np.isnan(x)
            out[seen] = self.woe[np.searchsorted(self.cuts, x[seen], side="left")]
            return out
        labels = values.astype("string")
        pos = labels.map(self.levels).to_numpy(dtype="float64", na_value=np.nan)
        out = np.full(len(labels), self.missing_woe)
        known = ~np.isnan(pos)
        out[known] = self.woe[pos[known].astype(int)]
        unseen = ~known & labels.notna().to_numpy()
        out[unseen] = self.woe[self.other_position] if self.other_position >= 0 else 0.0
        return out


def _bin_table(
    name: str,
    labels: list[str],
    bad: np.ndarray,
    n: np.ndarray,
    total_good: float,
    total_bad: float,
) -> pd.DataFrame:
    good = n - bad
    return pd.DataFrame(
        {
            "feature": name,
            "bin": labels,
            "n": n.astype("int64"),
            "share": n / (total_good + total_bad),
            "defaults": bad.astype("int64"),
            "default_rate": np.divide(bad, n, out=np.zeros_like(bad), where=n > 0),
            "woe": weight_of_evidence(good, bad, total_good, total_bad),
            "iv": information_value(good, bad, total_good, total_bad),
        }
    )


def bin_numeric(
    name: str,
    values: pd.Series,
    y: np.ndarray,
    sc_cfg: Mapping[str, Any],
    direction: int | None = None,
) -> FeatureBinning:
    """Monotone bins for a numeric feature.

    With ``direction`` None the direction with the higher information value is used.
    A declared direction that the data contradict leaves a single bin (information
    value 0), which removes the feature from the scorecard.
    """
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
    y = np.asarray(y).astype("float64")
    total_bad, total_good = float(y.sum()), float(len(y) - y.sum())
    seen = ~np.isnan(x)
    xs, ys = x[seen], y[seen]
    quantiles = np.linspace(0, 1, int(sc_cfg["fine_bins"]) + 1)[1:-1]
    edges = np.unique(np.quantile(xs, quantiles, method="lower")) if len(xs) else np.array([])
    edges = edges[edges < xs.max()] if len(xs) else edges
    fine = np.searchsorted(edges, xs, side="left")
    n_fine = np.bincount(fine, minlength=len(edges) + 1).astype("float64")
    bad_fine = np.bincount(fine, weights=ys, minlength=len(edges) + 1)
    min_count = float(sc_cfg["min_bin_share"]) * len(y)

    def build(d: int) -> list[list[int]]:
        return monotone_blocks(
            bad_fine, n_fine, d, min_count, int(sc_cfg["max_bins"]), total_good, total_bad
        )

    def iv_of(groups: list[list[int]]) -> float:
        b = np.array([bad_fine[g].sum() for g in groups])
        m = np.array([n_fine[g].sum() for g in groups])
        return float(information_value(m - b, b, total_good, total_bad).sum())

    if direction is None:
        options = {d: build(d) for d in (1, -1)}
        direction = max(options, key=lambda d: iv_of(options[d]))
        groups = options[direction]
    else:
        groups = build(int(direction))

    cuts = np.array([edges[g[-1]] for g in groups[:-1]], dtype="float64")
    bad = np.array([bad_fine[g].sum() for g in groups])
    n = np.array([n_fine[g].sum() for g in groups])
    labels = []
    for i in range(len(groups)):
        if len(groups) == 1:
            labels.append("all values")
        elif i == 0:
            labels.append(f"<= {_format_edge(cuts[0])}")
        elif i == len(groups) - 1:
            labels.append(f"> {_format_edge(cuts[-1])}")
        else:
            labels.append(f"({_format_edge(cuts[i - 1])}, {_format_edge(cuts[i])}]")

    n_missing = float((~seen).sum())
    own_missing_bin = n_missing >= float(sc_cfg["min_missing_share"]) * len(y) and n_missing > 0
    missing_woe = 0.0
    if own_missing_bin:
        bad = np.append(bad, y[~seen].sum())
        n = np.append(n, n_missing)
        labels.append(MISSING_LABEL)
    table = _bin_table(name, labels, bad, n, total_good, total_bad)
    woe = table["woe"].to_numpy()
    if own_missing_bin:
        missing_woe = float(woe[-1])
        woe = woe[:-1]
    return FeatureBinning(
        name=name,
        kind="numeric",
        cuts=cuts,
        levels={},
        woe=woe,
        missing_woe=missing_woe,
        other_position=-1,
        direction=int(direction),
        table=table,
        iv=float(table["iv"].sum()),
    )


def bin_categorical(
    name: str, values: pd.Series, y: np.ndarray, sc_cfg: Mapping[str, Any]
) -> FeatureBinning:
    """One bin per level; levels below the minimum share are pooled into one bin."""
    y = np.asarray(y).astype("float64")
    total_bad, total_good = float(y.sum()), float(len(y) - y.sum())
    labels = values.astype("string").fillna(MISSING_LABEL).to_numpy(dtype=object)
    frame = pd.DataFrame({"level": labels, "y": y})
    stats = frame.groupby("level", sort=True)["y"].agg(["sum", "count"])
    small = stats["count"] < float(sc_cfg["min_bin_share"]) * len(y)
    kept = stats[~small].sort_values("count", ascending=False)
    names = list(kept.index)
    bad = kept["sum"].to_numpy(dtype="float64")
    n = kept["count"].to_numpy(dtype="float64")
    other_position = -1
    if small.any():
        other_position = len(names)
        names.append(OTHER_LABEL)
        bad = np.append(bad, stats.loc[small, "sum"].sum())
        n = np.append(n, stats.loc[small, "count"].sum())
    table = _bin_table(name, names, bad, n, total_good, total_bad)
    if other_position >= 0 and n[other_position] < float(sc_cfg["min_missing_share"]) * len(y):
        # Too few loans to estimate a weight of evidence: scored as the portfolio average.
        table.loc[other_position, ["woe", "iv"]] = 0.0
        table.loc[other_position, "bin"] = f"{OTHER_LABEL} (scored as average)"
    levels = {lvl: i for i, lvl in enumerate(names) if lvl != OTHER_LABEL}
    for lvl in stats.index[small]:
        levels[lvl] = other_position
    woe = table["woe"].to_numpy()
    missing_woe = float(woe[levels[MISSING_LABEL]]) if MISSING_LABEL in levels else 0.0
    return FeatureBinning(
        name=name,
        kind="categorical",
        cuts=np.array([]),
        levels=levels,
        woe=woe,
        missing_woe=missing_woe,
        other_position=other_position,
        direction=0,
        table=table,
        iv=float(table["iv"].sum()),
    )


@dataclass
class Scorecard:
    """Fitted scorecard: bins, regression with inference, and points."""

    spec: FeatureSpec
    target: str
    binnings: dict[str, FeatureBinning]
    features: list[str]
    intercept: float
    coef: dict[str, float]
    inference: pd.DataFrame
    dropped: list[dict[str, Any]]
    fit_stats: dict[str, Any]
    scaling: dict[str, float]
    iv_table: pd.DataFrame = field(default_factory=pd.DataFrame)

    def woe_frame(self, df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        """WoE value of every scorecard feature for raw loans ``df``."""
        engineered = engineer_features(df, self.spec)
        cols = features or self.features
        return pd.DataFrame(
            {f: self.binnings[f].woe_values(engineered[f]) for f in cols}, index=df.index
        )

    def log_odds_default(self, df: pd.DataFrame) -> np.ndarray:
        woe = self.woe_frame(df)
        beta = np.array([self.coef[f] for f in self.features])
        return self.intercept + woe.to_numpy() @ beta

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of default."""
        return 1.0 / (1.0 + np.exp(-self.log_odds_default(df)))

    def points_table(self) -> pd.DataFrame:
        """Points per bin. A loan's score is the sum of its bins' points.

        ``points = -(coefficient x WoE) x factor + (offset - factor x intercept) / k``
        with k features, so the total equals ``offset + factor x ln(odds of repayment)``.
        """
        factor, offset = self.scaling["factor"], self.scaling["offset"]
        base = (offset - factor * self.intercept) / len(self.features)
        parts = []
        for f in self.features:
            t = self.binnings[f].table.copy()
            t["points"] = -self.coef[f] * t["woe"] * factor + base
            t["points_rounded"] = np.rint(t["points"]).astype("int64")
            parts.append(t)
        out = pd.concat(parts, ignore_index=True)
        out["neutral_points"] = base
        return out

    def score(self, df: pd.DataFrame, rounded: bool = False) -> np.ndarray:
        """Score in points; higher is safer. ``rounded`` uses whole points per bin."""
        factor, offset = self.scaling["factor"], self.scaling["offset"]
        if not rounded:
            return offset - factor * self.log_odds_default(df)
        base = (offset - factor * self.intercept) / len(self.features)
        woe = self.woe_frame(df)
        total = np.zeros(len(df))
        for f in self.features:
            total += np.rint(-self.coef[f] * woe[f].to_numpy() * factor + base)
        return total


def points_scaling(sc_cfg: Mapping[str, Any]) -> dict[str, float]:
    """Factor and offset of ``score = offset + factor x ln(odds of repayment)``."""
    pdo = float(sc_cfg["points_to_double_odds"])
    factor = pdo / np.log(2.0)
    offset = float(sc_cfg["base_score"]) - factor * np.log(float(sc_cfg["base_odds"]))
    return {
        "points_to_double_odds": pdo,
        "base_score": float(sc_cfg["base_score"]),
        "base_odds": float(sc_cfg["base_odds"]),
        "factor": float(factor),
        "offset": float(offset),
    }


def _fit_logit(X: pd.DataFrame, y: np.ndarray) -> Any:
    return sm.Logit(y, sm.add_constant(X, has_constant="add")).fit(
        disp=0, method="newton", maxiter=100
    )


def fit_scorecard(
    train: pd.DataFrame,
    target: str,
    spec: FeatureSpec,
    sc_cfg: Mapping[str, Any],
    directions: Mapping[str, int] | None = None,
) -> Scorecard:
    """Bin, select and fit on the training split.

    ``directions`` maps engineered feature names to a declared direction of the default
    rate (+1 rises with the value, -1 falls); other numeric features take the direction
    the training data show.
    """
    directions = directions or {}
    y = train[target].to_numpy().astype("float64")
    if set(np.unique(y)) != {0.0, 1.0}:
        raise ValueError("The scorecard needs both defaults and non-defaults to fit.")
    engineered = engineer_features(train, spec)
    numeric, categorical = engineered_column_groups(spec)
    binnings: dict[str, FeatureBinning] = {}
    for f in numeric:
        binnings[f] = bin_numeric(f, engineered[f], y, sc_cfg, directions.get(f))
    for f in categorical:
        binnings[f] = bin_categorical(f, engineered[f], y, sc_cfg)

    iv_table = pd.DataFrame(
        [
            {
                "feature": f,
                "kind": b.kind,
                "bins": len(b.table),
                "direction": b.direction,
                "declared": f in directions,
                "iv": b.iv,
            }
            for f, b in binnings.items()
        ]
    ).sort_values("iv", ascending=False, ignore_index=True)

    min_iv = float(sc_cfg["min_iv"])
    dropped: list[dict[str, Any]] = [
        {"feature": r.feature, "reason": "information value below the minimum", "value": r.iv}
        for r in iv_table.itertuples()
        if r.iv < min_iv
    ]
    features = [r.feature for r in iv_table.itertuples() if r.iv >= min_iv]
    if not features:
        raise ValueError("No feature reaches the minimum information value.")
    woe = pd.DataFrame({f: binnings[f].woe_values(engineered[f]) for f in features})

    alpha = float(sc_cfg["significance"])
    while True:
        res = _fit_logit(woe[features], y)
        coefs = res.params.drop("const")
        if (coefs >= 0).any():
            worst = coefs.idxmax()
            dropped.append(
                {"feature": worst, "reason": "wrong sign in the regression", "value": coefs[worst]}
            )
        else:
            pvals = res.pvalues.drop("const")
            worst = pvals.idxmax()
            if pvals[worst] <= alpha:
                break
            dropped.append(
                {"feature": worst, "reason": "not significant", "value": float(pvals[worst])}
            )
        features = [f for f in features if f != worst]
        if not features:
            raise ValueError("Every feature was removed from the scorecard.")

    inference = pd.DataFrame(
        {
            "term": res.params.index,
            "coefficient": res.params.to_numpy(),
            "std_error": res.bse.to_numpy(),
            "z": res.tvalues.to_numpy(),
            "p_value": res.pvalues.to_numpy(),
        }
    )
    corr = woe[features].corr().to_numpy()
    off_diagonal = np.abs(corr[~np.eye(len(features), dtype=bool)])
    fit_stats = {
        "n": int(res.nobs),
        "log_likelihood": float(res.llf),
        "log_likelihood_null": float(res.llnull),
        "pseudo_r2": float(res.prsquared),
        "converged": bool(res.mle_retvals.get("converged", False)),
        "max_abs_correlation": float(off_diagonal.max()) if len(off_diagonal) else 0.0,
    }
    return Scorecard(
        spec=spec,
        target=target,
        binnings=binnings,
        features=features,
        intercept=float(res.params["const"]),
        coef={f: float(res.params[f]) for f in features},
        inference=inference,
        dropped=dropped,
        fit_stats=fit_stats,
        scaling=points_scaling(sc_cfg),
        iv_table=iv_table,
    )


__all__ = [
    "MISSING_LABEL",
    "OTHER_LABEL",
    "FeatureBinning",
    "Scorecard",
    "bin_categorical",
    "bin_numeric",
    "fit_scorecard",
    "information_value",
    "monotone_blocks",
    "points_scaling",
    "weight_of_evidence",
]

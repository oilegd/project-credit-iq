"""Global surrogate: a shallow decision tree that imitates a PD model.

The tree is fitted to the model's log-odds on one set of loans, using the same engineered
features the models see, and judged on other loans by how much of the model's variation
it reproduces (R2) and how well it keeps the model's ranking. A tree of depth 3 has at
most 8 leaves, so it can be read as a handful of rules; if it reproduces most of the
model, the model is close to those rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

from creditiq.features.build_features import FeatureSpec, engineer_features


def tree_inputs(df: pd.DataFrame, spec: FeatureSpec, levels: dict[str, list[str]]) -> pd.DataFrame:
    """Engineered features with each nominal categorical as 0/1 columns for ``levels``."""
    frame = engineer_features(df, spec)
    for cat, values in levels.items():
        own = frame.pop(cat).astype("string")
        for v in values:
            frame[f"{cat}={v}"] = (own == v).fillna(False).astype("float64").to_numpy()
    return frame.astype("float64")


def category_levels(df: pd.DataFrame, spec: FeatureSpec) -> dict[str, list[str]]:
    frame = engineer_features(df, spec)
    return {
        cat: sorted(frame[cat].dropna().astype("string").unique().tolist())
        for cat in spec.nominal_categoricals
    }


@dataclass
class Surrogate:
    depth: int
    tree: DecisionTreeRegressor
    columns: list[str]
    levels: dict[str, list[str]]
    spec: FeatureSpec

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.tree.predict(tree_inputs(df, self.spec, self.levels)[self.columns])

    def rules(self, decimals: int = 2) -> str:
        return export_text(self.tree, feature_names=self.columns, decimals=decimals)

    @property
    def n_leaves(self) -> int:
        return int(self.tree.get_n_leaves())


def fit_surrogate(
    fit_rows: pd.DataFrame,
    target: np.ndarray,
    spec: FeatureSpec,
    depth: int,
    min_leaf_share: float,
    seed: int,
) -> Surrogate:
    """Tree of the given depth fitted to ``target`` (a model's log-odds on ``fit_rows``).

    A leaf holds at least ``min_leaf_share`` of the loans. Missing values are handled by
    the tree itself.
    """
    levels = category_levels(fit_rows, spec)
    X = tree_inputs(fit_rows, spec, levels)
    tree = DecisionTreeRegressor(
        max_depth=int(depth),
        min_samples_leaf=max(1, int(np.ceil(min_leaf_share * len(X)))),
        random_state=seed,
    )
    tree.fit(X, np.asarray(target, dtype="float64"))
    return Surrogate(int(depth), tree, list(X.columns), levels, spec)


def fidelity(model_scores: np.ndarray, surrogate_scores: np.ndarray) -> dict[str, float]:
    """R2 of the surrogate against the model's log-odds, and their rank correlation."""
    y = np.asarray(model_scores, dtype="float64")
    s = np.asarray(surrogate_scores, dtype="float64")
    total = float(((y - y.mean()) ** 2).sum())
    if total == 0.0:
        return {"r2": float("nan"), "spearman": float("nan")}
    r2 = 1.0 - float(((y - s) ** 2).sum()) / total
    # A surrogate with one leaf gives every loan the same score: no ranking to compare.
    if np.ptp(s) == 0.0:
        return {"r2": r2, "spearman": float("nan")}
    spearman = float(pd.Series(y).rank().corr(pd.Series(s).rank()))
    return {"r2": r2, "spearman": spearman}


__all__ = ["Surrogate", "category_levels", "fidelity", "fit_surrogate", "tree_inputs"]

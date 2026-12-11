"""Stage 2: PD models on a fixed-horizon default flag, and the tools that compare them.

Four models answer one question, "how much does model complexity buy on this data?":

* ``scorecard``     - weight-of-evidence logistic regression (``creditiq.models.scorecard``)
* ``ebm``           - Explainable Boosting Machine: additive shapes plus a few pairs
* ``monotone_gbm``  - LightGBM with monotone constraints declared on raw inputs
* ``mlp``           - small neural network (``creditiq.models.mlp``, optional PyTorch)

Every model exposes ``predict_proba(raw loans) -> probability of default`` (one value per
loan), so the comparison code does not care which model it is looking at.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from creditiq.config import Config
from creditiq.features.build_features import (
    DERIVED_SOURCES,
    FeatureSpec,
    engineer_features,
    engineered_column_groups,
    make_preprocessor,
)
from creditiq.models.evaluate import gini
from creditiq.models.scorecard import Scorecard, fit_scorecard
from creditiq.models.train import select_candidate

SCORECARD, EBM, MONOTONE_GBM, MLP = "scorecard", "ebm", "monotone_gbm", "mlp"
UNCONSTRAINED_GBM = "unconstrained_gbm"
MODEL_LABELS = {
    SCORECARD: "Scorecard (WoE logistic regression)",
    EBM: "Explainable Boosting Machine",
    MONOTONE_GBM: "Monotone gradient boosting",
    MLP: "Neural network (MLP)",
    UNCONSTRAINED_GBM: "Gradient boosting without constraints",
}

# Engineered feature -> {raw input: +1 if the feature rises with that input, -1 if it falls}.
# A raw input that enters the model under its own name needs no entry.
RAW_INPUT_SIGNS: dict[str, dict[str, int]] = {
    "log_annual_inc": {"annual_inc": 1},
    "log_revol_bal": {"revol_bal": 1},
    "loan_to_income": {"loan_amnt": 1, "annual_inc": -1},
    "revol_bal_to_income": {"revol_bal": 1, "annual_inc": -1},
    "open_to_total_acc": {"open_acc": 1, "total_acc": -1},
    "installment_to_monthly_income": {"installment": 1, "annual_inc": -1},
    "has_delinq_history": {"delinq_2yrs": 1},
    "has_public_record": {"pub_rec": 1},
    "credit_history_months": {"earliest_cr_line": -1},
}
# "Months since ..." inputs are empty when there is nothing on file, so the same input says
# "never" (safest) and "long ago" at opposite ends: no single direction can be declared.
NO_SINGLE_DIRECTION = frozenset(
    {"mths_since_last_delinq", "mths_since_last_record", "mths_since_last_major_derog"}
)


def feature_directions(spec: FeatureSpec, monotone_cfg: Mapping[str, int]) -> dict[str, int]:
    """Constraint on each engineered feature implied by the directions of raw inputs.

    ``monotone_cfg`` maps a raw input to +1 (the PD may not fall when the input rises) or
    -1 (it may not rise). Every engineered feature built from that input is constrained
    in the matching direction, so the declared behaviour holds for the raw input itself
    and not only for one of its transforms.
    """
    numeric, _ = engineered_column_groups(spec)
    out: dict[str, int] = {}
    for raw, direction in monotone_cfg.items():
        if direction not in (1, -1):
            raise ValueError(f"Direction of '{raw}' must be +1 or -1, got {direction!r}.")
        if raw in NO_SINGLE_DIRECTION:
            raise ValueError(f"'{raw}' is empty when nothing is on file; it has no one direction.")
        if raw not in spec.input_columns:
            raise KeyError(f"'{raw}' is not an input of feature set '{spec.name}'.")
        touched = False
        for f in numeric:
            if f == raw:
                sign = 1
            elif raw in RAW_INPUT_SIGNS.get(f, {}):
                sign = RAW_INPUT_SIGNS[f][raw]
            elif raw in DERIVED_SOURCES.get(f, []):
                raise ValueError(f"No sign recorded for feature '{f}' with respect to '{raw}'.")
            else:
                continue
            implied = int(direction) * sign
            if out.get(f, implied) != implied:
                raise ValueError(f"Conflicting directions for feature '{f}' (via '{raw}').")
            out[f] = implied
            touched = True
        if not touched:
            raise ValueError(f"'{raw}' does not reach any numeric model feature.")
    return out


@dataclass
class PipelinePD:
    """A fitted sklearn pipeline (preprocessing + classifier) as a PD model."""

    pipeline: Pipeline

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df)[:, 1]


@dataclass
class EbmPD:
    """Explainable Boosting Machine on the engineered feature frame."""

    spec: FeatureSpec
    model: Any

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(ebm_frame(df, self.spec))[:, 1]


@dataclass
class FittedPD:
    """One fitted PD model with what the report needs to say about it."""

    name: str
    model: Any  # Scorecard | PipelinePD | EbmPD | MLPEnsemble
    fit_seconds: float
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return MODEL_LABELS[self.name]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(df), dtype="float64")


def fit_scorecard_pd(
    train: pd.DataFrame, target: str, spec: FeatureSpec, cfg: Config, directions: Mapping[str, int]
) -> FittedPD:
    t0 = time.perf_counter()
    card: Scorecard = fit_scorecard(train, target, spec, cfg["pd_models"]["scorecard"], directions)
    return FittedPD(
        SCORECARD,
        card,
        time.perf_counter() - t0,
        {"n_features": len(card.features), "n_candidates": len(card.binnings)},
    )


def fit_gbm_pd(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    target: str,
    spec: FeatureSpec,
    cfg: Config,
    directions: Mapping[str, int] | None,
) -> FittedPD:
    """LightGBM over the project's parameter grid, stopped on the validation split.

    With ``directions`` the monotone constraints are applied; with None the same grid is
    fitted without them, which prices the constraints.
    """
    mcfg = cfg["model"]["lightgbm"]
    metric = cfg["model"]["primary_metric"]
    y_tr, y_va = train[target].to_numpy(), valid[target].to_numpy()
    t0 = time.perf_counter()
    pre = make_preprocessor("tree", spec, {})
    X_tr = pre.fit_transform(train)
    X_va = pre.transform(valid)
    _, cats = engineered_column_groups(spec)
    extra: dict[str, Any] = {"deterministic": True, "force_row_wise": True}
    if directions is not None:
        extra["monotone_constraints"] = [int(directions.get(c, 0)) for c in X_tr.columns]
        extra["monotone_constraints_method"] = cfg["pd_models"]["monotone_gbm"]["method"]
    rows, fitted = [], []
    for params in mcfg["param_grid"]:
        clf = lgb.LGBMClassifier(
            n_estimators=mcfg["n_estimators"],
            learning_rate=mcfg["learning_rate"],
            random_state=cfg.seed,
            **mcfg["fixed_params"],
            **params,
            **extra,
        )
        fit_kwargs: dict[str, Any] = {
            "eval_metric": "auc",
            "categorical_feature": cats,
            "callbacks": [lgb.early_stopping(mcfg["early_stopping_rounds"], verbose=False)],
        }
        # LightGBM >= 4.6 renamed eval_set -> eval_X/eval_y.
        if "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters:
            fit_kwargs |= {"eval_X": (X_va,), "eval_y": (y_va,)}
        else:
            fit_kwargs["eval_set"] = [(X_va, y_va)]
        clf.fit(X_tr, y_tr, **fit_kwargs)
        p_va = clf.predict_proba(X_va)[:, 1]
        rows.append(
            {
                **params,
                "best_iteration": int(clf.best_iteration_),
                f"val_{metric}": float(roc_auc_score(y_va, p_va)),
                "val_log_loss": float(log_loss(y_va, p_va, labels=[0, 1])),
            }
        )
        fitted.append(clf)
    idx = select_candidate(rows, metric, cfg["model"].get("selection_tolerance", 0.0))
    for i, r in enumerate(rows):
        r["selected"] = i == idx
    name = MONOTONE_GBM if directions is not None else UNCONSTRAINED_GBM
    details = {
        "tuning": rows,
        "params": {k: v for k, v in rows[idx].items() if k != "selected"},
        "constraints": dict(directions) if directions is not None else {},
    }
    model = PipelinePD(Pipeline([("prep", pre), ("model", fitted[idx])]))
    return FittedPD(name, model, time.perf_counter() - t0, details)


def ebm_frame(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Engineered features as the EBM takes them (it bins numerics and missing itself)."""
    frame = engineer_features(df, spec)
    for col in spec.nominal_categoricals:
        frame[col] = frame[col].fillna("MISSING").astype(str)
    return frame


def fit_ebm_pd(train: pd.DataFrame, target: str, spec: FeatureSpec, cfg: Config) -> FittedPD:
    """Additive model with pairwise interactions.

    The EBM holds back its own share of the training split for early stopping, so it
    uses neither the validation nor the calibration split.
    """
    from interpret.glassbox import ExplainableBoostingClassifier

    ecfg = cfg["pd_models"]["ebm"]
    t0 = time.perf_counter()
    X = ebm_frame(train, spec)
    numeric, _ = engineered_column_groups(spec)
    model = ExplainableBoostingClassifier(
        feature_names=list(X.columns),
        feature_types=["continuous" if c in numeric else "nominal" for c in X.columns],
        interactions=int(ecfg["interactions"]),
        outer_bags=int(ecfg["outer_bags"]),
        random_state=cfg.seed,
    )
    model.fit(X, train[target].to_numpy())
    importances = pd.Series(model.term_importances(), index=list(model.term_names_))
    details = {
        "term_importance": importances.sort_values(ascending=False).to_dict(),
        "interactions": [t for t in model.term_names_ if " & " in t],
        "n_terms": len(model.term_names_),
    }
    return FittedPD(EBM, EbmPD(spec, model), time.perf_counter() - t0, details)


def fit_mlp_pd(
    train: pd.DataFrame, valid: pd.DataFrame, target: str, spec: FeatureSpec, cfg: Config
) -> FittedPD:
    from creditiq.models.mlp import fit_mlp

    clip = cfg["model"]["logistic_regression"].get("clip_quantiles", [0.005, 0.995])
    ens = fit_mlp(train, valid, target, spec, cfg["pd_models"]["mlp"], cfg.seed, clip)
    each = ens.predict_each(valid)
    y_va = valid[target].to_numpy()
    history = ens.history.assign(val_gini=[gini(y_va, each[:, j]) for j in range(each.shape[1])])
    details = {
        "history": history.to_dict(orient="records"),
        "n_inputs": ens.n_inputs,
        "val_gini_min": float(history["val_gini"].min()),
        "val_gini_max": float(history["val_gini"].max()),
    }
    return FittedPD(MLP, ens, ens.fit_seconds, details)


# --------------------------------------------------------------------------- comparison


def select_simplest(
    scores: Mapping[str, float],
    order: Sequence[str],
    tolerance: float,
    eligible: Collection[str] | None = None,
) -> str:
    """Simplest model whose score is within ``tolerance`` of the best.

    ``order`` lists the candidates from simplest to most complex. A more complex model
    is chosen only when it beats every simpler one by more than the tolerance. With
    ``eligible``, the other candidates are left out first, so the best is the best
    eligible one.
    """
    candidates = [m for m in order if m in scores and (eligible is None or m in eligible)]
    if not candidates:
        raise ValueError("No eligible candidate model has a score.")
    best = max(scores[m] for m in candidates)
    for m in candidates:
        if scores[m] >= best - tolerance:
            return m
    raise AssertionError("unreachable")


def grouped_bootstrap_difference(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    groups: np.ndarray,
    reps: int = 200,
    ci: float = 0.95,
    seed: int = 42,
    metric: Callable[[np.ndarray, np.ndarray], float] = gini,
) -> dict[str, float]:
    """``metric(a) - metric(b)`` with an interval from resampling whole groups.

    Both models are scored on the same resampled loans, so the interval is for the
    difference itself, which is far tighter than the two separate intervals suggest.
    """
    y = np.asarray(y).astype(int)
    p_a, p_b = np.asarray(p_a, dtype="float64"), np.asarray(p_b, dtype="float64")
    labels, inverse = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(labels))]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(labels), len(labels))])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(metric(y[idx], p_a[idx]) - metric(y[idx], p_b[idx]))
    arr = np.asarray(diffs)
    alpha = (1 - ci) / 2
    return {
        "point": float(metric(y, p_a) - metric(y, p_b)),
        "lower": float(np.quantile(arr, alpha)),
        "upper": float(np.quantile(arr, 1 - alpha)),
        "std_error": float(arr.std(ddof=1)),
        "n_groups": int(len(labels)),
        "reps": int(len(arr)),
    }


def rank_agreement(
    preds: Mapping[str, np.ndarray], top_share: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman rank correlation between models, and overlap of their riskiest loans.

    The overlap of A with B is the share of A's riskiest ``top_share`` of loans that B
    also places in its riskiest ``top_share``.
    """
    names = list(preds)
    ranks = pd.DataFrame({m: pd.Series(preds[m]).rank(method="average") for m in names})
    spearman = ranks.corr(method="pearson")
    n = len(ranks)
    k = max(1, int(round(top_share * n)))
    top = {m: set(np.argsort(-np.asarray(preds[m]), kind="stable")[:k]) for m in names}
    overlap = pd.DataFrame(
        [[len(top[a] & top[b]) / k for b in names] for a in names], index=names, columns=names
    )
    return spearman, overlap


def input_grid(values: pd.Series, n_points: int, upper: float = 0.999) -> list[Any]:
    """Values an input is moved through in the wrong-way check (numbers or dates).

    Every observed value from the minimum to the ``upper`` quantile when there are at most
    ``n_points`` of them (counts such as public records), otherwise observed values at
    ``n_points`` evenly spaced quantiles over the same range.
    """
    seen = values.dropna()
    top = seen.quantile(upper, interpolation="lower")
    distinct = np.sort(pd.unique(seen[seen <= top]))
    if len(distinct) <= n_points:
        return list(distinct)
    qs = np.linspace(0.0, upper, n_points)
    return list(pd.unique(seen.quantile(qs, interpolation="lower")))


def wrong_way_steps(
    predict: Callable[[pd.DataFrame], np.ndarray],
    loans: pd.DataFrame,
    raw_input: str,
    direction: int,
    grid: Sequence[Any],
    tolerance: float = 1e-9,
) -> dict[str, float]:
    """Move one raw input along ``grid`` for every loan, everything else held fixed.

    A step is wrong-way when the PD moves against ``direction`` by more than
    ``tolerance``. A model that honours the declared direction has none.
    """
    preds = np.empty((len(loans), len(grid)), dtype="float64")
    for j, value in enumerate(grid):
        moved = loans.copy()
        moved[raw_input] = pd.Series([value] * len(loans), index=loans.index).astype(
            loans[raw_input].dtype
        )
        preds[:, j] = predict(moved)
    steps = np.diff(preds, axis=1) * direction
    wrong = steps < -tolerance
    return {
        "n_loans": int(len(loans)),
        "n_steps": int(steps.size),
        "share_wrong_steps": float(wrong.mean()) if steps.size else 0.0,
        "share_loans_with_wrong_step": float(wrong.any(axis=1).mean()) if steps.size else 0.0,
        "largest_wrong_move": float(max(0.0, -steps.min())) if steps.size else 0.0,
    }


__all__ = [
    "EBM",
    "MLP",
    "MODEL_LABELS",
    "MONOTONE_GBM",
    "NO_SINGLE_DIRECTION",
    "RAW_INPUT_SIGNS",
    "SCORECARD",
    "UNCONSTRAINED_GBM",
    "EbmPD",
    "FittedPD",
    "PipelinePD",
    "ebm_frame",
    "feature_directions",
    "fit_ebm_pd",
    "fit_gbm_pd",
    "fit_mlp_pd",
    "fit_scorecard_pd",
    "grouped_bootstrap_difference",
    "input_grid",
    "rank_agreement",
    "select_simplest",
    "wrong_way_steps",
]

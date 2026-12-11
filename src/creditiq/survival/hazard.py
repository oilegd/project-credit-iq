"""Discrete-time competing-risks hazard models on the loan-month panel.

Each loan-month is one multinomial trial: the loan continues (0), defaults (1) or prepays
(2). A model gives, for any loan, the monthly hazards of default and prepayment over its
term; ``survival.term_structure`` turns them into cumulative probabilities.

* :class:`HazardMNL` - multinomial logit (``survival.mnlogit``). Each cause has its own
  baseline: one level per band of months on book and per term, defined only in the months
  in which the cause is possible. Origination features enter both causes linearly. In the
  default equation every feature derived from an input with a declared direction must
  carry that direction's sign; a feature that does not is removed from the default
  equation and the model is refitted (it stays in the prepayment equation).
* :class:`HazardGBM` - the same target with multiclass LightGBM; months on book is a
  feature, and impossible outcomes are removed after prediction.

Rows after the last scheduled month are left out: a loan still on book then is late, and
its exits there (default after the term, payoff at maturity) are outside both models.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from creditiq.config import Config
from creditiq.data.panel import EVENT_COLUMN, MONTH_COLUMN
from creditiq.data.target import LOAN_ID_COLUMN, term_months
from creditiq.features.build_features import (
    FeatureSpec,
    engineered_column_groups,
    make_preprocessor,
)
from creditiq.features.collinearity import screen_columns
from creditiq.survival.mnlogit import MultinomialLogitFit, fit_multinomial_logit

DEFAULT, PREPAYMENT = 1, 2
CAUSE_NAMES = {DEFAULT: "default", PREPAYMENT: "prepayment"}
MONTH_FEATURE = "month_on_book"
# Default for ``survival.collinear_share``: a covariate of which less than this share of
# the variance is left unexplained by the earlier covariates and a constant is left out.
COLLINEAR_SHARE = 1e-3
LOAN_CHUNK = 20_000


@dataclass(frozen=True)
class ExitRules:
    """In which months each cause is possible (the Stage 0 rules)."""

    past_due_months: int
    min_months_early: int

    @classmethod
    def from_config(cls, cfg: Config) -> ExitRules:
        hz = cfg["target"]["horizon"]
        return cls(int(hz["default_days_past_due"]) // 30, int(hz["prepayment_min_months_early"]))

    def first_month(self, cause: int) -> int:
        return self.past_due_months + 1 if cause == DEFAULT else 1

    def last_month(self, cause: int, term: int) -> int:
        return term if cause == DEFAULT else term - self.min_months_early

    def available(self, month: np.ndarray, term: np.ndarray) -> np.ndarray:
        """``(n, 2)``: whether default and prepayment are possible in each loan-month."""
        month, term = np.asarray(month), np.asarray(term)
        return np.column_stack(
            [
                (month > self.past_due_months) & (month <= term),
                month <= term - self.min_months_early,
            ]
        )


def bands(starts: Sequence[int], first: int, last: int) -> list[tuple[int, int]]:
    """Consecutive bands ``(start, end)`` covering months ``first .. last``."""
    use = sorted(int(s) for s in starts if int(s) <= last)
    if not use or use[0] != first:
        raise ValueError(f"Band starts must begin at month {first}: {list(starts)}")
    ends = [s - 1 for s in use[1:]] + [last]
    return list(zip(use, ends, strict=True))


def merge_sparse_bands(
    band_list: Sequence[tuple[int, int]], event_months: np.ndarray, min_events: int
) -> list[tuple[int, int]]:
    """Merge every band with fewer than ``min_events`` events into a neighbour.

    The sparsest stretch is usually the end of the term, so merging runs from the last band
    backwards; a band is merged into the one before it, the first band into the next. A band
    without events has no finite maximum-likelihood estimate.
    """
    merged = list(band_list)
    while len(merged) > 1:
        counts = [int(((event_months >= s) & (event_months <= e)).sum()) for s, e in merged]
        sparse = [i for i, c in enumerate(counts) if c < min_events]
        if not sparse:
            break
        i = sparse[-1]
        j = i - 1 if i > 0 else 1
        lo, hi = min(i, j), max(i, j)
        merged[lo : hi + 1] = [(merged[lo][0], merged[hi][1])]
    return merged


def loan_terms(loans: pd.DataFrame) -> np.ndarray:
    return term_months(loans["term"]).to_numpy().astype("int64")


def panel_positions(loans: pd.DataFrame, panel: pd.DataFrame) -> np.ndarray:
    """Row position in ``loans`` of each panel row (every panel loan must be in ``loans``)."""
    ids = loans[LOAN_ID_COLUMN].to_numpy()
    order = np.argsort(ids, kind="stable")
    where = np.searchsorted(ids[order], panel[LOAN_ID_COLUMN].to_numpy())
    where = np.minimum(where, len(ids) - 1)
    pos = order[where]
    if not (ids[pos] == panel[LOAN_ID_COLUMN].to_numpy()).all():
        raise ValueError("A panel loan is missing from the loans given.")
    return pos


def choose_covariates(
    encoded: pd.DataFrame, spec: FeatureSpec, min_share: float = COLLINEAR_SHARE
) -> tuple[list[str], list[dict[str, str]]]:
    """Covariates of the multinomial logit, and the columns left out with the reason.

    Term is carried by the baselines. One level of each categorical is the reference (its
    most frequent level). A column of which less than ``min_share`` of the variance is left
    unexplained by the earlier columns and a constant is left out. That covers exact
    duplicates ("has a major derogatory" and the missing-value indicator of "months since
    the last major derogatory") and near ones: "has a delinquency history" and the
    missing-value indicator of "months since the last delinquency" differ only for the
    few loans with a delinquency but no date, and a contrast carried by a handful of loans
    without events has no finite estimate.
    """
    dropped: list[dict[str, str]] = []
    columns = list(encoded.columns)
    if "term_months" in columns:
        columns.remove("term_months")
        dropped.append({"column": "term_months", "reason": "carried by the baselines"})
    for cat in spec.nominal_categoricals:
        group = [c for c in columns if c.startswith(f"{cat}_")]
        if group:
            ref = max(group, key=lambda c: (float(encoded[c].mean()), c))
            columns.remove(ref)
            dropped.append({"column": ref, "reason": "reference level"})
    kept, screened = screen_columns(encoded, columns, min_share)
    return kept, dropped + screened


@dataclass
class HazardMNL:
    """Multinomial-logit hazard model with cause-specific baselines by term."""

    spec: FeatureSpec
    preprocessor: Pipeline
    covariates: list[str]
    baseline: list[tuple[int, int, int, int]]  # (cause, term, start, end) per column
    fit: MultinomialLogitFit
    rules: ExitRules
    removed: list[dict[str, Any]] = field(default_factory=list)
    dropped: list[dict[str, str]] = field(default_factory=list)
    n_rows: int = 0
    n_events: dict[str, int] = field(default_factory=dict)
    fit_seconds: float = 0.0

    @property
    def terms(self) -> list[int]:
        return sorted({b[1] for b in self.baseline})

    def covariate_matrix(self, loans: pd.DataFrame) -> np.ndarray:
        return self.preprocessor.transform(loans)[self.covariates].to_numpy("float64")

    def baseline_curve(self, cause: int, term: int, months: int) -> np.ndarray:
        """Baseline log-odds in months ``1 .. months``; ``-inf`` where the cause is impossible."""
        row = 0 if cause == DEFAULT else 1
        curve = np.full(months, -np.inf)
        for j, (c, t, start, end) in enumerate(self.baseline):
            if c == cause and t == term:
                curve[start - 1 : min(end, months)] = self.fit.coef[row, j]
        return curve

    def hazards(
        self, loans: pd.DataFrame, max_month: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Monthly default and prepayment hazards, shape ``(n, months)``; zero after the term."""
        term = loan_terms(loans)
        months = int(max_month or term.max())
        unknown = sorted(set(np.unique(term)) - set(self.terms))
        if unknown:
            raise ValueError(f"No baseline for term(s) {unknown}.")
        q = len(self.baseline)
        h_d = np.zeros((len(loans), months))
        h_p = np.zeros((len(loans), months))
        for start in range(0, len(loans), LOAN_CHUNK):
            part = loans.iloc[start : start + LOAN_CHUNK]
            Z = self.covariate_matrix(part)
            lin_d = Z @ self.fit.coef[0, q:]
            lin_p = Z @ self.fit.coef[1, q:]
            t_part = term[start : start + LOAN_CHUNK]
            for t in np.unique(t_part):
                rows = np.flatnonzero(t_part == t)
                e_d = np.exp(self.baseline_curve(DEFAULT, t, months)[None, :] + lin_d[rows, None])
                e_p = np.exp(
                    self.baseline_curve(PREPAYMENT, t, months)[None, :] + lin_p[rows, None]
                )
                denom = 1.0 + e_d + e_p
                h_d[start + rows] = e_d / denom
                h_p[start + rows] = e_p / denom
        return h_d, h_p

    def coefficients(self) -> pd.DataFrame:
        """Covariate coefficients of both causes with standard errors."""
        q = len(self.baseline)
        rows = []
        for i, cause in enumerate((DEFAULT, PREPAYMENT)):
            for j, name in enumerate(self.covariates):
                free = self.fit.free is None or bool(self.fit.free[i, q + j])
                coef, se = self.fit.coef[i, q + j], self.fit.se[i, q + j]
                rows.append(
                    {
                        "cause": CAUSE_NAMES[cause],
                        "covariate": name,
                        "coefficient": float(coef) if free else None,
                        "std_error": float(se) if free else None,
                        "z": float(coef / se) if free else None,
                    }
                )
        return pd.DataFrame(rows)


def _design(
    model_baseline: list[tuple[int, int, int, int]],
    Z: np.ndarray,
    pos: np.ndarray,
    month: np.ndarray,
    term: np.ndarray,
) -> np.ndarray:
    q = len(model_baseline)
    X = np.zeros((len(month), q + Z.shape[1]), dtype="float32")
    for j, (_, t, start, end) in enumerate(model_baseline):
        X[:, j] = (term == t) & (month >= start) & (month <= end)
    step = 500_000
    for s in range(0, len(month), step):
        X[s : s + step, q:] = Z[pos[s : s + step]]
    return X


def fit_hazard_mnl(
    loans: pd.DataFrame,
    panel: pd.DataFrame,
    spec: FeatureSpec,
    cfg: Config,
    directions: Mapping[str, int],
) -> HazardMNL:
    """Fit on the panel rows of ``loans`` (months up to each loan's term)."""
    t0 = time.perf_counter()
    scfg = cfg["survival"]
    rules = ExitRules.from_config(cfg)
    pre = make_preprocessor("linear", spec, {"clip_quantiles": list(scfg["clip_quantiles"])})
    encoded = pre.fit_transform(loans)
    covariates, dropped = choose_covariates(
        encoded, spec, float(scfg.get("collinear_share", COLLINEAR_SHARE))
    )
    Z = encoded[covariates].to_numpy("float64")
    term = loan_terms(loans)
    pos = panel_positions(loans, panel)
    month = panel[MONTH_COLUMN].to_numpy().astype("int64")
    keep = month <= term[pos]
    pos, month = pos[keep], month[keep]
    y = panel[EVENT_COLUMN].to_numpy()[keep].astype("int64")
    row_term = term[pos]
    baseline = []
    for cause in (DEFAULT, PREPAYMENT):
        for t in sorted(int(v) for v in np.unique(term)):
            candidate = bands(
                scfg["baseline_bands"][CAUSE_NAMES[cause]],
                rules.first_month(cause),
                rules.last_month(cause, t),
            )
            events = month[(y == cause) & (row_term == t)]
            for start, end in merge_sparse_bands(candidate, events, int(scfg["min_band_events"])):
                baseline.append((cause, t, start, end))
    X = _design(baseline, Z, pos, month, row_term)
    available = rules.available(month, row_term)
    q = len(baseline)
    free = np.zeros((2, X.shape[1]), dtype=bool)
    free[0, [j for j, b in enumerate(baseline) if b[0] == DEFAULT]] = True
    free[1, [j for j, b in enumerate(baseline) if b[0] == PREPAYMENT]] = True
    free[:, q:] = True
    constrained = {
        q + j: int(directions[c]) for j, c in enumerate(covariates) if directions.get(c, 0)
    }
    removed: list[dict[str, Any]] = []
    init = None
    while True:
        fit = fit_multinomial_logit(X, y, n_classes=3, available=available, free=free, init=init)
        se_free = fit.se[free]
        if not (np.isfinite(se_free).all() and (se_free > 0).all()):
            raise RuntimeError(
                "The hazard model is not identified: a standard error is zero or not finite."
            )
        wrong = [
            (col, fit.coef[0, col] / fit.se[0, col])
            for col, sign in constrained.items()
            if free[0, col] and sign * fit.coef[0, col] < 0
        ]
        if not wrong:
            break
        col, z = max(wrong, key=lambda cz: (abs(cz[1]), -cz[0]))
        removed.append(
            {
                "covariate": covariates[col - q],
                "declared": constrained[col],
                "coefficient": float(fit.coef[0, col]),
                "z": float(z),
            }
        )
        free[0, col] = False
        init = fit.coef
    if not fit.converged:
        raise RuntimeError(f"The hazard model did not converge in {fit.n_iter} iterations.")
    return HazardMNL(
        spec=spec,
        preprocessor=pre,
        covariates=covariates,
        baseline=baseline,
        fit=fit,
        rules=rules,
        removed=removed,
        dropped=dropped,
        n_rows=int(len(y)),
        n_events={CAUSE_NAMES[c]: int((y == c).sum()) for c in (DEFAULT, PREPAYMENT)},
        fit_seconds=time.perf_counter() - t0,
    )


@dataclass
class HazardGBM:
    """Multiclass LightGBM on loan-months: continue, default, prepay."""

    spec: FeatureSpec
    preprocessor: Pipeline
    booster: lgb.Booster
    rules: ExitRules
    best_iteration: int
    feature_names: list[str]
    details: dict[str, Any] = field(default_factory=dict)
    fit_seconds: float = 0.0

    def hazards(self, loans: pd.DataFrame, max_month: int) -> tuple[np.ndarray, np.ndarray]:
        """Monthly default and prepayment hazards up to ``max_month``; zero after the term."""
        term = loan_terms(loans)
        h_d = np.zeros((len(loans), max_month))
        h_p = np.zeros((len(loans), max_month))
        for start in range(0, len(loans), LOAN_CHUNK):
            part = loans.iloc[start : start + LOAN_CHUNK]
            features = self.preprocessor.transform(part).to_numpy("float64")
            t_part = term[start : start + LOAN_CHUNK]
            span = np.minimum(t_part, max_month)
            loan = np.repeat(np.arange(len(part)), span)
            month = np.concatenate([np.arange(1, s + 1) for s in span])
            rows = np.column_stack([features[loan], month])
            prob = self.booster.predict(rows, num_iteration=self.best_iteration)
            prob[:, 1:] *= self.rules.available(month, t_part[loan])
            prob /= prob.sum(axis=1, keepdims=True)
            h_d[start + loan, month - 1] = prob[:, 1]
            h_p[start + loan, month - 1] = prob[:, 2]
        return h_d, h_p


def _gbm_rows(
    pre: Pipeline, loans: pd.DataFrame, panel: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    term = loan_terms(loans)
    pos = panel_positions(loans, panel)
    month = panel[MONTH_COLUMN].to_numpy().astype("int64")
    keep = month <= term[pos]
    features = pre.transform(loans).to_numpy("float64")
    X = np.column_stack([features[pos[keep]], month[keep]])
    return X, panel[EVENT_COLUMN].to_numpy()[keep].astype("int64")


def fit_hazard_gbm(
    loans: pd.DataFrame,
    panel: pd.DataFrame,
    stop_loans: pd.DataFrame,
    stop_panel: pd.DataFrame,
    spec: FeatureSpec,
    cfg: Config,
) -> HazardGBM:
    """Fit on the panel rows of ``loans``; stop on those of ``stop_loans``."""
    t0 = time.perf_counter()
    gcfg = cfg["survival"]["gbm"]
    pre = make_preprocessor("tree", spec, {})
    pre.fit(loans)
    names = [*pre.get_feature_names_out(), MONTH_FEATURE]
    X, y = _gbm_rows(pre, loans, panel)
    X_stop, y_stop = _gbm_rows(pre, stop_loans, stop_panel)
    _, cats = engineered_column_groups(spec)
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "learning_rate": float(gcfg["learning_rate"]),
        "num_leaves": int(gcfg["num_leaves"]),
        "min_child_samples": int(gcfg["min_child_samples"]),
        "feature_fraction": float(gcfg["feature_fraction"]),
        "bagging_fraction": float(gcfg["bagging_fraction"]),
        "bagging_freq": int(gcfg["bagging_freq"]),
        "lambda_l2": float(gcfg["lambda_l2"]),
        "seed": cfg.seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
    }
    train_set = lgb.Dataset(X, y, feature_name=names, categorical_feature=cats, free_raw_data=True)
    stop_set = lgb.Dataset(
        X_stop, y_stop, feature_name=names, categorical_feature=cats, reference=train_set
    )
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=int(gcfg["max_rounds"]),
        valid_sets=[stop_set],
        callbacks=[lgb.early_stopping(int(gcfg["early_stopping_rounds"]), verbose=False)],
    )
    gain = booster.feature_importance(importance_type="gain", iteration=booster.best_iteration)
    importance = pd.Series(gain, index=names).sort_values(ascending=False)
    return HazardGBM(
        spec=spec,
        preprocessor=pre,
        booster=booster,
        rules=ExitRules.from_config(cfg),
        best_iteration=int(booster.best_iteration),
        feature_names=names,
        details={
            "n_rows": int(len(y)),
            "n_rows_stop": int(len(y_stop)),
            "best_iteration": int(booster.best_iteration),
            "stop_log_loss": float(booster.best_score["valid_0"]["multi_logloss"]),
            "gain_share": (importance / importance.sum()).head(10).to_dict(),
        },
        fit_seconds=time.perf_counter() - t0,
    )


__all__ = [
    "CAUSE_NAMES",
    "DEFAULT",
    "PREPAYMENT",
    "ExitRules",
    "HazardGBM",
    "HazardMNL",
    "bands",
    "choose_covariates",
    "merge_sparse_bands",
    "fit_hazard_gbm",
    "fit_hazard_mnl",
    "panel_positions",
]

"""Stage 7: a synthetic twin of the loan file.

Question: can we produce data that behaves like the real loans without containing any of them?

Reads ``data/processed/loans_horizon.parquet`` (``scripts/build_horizon_data.py``) and the
Stage 4 hazard models and term structures (``scripts/build_survival.py``).

1. The real loans are split at random, within each term and issue month, into a fitting part
   and a holdout (``synthetic_twin.holdout_share``). The twin learns from the fitting part only.
2. Gaussian copulas for 22 application and origination columns, one per term, issue year and
   delinquency record (``creditiq.synth.twin``); rules for the columns that follow from others;
   the rate card and the realised LGD (Stage 5's definition) of the fitting loans.
3. A twin with as many loans of each term and issue month as the real file, split among the
   delinquency records by the fitting loans' shares. How each twin loan ends is drawn from the
   Stage 4 logit's hazards; the Stage 0 rules are then applied to the twin as to the real file.
4. Fidelity (the twin against the fitting loans), utility (the Stage 2 model trained on the
   twin or on the fitting loans, tested on held-out real loans of the test split) and privacy
   (exact copies, and the distance to the closest fitting loan against held-out real loans).
5. Planted truth: the twin is drawn from a known copula and a known hazard model, so fitting
   both again on the twin must return them.

Outputs, all local: the twin (``paths.twin_dir``), its generator (``models/synth/``), the
metrics and the report. Whether data derived from the Lending Club file may be shared is not
settled, so the twin stays on this machine.

Usage (from the repository root):
    python scripts/build_twin.py
    python scripts/build_twin.py --report-only
"""

from __future__ import annotations

import logging
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from creditiq.cli import TWIN_FILE, base_parser, config_from_args, require_file
from creditiq.config import Config
from creditiq.data.clean import clean_loans
from creditiq.data.pipeline import build_horizon_dataset
from creditiq.data.simulator import SimulationSpec
from creditiq.data.split import SPLIT_COLUMN
from creditiq.data.target import (
    EXIT_MONTH_COLUMN,
    EXIT_OPEN,
    EXIT_TYPE_COLUMN,
    LOAN_ID_COLUMN,
    horizon_target_name,
)
from creditiq.features.build_features import resolve_feature_spec
from creditiq.models.artifacts import read_json, write_json
from creditiq.models.evaluate import gini, grouped_bootstrap_ci
from creditiq.models.pd_models import (
    feature_directions,
    fit_gbm_pd,
    grouped_bootstrap_difference,
)
from creditiq.reporting.stage_reports import write_stage7_report
from creditiq.risk.lgd import realised_loss
from creditiq.survival.hazard import loan_terms
from creditiq.synth.copula import (
    RHO_BOUND,
    ContinuousMarginal,
    GaussianCopula,
    OrdinalMarginal,
    correlation_z,
)
from creditiq.synth.evaluate import (
    DistanceSpace,
    association_gaps,
    column_distance,
    exact_matches,
    family_z_limit,
    missing_patterns,
    nearest_distances,
    pattern_distance,
)
from creditiq.synth.twin import (
    ENFORCED_RULES,
    NOMINAL,
    TWIN_COLUMNS,
    WITH_MISSING,
    RateCard,
    RuleChanges,
    TwinGenerator,
    first_issue_month,
    fit_strata,
    holdout_mask,
    loan_counts,
    order_keys,
    privacy_frame,
    refit_hazards,
    risk_orders,
    rule_shares,
    state_shares,
    twin_source,
)

logger = logging.getLogger("build_twin")

HORIZON_FILE = "loans_horizon.parquet"
TERM_FILE = "term_structure.parquet"
HAZARD_FILE = "survival/hazard_models.joblib"
GENERATOR_FILE = "synth/twin_generator.joblib"
# Random streams, each with the project seed.
HOLDOUT_STREAM = 700
COPULA_STREAM = 701
OUTCOME_STREAM = 702
UTILITY_STREAM = 703
PRIVACY_STREAM = 704
REPLICATION_STREAM = 705  # with the replication's number
LARGE_DRAW_STREAM = 706
# Draws of one copula, to see whether its sampler returns the planted value of a pair that
# failed the planted-truth check (standard error about 0.004 for a correlation near 0.1).
LARGE_DRAW = 500_000
# Pairs further than this many standard errors from their planted correlation are listed one
# by one (copula, pair, distance), so the far tail of the distances can be read; it lies
# below any limit of the check.
FAR_Z = 3.0
# Columns the rules make, compared as the copula's columns are (True: a number).
RULE_COLUMNS = {"total_acc": True, "int_rate": True, "installment": True, "grade": False}
# Classes each ordered column is cut into for Cramer's V.
CRAMER_CLASSES = 10


def fit_generator(
    fit_loans: pd.DataFrame,
    cfg: Config,
    hazard_model: Any,
    first_month: pd.Period,
    n_months: int,
    columns: list[str],
) -> TwinGenerator:
    tcfg = cfg["synthetic_twin"]
    hz = cfg["target"]["horizon"]
    target = horizon_target_name(int(hz["headline_months"]))
    train = fit_loans[(fit_loans[SPLIT_COLUMN].astype("string") == "train").to_numpy()]
    orders = risk_orders(train, target)
    for name in NOMINAL:  # a level never seen in the training split goes last
        rest = sorted(set(fit_loans[name].dropna().astype(str)) - set(orders[name]))
        orders[name] = [*orders[name], *rest]
    source = twin_source(fit_loans, first_month)
    term = loan_terms(fit_loans)
    t0 = time.perf_counter()
    strata = fit_strata(
        source,
        term,
        first_month,
        orders,
        int(tcfg["quantile_points"]),
        int(tcfg["min_level_count"]),
        int(tcfg["correlation_classes"]),
        float(tcfg["eigen_floor"]),
        int(tcfg["min_stratum_loans"]),
    )
    logger.info("%d copulas fitted in %.0f s", len(strata), time.perf_counter() - t0)
    clip = cfg["loss_pricing"]["lgd"]["clip"]
    lgd_values = realised_loss(fit_loans)["lgd"].clip(float(clip[0]), float(clip[1]))
    spec = SimulationSpec(
        snapshot=str(tcfg["snapshot"]),
        default_days_past_due=int(hz["default_days_past_due"]),
        prepayment_min_months_early=int(hz["prepayment_min_months_early"]),
    )
    return TwinGenerator(
        strata=strata,
        state_shares=state_shares(source, term),
        card=RateCard.fit(fit_loans, first_month, n_months),
        lgd=ContinuousMarginal.fit(lgd_values.to_numpy(), int(tcfg["quantile_points"])),
        hazard_model=hazard_model,
        spec=spec,
        first_month=first_month,
        recent_delinquency_months=int(tcfg["recent_delinquency_months"]),
        columns=columns,
        orders=orders,
    )


# --- fidelity ----------------------------------------------------------------------------------


def stratum_fidelity(
    gen: TwinGenerator,
    term: int,
    real: pd.DataFrame,
    holdout: pd.DataFrame,
    twin: pd.DataFrame,
) -> dict[str, Any]:
    """Columns, pairs and missing values of the twin's loans of one term against the fitting
    loans; the holdout against the fitting loans shows the size of sampling noise."""
    frames = {"real": real, "holdout": holdout, "twin": twin}
    src = {k: twin_source(v, gen.first_month) for k, v in frames.items()}
    rows = []
    for col in TWIN_COLUMNS:
        numeric = col.kind != "text"
        twin_d = column_distance(src["real"][col.name], src["twin"][col.name], numeric)
        hold_d = column_distance(src["real"][col.name], src["holdout"][col.name], numeric)
        made_by = "given" if col.name == "issue_month" else "copula"
        rows.append(
            {"column": col.name, "label": col.label, "made_by": made_by}
            | twin_d
            | {"holdout_distance": hold_d["distance"]}
        )
    for name, numeric in RULE_COLUMNS.items():
        twin_d = column_distance(real[name], twin[name], numeric)
        hold_d = column_distance(real[name], holdout[name], numeric)
        rows.append(
            {"column": name, "label": name, "made_by": "rule"}
            | twin_d
            | {"holdout_distance": hold_d["distance"]}
        )
    names = [c.name for c in TWIN_COLUMNS]
    keys = {k: order_keys(v, gen.orders) for k, v in src.items()}
    nominal = [c for c in NOMINAL if len(gen.orders[c]) > 2]
    pairs = association_gaps(keys["real"], keys["twin"], names, nominal, CRAMER_CLASSES)
    bench = association_gaps(keys["real"], keys["holdout"], names, nominal, CRAMER_CLASSES)
    real_patterns = missing_patterns(src["real"], WITH_MISSING)
    tvd, patterns = pattern_distance(real_patterns, missing_patterns(src["twin"], WITH_MISSING))
    tvd_hold, _ = pattern_distance(real_patterns, missing_patterns(src["holdout"], WITH_MISSING))
    summary = ("spearman_max_gap", "spearman_mean_gap", "cramers_v_max_gap", "cramers_v_mean_gap")
    return {
        "term": term,
        "n_real": int(len(real)),
        "n_holdout": int(len(holdout)),
        "n_twin": int(len(twin)),
        "columns": rows,
        "pairs": {k: v for k, v in pairs.items() if k not in ("spearman_real", "spearman_twin")},
        "pairs_holdout": {k: bench[k] for k in summary},
        "patterns": patterns,
        "pattern_distance": tvd,
        "pattern_distance_holdout": tvd_hold,
    }


def outcome_summary(loans: pd.DataFrame, target: str) -> dict[str, Any]:
    """Exit shares and the 12-month default rate by term, and the default rate by issue year."""
    term = loan_terms(loans)
    year = loans["issue_d"].dt.year.to_numpy()
    exits = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    y = loans[target].to_numpy("float64")
    out: dict[str, Any] = {"by_term": [], "by_year": []}
    for t in sorted(int(v) for v in np.unique(term)):
        sel = term == t
        shares = {e: float((exits[sel] == e).mean()) for e in ("default", "prepayment", "maturity")}
        out["by_term"].append(
            {"term": t, "n": int(sel.sum())}
            | shares
            | {"open": float((exits[sel] == EXIT_OPEN).mean()), "default_12m": float(y[sel].mean())}
        )
        for yr in sorted(int(v) for v in np.unique(year[sel])):
            s = sel & (year == yr)
            out["by_year"].append(
                {"term": t, "year": yr, "n": int(s.sum()), "default_12m": float(y[s].mean())}
            )
    return out


# --- utility ----------------------------------------------------------------------------------


def utility(
    real: pd.DataFrame,
    fit: np.ndarray,
    holdout: np.ndarray,
    twin: pd.DataFrame,
    generator_pd: pd.Series,
    cfg: Config,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """The Stage 2 model trained on the fitting loans and on as many twin loans, both tested on
    the held-out real loans of the test split; the twin's own outcome model beside them."""
    target = horizon_target_name(int(cfg["target"]["horizon"]["headline_months"]))
    spec = resolve_feature_spec(cfg.raw, cfg["pd_models"]["feature_set"])
    directions = feature_directions(spec, cfg["pd_models"]["monotone"])
    split = real[SPLIT_COLUMN].astype("string").to_numpy()
    real_train = real[(split == "train") & fit]
    real_valid = real[(split == "validation") & fit]
    test = real[(split == "test") & holdout]
    tsplit = twin[SPLIT_COLUMN].astype("string").to_numpy()

    def subset(part: pd.DataFrame, n: int) -> pd.DataFrame:
        return part.iloc[np.sort(rng.choice(len(part), size=n, replace=False))]

    twin_train = subset(twin[tsplit == "train"], len(real_train))
    twin_valid = subset(twin[tsplit == "validation"], len(real_valid))
    t0 = time.perf_counter()
    on_real = fit_gbm_pd(real_train, real_valid, target, spec, cfg, directions)
    on_twin = fit_gbm_pd(twin_train, twin_valid, target, spec, cfg, directions)
    logger.info("Utility models fitted in %.0f s", time.perf_counter() - t0)
    y = test[target].to_numpy().astype(int)
    months = test["issue_d"].dt.to_period("M").astype(str).to_numpy()
    reps, ci = int(cfg["evaluation"]["bootstrap_reps"]), float(cfg["evaluation"]["bootstrap_ci"])
    scores = {
        "real": on_real.predict_proba(test),
        "twin": on_twin.predict_proba(test),
        "generator": generator_pd.loc[test[LOAN_ID_COLUMN].to_numpy()].to_numpy("float64"),
    }
    rows = {}
    for name, p in scores.items():
        boot = grouped_bootstrap_ci(y, p, months, reps, ci, cfg.seed, {"gini": gini})["gini"]
        rows[name] = {
            "gini": boot["point"],
            "lower": boot["lower"],
            "upper": boot["upper"],
            "mean_pd": float(p.mean()),
        }
    pairs = (("real", "twin"), ("real", "generator"), ("generator", "twin"))
    diff = {
        f"{a}_minus_{b}": grouped_bootstrap_difference(
            y, scores[a], scores[b], months, reps, ci, cfg.seed
        )
        for a, b in pairs
    }
    return {
        "target": target,
        "n_train": int(len(real_train)),
        "n_valid": int(len(real_valid)),
        "n_test": int(len(test)),
        "n_test_months": int(len(np.unique(months))),
        "bootstrap_reps": reps,
        "test_default_rate": float(y.mean()),
        "real_train_default_rate": float(real_train[target].mean()),
        "twin_train_default_rate": float(twin_train[target].mean()),
        "models": rows,
        "differences": diff,
        "params": {"real": on_real.details["params"], "twin": on_twin.details["params"]},
    }


# --- privacy ----------------------------------------------------------------------------------


def privacy(
    fit_frame: pd.DataFrame,
    holdout_frame: pd.DataFrame,
    twin_frame: pd.DataFrame,
    cfg: Config,
    rng: np.random.Generator,
) -> dict[str, Any]:
    tcfg = cfg["synthetic_twin"]
    ordered = [c for c in fit_frame.columns if c not in NOMINAL]
    missing_at = {c.name: c.missing_at for c in TWIN_COLUMNS if c.missing_at}
    t0 = time.perf_counter()
    copies_twin = exact_matches(twin_frame, fit_frame)
    copies_holdout = exact_matches(holdout_frame, fit_frame)
    space = DistanceSpace.fit(fit_frame, ordered, NOMINAL, missing_at)
    reference = space.encode(fit_frame)
    n = int(tcfg["privacy_sample"])
    q_twin = twin_frame.iloc[np.sort(rng.choice(len(twin_frame), size=n, replace=False))]
    q_hold = holdout_frame.iloc[np.sort(rng.choice(len(holdout_frame), size=n, replace=False))]
    d_twin = nearest_distances(space.encode(q_twin), reference)
    d_hold = nearest_distances(space.encode(q_hold), reference)
    logger.info("Privacy measures in %.0f s", time.perf_counter() - t0)
    q = float(tcfg["tolerance"]["dcr_quantile"])
    cut = float(np.quantile(d_hold, q))
    probs = [0.01, 0.05, 0.25, 0.5]
    return {
        "n_fit": int(len(fit_frame)),
        "n_twin": int(len(twin_frame)),
        "n_holdout": int(len(holdout_frame)),
        "n_sample": n,
        "n_columns": int(fit_frame.shape[1]),
        "copies_twin": copies_twin,
        "copies_holdout": copies_holdout,
        "copy_share_twin": copies_twin / len(twin_frame),
        "copy_share_holdout": copies_holdout / len(holdout_frame),
        "quantile": q,
        "holdout_cut": cut,
        "share_twin_below": float((d_twin < cut).mean()),
        "share_holdout_below": float((d_hold < cut).mean()),
        "quantiles": [
            {
                "prob": p,
                "twin": float(np.quantile(d_twin, p)),
                "holdout": float(np.quantile(d_hold, p)),
            }
            for p in probs
        ],
        "zero_distance_twin": int((d_twin == 0).sum()),
        "zero_distance_holdout": int((d_hold == 0).sum()),
    }


# --- planted truth ----------------------------------------------------------------------------


def copula_recovery(
    gen: TwinGenerator, raw: dict[str, dict[str, np.ndarray]], cfg: Config
) -> list[dict]:
    """Fit each copula again on the twin's draws before the rules; compare with the one used.

    Left out of the test: a pair with a column constant in the stratum (it has no
    correlation), and a pair whose planted estimate lies at the bound of the search
    (``RHO_BOUND``), where an estimate is not normal and a standard error does not apply."""
    tcfg = cfg["synthetic_twin"]
    out = []
    for key, values in sorted(raw.items()):
        stratum = gen.strata[key]
        model = stratum.copula
        marginals = {
            name: OrdinalMarginal.fit(values[name], m.n_levels)
            if isinstance(m, OrdinalMarginal)
            else m
            for name, m in zip(model.names, model.marginals, strict=True)
        }
        refit = GaussianCopula.fit(
            {name: values[name] for name in model.names},
            marginals,
            int(tcfg["correlation_classes"]),
            float(tcfg["eigen_floor"]),
        )
        z = correlation_z(refit, model.corr, model.names)
        iu = np.triu_indices(len(model.names), 1)
        zu, gap = z[iu], np.abs(refit.corr_pairwise - model.corr)[iu]
        at_bound = np.abs(model.corr_pairwise[iu]) >= RHO_BOUND - 1e-9
        finite = np.isfinite(zu) & ~at_bound
        absz = np.where(finite, np.abs(zu), -1.0)
        k = int(np.argmax(absz))
        far = np.flatnonzero(absz > FAR_Z)
        out.append(
            {
                "key": key,
                "term": stratum.term,
                "years": list(stratum.years),
                "state": stratum.state,
                "n": int(len(values[model.names[0]])),
                "n_pairs": int(finite.sum()),
                "n_at_bound": int((np.isfinite(zu) & at_bound).sum()),
                "max_abs_z": float(np.abs(zu[finite]).max()),
                "share_abs_z_above_2": float((np.abs(zu[finite]) > 2).mean()),
                "n_beyond_2": int((absz > 2).sum()),
                "beyond_far": [
                    {"pair": [model.names[iu[0][j]], model.names[iu[1][j]]], "z": float(zu[j])}
                    for j in far[np.argsort(-absz[far], kind="stable")]
                ],
                "max_abs_gap": float(gap[finite].max()),
                "worst_pair": [model.names[iu[0][k]], model.names[iu[1][k]]],
                "worst_planted": float(model.corr[iu][k]),
                "worst_estimate": float(refit.corr_pairwise[iu][k]),
                "worst_se": float(refit.se[iu][k]),
            }
        )
    return out


def copula_replications(
    gen: TwinGenerator, counts: pd.DataFrame, cfg: Config, n_draws: int
) -> list[dict[str, Any]]:
    """The copulas' planted-truth check on further draws, each with its own random stream:
    how often right copulas fail it, and whether their distances follow the normal the limit
    assumes. Reported beside the check; not a check."""
    family = float(cfg["synthetic_twin"]["tolerance"]["family_error"])
    floor = float(cfg["synthetic_twin"]["tolerance"]["z_max"])
    out = []
    t0 = time.perf_counter()
    for r in range(n_draws):
        _, raw, _ = gen.draw(counts, np.random.default_rng([cfg.seed, REPLICATION_STREAM, r]))
        rows = copula_recovery(gen, raw, cfg)
        n_pairs = sum(x["n_pairs"] for x in rows)
        worst = max(rows, key=lambda x: x["max_abs_z"])
        limit = family_z_limit(n_pairs, family, floor)
        if limit < FAR_Z:  # every pair beyond the limit must be among those listed
            raise ValueError(f"limit {limit} below FAR_Z {FAR_Z}")
        out.append(
            {
                "draw": r,
                "n_pairs": n_pairs,
                "max_abs_z": worst["max_abs_z"],
                "worst_key": worst["key"],
                "worst_pair": worst["worst_pair"],
                "share_abs_z_above_2": float(
                    sum(x["share_abs_z_above_2"] * x["n_pairs"] for x in rows) / n_pairs
                ),
                "n_beyond_2": sum(x["n_beyond_2"] for x in rows),
                "beyond_far": sorted(
                    ({"key": x["key"], **f} for x in rows for f in x["beyond_far"]),
                    key=lambda f: -abs(f["z"]),
                ),
                "limit": limit,
            }
        )
    logger.info(
        "%d further draws of the copulas checked in %.0f s", n_draws, time.perf_counter() - t0
    )
    return out


def pair_at_large_n(gen: TwinGenerator, key: str, a: str, b: str, cfg: Config) -> dict[str, Any]:
    """One pair's correlation estimated again on ``LARGE_DRAW`` draws of its copula, given
    issue months in the copula's own shares: whether the sampler returns the planted value."""
    copula = gen.strata[key].copula
    rng = np.random.default_rng([cfg.seed, LARGE_DRAW_STREAM])
    month = copula.marginals[copula.names.index("issue_month")]
    months = rng.choice(month.n_levels, size=LARGE_DRAW, p=month.shares)
    values = copula.sample(rng, given=("issue_month", months))
    marginals = {}
    for name in (a, b):
        m = copula.marginals[copula.names.index(name)]
        marginals[name] = (
            OrdinalMarginal.fit(values[name], m.n_levels) if isinstance(m, OrdinalMarginal) else m
        )
    tcfg = cfg["synthetic_twin"]
    refit = GaussianCopula.fit(
        {a: values[a], b: values[b]},
        marginals,
        int(tcfg["correlation_classes"]),
        float(tcfg["eigen_floor"]),
    )
    i, j = copula.names.index(a), copula.names.index(b)
    return {
        "key": key,
        "pair": [a, b],
        "n": LARGE_DRAW,
        "planted": float(copula.corr[i, j]),
        "estimate": float(refit.corr_pairwise[0, 1]),
        "se": float(refit.se[0, 1]),
    }


def hazard_recovery(
    gen: TwinGenerator, twin: pd.DataFrame, panel: pd.DataFrame, min_loans: int
) -> dict[str, Any]:
    """Fit the generator's hazard model again on the twin's training loans in the panel."""
    model = gen.hazard_model
    train_ids = twin.loc[twin[SPLIT_COLUMN].astype("string") == "train", LOAN_ID_COLUMN]
    rows = panel[panel[LOAN_ID_COLUMN].isin(train_ids)]
    loans = twin[twin[LOAN_ID_COLUMN].isin(rows[LOAN_ID_COLUMN].unique())]
    t0 = time.perf_counter()
    refit = refit_hazards(model, loans, rows, min_loans)
    logger.info("Hazard model refitted on the twin in %.0f s", time.perf_counter() - t0)
    fit, free = refit.fit, refit.free
    z = (fit.coef - model.fit.coef)[free] / fit.se[free]
    q = len(model.baseline)
    coefficients = []
    for i, cause in enumerate(("default", "prepayment")):
        for j in range(fit.coef.shape[1]):
            if not free[i, j]:
                continue
            if j < q:
                _, t, start, end = model.baseline[j]
                label = f"baseline, {t}-month loans, months {start}-{end}"
            else:
                label = model.covariates[j - q]
            coefficients.append(
                {
                    "cause": cause,
                    "coefficient": label,
                    "planted": float(model.fit.coef[i, j]),
                    "estimate": float(fit.coef[i, j]),
                    "se": float(fit.se[i, j]),
                }
            )
    for row, value in zip(coefficients, z, strict=True):
        row["z"] = float(value)
    return {
        "n_loans": refit.n_loans,
        "n_rows": int(fit.n_obs),
        "n_coefficients": int(free.sum()),
        "held": refit.held,
        "converged": bool(fit.converged),
        "max_abs_z": float(np.abs(z).max()),
        "share_abs_z_above_2": float((np.abs(z) > 2).mean()),
        "worst": sorted(coefficients, key=lambda r: -abs(r["z"]))[:8],
    }


# --- checks -----------------------------------------------------------------------------------


def stage7_checks(payload: dict[str, Any], tol: dict[str, Any]) -> list[dict[str, Any]]:
    tw, fid, pv = payload["twin"], payload["fidelity"], payload["privacy"]
    worst_term, worst_col = max(
        ((f["term"], r) for f in fid for r in f["columns"]), key=lambda tr: tr[1]["distance"]
    )
    sp_max = max(f["pairs"]["spearman_max_gap"] for f in fid)
    cv_max = max(f["pairs"]["cramers_v_max_gap"] for f in fid)
    pat_max = max(f["pattern_distance"] for f in fid)
    pd_rel = max(abs(r["relative"]) for r in payload["mean_pd"])
    ut = payload["utility"]
    gap = ut["differences"]["real_minus_twin"]["point"]
    cop = payload["planted_truth"]["copula"]
    hz = payload["planted_truth"]["hazards"]
    cop_z = max(r["max_abs_z"] for r in cop)
    n_pairs = sum(r["n_pairs"] for r in cop)
    lowest_rule = min(payload["rules"]["twin"][k] for k in ENFORCED_RULES)
    cop_limit = payload["planted_truth"]["limits"]["copula"]
    hz_limit = payload["planted_truth"]["limits"]["hazards"]
    reps = payload["planted_truth"]["replications"]
    reps_text = (
        f"; on {len(reps)} further draws the largest is "
        f"{max(r['max_abs_z'] for r in reps):.2f}, beyond the limit in "
        f"{sum(r['max_abs_z'] > r['limit'] for r in reps)}"
        if reps
        else ""
    )
    n_rare = sum(h["reason"] == "rare" for h in hz["held"])
    n_given = sum(h["reason"] == "determined" for h in hz["held"])
    return [
        {
            "check": "The twin has as many loans of each term and issue month as the real file",
            "passed": tw["counts_equal"],
            "detail": f"{tw['n']:,} loans",
        },
        {
            "check": "The Stage 0 rules find in the twin's file the exit drawn for every loan",
            "passed": tw["n_exit_type_differs"] == 0 and tw["n_exit_month_differs"] == 0,
            "detail": f"{tw['n_exit_type_differs']} exit types and "
            f"{tw['n_exit_month_differs']} exit months differ",
        },
        {
            "check": "Stage 0's loan-month panel of the twin reconciles with the twin's loans",
            "passed": tw["panel_reconciles"],
            "detail": f"{tw['n_panel_loans']:,} loans, {tw['n_panel_rows']:,} loan-months",
        },
        {
            "check": "Cleaning leaves the hazard model's covariates of every twin loan unchanged",
            "passed": tw["covariate_gap"] <= 1e-9,
            "detail": f"largest difference {tw['covariate_gap']:.1e}",
        },
        {
            "check": "Every twin loan keeps every rule the twin is built to keep",
            "passed": lowest_rule == 1.0,
            "detail": f"lowest share {lowest_rule:.4f}",
        },
        {
            "check": "Every column within the distance limit of the fitting loans, in both terms",
            "passed": worst_col["distance"] <= float(tol["column_distance_max"]),
            "detail": f"largest {worst_col['distance']:.4f} ({worst_col['column']}, "
            f"{worst_term}-month loans; limit {tol['column_distance_max']})",
        },
        {
            "check": "Rank correlation of every pair of columns within the limit",
            "passed": sp_max <= float(tol["spearman_gap_max"]),
            "detail": f"largest gap {sp_max:.4f} (limit {tol['spearman_gap_max']})",
        },
        {
            "check": "Cramer's V of every unordered column with every other within the limit",
            "passed": cv_max <= float(tol["cramers_v_gap_max"]),
            "detail": f"largest gap {cv_max:.4f} (limit {tol['cramers_v_gap_max']})",
        },
        {
            "check": "Shares of the combinations of missing columns within the limit",
            "passed": pat_max <= float(tol["missing_pattern_max"]),
            "detail": f"largest total variation {pat_max:.4f} (limit {tol['missing_pattern_max']})",
        },
        {
            "check": "Mean 12-month PD of the Stage 4 logit within the limit of the fitting "
            "loans', in both terms",
            "passed": pd_rel <= float(tol["mean_pd_rel_max"]),
            "detail": f"largest relative difference {100 * pd_rel:.1f}% "
            f"(limit {100 * float(tol['mean_pd_rel_max']):.0f}%)",
        },
        {
            "check": "The Stage 2 model trained on the twin ranks held-out real loans within the "
            "limit of the same model trained on real loans",
            "passed": gap <= float(tol["gini_gap_max"]),
            "detail": f"Gini {ut['models']['twin']['gini']:.3f} trained on the twin, "
            f"{ut['models']['real']['gini']:.3f} on real loans; real minus twin {gap:+.3f} "
            f"(limit {tol['gini_gap_max']})",
        },
        {
            "check": "No more exact copies of fitting loans in the twin than among held-out "
            "real loans",
            "passed": pv["copy_share_twin"] <= pv["copy_share_holdout"],
            "detail": f"{pv['copies_twin']:,} of {pv['n_twin']:,} twin loans; "
            f"{pv['copies_holdout']:,} of {pv['n_holdout']:,} held-out loans",
        },
        {
            "check": "Few twin loans closer to a fitting loan than the closest held-out real loans",
            "passed": pv["share_twin_below"] <= float(tol["dcr_share_max"]),
            "detail": f"{100 * pv['share_twin_below']:.1f}% of twin loans below the held-out "
            f"loans' {100 * pv['quantile']:.0f}% quantile "
            f"(limit {100 * float(tol['dcr_share_max']):.0f}%)",
        },
        {
            "check": "Planted truth: the copulas fitted again on the twin return their "
            "correlations",
            "passed": cop_z <= cop_limit,
            "detail": f"largest distance {cop_z:.2f} standard errors over {n_pairs:,} pairs in "
            f"{len(cop)} copulas; {sum(r['n_at_bound'] for r in cop)} pairs at the bound not "
            f"tested (limit {cop_limit:.2f}){reps_text}",
        },
        {
            "check": "Planted truth: the hazard model fitted again on the twin returns its "
            "coefficients",
            "passed": hz["converged"] and hz["max_abs_z"] <= hz_limit,
            "detail": f"largest distance {hz['max_abs_z']:.2f} standard errors over "
            f"{hz['n_coefficients']} coefficients; held at the planted value: {n_rare} rare "
            f"{'covariate' if n_rare == 1 else 'covariates'}, {n_given} given exactly by the "
            f"others (limit {hz_limit:.2f})",
        },
    ]


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rewrite the report from the saved metrics file; fits nothing.",
    )
    args = parser.parse_args()
    cfg = config_from_args(args)
    metrics_path = cfg.path("metrics_dir") / "stage7_synthetic_twin.json"
    report_path = cfg.path("reports_dir") / "stages" / "07_synthetic_twin.md"
    if args.report_only:
        saved = read_json(require_file(metrics_path, "Run without --report-only first"))
        logger.info("Wrote %s", write_stage7_report(report_path, saved))
        return

    tcfg = cfg["synthetic_twin"]
    target = horizon_target_name(int(cfg["target"]["horizon"]["headline_months"]))
    processed = cfg.path("processed_dir")
    real = pd.read_parquet(
        require_file(processed / HORIZON_FILE, "Run: python scripts/build_horizon_data.py")
    )
    models = joblib.load(
        require_file(cfg.path("models_dir") / HAZARD_FILE, "Run: python scripts/build_survival.py")
    )
    term_structure = pd.read_parquet(
        require_file(processed / TERM_FILE, "Run: python scripts/build_survival.py"),
        columns=[LOAN_ID_COLUMN, "pd_12m"],
    ).set_index(LOAN_ID_COLUMN)["pd_12m"]
    added = {LOAN_ID_COLUMN, SPLIT_COLUMN, EXIT_TYPE_COLUMN, EXIT_MONTH_COLUMN}
    added |= {"months_observed", "payments_made"}
    file_columns = [c for c in real.columns if c not in added and not c.startswith("default_")]
    first_month = first_issue_month(real)
    n_months = int(twin_source(real, first_month)["issue_month"].max()) + 1

    # 1. fitting part and holdout
    holdout = holdout_mask(
        real, float(tcfg["holdout_share"]), np.random.default_rng([cfg.seed, HOLDOUT_STREAM])
    )
    fit = ~holdout
    fit_loans = real[fit]
    logger.info("Fitting part %s loans, holdout %s", f"{fit.sum():,}", f"{holdout.sum():,}")

    # 2. generator
    gen = fit_generator(fit_loans, cfg, models["mnl"], first_month, n_months, file_columns)

    # 3. the twin, then Stage 0 on it
    counts = loan_counts(real, first_month)
    t0 = time.perf_counter()
    app, raw_draws, changes = gen.draw(counts, np.random.default_rng([cfg.seed, COPULA_STREAM]))
    twin_file, truth = gen.outcomes(app, np.random.default_rng([cfg.seed, OUTCOME_STREAM]))
    logger.info("Twin of %s loans drawn in %.0f s", f"{len(twin_file):,}", time.perf_counter() - t0)
    twin_dir = cfg.path("twin_dir")
    twin_dir.mkdir(parents=True, exist_ok=True)
    twin_file.to_parquet(twin_dir / TWIN_FILE, index=False)
    gen_path = cfg.path("models_dir") / GENERATOR_FILE
    gen_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(gen, gen_path)

    clean_twin, _ = clean_loans(twin_file, cfg["data"])
    if len(clean_twin) != len(twin_file):
        raise SystemExit(
            f"Cleaning dropped {len(twin_file) - len(clean_twin)} twin loans as duplicates or "
            "without a status; the drawn outcomes would no longer line up with the loans."
        )
    hd = build_horizon_dataset(clean_twin, cfg)
    twin = hd.loans
    exit_now = twin[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    same_type = exit_now == truth.exit_type.astype(str)
    exited = exit_now != EXIT_OPEN
    exit_month = twin[EXIT_MONTH_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    same_month = exit_month[exited] == truth.event_month[exited]
    hazard_model = gen.hazard_model
    covariate_gap = float(
        np.abs(hazard_model.covariate_matrix(twin_file) - hazard_model.covariate_matrix(twin)).max()
    )
    twin_counts = loan_counts(twin, first_month)
    clip = cfg["loss_pricing"]["lgd"]["clip"]
    lgd_fit = realised_loss(fit_loans)["lgd"].clip(float(clip[0]), float(clip[1]))
    lgd_twin = realised_loss(twin)["lgd"]

    payload: dict[str, Any] = {
        "settings": dict(tcfg),
        "real": {
            "n": int(len(real)),
            "n_fit": int(fit.sum()),
            "n_holdout": int(holdout.sum()),
            "first_month": str(first_month),
            "n_months": n_months,
        },
        "twin": {
            "n": int(len(twin)),
            "counts_equal": bool(twin_counts.equals(counts)),
            "n_exit_type_differs": int((~same_type).sum()),
            "n_exit_month_differs": int((~same_month).sum()),
            "covariate_gap": covariate_gap,
            "panel_sample_rate": float(cfg["panel"]["sample_rate"]),
            "n_panel_loans": int(len(hd.panel_loan_ids)),
            "n_panel_rows": int(len(hd.panel)),
            "panel_reconciles": bool(hd.reconciliation["reconciles"]),
        },
        "columns": [
            {
                "name": c.name,
                "label": c.label,
                "kind": c.kind,
                "missing_at": c.missing_at,
                "unit": c.unit,
                "order": c.order,
                "pooled": c.pool,
                "after": c.after,
            }
            for c in TWIN_COLUMNS
        ],
        "orders": gen.orders,
        "strata": [],
        "lgd": {
            "n_fit": int(len(lgd_fit)),
            "n_twin": int(len(lgd_twin)),
            "mean_fit": float(lgd_fit.mean()),
            "mean_twin": float(lgd_twin.mean()),
            "median_fit": float(lgd_fit.median()),
            "median_twin": float(lgd_twin.median()),
            "total_loss_share_fit": float((lgd_fit >= 1.0).mean()),
            "total_loss_share_twin": float((lgd_twin >= 1.0 - 1e-6).mean()),
        },
    }
    twin_keys = gen.stratum_keys(twin)
    for key, model in sorted(gen.strata.items()):
        c = model.copula
        iu = np.triu_indices(len(c.names), 1)
        top = np.argsort(-np.abs(c.corr[iu]))[:12]
        payload["strata"].append(
            {
                "key": key,
                "term": model.term,
                "years": list(model.years),
                "state": model.state,
                "n_fit": model.n_fit,
                "n_twin": int((twin_keys == key).sum()),
                "least_eigenvalue": c.least_eigenvalue,
                "max_adjustment": float(np.abs(c.corr - c.corr_pairwise).max()),
                "names": c.names,
                "corr": c.corr.tolist(),
                "top_pairs": [
                    {
                        "a": c.names[iu[0][k]],
                        "b": c.names[iu[1][k]],
                        "rho": float(c.corr[iu][k]),
                        "se": float(c.se[iu][k]),
                    }
                    for k in top
                ],
                "pooled": {
                    name: {
                        "low": lv.low,
                        "high": lv.high,
                        "merged": lv.merged,
                        "n_levels": len(lv.values),
                    }
                    for name, lv in model.levels.items()
                },
                "rule_changes": vars(changes.get(key, RuleChanges())),
            }
        )

    # 4. fidelity
    logger.info("Fidelity")
    recent = int(tcfg["recent_delinquency_months"])
    payload["rules"] = {
        "real": rule_shares(fit_loans, gen.card, first_month, recent),
        "twin": rule_shares(twin, gen.card, first_month, recent),
    }
    real_terms, twin_terms = loan_terms(real), loan_terms(twin)
    terms = sorted({m.term for m in gen.strata.values()})
    payload["fidelity"] = [
        stratum_fidelity(
            gen,
            term,
            real[fit & (real_terms == term)],
            real[holdout & (real_terms == term)],
            twin[twin_terms == term],
        )
        for term in terms
    ]
    pd_real = term_structure.loc[real[LOAN_ID_COLUMN].to_numpy()].to_numpy("float64")
    payload["mean_pd"] = []
    for term in terms:
        r = float(pd_real[fit & (real_terms == term)].mean())
        tw = float(truth.pd_12m[twin_terms == term].mean())
        payload["mean_pd"].append({"term": term, "real": r, "twin": tw, "relative": tw / r - 1.0})
    payload["outcomes"] = {
        "real": outcome_summary(real[fit], target),
        "twin": outcome_summary(twin, target),
    }

    # utility and privacy
    logger.info("Utility")
    payload["utility"] = utility(
        real,
        fit,
        holdout,
        twin,
        term_structure,
        cfg,
        np.random.default_rng([cfg.seed, UTILITY_STREAM]),
    )
    logger.info("Privacy")
    payload["privacy"] = privacy(
        privacy_frame(real[fit], first_month),
        privacy_frame(real[holdout], first_month),
        privacy_frame(twin, first_month),
        cfg,
        np.random.default_rng([cfg.seed, PRIVACY_STREAM]),
    )

    # 5. planted truth
    logger.info("Planted truth")
    pt = payload["planted_truth"] = {
        "rho_bound": RHO_BOUND,
        "far_z": FAR_Z,
        "copula": copula_recovery(gen, raw_draws, cfg),
        "hazards": hazard_recovery(gen, twin, hd.panel, int(tcfg["refit_min_indicator_loans"])),
    }
    family, floor = float(tcfg["tolerance"]["family_error"]), float(tcfg["tolerance"]["z_max"])
    pt["limits"] = {
        "copula": family_z_limit(sum(r["n_pairs"] for r in pt["copula"]), family, floor),
        "hazards": family_z_limit(pt["hazards"]["n_coefficients"], family, floor),
    }
    pt["replications"] = copula_replications(gen, counts, cfg, int(tcfg["planted_replications"]))
    worst_copula = max(pt["copula"], key=lambda r: r["max_abs_z"])
    if worst_copula["max_abs_z"] > pt["limits"]["copula"]:
        pt["large_draw"] = pair_at_large_n(
            gen, worst_copula["key"], *worst_copula["worst_pair"], cfg
        )

    payload["checks"] = stage7_checks(payload, tcfg["tolerance"])
    for c in payload["checks"]:
        logger.info("%s: %s (%s)", "PASS" if c["passed"] else "FAIL", c["check"], c["detail"])
    write_json(payload, metrics_path)
    logger.info("Wrote %s", write_stage7_report(report_path, read_json(metrics_path)))
    if not all(c["passed"] for c in payload["checks"]):
        raise SystemExit("Stage 7 checks failed.")


if __name__ == "__main__":
    main()

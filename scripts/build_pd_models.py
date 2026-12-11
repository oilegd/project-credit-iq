"""Stage 2: four PD models on the fixed-horizon default flags, and their comparison.

Reads ``data/processed/loans_horizon.parquet`` (``scripts/build_horizon_data.py``).

Order of work for each horizon:

1. fit on the training split (boosting and the network stop on the validation split);
2. move loans of the selection split along each constrained input: with
   ``pd_models.selection.require_declared_directions`` only a model without a wrong-way
   step there may be chosen;
3. choose a model on the selection split by the rule in ``pd_models.selection``;
4. fit each model's calibrator on the calibration split;
5. only then score the test split.

Usage (from the repository root):
    python scripts/build_pd_models.py
    python scripts/build_pd_models.py --skip-test      # stop after step 2
"""

from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from statsmodels.stats.proportion import proportion_confint

from creditiq.cli import base_parser, config_from_args, require_file
from creditiq.config import Config
from creditiq.data.simulator import simulate_loans
from creditiq.data.split import SPLIT_COLUMN
from creditiq.data.target import LOAN_ID_COLUMN, horizon_target_name, term_months
from creditiq.features.build_features import (
    FeatureSpec,
    engineered_column_groups,
    feature_raw_sources,
    resolve_feature_spec,
)
from creditiq.features.leakage_checks import forbidden_columns
from creditiq.models.artifacts import read_json, write_json
from creditiq.models.calibrate import select_calibration
from creditiq.models.evaluate import gini, grouped_bootstrap_ci, risk_metrics
from creditiq.models.pd_models import (
    EBM,
    MLP,
    MODEL_LABELS,
    MONOTONE_GBM,
    SCORECARD,
    UNCONSTRAINED_GBM,
    FittedPD,
    feature_directions,
    fit_ebm_pd,
    fit_gbm_pd,
    fit_mlp_pd,
    fit_scorecard_pd,
    grouped_bootstrap_difference,
    input_grid,
    rank_agreement,
    select_simplest,
    wrong_way_steps,
)
from creditiq.reporting.stage_reports import write_stage2_report
from creditiq.survival.recovery import simulated_horizon_loans

logger = logging.getLogger("build_pd_models")

HORIZON_FILE = "loans_horizon.parquet"
SCORES_FILE = "pd_scores.parquet"
MODELS_SUBDIR = "pd_models"
STAGE0_METRICS = "stage0_foundations.json"


def fit_models(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    target: str,
    spec: FeatureSpec,
    cfg: Config,
    directions: dict[str, int],
    names: list[str],
) -> dict[str, FittedPD]:
    fitters = {
        SCORECARD: lambda: fit_scorecard_pd(train, target, spec, cfg, directions),
        EBM: lambda: fit_ebm_pd(train, target, spec, cfg),
        MONOTONE_GBM: lambda: fit_gbm_pd(train, valid, target, spec, cfg, directions),
        MLP: lambda: fit_mlp_pd(train, valid, target, spec, cfg),
        UNCONSTRAINED_GBM: lambda: fit_gbm_pd(train, valid, target, spec, cfg, None),
    }
    out = {}
    for name in names:
        out[name] = fitters[name]()
        logger.info("%s fitted on %s in %.0f s", name, target, out[name].fit_seconds)
    return out


def issue_month(frame: pd.DataFrame, cfg: Config) -> np.ndarray:
    return frame[cfg["split"]["date_column"]].dt.to_period("M").astype(str).to_numpy()


def check_sample(frame: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The loans of one split that the wrong-way check moves."""
    n = min(int(cfg["pd_models"]["monotone_check"]["n_loans"]), len(frame))
    return frame.sample(n=n, random_state=cfg.seed)


def wrong_way_table(
    models: dict[str, FittedPD], loans: pd.DataFrame, train: pd.DataFrame, cfg: Config
) -> dict[str, dict[str, Any]]:
    """Move each constrained raw input of ``loans`` along its grid, for every model."""
    pcfg = cfg["pd_models"]
    check_cfg = pcfg["monotone_check"]
    table: dict[str, dict[str, Any]] = {}
    for raw_input, direction in pcfg["monotone"].items():
        grid = input_grid(
            train[raw_input], int(check_cfg["grid_points"]), float(check_cfg["upper_quantile"])
        )
        table[raw_input] = {
            m: wrong_way_steps(model.predict_proba, loans, raw_input, int(direction), grid)
            | {"grid_points": len(grid)}
            for m, model in models.items()
        }
    return table


def wrong_way_total(table: dict[str, dict[str, Any]], model: str) -> tuple[int, int]:
    """Wrong-way steps and steps checked for one model, summed over the inputs."""
    wrong = sum(round(r[model]["share_wrong_steps"] * r[model]["n_steps"]) for r in table.values())
    return int(wrong), int(sum(r[model]["n_steps"] for r in table.values()))


def eligible_models(selection: dict[str, Any]) -> list[str]:
    """Candidates the selection rule may choose, from the saved selection results."""
    order = selection["order"]
    if not selection["require_declared_directions"]:
        return list(order)
    return [m for m in order if selection["wrong_way_steps"][m] == 0]


def low_end_check(
    test: pd.DataFrame, y: np.ndarray, calibrated: dict[str, np.ndarray], cfg: Config
) -> list[dict[str, Any]]:
    """Calibrated PDs against observed defaults where the data contradict a declared direction.

    The declared directions make the lowest values of these inputs the safest; the training
    loans say otherwise (warning W17). The last row is every test loan, for comparison.
    """
    segments = [
        (f"{raw} <= {upper}", (test[raw] <= upper).to_numpy())
        for raw, upper in cfg["pd_models"]["low_end"].items()
    ]
    segments.append(("all test loans", np.ones(len(test), dtype=bool)))
    rows = []
    for name, mask in segments:
        k, n = int(y[mask].sum()), int(mask.sum())
        lower, upper = proportion_confint(k, n, alpha=0.05, method="wilson")
        rows.append(
            {
                "segment": name,
                "n": n,
                "defaults": k,
                "default_rate": k / n,
                "default_rate_lower": float(lower),
                "default_rate_upper": float(upper),
                "mean_pd": {m: float(p[mask].mean()) for m, p in calibrated.items()},
            }
        )
    return rows


def direction_evidence(
    train: pd.DataFrame, target: str, spec: FeatureSpec, cfg: Config, reasons: dict[str, str]
) -> list[dict[str, Any]]:
    """Declared direction of each constrained input next to what the training data show."""
    monotone = cfg["pd_models"]["monotone"]
    per_feature = feature_directions(spec, monotone)
    y = train[target].astype(float)
    rows = []
    for raw, direction in monotone.items():
        values = train[raw]
        seen = values.notna()
        x = values[seen].astype("int64") if values.dtype.kind == "M" else values[seen]
        x = pd.to_numeric(x).astype("float64")
        rho = float(x.rank().corr(y[seen].rank()))
        low_cut, high_cut = x.quantile(0.2), x.quantile(0.8)
        low = y[seen][x <= low_cut]
        # Many inputs are zero for most borrowers: then "high" is everything above the low end.
        high = y[seen][x >= high_cut] if high_cut > low_cut else y[seen][x > low_cut]
        rows.append(
            {
                "input": raw,
                "declared": int(direction),
                "reason": reasons.get(f"pd_models.monotone.{raw}", ""),
                "rank_correlation_train": rho,
                "agrees": bool(np.sign(rho) == np.sign(direction)),
                "default_rate_low_end": float(low.mean()),
                "default_rate_high_end": float(high.mean()),
                "features": {
                    f: d for f, d in per_feature.items() if raw in feature_raw_sources(f, spec)
                },
            }
        )
    return rows


def label_maturity_check(
    chosen: str,
    frames: dict[str, pd.DataFrame],
    horizon: int,
    target: str,
    spec: FeatureSpec,
    cfg: Config,
    directions: dict[str, int],
    full_test_score: np.ndarray,
) -> dict[str, Any]:
    """Refit the chosen model on loans whose outcome was known before the first test loan.

    The split is by issue month, but a loan issued in the last months of the training
    period has an outcome that is only complete after the first test loans were made. A
    lender scoring those test loans could not have trained on it. This refit drops such
    loans and measures what the cleaner design costs.
    """
    date_col = cfg["split"]["date_column"]
    train, test = frames["train"], frames["test"]
    first_test = test[date_col].dt.to_period("M").min()
    cutoff = first_test - (horizon + 1)
    month = train[date_col].dt.to_period("M")
    matured = train[month <= cutoff]
    stopped_on = None
    if chosen in (SCORECARD, EBM):
        fit_part, stop_part = matured, matured
    else:  # models that stop on a later split: the last matured quarter plays that role
        stop_part = matured[month[matured.index] > cutoff - 3]
        fit_part = matured[month[matured.index] <= cutoff - 3]
        stopped_on = [str(cutoff - 2), str(cutoff)]
    model = fit_models(fit_part, stop_part, target, spec, cfg, directions, [chosen])[chosen]
    y = test[target].to_numpy()
    score = model.predict_proba(test)
    diff = grouped_bootstrap_difference(
        y,
        score,
        full_test_score,
        issue_month(test, cfg),
        reps=int(cfg["evaluation"]["bootstrap_reps"]),
        ci=float(cfg["evaluation"]["bootstrap_ci"]),
        seed=cfg.seed,
    )
    return {
        "model": chosen,
        "last_training_month": str(cutoff),
        "first_test_month": str(first_test),
        "n_train_full": int(len(train)),
        "n_train_matured": int(len(fit_part)),
        "stopped_on": stopped_on,
        "n_stop": None if stopped_on is None else int(len(stop_part)),
        "test_gini_matured": gini(y, score),
        "test_gini_full": gini(y, full_test_score),
        "difference": diff,
    }


def scorecard_payload(card, frames: dict[str, pd.DataFrame], target: str) -> dict[str, Any]:
    """Tables of the scorecard, and what rounding the points to whole numbers costs."""
    valid = frames["validation"]
    y = valid[target].to_numpy()
    exact = -card.score(valid)
    rounded = -card.score(valid, rounded=True)
    points = card.points_table()
    return {
        "features": card.features,
        "iv_table": card.iv_table.to_dict(orient="records"),
        "inference": card.inference.to_dict(orient="records"),
        "dropped": card.dropped,
        "fit_stats": card.fit_stats,
        "scaling": card.scaling,
        "points": points.to_dict(orient="records"),
        "score_range": [
            float(points.groupby("feature")["points_rounded"].min().sum()),
            float(points.groupby("feature")["points_rounded"].max().sum()),
        ],
        "rounding": {
            "split": "validation",
            "gini_exact": gini(y, exact),
            "gini_rounded": gini(y, rounded),
        },
    }


def run_horizon(
    horizon: int,
    frames: dict[str, pd.DataFrame],
    spec: FeatureSpec,
    cfg: Config,
    directions: dict[str, int],
    skip_test: bool,
    chosen_override: str | None,
) -> tuple[dict[str, Any], dict[str, FittedPD], dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Fit, select, calibrate and (unless ``skip_test``) test the models of one horizon."""
    pcfg = cfg["pd_models"]
    target = horizon_target_name(horizon)
    order = list(pcfg["selection"]["complexity_order"])
    sel_split = pcfg["selection"]["split"]
    tolerance = float(pcfg["selection"]["tolerance_gini"])
    reps = int(cfg["evaluation"]["bootstrap_reps"])
    ci = float(cfg["evaluation"]["bootstrap_ci"])

    models = fit_models(
        frames["train"],
        frames["validation"],
        target,
        spec,
        cfg,
        directions,
        [*order, UNCONSTRAINED_GBM],
    )
    opened = ["train", "validation", "calibration"]  # the test split is scored last
    scores = {s: {m: models[m].predict_proba(frames[s]) for m in models} for s in opened}
    y = {s: frames[s][target].to_numpy() for s in opened}

    # --- selection, before the test split is scored ------------------------------------
    sel_scores = {m: gini(y[sel_split], scores[sel_split][m]) for m in order}
    require = bool(pcfg["selection"]["require_declared_directions"])
    sel_sample = check_sample(frames[sel_split], cfg)
    sel_wrong = wrong_way_table(models, sel_sample, frames["train"], cfg)
    wrong_counts = {m: wrong_way_total(sel_wrong, m) for m in models}
    selection: dict[str, Any] = {
        "split": sel_split,
        "tolerance_gini": tolerance,
        "order": order,
        "gini": sel_scores,
        "best": max(sel_scores, key=sel_scores.get),
        "require_declared_directions": require,
        "wrong_way_loans": int(len(sel_sample)),
        "wrong_way_steps": {m: wrong_counts[m][0] for m in models},
        "wrong_way_steps_checked": {m: wrong_counts[m][1] for m in models},
        "wrong_way": sel_wrong,
    }
    eligible = eligible_models(selection)
    rule_choice = select_simplest(sel_scores, order, tolerance, eligible)
    chosen = chosen_override or rule_choice
    selection |= {
        "eligible": eligible,
        "best_eligible": max(eligible, key=sel_scores.get),
        "rule_choice": rule_choice,
        "choice_without_requirement": select_simplest(sel_scores, order, tolerance),
        "chosen": chosen,
        "rule_applied_here": chosen_override is None,
    }
    sel_months = issue_month(frames[sel_split], cfg)
    sel_diffs = {
        m: grouped_bootstrap_difference(
            y[sel_split],
            scores[sel_split][m],
            scores[sel_split][chosen],
            sel_months,
            reps,
            ci,
            cfg.seed,
        )
        for m in order
        if m != chosen
    }
    selection["difference_to_chosen"] = sel_diffs
    logger.info(
        "%s: selection Gini %s, eligible %s -> chosen %s", target, sel_scores, eligible, chosen
    )

    # --- calibration mapping of every model, fitted on the calibration split -------------
    ccfg = cfg["model"]["calibration"]
    calibrators = {}
    for m in models:
        calibrators[m], _ = select_calibration(
            scores["calibration"][m],
            y["calibration"],
            methods=ccfg["methods"],
            cv_folds=int(ccfg["cv_folds"]),
            metric=ccfg["selection_metric"],
            seed=cfg.seed,
        )

    model_rows: dict[str, Any] = {}
    for m, fitted in models.items():
        details = {k: v for k, v in fitted.details.items() if k not in {"term_importance"}}
        if "term_importance" in fitted.details:
            details["top_terms"] = dict(list(fitted.details["term_importance"].items())[:10])
        model_rows[m] = {
            "label": fitted.label,
            "candidate": m in order,
            "calibration_method": calibrators[m].method,
            "train": risk_metrics(y["train"], scores["train"][m]),
            "validation": risk_metrics(y["validation"], scores["validation"][m]),
            "calibration": risk_metrics(y["calibration"], scores["calibration"][m]),
            "details": details,
        }

    payload: dict[str, Any] = {
        "horizon": horizon,
        "target": target,
        "splits": {
            s: {"n": int(len(frames[s])), "default_rate": float(frames[s][target].mean())}
            for s in frames
        },
        "selection": selection,
        "models": model_rows,
    }
    calibrated: dict[str, dict[str, np.ndarray]] = {
        s: {m: calibrators[m].transform(scores[s][m]) for m in models} for s in opened
    }
    if skip_test:
        return payload, models, calibrators, calibrated

    # --- test split ---------------------------------------------------------------------
    test = frames["test"]
    scores["test"] = {m: models[m].predict_proba(test) for m in models}
    y["test"] = test[target].to_numpy()
    calibrated["test"] = {m: calibrators[m].transform(scores["test"][m]) for m in models}
    months = issue_month(test, cfg)
    terms = term_months(test["term"]).to_numpy()
    for m in models:
        raw, cal = scores["test"][m], calibrated["test"][m]
        boot = grouped_bootstrap_ci(y["test"], raw, months, reps, ci, cfg.seed, {"gini": gini})
        model_rows[m]["test"] = risk_metrics(y["test"], raw)
        model_rows[m]["test_calibrated"] = risk_metrics(y["test"], cal)
        model_rows[m]["test_gini_ci"] = boot["gini"]
        model_rows[m]["test_gini_by_term"] = {
            int(t): gini(y["test"][terms == t], raw[terms == t]) for t in np.unique(terms)
        }
        model_rows[m]["test_gini_by_month"] = {
            mo: gini(y["test"][months == mo], raw[months == mo]) for mo in np.unique(months)
        }
    payload["test_differences_to_chosen"] = {
        m: grouped_bootstrap_difference(
            y["test"], scores["test"][m], scores["test"][chosen], months, reps, ci, cfg.seed
        )
        for m in models
        if m != chosen
    }
    payload["constraint_cost"] = grouped_bootstrap_difference(
        y["test"],
        scores["test"][MONOTONE_GBM],
        scores["test"][UNCONSTRAINED_GBM],
        months,
        reps,
        ci,
        cfg.seed,
    )
    spearman, overlap = rank_agreement(
        {m: scores["test"][m] for m in order}, float(pcfg["agreement"]["top_share"])
    )
    payload["agreement"] = {
        "top_share": float(pcfg["agreement"]["top_share"]),
        "spearman": spearman.to_dict(),
        "top_overlap": overlap.to_dict(),
    }

    # No wrong-way step: move each constrained raw input, everything else fixed.
    sample = check_sample(test, cfg)
    payload["wrong_way"] = wrong_way_table(models, sample, frames["train"], cfg)
    if chosen_override is None:  # headline horizon only
        payload["monotone_methods"] = monotone_method_check(
            frames, target, spec, cfg, directions, sample, models[MONOTONE_GBM]
        )
        payload["low_end"] = low_end_check(test, y["test"], calibrated["test"], cfg)
    return payload, models, calibrators, calibrated


MONOTONE_METHODS = ("basic", "intermediate", "advanced")


def monotone_method_check(
    frames: dict[str, pd.DataFrame],
    target: str,
    spec: FeatureSpec,
    cfg: Config,
    directions: dict[str, int],
    sample: pd.DataFrame,
    configured: FittedPD,
) -> list[dict[str, Any]]:
    """Do LightGBM's three ways of enforcing monotone constraints all hold?

    Each method is fitted with the same grid and moved along every constrained input.
    """
    pcfg = cfg["pd_models"]
    y = frames["test"][target].to_numpy()
    rows = []
    for method in MONOTONE_METHODS:
        if method == pcfg["monotone_gbm"]["method"]:
            model = configured
        else:
            other = cfg.with_overrides({"pd_models": {"monotone_gbm": {"method": method}}})
            model = fit_gbm_pd(
                frames["train"], frames["validation"], target, spec, other, directions
            )
        wrong_steps, steps, largest, inputs = 0.0, 0, 0.0, []
        for raw_input, direction in pcfg["monotone"].items():
            grid = input_grid(
                frames["train"][raw_input],
                int(pcfg["monotone_check"]["grid_points"]),
                float(pcfg["monotone_check"]["upper_quantile"]),
            )
            res = wrong_way_steps(model.predict_proba, sample, raw_input, int(direction), grid)
            wrong_steps += res["share_wrong_steps"] * res["n_steps"]
            steps += res["n_steps"]
            largest = max(largest, res["largest_wrong_move"])
            if res["share_wrong_steps"] > 0:
                inputs.append(raw_input)
        rows.append(
            {
                "method": method,
                "used": method == pcfg["monotone_gbm"]["method"],
                "n_steps": steps,
                "wrong_steps": int(round(wrong_steps)),
                "largest_wrong_move": largest,
                "inputs_affected": inputs,
                "test_gini": gini(y, model.predict_proba(frames["test"])),
            }
        )
    return rows


def planted_truth(cfg: Config, spec: FeatureSpec, directions: dict[str, int]) -> dict[str, Any]:
    """Fit the same four models on simulated loans and compare them with the planted PD."""
    pcfg = cfg["pd_models"]
    n = int(pcfg["planted_truth"]["n_loans"])
    seed = int(cfg["simulator"]["seed"])
    horizon = int(pcfg["horizons"][0])
    target = horizon_target_name(horizon)
    sim = simulate_loans(n, seed=seed)
    loans = simulated_horizon_loans(sim, cfg)
    true_pd = sim.truth[f"pd_true_{horizon}m"].to_numpy()
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    frames = {s: loans[split == s] for s in ("train", "validation", "test")}
    order = list(pcfg["selection"]["complexity_order"])
    models = fit_models(frames["train"], frames["validation"], target, spec, cfg, directions, order)
    is_test = split == "test"
    y = frames["test"][target].to_numpy()
    truth_gini = gini(y, true_pd[is_test])
    gap_max = float(pcfg["planted_truth"]["gini_gap_max"])
    rows = []
    for m in order:
        p = models[m].predict_proba(frames["test"])
        g = gini(y, p)
        rows.append(
            {
                "model": m,
                "label": MODEL_LABELS[m],
                "gini": g,
                "gap_to_truth": truth_gini - g,
                "rank_correlation_with_true_pd": float(
                    pd.Series(p).rank().corr(pd.Series(true_pd[is_test]).rank())
                ),
                "mean_predicted": float(p.mean()),
                "passed": bool(abs(truth_gini - g) <= gap_max),
            }
        )
    # The scorecard once more on a larger sample: estimation noise must shrink.
    n_large = int(pcfg["planted_truth"]["n_loans_large"])
    sim_l = simulate_loans(n_large, seed=seed)
    loans_l = simulated_horizon_loans(sim_l, cfg)
    split_l = loans_l[SPLIT_COLUMN].astype("string").to_numpy()
    train_l, test_l = loans_l[split_l == "train"], loans_l[split_l == "test"]
    card_l = fit_scorecard_pd(train_l, target, spec, cfg, directions)
    y_l = test_l[target].to_numpy()
    truth_l = gini(y_l, sim_l.truth[f"pd_true_{horizon}m"].to_numpy()[split_l == "test"])
    large = {
        "n_loans": n_large,
        "n_train": int(len(train_l)),
        "n_train_defaults": int(train_l[target].sum()),
        "true_pd_gini": truth_l,
        "scorecard_gini": gini(y_l, card_l.predict_proba(test_l)),
    }
    large["gap_to_truth"] = large["true_pd_gini"] - large["scorecard_gini"]
    return {
        "large_sample": large,
        "n_train_defaults": int(frames["train"][target].sum()),
        "n_loans": n,
        "seed": seed,
        "target": target,
        "n_train": int(len(frames["train"])),
        "n_test": int(is_test.sum()),
        "n_test_defaults": int(y.sum()),
        "default_rate_test": float(y.mean()),
        "mean_true_pd_test": float(true_pd[is_test].mean()),
        "true_pd_gini": truth_gini,
        "gini_gap_max": gap_max,
        "rows": rows,
    }


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Fit and select only; the test split is not scored and nothing is written.",
    )
    parser.add_argument("--skip-planted", action="store_true", help="Skip the simulated check.")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rewrite the report from the saved metrics file; fits nothing.",
    )
    args = parser.parse_args()
    cfg = config_from_args(args)
    metrics_path = cfg.path("metrics_dir") / "stage2_pd_models.json"
    report_path = cfg.path("reports_dir") / "stages" / "02_pd_models.md"
    if args.report_only:
        saved_payload = read_json(require_file(metrics_path, "Run without --report-only first"))
        logger.info("Wrote %s", write_stage2_report(report_path, saved_payload))
        return
    pcfg = cfg["pd_models"]
    spec = resolve_feature_spec(cfg.raw, pcfg["feature_set"])
    directions = feature_directions(spec, pcfg["monotone"])
    horizons = [int(h) for h in pcfg["horizons"]]
    if horizons[0] != int(cfg["target"]["horizon"]["headline_months"]):
        raise ValueError("pd_models.horizons must start with the headline horizon.")

    processed_dir = cfg.path("processed_dir")
    loans = pd.read_parquet(
        require_file(processed_dir / HORIZON_FILE, "Run: python scripts/build_horizon_data.py")
    )
    targets = [horizon_target_name(h) for h in horizons]
    forbidden = forbidden_columns(cfg["feature_catalog"])
    used = set(spec.model_input_columns)
    split = loans[SPLIT_COLUMN].astype("string")
    frames = {s: loans[(split == s).to_numpy()] for s in split.unique()}

    register = yaml.safe_load(
        (cfg.root / "config" / "input_register.yaml").read_text(encoding="utf-8")
    )
    reasons = {e["key"]: " ".join(str(e["reason"]).split()) for e in register["inputs"]}
    numeric, categorical = engineered_column_groups(spec)
    payload: dict[str, Any] = {
        "feature_set": spec.name,
        "n_inputs": len(spec.model_input_columns),
        "n_features": len(numeric) + len(categorical),
        "horizons": horizons,
        "test_opened": not args.skip_test,
        "directions": direction_evidence(frames["train"], targets[0], spec, cfg, reasons),
        "settings": {
            "scorecard": dict(pcfg["scorecard"]),
            "ebm": dict(pcfg["ebm"]),
            "mlp": dict(pcfg["mlp"]),
            "monotone_gbm": dict(pcfg["monotone_gbm"]),
            "gbm_grid": cfg["model"]["lightgbm"]["param_grid"],
            "bootstrap_reps": int(cfg["evaluation"]["bootstrap_reps"]),
            "monotone_check": dict(pcfg["monotone_check"]),
        },
        "by_horizon": {},
    }

    scores_out = loans[[LOAN_ID_COLUMN, SPLIT_COLUMN]].copy()
    chosen: str | None = None
    saved: dict[str, Any] = {}
    for h in horizons:
        result, models, calibrators, calibrated = run_horizon(
            h, frames, spec, cfg, directions, args.skip_test, chosen
        )
        chosen = chosen or result["selection"]["chosen"]
        target = horizon_target_name(h)
        if h == horizons[0]:
            payload["scorecard"] = scorecard_payload(models[SCORECARD].model, frames, target)
        if not args.skip_test:
            if h == horizons[0]:
                full = models[chosen].predict_proba(frames["test"])
                result["label_maturity"] = label_maturity_check(
                    chosen, frames, h, target, spec, cfg, directions, full
                )
            for m in models:
                column = pd.concat(
                    [pd.Series(calibrated[s][m], index=frames[s].index) for s in calibrated]
                )
                scores_out[f"pd_{h}m_{m}"] = column.reindex(scores_out.index)
            scores_out[f"pd_{h}m"] = scores_out[f"pd_{h}m_{chosen}"]
            saved[target] = {"models": models, "calibrators": calibrators, "chosen": chosen}
        payload["by_horizon"][str(h)] = result
    payload["chosen"] = chosen

    if not args.skip_planted:
        payload["planted_truth"] = planted_truth(cfg, spec, directions)

    # --- baseline from Stage 0 and checks ----------------------------------------------
    stage0 = cfg.path("metrics_dir") / STAGE0_METRICS
    if stage0.is_file():
        base = read_json(stage0).get("baseline") or {}
        payload["baseline"] = {r["target"]: r for r in base.get("rows", [])}
    head = payload["by_horizon"][str(horizons[0])]
    card = payload["scorecard"]
    coefs = [r for r in card["inference"] if r["term"] != "const"]
    checks = [
        {
            "check": "No model input is an outcome or post-origination column",
            "passed": not (used & forbidden) and not (used & set(targets)),
            "detail": f"{len(used)} raw inputs checked against {len(forbidden)} forbidden columns",
        },
        {
            "check": "Every scorecard coefficient has the expected (negative) sign",
            "passed": all(r["coefficient"] < 0 for r in coefs),
            "detail": f"{len(coefs)} features; largest coefficient "
            f"{max(r['coefficient'] for r in coefs):.3f}",
        },
        {
            "check": "The chosen model follows the registered selection rule",
            "passed": head["selection"]["chosen"]
            == select_simplest(
                head["selection"]["gini"],
                head["selection"]["order"],
                head["selection"]["tolerance_gini"],
                eligible_models(head["selection"]),
            ),
            "detail": f"{MODEL_LABELS[chosen]} on the {head['selection']['split']} split; "
            "eligible: " + ", ".join(MODEL_LABELS[m] for m in eligible_models(head["selection"])),
        },
    ]
    if not args.skip_test:
        pd_columns = [c for c in scores_out.columns if c.startswith("pd_")]
        checks.append(
            {
                "check": "One PD per loan, horizon and model, none missing",
                "passed": len(scores_out) == len(loans)
                and scores_out[LOAN_ID_COLUMN].is_unique
                and not scores_out[pd_columns].isna().any().any(),
                "detail": f"{len(scores_out):,} loans x {len(pd_columns)} PD columns",
            }
        )
        must_hold = [MONOTONE_GBM, SCORECARD]
        if head["selection"]["require_declared_directions"] and chosen not in must_hold:
            must_hold.append(chosen)
        for name in must_hold:
            totals = [
                wrong_way_total(payload["by_horizon"][str(h)]["wrong_way"], name) for h in horizons
            ]
            checks.append(
                {
                    "check": f"No wrong-way step on the test loans: {MODEL_LABELS[name]}",
                    "passed": sum(t[0] for t in totals) == 0,
                    "detail": f"{sum(t[1] for t in totals):,} steps across "
                    f"{len(head['wrong_way'])} inputs and {len(horizons)} horizons",
                }
            )
    if "planted_truth" in payload:
        pt = payload["planted_truth"]
        checks.append(
            {
                "check": "Each model ranks simulated loans close to the planted PD",
                "passed": all(r["passed"] for r in pt["rows"]),
                "detail": f"largest Gini gap {max(abs(r['gap_to_truth']) for r in pt['rows']):.3f}"
                f" (limit {pt['gini_gap_max']})",
            }
        )
    payload["checks"] = checks
    for c in checks:
        logger.info("%s: %s (%s)", "PASS" if c["passed"] else "FAIL", c["check"], c["detail"])

    if args.skip_test:
        sel = head["selection"]
        logger.info("Test split not opened. Selection Gini: %s", sel["gini"])
        logger.info("Differences to the chosen model: %s", sel["difference_to_chosen"])
        if "planted_truth" in payload:
            logger.info("Planted truth: %s", payload["planted_truth"])
        return

    scores_out.to_parquet(processed_dir / SCORES_FILE, index=False)
    models_dir = cfg.path("models_dir") / MODELS_SUBDIR
    models_dir.mkdir(parents=True, exist_ok=True)
    for target, bundle in saved.items():
        joblib.dump(bundle, models_dir / f"{target}.joblib")
    write_json(payload, metrics_path)
    # The report is written from the saved file, so --report-only reproduces it exactly.
    report = write_stage2_report(report_path, read_json(metrics_path))
    logger.info("Wrote %s", report)
    if not all(c["passed"] for c in checks):
        raise SystemExit("Stage 2 checks failed.")


if __name__ == "__main__":
    main()

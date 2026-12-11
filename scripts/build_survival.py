"""Stage 4: competing-risks survival - when loans default or prepay, and the PD term structure.

Reads ``data/processed/loans_horizon.parquet`` and ``loan_month_panel.parquet``
(``scripts/build_horizon_data.py``) and, for the comparison at 12 months, the Stage 2
outputs (``scripts/build_pd_models.py``).

1. Non-parametric curves on the training split: Aalen-Johansen cumulative incidence of
   default, prepayment and maturity, and Kaplan-Meier for default with the other exits
   treated as censoring, by term and by grade.
2. Hazard models on the loan-months of the training loans in the panel sample: a
   multinomial logit and a multiclass LightGBM (stopped on the validation split).
3. A term structure for every loan; backtests by issue quarter; the 12-month value against
   the Stage 2 model; a check of the declared directions.
4. The same estimators on simulated loans with planted hazards.

Usage (from the repository root):
    python scripts/build_survival.py
    python scripts/build_survival.py --report-only
"""

from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd

from creditiq.cli import base_parser, config_from_args, require_file
from creditiq.config import Config
from creditiq.data.panel import EVENT_COLUMN, build_loan_month_panel
from creditiq.data.simulator import (
    cumulative_incidence,
    dependent_risk_spec,
    net_default_probability,
    simulate_loans,
)
from creditiq.data.split import SPLIT_COLUMN
from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_MONTH_COLUMN,
    EXIT_PREPAYMENT,
    EXIT_TYPE_COLUMN,
    LOAN_ID_COLUMN,
    horizon_target_name,
)
from creditiq.features.build_features import FeatureSpec, resolve_feature_spec
from creditiq.models.artifacts import read_json, write_json
from creditiq.models.evaluate import gini, grouped_bootstrap_ci
from creditiq.models.pd_models import (
    MODEL_LABELS,
    feature_directions,
    grouped_bootstrap_difference,
    input_grid,
)
from creditiq.reporting.stage_reports import write_stage4_report
from creditiq.survival.hazard import (
    CAUSE_NAMES,
    HazardGBM,
    HazardMNL,
    bands,
    fit_hazard_gbm,
    fit_hazard_mnl,
    loan_terms,
)
from creditiq.survival.nonparametric import EXIT_CAUSES, aalen_johansen, curves_at, loan_exits
from creditiq.survival.recovery import simulated_horizon_loans
from creditiq.survival.term_structure import mean_curves, summarise

logger = logging.getLogger("build_survival")

HORIZON_FILE = "loans_horizon.parquet"
PANEL_FILE = "loan_month_panel.parquet"
SCORES_FILE = "pd_scores.parquet"
OUT_FILE = "term_structure.parquet"
MODELS_SUBDIR = "survival"
STAGE2_METRICS = "stage2_pd_models.json"
HORIZONS = (12, 24, 36)
EXIT_LABELS = {1: "default", 2: "prepayment", 3: "maturity"}


def issue_month(frame: pd.DataFrame, cfg: Config) -> np.ndarray:
    return frame[cfg["split"]["date_column"]].dt.to_period("M").astype(str).to_numpy()


def observed_by(frame: pd.DataFrame, exit_type: str, months: int) -> np.ndarray:
    """1 if the loan exited by ``exit_type`` on or before month ``months``."""
    hit = frame[EXIT_TYPE_COLUMN].astype("string") == exit_type
    return (hit & (frame[EXIT_MONTH_COLUMN].astype("float64") <= months)).to_numpy().astype(int)


# --- 1. non-parametric ---------------------------------------------------------------------


def life_table(
    time: np.ndarray, cause: np.ndarray, term: np.ndarray, band_starts: list[int]
) -> list[dict[str, Any]]:
    """Monthly default and prepayment rates of the loans still on book, by term and band.

    A rate is the exits in the band divided by the loan-months at risk in it: the average
    monthly hazard of the band, before any covariate.
    """
    rows = []
    for t in sorted(int(v) for v in np.unique(term)):
        sel = term == t
        table = aalen_johansen(time[sel], cause[sel], EXIT_CAUSES, max_time=t)
        for start, end in bands(band_starts, 1, t):
            part = table[(table["month"] >= start) & (table["month"] <= end)]
            at_risk = int(part["at_risk"].sum())
            rows.append(
                {
                    "term": t,
                    "start": start,
                    "end": end,
                    "loan_months": at_risk,
                    "default_events": int(part["exits_1"].sum()),
                    "prepayment_events": int(part["exits_2"].sum()),
                    "default_rate": float(part["exits_1"].sum() / at_risk),
                    "prepayment_rate": float(part["exits_2"].sum() / at_risk),
                }
            )
    return rows


def nonparametric(train: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """Aalen-Johansen and naive Kaplan-Meier curves by term and by grade (training split)."""
    reps, seed = int(cfg["evaluation"]["bootstrap_reps"]), cfg.seed
    report_months = [int(m) for m in cfg["survival"]["report_months"]]
    time, cause = loan_exits(train)
    term = loan_terms(train)
    band_starts = [int(m) for m in cfg["survival"]["baseline_bands"]["prepayment"]]
    by_term = []
    for t in sorted(np.unique(term)):
        sel = term == t
        months = [m for m in report_months if m <= t]
        months = sorted({*months, int(t)})
        curves = curves_at(time[sel], cause[sel], EXIT_CAUSES, months, reps, seed)
        curves["cause"] = curves["cause"].map(EXIT_LABELS)
        by_term.append({"term": int(t), "n": int(sel.sum()), "curves": curves.to_dict("records")})
    grades = train["grade"].astype("string").to_numpy()
    by_grade = []
    for g in sorted(np.unique(grades)):
        sel = grades == g
        curves = curves_at(time[sel], cause[sel], (1, 2), list(HORIZONS), reps, seed)
        curves["cause"] = curves["cause"].map(EXIT_LABELS)
        by_grade.append({"grade": str(g), "n": int(sel.sum()), "curves": curves.to_dict("records")})
    pooled = curves_at(time, cause, (1, 2), list(HORIZONS), reps, seed)
    observed = {h: float(train[horizon_target_name(h)].mean()) for h in HORIZONS}
    default_cif = pooled[pooled["cause"] == 1].set_index("month")["cif"]
    gap = max(abs(float(default_cif[h]) - observed[h]) for h in HORIZONS)
    return {
        "by_term": by_term,
        "life_table": life_table(time, cause, term, band_starts),
        "by_grade": by_grade,
        "pooled": pooled.assign(cause=pooled["cause"].map(EXIT_LABELS)).to_dict("records"),
        "observed_default_rate": {str(h): v for h, v in observed.items()},
        "max_gap_to_observed": float(gap),
        "n_open": int((cause == 0).sum()),
        "min_months_open": int(time[cause == 0].min()) if (cause == 0).any() else None,
    }


# --- 2. and 3. hazard models and term structures ----------------------------------------------


def term_structures(
    model: HazardMNL | HazardGBM, loans: pd.DataFrame, max_month: int | None, lifetime: bool
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-loan summary and mean curves by split and term."""
    h_d, h_p = (
        model.hazards(loans) if isinstance(model, HazardMNL) else model.hazards(loans, max_month)
    )
    term = loan_terms(loans)
    summary = summarise(h_d, h_p, term, HORIZONS, lifetime=lifetime)
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    curves = {}
    for s in ("train", "validation", "calibration", "test"):
        for t in sorted(np.unique(term)):
            sel = (split == s) & (term == t)
            months = list(range(1, min(int(t), h_d.shape[1]) + 1))
            curves[f"{s}_{int(t)}"] = mean_curves(h_d[sel], h_p[sel], months)
    return summary, curves


def observed_curves(loans: pd.DataFrame) -> dict[str, Any]:
    """Share of loans that defaulted or prepaid by each month, by split and term.

    The shares are exact up to ``exact_to``, the shortest time a loan of the group that is
    still open has been observed; after it the snapshot cuts some loans off.
    """
    term = loan_terms(loans)
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    exit_type = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    month = loans[EXIT_MONTH_COLUMN].astype("float64").to_numpy()
    time, cause = loan_exits(loans)
    out = {}
    for s in ("train", "validation", "calibration", "test"):
        for t in sorted(np.unique(term)):
            sel = (split == s) & (term == t)
            months = list(range(1, int(t) + 1))
            still_open = sel & (cause == 0)
            out[f"{s}_{int(t)}"] = {
                "n": int(sel.sum()),
                "exact_to": int(min(int(t), time[still_open].min()))
                if still_open.any()
                else int(t),
                "months": months,
                "default": [
                    float(((exit_type[sel] == EXIT_DEFAULT) & (month[sel] <= m)).mean())
                    for m in months
                ],
                "prepayment": [
                    float(((exit_type[sel] == EXIT_PREPAYMENT) & (month[sel] <= m)).mean())
                    for m in months
                ],
            }
    return out


def level_table(
    loans: pd.DataFrame,
    preds: dict[str, pd.DataFrame],
    n_fit: int,
    n_fit_loans_by_split: dict[str, int],
) -> list[dict[str, Any]]:
    """Mean PD and prepayment probability against the observed shares, by split and horizon.

    For the training split the z-score compares the mean PD with the observed rate. The
    model was fitted on a sample of the training loans, whose default rate differs from
    the whole split's by sampling error alone; its standard error is
    ``sqrt(p (1 - p) (1 / n_sample - 1 / n_split))``.
    """
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    rows = []
    for s in ("train", "validation", "calibration", "test"):
        sel = split == s
        part = loans[sel]
        for h in HORIZONS:
            y = part[horizon_target_name(h)].to_numpy().astype(float)
            prepaid = observed_by(part, EXIT_PREPAYMENT, h)
            row = {
                "split": s,
                "horizon": h,
                "n": int(sel.sum()),
                "observed_default": float(y.mean()),
                "observed_prepayment": float(prepaid.mean()),
            }
            for name, frame in preds.items():
                row[f"{name}_pd"] = float(frame.loc[sel, f"pd_{h}m"].mean())
                row[f"{name}_prepay"] = float(frame.loc[sel, f"prepay_{h}m"].mean())
            if s == "train":
                p = row["observed_default"]
                se = np.sqrt(p * (1 - p) * (1 / n_fit - 1 / row["n"]))
                row["se_sampling"] = float(se)
                for name in preds:
                    row[f"{name}_z"] = float((row[f"{name}_pd"] - p) / se)
            row["n_in_fit"] = int(n_fit_loans_by_split.get(s, 0))
            rows.append(row)
    return rows


def vintage_backtest(
    loans: pd.DataFrame, preds: dict[str, pd.DataFrame], cfg: Config
) -> list[dict[str, Any]]:
    """Observed against predicted defaults by issue quarter, at each horizon."""
    band = float(cfg["survival"]["backtest"]["ratio_band"])
    quarter = loans[cfg["split"]["date_column"]].dt.to_period("Q").astype(str).to_numpy()
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    rows = []
    for q in sorted(np.unique(quarter)):
        sel = quarter == q
        row: dict[str, Any] = {"quarter": q, "split": str(split[sel][0]), "n": int(sel.sum())}
        for h in HORIZONS:
            observed = int(loans.loc[sel, horizon_target_name(h)].sum())
            row[f"observed_{h}m"] = observed
            for name, frame in preds.items():
                predicted = float(frame.loc[sel, f"pd_{h}m"].sum())
                ratio = observed / predicted
                row[f"{name}_predicted_{h}m"] = predicted
                row[f"{name}_ratio_{h}m"] = ratio
                row[f"{name}_within_{h}m"] = bool(abs(ratio - 1) <= band)
        rows.append(row)
    return rows


def stage2_comparison(
    loans: pd.DataFrame, preds: dict[str, pd.DataFrame], cfg: Config
) -> dict[str, Any] | None:
    """12-month PD of the term structures against the Stage 2 model on the test split."""
    models_dir = cfg.path("models_dir") / "pd_models"
    bundle_path = models_dir / f"{horizon_target_name(12)}.joblib"
    metrics_path = cfg.path("metrics_dir") / STAGE2_METRICS
    scores_path = cfg.path("processed_dir") / SCORES_FILE
    if not (bundle_path.is_file() and metrics_path.is_file() and scores_path.is_file()):
        logger.warning("Stage 2 outputs not found; the 12-month comparison is skipped.")
        return None
    bundle = joblib.load(bundle_path)
    chosen = bundle["chosen"]
    test_mask = (loans[SPLIT_COLUMN].astype("string") == "test").to_numpy()
    test = loans[test_mask]
    y = test[horizon_target_name(12)].to_numpy().astype(int)
    stage2_raw = bundle["models"][chosen].predict_proba(test)
    reported = read_json(metrics_path)["by_horizon"]["12"]["models"][chosen]["test"]["gini"]
    scores = pd.read_parquet(scores_path, columns=[LOAN_ID_COLUMN, "pd_12m"])
    stage2_cal = (
        scores.set_index(LOAN_ID_COLUMN).loc[test[LOAN_ID_COLUMN].to_numpy(), "pd_12m"].to_numpy()
    )
    months = issue_month(test, cfg)
    reps, ci = int(cfg["evaluation"]["bootstrap_reps"]), float(cfg["evaluation"]["bootstrap_ci"])
    series = {"stage2": stage2_raw} | {
        name: frame.loc[test_mask, "pd_12m"].to_numpy() for name, frame in preds.items()
    }
    rows = []
    for name, p in series.items():
        boot = grouped_bootstrap_ci(y, p, months, reps, ci, cfg.seed, {"gini": gini})["gini"]
        row = {"model": name, "gini": boot["point"], "lower": boot["lower"], "upper": boot["upper"]}
        if name != "stage2":
            row["difference_to_stage2"] = grouped_bootstrap_difference(
                y, p, stage2_raw, months, reps, ci, cfg.seed
            )
            row["spearman_with_stage2"] = float(
                pd.Series(p).rank().corr(pd.Series(stage2_raw).rank())
            )
            row["mean_pd"] = float(p.mean())
        else:
            row["mean_pd"] = float(stage2_cal.mean())
        rows.append(row)
    return {
        "chosen": chosen,
        "chosen_label": MODEL_LABELS[chosen],
        "reported_gini": float(reported),
        "recomputed_gini": float(gini(y, stage2_raw)),
        "observed": float(y.mean()),
        "n": int(len(test)),
        "rows": rows,
    }


def direction_check(
    models: dict[str, HazardMNL | HazardGBM], loans: pd.DataFrame, cfg: Config
) -> dict[str, Any]:
    """Move each constrained input of 500 selection-split loans; does the PD move the right way?"""
    pcfg = cfg["pd_models"]
    ccfg = pcfg["monotone_check"]
    split = loans[SPLIT_COLUMN].astype("string")
    pool = loans[(split == pcfg["selection"]["split"]).to_numpy()]
    sample = pool.sample(n=min(int(ccfg["n_loans"]), len(pool)), random_state=cfg.seed)
    train = loans[(split == "train").to_numpy()]
    term = loan_terms(sample)
    out: dict[str, Any] = {"n_loans": int(len(sample)), "inputs": {}}
    for raw, direction in pcfg["monotone"].items():
        grid = input_grid(train[raw], int(ccfg["grid_points"]), float(ccfg["upper_quantile"]))
        entry: dict[str, Any] = {"grid_points": len(grid)}
        for name, model in models.items():
            preds = {h: np.empty((len(sample), len(grid))) for h in (12, 36)}
            for j, value in enumerate(grid):
                moved = sample.copy()
                moved[raw] = pd.Series([value] * len(sample), index=sample.index).astype(
                    sample[raw].dtype
                )
                h_d, h_p = (
                    model.hazards(moved)
                    if isinstance(model, HazardMNL)
                    else model.hazards(moved, 36)
                )
                ts = summarise(h_d, h_p, term, (12, 36), lifetime=False)
                for h in (12, 36):
                    preds[h][:, j] = ts[f"pd_{h}m"].to_numpy()
            for h in (12, 36):
                steps = np.diff(preds[h], axis=1) * int(direction)
                wrong = steps < -1e-9
                entry[f"{name}_{h}m"] = {
                    "n_steps": int(steps.size),
                    "share_wrong_steps": float(wrong.mean()) if steps.size else 0.0,
                    "largest_wrong_move": float(max(0.0, -steps.min())) if steps.size else 0.0,
                }
        out["inputs"][raw] = entry
    return out


# --- 4. planted truth ----------------------------------------------------------------------------


def planted_truth(cfg: Config, spec: FeatureSpec, directions: dict[str, int]) -> dict[str, Any]:
    """Recovery of the planted cumulative incidence and PD on simulated loans."""
    scfg = cfg["survival"]
    n = int(scfg["planted_truth"]["n_loans"])
    seed = int(cfg["simulator"]["seed"])
    reps = int(cfg["evaluation"]["bootstrap_reps"])
    out: dict[str, Any] = {"n_loans": n, "seed": seed, "nonparametric": [], "models": []}
    for kind, sim_spec in (("independent", None), ("dependent", dependent_risk_spec())):
        sim = simulate_loans(n, seed=seed, spec=sim_spec)
        loans = simulated_horizon_loans(sim, cfg)
        time, cause = loan_exits(loans)
        cif_d, cif_p = cumulative_incidence(sim.hazard_default, sim.hazard_prepayment)
        net = net_default_probability(sim.hazard_default)
        curves = curves_at(time, cause, (1, 2), list(HORIZONS), reps, cfg.seed)
        for r in curves.to_dict("records"):
            truth = (cif_d if r["cause"] == 1 else cif_p)[:, r["month"] - 1].mean()
            row = {
                "simulation": kind,
                "cause": EXIT_LABELS[r["cause"]],
                "month": r["month"],
                "estimate": r["cif"],
                "se": r["cif_se"],
                "truth": float(truth),
                "z": float((r["cif"] - truth) / r["cif_se"]),
            }
            if r["cause"] == 1:
                row["naive"] = r["naive"]
                row["naive_se"] = r["naive_se"]
                row["truth_without_prepayment"] = float(net[:, r["month"] - 1].mean())
            out["nonparametric"].append(row)
        if kind != "independent":
            continue
        panel = build_loan_month_panel(loans)
        split = loans[SPLIT_COLUMN].astype("string").to_numpy()
        part = {s: loans[split == s] for s in ("train", "validation", "test")}
        rows_of = {s: panel[panel[LOAN_ID_COLUMN].isin(part[s][LOAN_ID_COLUMN])] for s in part}
        fitted = {
            "mnl": fit_hazard_mnl(part["train"], rows_of["train"], spec, cfg, directions),
            "gbm": fit_hazard_gbm(
                part["train"],
                rows_of["train"],
                part["validation"],
                rows_of["validation"],
                spec,
                cfg,
            ),
        }
        test = part["test"]
        is_test = split == "test"
        for name, model in fitted.items():
            h_d, h_p = (
                model.hazards(test) if isinstance(model, HazardMNL) else model.hazards(test, 36)
            )
            ts = summarise(h_d, h_p, loan_terms(test), HORIZONS, lifetime=False)
            for h in (12, 36):
                y = test[horizon_target_name(h)].to_numpy().astype(int)
                truth = sim.truth[f"pd_true_{h}m"].to_numpy()[is_test]
                p = ts[f"pd_{h}m"].to_numpy()
                out["models"].append(
                    {
                        "model": name,
                        "horizon": h,
                        "gini": gini(y, p),
                        "true_pd_gini": gini(y, truth),
                        "gap": gini(y, truth) - gini(y, p),
                        "mean_pd": float(p.mean()),
                        "mean_true_pd": float(truth.mean()),
                        "relative_difference": float(p.mean() / truth.mean() - 1),
                        "rank_correlation": float(
                            pd.Series(p).rank().corr(pd.Series(truth).rank())
                        ),
                    }
                )
        out["n_test"] = int(is_test.sum())
        out["n_train"] = int(len(part["train"]))
        out["mnl_removed"] = fitted["mnl"].removed
    return out


# --- payload helpers -------------------------------------------------------------------------


def mnl_payload(model: HazardMNL) -> dict[str, Any]:
    coefs = model.coefficients()
    baseline = []
    for j, (cause, term, start, end) in enumerate(model.baseline):
        row = 0 if cause == 1 else 1
        coef = float(model.fit.coef[row, j])
        baseline.append(
            {
                "cause": CAUSE_NAMES[cause],
                "term": term,
                "start": start,
                "end": end,
                "coefficient": coef,
                "std_error": float(model.fit.se[row, j]),
            }
        )
    return {
        "n_rows": model.n_rows,
        "n_events": model.n_events,
        "n_covariates": len(model.covariates),
        "covariates": coefs.to_dict("records"),
        "baseline": baseline,
        "removed": model.removed,
        "dropped": model.dropped,
        "loglik": float(model.fit.loglik),
        "n_iter": int(model.fit.n_iter),
        "converged": bool(model.fit.converged),
    }


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--skip-planted", action="store_true", help="Skip the simulated check.")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rewrite the report from the saved metrics file; fits nothing.",
    )
    args = parser.parse_args()
    cfg = config_from_args(args)
    metrics_path = cfg.path("metrics_dir") / "stage4_survival.json"
    report_path = cfg.path("reports_dir") / "stages" / "04_survival.md"
    if args.report_only:
        saved = read_json(require_file(metrics_path, "Run without --report-only first"))
        logger.info("Wrote %s", write_stage4_report(report_path, saved))
        return

    scfg = cfg["survival"]
    spec = resolve_feature_spec(cfg.raw, scfg["feature_set"])
    directions = feature_directions(spec, cfg["pd_models"]["monotone"])
    processed = cfg.path("processed_dir")
    loans = pd.read_parquet(
        require_file(processed / HORIZON_FILE, "Run: python scripts/build_horizon_data.py")
    )
    panel = pd.read_parquet(require_file(processed / PANEL_FILE, "Run build_horizon_data.py"))
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    in_panel = loans[LOAN_ID_COLUMN].isin(panel[LOAN_ID_COLUMN]).to_numpy()
    fit_loans = loans[(split == "train") & in_panel]
    stop_loans = loans[(split == "validation") & in_panel]
    fit_rows = panel[panel[LOAN_ID_COLUMN].isin(fit_loans[LOAN_ID_COLUMN])]
    stop_rows = panel[panel[LOAN_ID_COLUMN].isin(stop_loans[LOAN_ID_COLUMN])]

    payload: dict[str, Any] = {
        "feature_set": spec.name,
        "horizons": list(HORIZONS),
        "panel_sample_rate": float(cfg["panel"]["sample_rate"]),
        "settings": {
            "report_months": [int(m) for m in scfg["report_months"]],
            "baseline_bands": {k: list(v) for k, v in scfg["baseline_bands"].items()},
            "min_band_events": int(scfg["min_band_events"]),
            "clip_quantiles": list(scfg["clip_quantiles"]),
            "gbm": dict(scfg["gbm"]),
            "tolerance": dict(scfg["tolerance"]),
            "ratio_band": float(scfg["backtest"]["ratio_band"]),
            "bootstrap_reps": int(cfg["evaluation"]["bootstrap_reps"]),
        },
        "splits": {
            s: {"n": int((split == s).sum()), "n_in_panel": int(((split == s) & in_panel).sum())}
            for s in ("train", "validation", "calibration", "test")
        },
    }

    # Panel rows tie back to the loans they describe.
    terms_fit = loan_terms(fit_loans)
    fit_exit = fit_loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    fit_month = fit_loans[EXIT_MONTH_COLUMN].astype("float64").to_numpy()
    after_term = (fit_exit == EXIT_DEFAULT) & (fit_month > terms_fit)
    events = fit_rows[EVENT_COLUMN].value_counts()
    payload["panel"] = {
        "rows": int(len(fit_rows)),
        "loans": int(len(fit_loans)),
        "default_events": int(events.get(1, 0)),
        "prepayment_events": int(events.get(2, 0)),
        "loan_defaults": int((fit_exit == EXIT_DEFAULT).sum()),
        "loan_prepayments": int((fit_exit == EXIT_PREPAYMENT).sum()),
        "defaults_after_term": int(after_term.sum()),
        "share_defaults_after_term_all_loans": float(
            (
                (loans[EXIT_TYPE_COLUMN].astype("string") == EXIT_DEFAULT).to_numpy()
                & (loans[EXIT_MONTH_COLUMN].astype("float64").to_numpy() > loan_terms(loans))
            ).sum()
            / (loans[EXIT_TYPE_COLUMN].astype("string") == EXIT_DEFAULT).sum()
        ),
    }

    logger.info("Non-parametric curves")
    payload["nonparametric"] = nonparametric(loans[split == "train"], cfg)

    logger.info("Hazard models on %s loan-months", f"{len(fit_rows):,}")
    mnl = fit_hazard_mnl(fit_loans, fit_rows, spec, cfg, directions)
    logger.info("Multinomial logit: %s iterations, %.0f s", mnl.fit.n_iter, mnl.fit_seconds)
    gbm = fit_hazard_gbm(fit_loans, fit_rows, stop_loans, stop_rows, spec, cfg)
    logger.info("Boosting: %s rounds, %.0f s", gbm.best_iteration, gbm.fit_seconds)
    payload["mnl"] = mnl_payload(mnl)
    payload["gbm"] = gbm.details

    logger.info("Term structures")
    ts_mnl, curves_mnl = term_structures(mnl, loans, None, lifetime=True)
    ts_gbm, curves_gbm = term_structures(gbm, loans, int(scfg["gbm"]["max_month"]), False)
    preds = {"mnl": ts_mnl, "gbm": ts_gbm}
    payload["curves"] = {
        "mnl": curves_mnl,
        "gbm": curves_gbm,
        "observed": observed_curves(loans),
    }
    n_fit_by_split = {"train": int(len(fit_loans))}
    payload["levels"] = level_table(loans, preds, int(len(fit_loans)), n_fit_by_split)
    payload["vintages"] = vintage_backtest(loans, preds, cfg)
    payload["lifetime"] = {
        "mean_pd_life_by_term": {
            str(int(t)): float(ts_mnl.loc[loan_terms(loans) == t, "pd_life"].mean())
            for t in np.unique(loan_terms(loans))
        },
        "mean_expected_months_by_term": {
            str(int(t)): float(ts_mnl.loc[loan_terms(loans) == t, "expected_months"].mean())
            for t in np.unique(loan_terms(loans))
        },
    }
    payload["stage2"] = stage2_comparison(loans, preds, cfg)
    logger.info("Direction check")
    payload["directions"] = direction_check({"mnl": mnl, "gbm": gbm}, loans, cfg)
    if not args.skip_planted:
        logger.info("Planted truth")
        payload["planted_truth"] = planted_truth(cfg, spec, directions)

    # --- checks ------------------------------------------------------------------------------
    tol = scfg["tolerance"]
    train_levels = [r for r in payload["levels"] if r["split"] == "train"]
    coefs = pd.DataFrame(payload["mnl"]["covariates"])
    signed = coefs[(coefs["cause"] == "default") & coefs["coefficient"].notna()]
    wrong_sign = [
        r["covariate"]
        for r in signed.to_dict("records")
        if directions.get(r["covariate"], 0) * r["coefficient"] < 0
    ]
    pnl = payload["panel"]
    checks = [
        {
            "check": "Panel events tie back to the loans of the fitting sample",
            "passed": pnl["default_events"] == pnl["loan_defaults"]
            and pnl["prepayment_events"] == pnl["loan_prepayments"],
            "detail": f"{pnl['rows']:,} loan-months of {pnl['loans']:,} loans; "
            f"{pnl['default_events']:,} defaults, {pnl['prepayment_events']:,} prepayments",
        },
        {
            "check": "Aalen-Johansen equals the observed default rate (training split, "
            "12, 24 and 36 months)",
            "passed": payload["nonparametric"]["max_gap_to_observed"] < 1e-12,
            "detail": f"largest difference {payload['nonparametric']['max_gap_to_observed']:.1e}",
        },
        {
            "check": "Every default coefficient of an input with a declared direction has its sign",
            "passed": not wrong_sign,
            "detail": f"{len(payload['mnl']['removed'])} removed by the sign rule"
            + (f"; wrong: {', '.join(wrong_sign)}" if wrong_sign else ""),
        },
        {
            "check": "Mean PD of the multinomial logit matches the training split "
            "(12, 24 and 36 months)",
            "passed": all(abs(r["mnl_z"]) <= float(tol["z_max"]) for r in train_levels),
            "detail": "z = "
            + ", ".join(f"{r['mnl_z']:+.2f}" for r in train_levels)
            + f" (limit {tol['z_max']})",
        },
        {
            "check": "The boosting stopped before its round limit",
            "passed": gbm.best_iteration < int(scfg["gbm"]["max_rounds"]),
            "detail": f"{gbm.best_iteration} rounds",
        },
    ]
    s2 = payload["stage2"]
    if s2 is not None:
        checks.append(
            {
                "check": "The saved Stage 2 model reproduces its reported test Gini",
                "passed": abs(s2["recomputed_gini"] - s2["reported_gini"]) < 1e-9,
                "detail": f"{s2['recomputed_gini']:.4f} against {s2['reported_gini']:.4f}",
            }
        )
    if "planted_truth" in payload:
        pt = payload["planted_truth"]
        zs = [abs(r["z"]) for r in pt["nonparametric"]]
        checks.append(
            {
                "check": "Aalen-Johansen recovers the planted cumulative incidence "
                "(independent and dependent risks)",
                "passed": max(zs) <= float(tol["z_max"]),
                "detail": f"largest distance {max(zs):.2f} standard errors",
            }
        )
        gaps = [r["gap"] for r in pt["models"]]
        rel = [abs(r["relative_difference"]) for r in pt["models"]]
        checks.append(
            {
                "check": "Both hazard models come close to the planted PD (12 and 36 months)",
                "passed": max(abs(g) for g in gaps) <= float(tol["gini_gap_max"])
                and max(rel) <= float(tol["mean_rel_max"]),
                "detail": f"Gini gaps {min(gaps):.3f} to {max(gaps):.3f}; mean PD off by at "
                f"most {100 * max(rel):.1f}%",
            }
        )
    payload["checks"] = checks
    for c in checks:
        logger.info("%s: %s (%s)", "PASS" if c["passed"] else "FAIL", c["check"], c["detail"])

    out = pd.concat(
        [
            loans[[LOAN_ID_COLUMN, SPLIT_COLUMN]].reset_index(drop=True),
            ts_mnl.reset_index(drop=True),
            ts_gbm.add_suffix("_gbm").reset_index(drop=True),
        ],
        axis=1,
    )
    out.to_parquet(processed / OUT_FILE, index=False)
    models_dir = cfg.path("models_dir") / MODELS_SUBDIR
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"mnl": mnl, "gbm": gbm}, models_dir / "hazard_models.joblib")
    write_json(payload, metrics_path)
    report = write_stage4_report(report_path, read_json(metrics_path))
    logger.info("Wrote %s", report)
    if not all(c["passed"] for c in checks):
        raise SystemExit("Stage 4 checks failed.")


if __name__ == "__main__":
    main()

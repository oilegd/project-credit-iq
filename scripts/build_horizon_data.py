"""Stage 0: fixed-horizon targets on all loans, loan exits and the loan-month panel.

Reads the cleaned all-status file written by ``scripts/prepare_data.py``.

Usage (from the repository root):
    python scripts/build_horizon_data.py
    python scripts/build_horizon_data.py --synthetic
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from creditiq.cli import base_parser, clean_all_path, config_from_args, require_file
from creditiq.data.exit_evidence import (
    default_date_evidence,
    default_date_sensitivity,
    prepayment_evidence,
)
from creditiq.data.pipeline import HorizonData, build_horizon_dataset
from creditiq.data.split import SPLIT_COLUMN
from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_OPEN,
    EXIT_TYPE_COLUMN,
    MONTHS_OBSERVED_COLUMN,
    OUTCOME_COLUMNS,
    horizon_target_name,
    term_months,
)
from creditiq.features.build_features import resolve_feature_spec
from creditiq.features.leakage_checks import forbidden_columns
from creditiq.models.artifacts import write_json
from creditiq.models.evaluate import (
    gini,
    grouped_bootstrap_ci,
    ks_statistic,
    population_stability_index,
)
from creditiq.models.predict import ArtifactsNotFoundError, load_model
from creditiq.reporting.stage_reports import write_stage0_report

logger = logging.getLogger("build_horizon_data")

HORIZON_FILE = "loans_horizon.parquet"
PANEL_FILE = "loan_month_panel.parquet"


def baseline_ranking(hd: HorizonData, cfg, horizons: list[int]) -> dict | None:
    """Rank the test split with the saved lifetime model, against each horizon target."""
    feature_set = cfg["features"]["default_set"]
    try:
        bundle = load_model(cfg.path("models_dir"), feature_set)
    except ArtifactsNotFoundError:
        logger.warning("No saved model for '%s'; baseline section skipped.", feature_set)
        return None
    loans = hd.loans
    split = loans[SPLIT_COLUMN].astype("string")
    score = bundle.predict_proba(loans)
    test = (split == "test").to_numpy()
    month = loans.loc[test, cfg["split"]["date_column"]].dt.to_period("M").astype(str).to_numpy()
    rows = []
    for h in horizons:
        y = loans.loc[test, horizon_target_name(h)].to_numpy()
        ci = grouped_bootstrap_ci(
            y,
            score[test],
            month,
            reps=int(cfg["evaluation"]["bootstrap_reps"]),
            ci=float(cfg["evaluation"]["bootstrap_ci"]),
            seed=cfg.seed,
            metrics={"gini": gini},
        )["gini"]
        rows.append(
            {
                "target": horizon_target_name(h),
                "n": int(test.sum()),
                "default_rate": float(y.mean()),
                "gini": ci["point"],
                "gini_lower": ci["lower"],
                "gini_upper": ci["upper"],
                "ks": ks_statistic(y, score[test]),
            }
        )
    # The same score within each term, and on the lifetime label it was trained for.
    test_loans = loans.loc[test]
    resolved = (test_loans[EXIT_TYPE_COLUMN].astype("string") != EXIT_OPEN).to_numpy()
    lifetime = (test_loans[EXIT_TYPE_COLUMN].astype("string") == EXIT_DEFAULT).to_numpy()
    test_score = score[test]
    by_term = []
    for term, idx in test_loans.groupby(term_months(test_loans["term"])).indices.items():
        keep = np.zeros(len(test_loans), dtype=bool)
        keep[idx] = True
        row = {"term_months": int(term), "n": int(keep.sum())}
        for h in horizons:
            y = test_loans[horizon_target_name(h)].to_numpy()[keep]
            row[f"gini_{h}m"] = gini(y, test_score[keep])
        row["gini_lifetime_resolved"] = gini(lifetime[keep & resolved], test_score[keep & resolved])
        by_term.append(row)
    return {
        "lifetime_resolved_gini": gini(lifetime[resolved], test_score[resolved]),
        "by_term": by_term,
        "feature_set": feature_set,
        "model": bundle.name,
        "n_test": int(test.sum()),
        "n_groups": int(len(np.unique(month))),
        "test_first": str(month.min()),
        "test_last": str(month.max()),
        "rows": rows,
        "score_psi_train_test": population_stability_index(
            score[(split == "train").to_numpy()], score[test]
        ),
    }


def main() -> None:
    parser = base_parser(__doc__)
    args = parser.parse_args()
    cfg = config_from_args(args)
    hz = cfg["target"]["horizon"]
    horizons = [int(h) for h in hz["months"]]

    clean_all = pd.read_parquet(
        require_file(clean_all_path(cfg), "Run: python scripts/prepare_data.py")
    )
    hd = build_horizon_dataset(clean_all, cfg)
    loans = hd.loans

    processed_dir = cfg.path("processed_dir")
    processed_dir.mkdir(parents=True, exist_ok=True)
    loans.to_parquet(processed_dir / HORIZON_FILE, index=False)
    hd.panel.to_parquet(processed_dir / PANEL_FILE, index=False)
    logger.info("Wrote %s and %s", processed_dir / HORIZON_FILE, processed_dir / PANEL_FILE)

    # Checks: the new outcome columns are on the deny-list and no feature set uses them.
    forbidden = forbidden_columns(cfg["feature_catalog"])
    new_columns = [*OUTCOME_COLUMNS, *(horizon_target_name(h) for h in horizons)]
    not_denied = sorted(set(new_columns) - forbidden)
    used = sorted(
        {
            col
            for name in cfg["features"]["sets"]
            for col in resolve_feature_spec(cfg.raw, name).model_input_columns
        }
        & (set(new_columns) | {hz["last_payment_date_column"]})
    )
    open_mask = loans[EXIT_TYPE_COLUMN].astype("string") == EXIT_OPEN
    min_open = int(loans.loc[open_mask, MONTHS_OBSERVED_COLUMN].min()) if open_mask.any() else 0
    rec = hd.reconciliation
    checks = [
        {
            "check": "Outcome columns are on the feature deny-list",
            "passed": not not_denied and hz["last_payment_date_column"] in forbidden,
            "detail": "missing: " + ", ".join(not_denied) if not_denied else "all listed",
        },
        {
            "check": "No feature set uses an outcome column",
            "passed": not used,
            "detail": ", ".join(used) if used else "none used",
        },
        {
            "check": "Open loans equal loans with an unresolved status",
            "passed": rec["open_loans"] == rec["unresolved_status_loans"],
            "detail": f"{rec['open_loans']:,} = {rec['unresolved_status_loans']:,}",
        },
        {
            "check": "Every horizon is observed for every loan",
            "passed": int(hd.horizon_by_split.filter(like="n_unobservable").to_numpy().sum()) == 0,
            "detail": f"shortest observation of an open loan: {min_open} months",
        },
        {
            "check": "Panel ties back to loan outcomes",
            "passed": bool(rec["reconciles"]),
            "detail": (
                f"{rec['panel_rows']:,} rows; {rec['panel_default_events']:,} defaults; "
                f"{rec['panel_prepayment_events']:,} prepayments"
            ),
        },
    ]

    headline = horizon_target_name(hz["headline_months"])
    by_month = loans.groupby(loans[cfg["split"]["date_column"]].dt.to_period("M"))[headline].mean()
    exit_counts = loans[EXIT_TYPE_COLUMN].astype("string").value_counts()
    payload = {
        "rules": {
            "horizons_months": horizons,
            "headline_months": int(hz["headline_months"]),
            "default_days_past_due": int(hz["default_days_past_due"]),
            "payment_count_tolerance": float(hz["payment_count_tolerance"]),
            "prepayment_min_months_early": int(hz["prepayment_min_months_early"]),
            "panel_sample_rate": float(cfg["panel"]["sample_rate"]),
            "seed": cfg.seed,
        },
        "exit_shares": [
            {"exit_type": k, "n_loans": int(v), "share": float(v / len(loans))}
            for k, v in exit_counts.items()
        ],
        "exits": hd.exits.astype({"exit_type": "string"}).to_dict("records"),
        "horizon_by_split": hd.horizon_by_split.to_dict("records"),
        "vintage_headline": {
            "n_months": int(len(by_month)),
            "min": float(by_month.min()),
            "max": float(by_month.max()),
            "mean": float(loans[headline].mean()),
        },
        "default_evidence": default_date_evidence(loans, cfg["target"]),
        "default_sensitivity": default_date_sensitivity(loans, cfg["target"]),
        "prepayment_evidence": prepayment_evidence(loans, cfg["target"]),
        "reconciliation": rec,
        "full_panel_rows": int(loans[MONTHS_OBSERVED_COLUMN].sum()),
        "min_months_observed_open": min_open,
        "n_unobservable_total": int(
            hd.horizon_by_split.filter(like="n_unobservable").to_numpy().sum()
        ),
        "baseline": baseline_ranking(hd, cfg, horizons),
        "checks": checks,
    }
    write_json(payload, cfg.path("metrics_dir") / "stage0_foundations.json")
    report = write_stage0_report(cfg.path("reports_dir") / "stages" / "00_foundations.md", payload)

    print("\nHow loans end:\n", pd.DataFrame(payload["exit_shares"]).to_string(index=False))
    print("\nFixed-horizon default rates:\n", hd.horizon_by_split.to_string(index=False))
    print("\nChecks:\n", pd.DataFrame(checks).to_string(index=False))
    print(f"\nReport: {report}")
    if not all(c["passed"] for c in checks):
        raise SystemExit("Stage 0 checks failed.")


if __name__ == "__main__":
    main()

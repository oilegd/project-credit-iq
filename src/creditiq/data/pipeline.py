"""End-to-end data preparation: validate -> clean -> target -> split.

Also builds the fixed-horizon dataset (all loans) and the loan-month panel.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from creditiq.config import Config
from creditiq.data.clean import CleaningLog, clean_loans
from creditiq.data.panel import build_loan_month_panel, reconcile_panel, sample_loans
from creditiq.data.split import SPLIT_COLUMN, assign_split, split_summary
from creditiq.data.target import (
    EXIT_OPEN,
    EXIT_TYPE_COLUMN,
    LOAN_ID_COLUMN,
    build_loan_outcomes,
    build_target,
    exit_summary,
    horizon_summary,
    horizon_target_name,
    status_summary,
)
from creditiq.data.validate import (
    ValidationReport,
    assert_valid,
    require_columns,
    validate_dataframe,
)

logger = logging.getLogger(__name__)


@dataclass
class PreparedData:
    data: pd.DataFrame
    cleaned_all: pd.DataFrame
    cleaning_log: CleaningLog
    raw_validation: ValidationReport
    clean_validation: ValidationReport
    status_counts: pd.DataFrame
    splits: pd.DataFrame


def _validate(df: pd.DataFrame, cfg: Config, numeric_ok: bool) -> ValidationReport:
    data_cfg = cfg["data"]
    numeric_cols = list(data_cfg["valid_ranges"].keys()) if numeric_ok else []
    date_cols = data_cfg["date_columns"] if numeric_ok else []
    return validate_dataframe(
        df,
        required_columns=data_cfg["required_columns"],
        numeric_columns=numeric_cols,
        date_columns=date_cols,
        valid_ranges=data_cfg["valid_ranges"],
        id_column=data_cfg.get("id_column"),
        fingerprint=data_cfg.get("duplicate_fingerprint"),
    )


def prepare_dataset(raw: pd.DataFrame, cfg: Config) -> PreparedData:
    """Run the full preparation pipeline on a raw (column-normalised) frame."""
    require_columns(raw, cfg["data"]["required_columns"])
    raw_report = _validate(raw, cfg, numeric_ok=False)
    status_counts = status_summary(raw, cfg["target"])

    cleaned, log = clean_loans(raw, cfg["data"])
    clean_report = _validate(cleaned, cfg, numeric_ok=True)
    assert_valid(clean_report)

    resolved, log = build_target(cleaned, cfg["target"], log)
    target = cfg["target"]["name"]
    resolved[SPLIT_COLUMN] = assign_split(resolved, target, cfg["split"], cfg.seed)
    n0 = len(resolved)
    resolved = resolved.loc[resolved[SPLIT_COLUMN].notna()].reset_index(drop=True)
    log.record_rows("drop_unsplittable", n0, len(resolved), "missing split date")
    resolved[SPLIT_COLUMN] = resolved[SPLIT_COLUMN].astype("category")
    splits = split_summary(resolved, target, cfg["split"]["date_column"])
    logger.info("Split summary:\n%s", splits.to_string())
    return PreparedData(
        data=resolved,
        cleaned_all=cleaned,
        cleaning_log=log,
        raw_validation=raw_report,
        clean_validation=clean_report,
        status_counts=status_counts,
        splits=splits,
    )


@dataclass
class HorizonData:
    """Fixed-horizon dataset on all loans plus the loan-month panel on a loan sample."""

    loans: pd.DataFrame
    panel: pd.DataFrame
    panel_loan_ids: np.ndarray
    exits: pd.DataFrame
    horizon_by_split: pd.DataFrame
    reconciliation: dict[str, int | bool]


def build_horizon_dataset(cleaned_all: pd.DataFrame, cfg: Config) -> HorizonData:
    """Date every loan's exit, flag default within each horizon, split, and build the panel.

    Unlike :func:`prepare_dataset`, no loan is dropped for being unresolved. The function
    fails if any configured horizon cannot be observed for some loan, or if the panel
    does not tie back to the loan-level outcomes.
    """
    target_cfg = cfg["target"]
    horizons = [int(h) for h in target_cfg["horizon"]["months"]]
    loans = build_loan_outcomes(cleaned_all.reset_index(drop=True), target_cfg)
    headline = horizon_target_name(target_cfg["horizon"]["headline_months"])
    loans[SPLIT_COLUMN] = assign_split(loans, headline, cfg["split"], cfg.seed).astype("category")

    by_split = horizon_summary(loans, horizons, SPLIT_COLUMN)
    order = {name: i for i, name in enumerate(["train", "validation", "calibration", "test"])}
    by_split = by_split.sort_values(SPLIT_COLUMN, key=lambda s: s.map(order)).reset_index(drop=True)
    unobservable = {h: int(loans[horizon_target_name(h)].isna().sum()) for h in horizons}
    if any(unobservable.values()):
        raise ValueError(
            f"Loans whose outcome cannot be observed at the horizon: {unobservable}. "
            "Shorten target.horizon.months or handle these loans explicitly."
        )
    for h in horizons:
        loans[horizon_target_name(h)] = loans[horizon_target_name(h)].astype("int8")

    ids = sample_loans(loans[LOAN_ID_COLUMN], float(cfg["panel"]["sample_rate"]), cfg.seed)
    sampled = loans.loc[loans[LOAN_ID_COLUMN].isin(ids)]
    panel = build_loan_month_panel(sampled)
    reconciliation = reconcile_panel(panel, sampled)
    exit_type = loans[EXIT_TYPE_COLUMN].astype("string")
    status = loans[target_cfg["status_column"]].astype("string").str.strip()
    reconciliation |= {
        "loans": int(len(loans)),
        "panel_loans": int(len(ids)),
        "open_loans": int((exit_type == EXIT_OPEN).sum()),
        "unresolved_status_loans": int(status.isin(target_cfg["excluded_statuses"]).sum()),
    }
    reconciliation["reconciles"] = bool(
        reconciliation["reconciles"]
        and reconciliation["open_loans"] == reconciliation["unresolved_status_loans"]
    )
    if not reconciliation["reconciles"]:
        raise ValueError(f"Loan-month panel does not reconcile: {reconciliation}")
    logger.info("Fixed-horizon default rates by split:\n%s", by_split.to_string(index=False))
    return HorizonData(
        loans=loans,
        panel=panel,
        panel_loan_ids=ids,
        exits=exit_summary(loans),
        horizon_by_split=by_split,
        reconciliation=reconciliation,
    )

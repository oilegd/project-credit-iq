"""Target construction.

* Lifetime label: map loan statuses to an adverse-outcome flag on resolved loans.
* Fixed-horizon labels: default within 12/24/36 months on all loans, together with each
  loan's exit type (default, prepayment, maturity, still open) and exit month.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from creditiq.data.clean import CleaningLog

logger = logging.getLogger(__name__)


class UnknownStatusError(ValueError):
    """Raised when the data contains a loan status not covered by the target definition."""


def status_summary(df: pd.DataFrame, target_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Count loans per status and the target class each status maps to."""
    status_col = target_cfg["status_column"]
    counts = df[status_col].astype("string").value_counts(dropna=False)
    mapping = {s: "positive (adverse)" for s in target_cfg["positive_statuses"]}
    mapping |= {s: "negative" for s in target_cfg["negative_statuses"]}
    mapping |= {s: "excluded (unresolved)" for s in target_cfg["excluded_statuses"]}
    out = counts.rename("n_loans").to_frame()
    out["share_pct"] = (out["n_loans"] / out["n_loans"].sum() * 100).round(2)
    out["target_class"] = [mapping.get(str(s), "UNMAPPED") for s in out.index]
    out.index.name = "loan_status"
    return out


def build_target(
    df: pd.DataFrame, target_cfg: Mapping[str, Any], log: CleaningLog | None = None
) -> tuple[pd.DataFrame, CleaningLog]:
    """Return resolved loans only, with a binary ``target_cfg['name']`` column.

    * positive: adverse resolved outcome (e.g. Charged Off / Default)
    * negative: Fully Paid
    * excluded: unresolved at the data snapshot (Current, Late, In Grace Period)

    Any status not listed in the configuration raises :class:`UnknownStatusError`
    rather than being silently assigned to a class.
    """
    log = log or CleaningLog()
    status_col = target_cfg["status_column"]
    if status_col not in df.columns:
        raise KeyError(f"Status column '{status_col}' not found.")
    positive = set(target_cfg["positive_statuses"])
    negative = set(target_cfg["negative_statuses"])
    excluded = set(target_cfg["excluded_statuses"])
    overlap = (positive & negative) | (positive & excluded) | (negative & excluded)
    if overlap:
        raise ValueError(f"Statuses assigned to more than one class: {sorted(overlap)}")

    status = df[status_col].astype("string").str.strip()
    known = positive | negative | excluded
    unknown = sorted(set(status.dropna().unique()) - known)
    if unknown:
        raise UnknownStatusError(
            f"Unmapped loan_status values {unknown}. Add them to target.* in config.yaml."
        )

    n0 = len(df)
    keep = status.isin(positive | negative)
    out = df.loc[keep].copy()
    out[target_cfg["name"]] = status[keep].isin(positive).astype("int8").to_numpy()
    log.record_rows(
        "exclude_unresolved_status",
        n0,
        len(out),
        "unresolved at snapshot: " + ", ".join(sorted(excluded)),
    )
    logger.info(
        "Target '%s': %s resolved loans, adverse rate %.4f",
        target_cfg["name"],
        f"{len(out):,}",
        out[target_cfg["name"]].mean() if len(out) else float("nan"),
    )
    return out.reset_index(drop=True), log


# --------------------------------------------------------------------------------------
# Fixed-horizon targets and loan exits (all loans, resolved or not)
# --------------------------------------------------------------------------------------

EXIT_DEFAULT = "default"
EXIT_PREPAYMENT = "prepayment"
EXIT_MATURITY = "maturity"
EXIT_OPEN = "open"
EXIT_TYPES = (EXIT_DEFAULT, EXIT_PREPAYMENT, EXIT_MATURITY, EXIT_OPEN)

LOAN_ID_COLUMN = "loan_id"
EXIT_TYPE_COLUMN = "exit_type"
EXIT_MONTH_COLUMN = "exit_month"
MONTHS_OBSERVED_COLUMN = "months_observed"
PAYMENTS_MADE_COLUMN = "payments_made"

# Columns written by ``build_loan_outcomes``. All are outcome-derived: never model inputs.
OUTCOME_COLUMNS = (
    EXIT_TYPE_COLUMN,
    EXIT_MONTH_COLUMN,
    MONTHS_OBSERVED_COLUMN,
    PAYMENTS_MADE_COLUMN,
)
DAYS_PER_INSTALMENT = 30


def horizon_target_name(horizon_months: int) -> str:
    return f"default_{int(horizon_months)}m"


def months_between(start: pd.Series, end: pd.Series) -> pd.Series:
    """Whole calendar months from ``start`` to ``end`` (NaN where either date is missing)."""
    start = pd.to_datetime(start)
    end = pd.to_datetime(end)
    months = (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)
    return months.astype("float64")


def term_months(term: pd.Series) -> pd.Series:
    """Contract term in months parsed from values such as ``'36 months'``."""
    parsed = pd.to_numeric(
        term.astype("string").str.extract(r"(\d+)", expand=False), errors="coerce"
    )
    if parsed.isna().any():
        raise ValueError(f"{int(parsed.isna().sum())} loan(s) have an unreadable term.")
    return parsed.astype("int16")


def instalments_paid(
    principal: np.ndarray,
    monthly_rate: np.ndarray,
    installment: np.ndarray,
    principal_repaid: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Number of scheduled instalments a borrower has paid in full, from principal repaid.

    After ``k`` scheduled payments an amortising loan has the balance
    ``B_k = L (1 + r)^k - P ((1 + r)^k - 1) / r``. Solving for ``k`` with the observed
    balance ``B = L - principal_repaid`` gives

        k = ln((P / r - B) / (P / r - L)) / ln(1 + r)

    The count is taken down to a whole number; an instalment counts as paid when at least
    ``1 - tolerance`` of its principal was repaid (interest accrues by the day, so a paid
    instalment often retires a little less principal than the schedule says). Rows that
    cannot be evaluated are returned as NaN.
    """
    L = np.asarray(principal, dtype="float64")
    r = np.asarray(monthly_rate, dtype="float64")
    P = np.asarray(installment, dtype="float64")
    B = np.clip(L - np.asarray(principal_repaid, dtype="float64"), 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.log((P / r - B) / (P / r - L)) / np.log1p(r)
        k = np.where(r > 0, k, (L - B) / P)
    k = np.where(np.isfinite(k), np.floor(k + tolerance), np.nan)
    return np.clip(k, 0.0, None)


def build_loan_outcomes(df: pd.DataFrame, target_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Date each loan's exit and build default-within-horizon flags for *all* loans.

    The export has no charge-off date. Two fields date a default instead: the date of the
    last payment and the principal repaid, which gives the number of instalments paid in
    full (:func:`instalments_paid`). The rules (``target.horizon`` in the configuration):

    * **Default** (``positive_statuses``): dated when the oldest unpaid instalment became
      ``default_days_past_due`` days past due. With ``k`` instalments paid (never more
      than the months up to the last payment), instalment ``k + 1`` fell due in month
      ``k + 1`` and the default month is ``k + 1 + default_days_past_due / 30``. A loan
      charged off without any payment defaults in month ``1 + default_days_past_due / 30``.
    * **Paid in full** (``negative_statuses``): exits in the month of the last payment.
      It is a *prepayment* if that month is at least ``prepayment_min_months_early``
      before the final scheduled payment, otherwise a payoff at *maturity*.
    * **Unresolved** (``excluded_statuses``): still *open*, observed up to the month of
      the last payment.

    ``default_<h>m`` is 1 if the loan defaulted on or before month ``h``, 0 if it is
    known not to have, and missing if the loan is open and was observed for fewer
    than ``h`` months.

    Returns a copy of ``df`` with ``loan_id`` (row position), ``exit_type``,
    ``exit_month``, ``months_observed``, ``payments_made`` and one ``default_<h>m``
    column per horizon.
    """
    hz = target_cfg["horizon"]
    days = int(hz["default_days_past_due"])
    early = int(hz["prepayment_min_months_early"])
    tolerance = float(hz["payment_count_tolerance"])
    horizons = [int(h) for h in hz["months"]]
    if days < 0 or days % DAYS_PER_INSTALMENT or early < 1 or not 0 <= tolerance < 1:
        raise ValueError("Invalid target.horizon settings.")
    if not horizons or min(horizons) < 1:
        raise ValueError("Invalid target.horizon.months.")
    past_due_months = days // DAYS_PER_INSTALMENT

    status = df[target_cfg["status_column"]].astype("string").str.strip()
    positive = set(target_cfg["positive_statuses"])
    negative = set(target_cfg["negative_statuses"])
    excluded = set(target_cfg["excluded_statuses"])
    unknown = sorted(set(status.dropna().unique()) - (positive | negative | excluded))
    if unknown or status.isna().any():
        raise UnknownStatusError(f"Unmapped or missing loan_status values: {unknown}")

    date_col = hz["issue_date_column"]
    pay_col = hz["last_payment_date_column"]
    if df[date_col].isna().any():
        raise ValueError(f"{int(df[date_col].isna().sum())} loan(s) have no {date_col}.")
    paid_months = months_between(df[date_col], df[pay_col])
    if (paid_months < 0).any():
        raise ValueError("Last payment precedes issue date for some loans.")
    term = term_months(df["term"]).to_numpy()

    is_default = status.isin(positive).to_numpy()
    is_paid = status.isin(negative).to_numpy()
    is_open = status.isin(excluded).to_numpy()
    if (is_paid & paid_months.isna().to_numpy()).any():
        raise ValueError("Fully paid loan(s) without a last payment date.")

    m = paid_months.fillna(0).to_numpy().astype("int64")
    counted = instalments_paid(
        df[hz["principal_column"]].to_numpy(),
        df[hz["rate_column"]].to_numpy() / 12.0,
        df[hz["installment_column"]].to_numpy(),
        df[hz["principal_repaid_column"]].to_numpy(),
        tolerance,
    )
    # Extra principal payments do not move the due dates: never more instalments than months.
    payments = np.where(np.isnan(counted), m, np.minimum(counted, m)).astype("int64")
    default_month = payments + 1 + past_due_months
    # A loan repaid in its issue month still spent one period on book.
    exit_month = np.where(is_default, default_month, np.where(is_paid, np.maximum(m, 1), -1))
    is_prepaid = is_paid & (exit_month <= term - early)
    exit_type = np.select(
        [is_default, is_prepaid, is_paid], [EXIT_DEFAULT, EXIT_PREPAYMENT, EXIT_MATURITY], EXIT_OPEN
    )
    months_observed = np.where(is_open, m, exit_month)

    out = df.copy()
    out.insert(0, LOAN_ID_COLUMN, np.arange(len(out), dtype="int32"))
    out[EXIT_TYPE_COLUMN] = pd.Categorical(exit_type, categories=list(EXIT_TYPES))
    out[EXIT_MONTH_COLUMN] = pd.array(np.where(is_open, 0, exit_month), dtype="Int16")
    out.loc[is_open, EXIT_MONTH_COLUMN] = pd.NA
    out[MONTHS_OBSERVED_COLUMN] = months_observed.astype("int16")
    out[PAYMENTS_MADE_COLUMN] = payments.astype("int16")
    for h in horizons:
        flag = pd.array((is_default & (exit_month <= h)).astype("int8"), dtype="Int8")
        flag[is_open & (months_observed < h)] = pd.NA
        out[horizon_target_name(h)] = flag
    logger.info(
        "Loan outcomes: %s loans | %s",
        f"{len(out):,}",
        ", ".join(f"{k} {v:,}" for k, v in out[EXIT_TYPE_COLUMN].value_counts().items()),
    )
    return out


def exit_summary(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Loans, share and median exit month per exit type and term."""
    term = term_months(outcomes["term"])
    grouped = outcomes.groupby([term.rename("term_months"), EXIT_TYPE_COLUMN], observed=False)
    out = grouped.agg(
        n_loans=(LOAN_ID_COLUMN, "size"),
        median_exit_month=(EXIT_MONTH_COLUMN, "median"),
        median_months_observed=(MONTHS_OBSERVED_COLUMN, "median"),
    ).reset_index()
    out["share_of_term"] = out["n_loans"] / out.groupby("term_months")["n_loans"].transform("sum")
    return out


def horizon_summary(
    outcomes: pd.DataFrame, horizons: list[int], by: str | pd.Series
) -> pd.DataFrame:
    """Loans, unobservable loans and default rate at each horizon, per group of ``by``."""
    key = outcomes[by].astype("string") if isinstance(by, str) else by
    rows = []
    for name, part in outcomes.groupby(key, observed=True, sort=False):
        row: dict[str, Any] = {key.name: name, "n_loans": len(part)}
        for h in horizons:
            col = part[horizon_target_name(h)]
            row[f"n_unobservable_{h}m"] = int(col.isna().sum())
            row[f"default_rate_{h}m"] = float(col.mean())
        rows.append(row)
    return pd.DataFrame(rows)

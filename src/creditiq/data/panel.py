"""Loan-month panel: one row per loan per month on book, with the event that ended it.

The panel is the input of discrete-time survival models. In month ``t`` a loan that is
still on book can default, prepay, or continue. A loan that reaches maturity, or is
still open at the data snapshot, leaves the panel without an event (it is censored).

The panel holds outcomes only. Features are joined by ``loan_id`` at fit time so that
the outcome columns never travel with model inputs.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_PREPAYMENT,
    EXIT_TYPE_COLUMN,
    LOAN_ID_COLUMN,
    MONTHS_OBSERVED_COLUMN,
)

logger = logging.getLogger(__name__)

MONTH_COLUMN = "month_on_book"
EVENT_COLUMN = "event"
EVENT_NONE = 0
EVENT_DEFAULT = 1
EVENT_PREPAYMENT = 2
EVENT_LABELS = {EVENT_NONE: "none", EVENT_DEFAULT: "default", EVENT_PREPAYMENT: "prepayment"}


def sample_loans(loan_ids: pd.Series | np.ndarray, rate: float, seed: int) -> np.ndarray:
    """Return a fixed random subset of ``loan_ids`` (sorted), of size ``round(rate * n)``.

    The draw depends only on the set of ids, the rate and the seed, not on row order.
    """
    if not 0 < rate <= 1:
        raise ValueError("Sample rate must be in (0, 1].")
    ids = np.sort(np.asarray(loan_ids))
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Loan ids are not unique.")
    if rate == 1:
        return ids
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(ids), size=int(round(rate * len(ids))), replace=False)
    return ids[np.sort(keep)]


def build_loan_month_panel(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Expand loan outcomes into loan-month rows.

    Each loan contributes rows for months ``1 .. months_observed``. The last row carries
    ``event`` = 1 (default) or 2 (prepayment); every other row, and every row of a loan
    that matured or is still open, carries 0.
    """
    n = outcomes[MONTHS_OBSERVED_COLUMN].to_numpy().astype("int64")
    if (n < 0).any():
        raise ValueError("Negative months_observed.")
    ids = outcomes[LOAN_ID_COLUMN].to_numpy()
    total = int(n.sum())
    starts = np.cumsum(n) - n
    loan_id = np.repeat(ids, n)
    month = (np.arange(total, dtype="int64") - np.repeat(starts, n) + 1).astype("int16")

    event = np.zeros(total, dtype="int8")
    exit_type = outcomes[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    last_row = starts + n - 1
    for label, code in ((EXIT_DEFAULT, EVENT_DEFAULT), (EXIT_PREPAYMENT, EVENT_PREPAYMENT)):
        mask = (exit_type == label) & (n > 0)
        event[last_row[mask]] = code

    panel = pd.DataFrame({LOAN_ID_COLUMN: loan_id, MONTH_COLUMN: month, EVENT_COLUMN: event})
    logger.info(
        "Loan-month panel: %s rows from %s loans", f"{len(panel):,}", f"{int((n > 0).sum()):,}"
    )
    return panel


def reconcile_panel(panel: pd.DataFrame, outcomes: pd.DataFrame) -> dict[str, int | bool]:
    """Tie the panel back to the loan outcomes it was built from."""
    exit_type = outcomes[EXIT_TYPE_COLUMN].astype("string")
    events = panel[EVENT_COLUMN].value_counts()
    per_loan = panel.groupby(LOAN_ID_COLUMN, sort=True)[MONTH_COLUMN].agg(["size", "max"])
    result: dict[str, int | bool] = {
        "panel_rows": int(len(panel)),
        "sum_months_observed": int(outcomes[MONTHS_OBSERVED_COLUMN].sum()),
        "panel_default_events": int(events.get(EVENT_DEFAULT, 0)),
        "loan_defaults": int((exit_type == EXIT_DEFAULT).sum()),
        "panel_prepayment_events": int(events.get(EVENT_PREPAYMENT, 0)),
        "loan_prepayments": int((exit_type == EXIT_PREPAYMENT).sum()),
        "max_events_per_loan": int(
            (panel[EVENT_COLUMN] != EVENT_NONE).groupby(panel[LOAN_ID_COLUMN]).sum().max()
        )
        if len(panel)
        else 0,
        "months_are_consecutive": bool((per_loan["size"] == per_loan["max"]).all()),
    }
    result["reconciles"] = bool(
        result["panel_rows"] == result["sum_months_observed"]
        and result["panel_default_events"] == result["loan_defaults"]
        and result["panel_prepayment_events"] == result["loan_prepayments"]
        and result["max_events_per_loan"] <= 1
        and result["months_are_consecutive"]
    )
    return result


def prepayment_allowed(
    month_on_book: np.ndarray, term_months: np.ndarray, min_months_early: int
) -> np.ndarray:
    """Whether a payoff in this month would count as a prepayment.

    A loan paid in full later than ``term - min_months_early`` exits at maturity, so the
    prepayment hazard is zero by definition in those months.
    """
    return np.asarray(month_on_book) <= np.asarray(term_months) - int(min_months_early)


def default_allowed(month_on_book: np.ndarray, past_due_months: int) -> np.ndarray:
    """Whether a default can be dated in this month.

    Default is dated ``past_due_months`` after the first unpaid instalment fell due, and
    the first instalment falls due in month 1, so no loan can default before month
    ``1 + past_due_months``. The default hazard is zero by definition in earlier months.
    """
    return np.asarray(month_on_book) > int(past_due_months)


def cumulative_default_from_panel(panel: pd.DataFrame, horizon: int) -> pd.Series:
    """Per loan: 1 if a default event occurs on or before month ``horizon``, else 0."""
    hit = (panel[EVENT_COLUMN] == EVENT_DEFAULT) & (panel[MONTH_COLUMN] <= horizon)
    return hit.groupby(panel[LOAN_ID_COLUMN]).any().astype("int8")

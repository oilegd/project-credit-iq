"""Fixed-horizon targets, loan exits and the loan-month panel (hand-built and synthetic data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditiq.data.panel import (
    EVENT_COLUMN,
    EVENT_DEFAULT,
    EVENT_NONE,
    EVENT_PREPAYMENT,
    MONTH_COLUMN,
    build_loan_month_panel,
    cumulative_default_from_panel,
    default_allowed,
    prepayment_allowed,
    reconcile_panel,
    sample_loans,
)
from creditiq.data.pipeline import build_horizon_dataset
from creditiq.data.split import SPLIT_COLUMN
from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_MATURITY,
    EXIT_OPEN,
    EXIT_PREPAYMENT,
    LOAN_ID_COLUMN,
    OUTCOME_COLUMNS,
    UnknownStatusError,
    build_loan_outcomes,
    horizon_target_name,
    instalments_paid,
    months_between,
)
from creditiq.features.build_features import resolve_feature_spec
from creditiq.features.leakage_checks import forbidden_columns

ISSUE = pd.Timestamp("2012-01-01")
PRINCIPAL, RATE = 10_000.0, 0.12


def _loans(rows: list[tuple]) -> pd.DataFrame:
    """Rows of (status, term, month of last payment or None[, instalments paid]).

    The instalments paid default to the month of the last payment (a borrower who paid on
    schedule until then). Principal repaid follows from the amortisation schedule.
    """
    status = [r[0] for r in rows]
    term = np.array([int(r[1].split()[0]) for r in rows])
    last = [r[2] for r in rows]
    paid = np.array([float(r[3]) if len(r) > 3 else float(r[2] or 0) for r in rows])
    r = RATE / 12
    payment = PRINCIPAL * r / (1 - (1 + r) ** (-term))
    growth = (1 + r) ** np.minimum(paid, term)
    balance = np.maximum(PRINCIPAL * growth - payment * (growth - 1) / r, 0)
    repaid = np.where(np.array(status) == "Fully Paid", PRINCIPAL, PRINCIPAL - balance)
    return pd.DataFrame(
        {
            "loan_status": status,
            "term": [r[1] for r in rows],
            "issue_d": ISSUE,
            "last_pymnt_d": [
                pd.NaT if m is None else ISSUE + pd.DateOffset(months=m) for m in last
            ],
            "funded_amnt": PRINCIPAL,
            "int_rate": RATE,
            "installment": payment,
            "total_rec_prncp": repaid,
        }
    )


CASES = [
    # (status, term, last payment month[, instalments paid]) -> exit type, exit month, flags
    # Default is dated 90 days after the oldest unpaid instalment fell due: paid + 4.
    (("Charged Off", "36 months", 8), (EXIT_DEFAULT, 12, (1, 1, 1))),
    (("Charged Off", "36 months", 9), (EXIT_DEFAULT, 13, (0, 1, 1))),
    (("Charged Off", "36 months", 20), (EXIT_DEFAULT, 24, (0, 1, 1))),
    (("Charged Off", "60 months", 33), (EXIT_DEFAULT, 37, (0, 0, 0))),
    (("Charged Off", "36 months", None), (EXIT_DEFAULT, 4, (1, 1, 1))),
    (("Default", "60 months", 21), (EXIT_DEFAULT, 25, (0, 0, 1))),
    # Paid in arrears: the last payment came in month 20 but only 14 instalments were paid.
    (("Charged Off", "36 months", 20, 14), (EXIT_DEFAULT, 18, (0, 1, 1))),
    (("Charged Off", "36 months", 12, 8), (EXIT_DEFAULT, 12, (1, 1, 1))),
    # Extra principal paid early does not move the due dates: capped at the last payment.
    (("Charged Off", "36 months", 10, 13), (EXIT_DEFAULT, 14, (0, 1, 1))),
    # An instalment with at least 90% of its principal repaid counts as paid.
    (("Charged Off", "36 months", 10, 9.95), (EXIT_DEFAULT, 14, (0, 1, 1))),
    (("Charged Off", "36 months", 10, 9.80), (EXIT_DEFAULT, 13, (0, 1, 1))),
    (("Fully Paid", "36 months", 0), (EXIT_PREPAYMENT, 1, (0, 0, 0))),
    (("Fully Paid", "36 months", 35), (EXIT_PREPAYMENT, 35, (0, 0, 0))),
    (("Fully Paid", "36 months", 36), (EXIT_MATURITY, 36, (0, 0, 0))),
    (("Fully Paid", "36 months", 40), (EXIT_MATURITY, 40, (0, 0, 0))),
    (("Fully Paid", "60 months", 59), (EXIT_PREPAYMENT, 59, (0, 0, 0))),
    (("Fully Paid", "60 months", 60), (EXIT_MATURITY, 60, (0, 0, 0))),
    (("Current", "60 months", 50), (EXIT_OPEN, None, (0, 0, 0))),
    (("Late (31-120 days)", "60 months", 47, 45), (EXIT_OPEN, None, (0, 0, 0))),
]


@pytest.mark.parametrize(("row", "expected"), CASES)
def test_exit_and_horizon_rules(cfg, row, expected):
    out = build_loan_outcomes(_loans([row]), cfg["target"]).iloc[0]
    exit_type, exit_month, flags = expected
    assert out["exit_type"] == exit_type
    if exit_month is None:
        assert pd.isna(out["exit_month"])
        assert out["months_observed"] == row[2]
    else:
        assert out["exit_month"] == exit_month
        assert out["months_observed"] == exit_month
    assert tuple(int(out[horizon_target_name(h)]) for h in (12, 24, 36)) == flags


def test_instalments_paid_inverts_the_amortisation_schedule():
    r, term = RATE / 12, 36
    payment = PRINCIPAL * r / (1 - (1 + r) ** (-term))
    k = np.arange(0, term + 1, dtype="float64")
    balance = PRINCIPAL * (1 + r) ** k - payment * ((1 + r) ** k - 1) / r
    counted = instalments_paid(PRINCIPAL, r, payment, PRINCIPAL - balance, tolerance=0.10)
    assert np.array_equal(counted, k)
    # Cent rounding of the amounts does not change the count.
    rounded = instalments_paid(
        PRINCIPAL, r, round(payment, 2), np.round(PRINCIPAL - balance, 2), tolerance=0.10
    )
    assert np.array_equal(rounded, k)
    # A rate of zero falls back to principal repaid over the instalment.
    assert instalments_paid(1200.0, 0.0, 100.0, 500.0, tolerance=0.10) == 5


def test_default_date_follows_the_days_past_due_setting(cfg):
    rows = [("Charged Off", "36 months", 8)]
    for days, month in ((0, 9), (30, 10), (90, 12), (150, 14)):
        target = cfg.with_overrides({"target": {"horizon": {"default_days_past_due": days}}})
        out = build_loan_outcomes(_loans(rows), target["target"]).iloc[0]
        assert out["exit_month"] == month
    bad = cfg.with_overrides({"target": {"horizon": {"default_days_past_due": 45}}})
    with pytest.raises(ValueError, match="Invalid"):
        build_loan_outcomes(_loans(rows), bad["target"])


def test_open_loan_observed_too_briefly_has_missing_flags(cfg):
    out = build_loan_outcomes(_loans([("Current", "60 months", 20)]), cfg["target"]).iloc[0]
    assert out["default_12m"] == 0
    assert pd.isna(out["default_24m"])
    assert pd.isna(out["default_36m"])


def test_unknown_status_and_bad_dates_raise(cfg):
    with pytest.raises(UnknownStatusError):
        build_loan_outcomes(_loans([("Mystery", "36 months", 5)]), cfg["target"])
    with pytest.raises(ValueError, match="precedes"):
        build_loan_outcomes(_loans([("Fully Paid", "36 months", -2)]), cfg["target"])
    with pytest.raises(ValueError, match="without a last payment"):
        build_loan_outcomes(_loans([("Fully Paid", "36 months", None)]), cfg["target"])


def test_months_between_counts_calendar_months():
    start = pd.Series(pd.to_datetime(["2012-01-01", "2013-11-01", "2014-12-01"]))
    end = pd.Series(pd.to_datetime(["2012-01-01", "2014-02-01", None]))
    result = months_between(start, end)
    assert result.iloc[0] == 0
    assert result.iloc[1] == 3
    assert np.isnan(result.iloc[2])


def test_horizon_dataset_fails_when_a_horizon_is_not_observed(cfg):
    rows = [("Fully Paid", "36 months", 30)] * 4 + [("Current", "60 months", 20)]
    with pytest.raises(ValueError, match="cannot be observed"):
        build_horizon_dataset(_loans(rows), cfg)


# --- synthetic end-to-end ---------------------------------------------------------------


@pytest.fixture(scope="module")
def horizon(prepared, cfg):
    return build_horizon_dataset(prepared.cleaned_all, cfg)


def test_no_loan_is_dropped_and_all_are_split(horizon, prepared):
    assert len(horizon.loans) == len(prepared.cleaned_all)
    assert horizon.loans[SPLIT_COLUMN].notna().all()
    assert horizon.loans[LOAN_ID_COLUMN].is_unique


def test_horizon_flags_are_nested_and_agree_with_lifetime_label(horizon, prepared, cfg):
    loans = horizon.loans
    assert (loans["default_12m"] <= loans["default_24m"]).all()
    assert (loans["default_24m"] <= loans["default_36m"]).all()
    # A loan that defaults within a horizon is adverse on the lifetime label too.
    is_default = loans["exit_type"].astype("string") == EXIT_DEFAULT
    assert (loans.loc[loans["default_36m"] == 1, "exit_type"] == EXIT_DEFAULT).all()
    assert int(is_default.sum()) == int(prepared.data[cfg["target"]["name"]].sum())
    # Unresolved loans are kept as open instead of being excluded.
    assert int((loans["exit_type"] == EXIT_OPEN).sum()) == len(prepared.cleaned_all) - len(
        prepared.data
    )


def test_horizon_split_matches_lifetime_split_for_resolved_loans(horizon, prepared):
    key = ["issue_d", "loan_amnt", "annual_inc", "revol_bal", "dti"]
    merged = horizon.loans.merge(prepared.data[[*key, SPLIT_COLUMN]], on=key, suffixes=("", "_old"))
    assert (
        merged[SPLIT_COLUMN].astype("string") == merged[f"{SPLIT_COLUMN}_old"].astype("string")
    ).all()


def test_outcome_columns_are_forbidden_as_features(cfg):
    forbidden = forbidden_columns(cfg["feature_catalog"])
    horizons = cfg["target"]["horizon"]["months"]
    new_columns = {*OUTCOME_COLUMNS, LOAN_ID_COLUMN, *(horizon_target_name(h) for h in horizons)}
    assert new_columns <= forbidden
    assert cfg["target"]["horizon"]["last_payment_date_column"] in forbidden
    for name in cfg["features"]["sets"]:
        assert not set(resolve_feature_spec(cfg.raw, name).model_input_columns) & forbidden


# --- loan-month panel -------------------------------------------------------------------


def test_panel_rows_and_events_by_hand(cfg):
    rows = [
        ("Charged Off", "36 months", 2),  # default in month 6
        ("Fully Paid", "36 months", 4),  # prepayment in month 4
        ("Fully Paid", "36 months", 36),  # maturity: 36 rows, no event
        ("Current", "60 months", 50),  # open: 50 rows, no event
        ("Charged Off", "36 months", None),  # no payment: default in month 4
    ]
    outcomes = build_loan_outcomes(_loans(rows), cfg["target"])
    panel = build_loan_month_panel(outcomes)
    assert len(panel) == 6 + 4 + 36 + 50 + 4
    by_loan = {k: g for k, g in panel.groupby(LOAN_ID_COLUMN)}
    assert by_loan[0][MONTH_COLUMN].tolist() == [1, 2, 3, 4, 5, 6]
    assert by_loan[0][EVENT_COLUMN].tolist() == [EVENT_NONE] * 5 + [EVENT_DEFAULT]
    assert by_loan[1][EVENT_COLUMN].tolist() == [EVENT_NONE] * 3 + [EVENT_PREPAYMENT]
    assert (by_loan[2][EVENT_COLUMN] == EVENT_NONE).all() and len(by_loan[2]) == 36
    assert (by_loan[3][EVENT_COLUMN] == EVENT_NONE).all() and len(by_loan[3]) == 50
    assert by_loan[4][EVENT_COLUMN].tolist() == [EVENT_NONE] * 3 + [EVENT_DEFAULT]
    # The panel never holds an outcome in a month where the rules make it impossible.
    past_due = cfg["target"]["horizon"]["default_days_past_due"] // 30
    defaults = panel[panel[EVENT_COLUMN] == EVENT_DEFAULT]
    assert default_allowed(defaults[MONTH_COLUMN], past_due).all()
    assert not default_allowed(np.array([1, 2, 3]), past_due).any()
    assert prepayment_allowed(np.array([35, 36]), np.array([36, 36]), 1).tolist() == [True, False]
    assert reconcile_panel(panel, outcomes)["reconciles"]


def test_panel_reconciles_and_reproduces_the_horizon_flags(horizon, cfg):
    sampled = horizon.loans[horizon.loans[LOAN_ID_COLUMN].isin(horizon.panel_loan_ids)]
    assert horizon.reconciliation["reconciles"]
    assert reconcile_panel(horizon.panel, sampled)["reconciles"]
    for h in cfg["target"]["horizon"]["months"]:
        from_panel = cumulative_default_from_panel(horizon.panel, h)
        expected = sampled.set_index(LOAN_ID_COLUMN)[horizon_target_name(h)]
        expected = expected[expected.index.isin(from_panel.index)]
        assert (from_panel.reindex(expected.index) == expected).all()


def test_reconcile_detects_a_tampered_panel(horizon):
    sampled = horizon.loans[horizon.loans[LOAN_ID_COLUMN].isin(horizon.panel_loan_ids)]
    broken = horizon.panel.copy()
    first_default = broken.index[broken[EVENT_COLUMN] == EVENT_DEFAULT][0]
    broken.loc[first_default, EVENT_COLUMN] = EVENT_NONE
    assert not reconcile_panel(broken, sampled)["reconciles"]
    assert not reconcile_panel(horizon.panel.iloc[1:], sampled)["reconciles"]


def test_sample_loans_is_fixed_by_seed_and_ignores_row_order():
    ids = np.arange(1000)
    a = sample_loans(ids, 0.25, seed=42)
    b = sample_loans(ids[::-1], 0.25, seed=42)
    assert len(a) == 250 and np.array_equal(a, b)
    assert not np.array_equal(a, sample_loans(ids, 0.25, seed=43))
    assert np.array_equal(sample_loans(ids, 1.0, seed=1), ids)
    with pytest.raises(ValueError):
        sample_loans(ids, 0.0, seed=1)
    with pytest.raises(ValueError):
        sample_loans(np.array([1, 1, 2]), 0.5, seed=1)

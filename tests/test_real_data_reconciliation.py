"""Reconciliation against the real Lending Club file. Skipped when the file is absent
(CI and fresh clones), so the suite still runs on synthetic data alone.

The reference values were measured on the Figshare export of 423,810 loans and are
recorded in docs/CREDITIQ_BUILD_PLAN.md, section 2.1.
"""

from __future__ import annotations

import pandas as pd
import pytest

from creditiq.cli import CLEAN_ALL_FILE
from creditiq.config import load_config
from creditiq.data.exit_evidence import default_date_evidence
from creditiq.data.pipeline import build_horizon_dataset
from creditiq.data.split import SPLIT_COLUMN

CLEAN_ALL = load_config().path("interim_dir") / CLEAN_ALL_FILE

pytestmark = pytest.mark.skipif(
    not CLEAN_ALL.is_file(), reason="real data not present (run scripts/prepare_data.py)"
)

EXIT_COUNTS = {"prepayment": 236_815, "maturity": 103_629, "default": 70_830, "open": 12_536}
DEFAULT_RATES = {  # split -> horizon -> rate
    "train": {12: 0.0308, 24: 0.0938, 36: 0.1388},
    "test": {12: 0.0320, 24: 0.1043, 36: 0.1585},
}


@pytest.fixture(scope="module")
def horizon():
    return build_horizon_dataset(pd.read_parquet(CLEAN_ALL), load_config())


def test_exit_counts_tie_to_loan_statuses(horizon):
    counts = horizon.loans["exit_type"].astype("string").value_counts().to_dict()
    assert counts == EXIT_COUNTS
    assert len(horizon.loans) == 423_810
    status = horizon.loans["loan_status"].astype("string")
    assert counts["default"] == int(status.isin(["Charged Off", "Default"]).sum())
    assert counts["prepayment"] + counts["maturity"] == int((status == "Fully Paid").sum())


def test_fixed_horizon_rates_reproduce_the_plan(horizon):
    by_split = horizon.horizon_by_split.set_index(SPLIT_COLUMN)
    for split, rates in DEFAULT_RATES.items():
        for h, rate in rates.items():
            assert by_split.loc[split, f"default_rate_{h}m"] == pytest.approx(rate, abs=5e-5)
            assert by_split.loc[split, f"n_unobservable_{h}m"] == 0


def test_payment_count_dates_defaults_before_the_snapshot_allows(horizon):
    """A charge-off needs months without payment: few first missed payments near the snapshot."""
    evidence = default_date_evidence(horizon.loans, load_config()["target"])
    assert evidence["too_late_last_payment_rule"] == 131
    assert evidence["too_late_payment_count_rule"] == 18
    assert evidence["typical_defaults_per_month"] > 150


def test_no_event_falls_in_a_month_the_rules_exclude(horizon):
    loans = horizon.loans
    assert loans.loc[loans["exit_type"] == "default", "exit_month"].min() == 4
    term = loans["term"].astype("string").str.extract(r"(\d+)", expand=False).astype(int)
    prepaid = loans["exit_type"] == "prepayment"
    assert (loans.loc[prepaid, "exit_month"] < term[prepaid]).all()


def test_panel_reconciles_on_real_data(horizon):
    assert horizon.reconciliation["reconciles"]
    assert horizon.reconciliation["open_loans"] == EXIT_COUNTS["open"]

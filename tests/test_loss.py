"""LGD, exposure and expected loss against hand calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditiq.risk.cashflows import balance_schedule, expected_cash_flows
from creditiq.risk.expected_loss import expected_exposure_share, expected_loss
from creditiq.risk.lgd import choose_lgd_model, r_squared, realised_loss
from creditiq.risk.realised import rebuilt_cash, rebuilt_cash_value


def test_realised_loss_by_hand():
    loans = pd.DataFrame(
        {
            "exit_type": ["default", "prepayment", "default"],
            "funded_amnt": [10_000.0, 5_000.0, 2_000.0],
            "total_rec_prncp": [4_000.0, 5_000.0, 500.0],
            "recoveries": [1_000.0, 0.0, 0.0],
            "collection_recovery_fee": [180.0, 0.0, 0.0],
        }
    )
    out = realised_loss(loans)
    assert list(out.index) == [0, 2]  # only the defaults
    assert out.loc[0, "ead"] == 6_000.0
    assert out.loc[0, "ead_share"] == pytest.approx(0.6)
    assert out.loc[0, "lgd"] == pytest.approx(1 - 820 / 6000)
    assert out.loc[0, "loss"] == pytest.approx(6000 - 820)
    assert out.loc[2, "lgd"] == 1.0


def test_value_of_the_rebuilt_cash_by_hand():
    """Instalments in months 1, 2, ...; a payoff or a recovery in the exit month."""
    rate, p, term = 0.12, 1000.0, 36
    i = rate / 12
    a = round(p * i / (1 - (1 + i) ** -term), 2)
    loans = pd.DataFrame(
        {
            "exit_type": ["default", "prepayment", "maturity", "open"],
            "exit_month": pd.array([7, 3, 36, pd.NA], dtype="Int16"),
            "payments_made": [2, 2, 36, 5],
            "funded_amnt": p,
            "int_rate": rate,
            "term": " 36 months",
            "installment": a,
            "recoveries": [100.0, 0.0, 0.0, 0.0],
            "collection_recovery_fee": [10.0, 0.0, 0.0, 0.0],
        }
    )
    months = 40
    ones = np.ones((4, months))
    assert rebuilt_cash_value(loans, ones) == pytest.approx(rebuilt_cash(loans))
    d = 1 / 1.004 ** np.arange(1, months + 1)  # a flat funding rate of 0.4% a month
    b2 = p * (1 + i) ** 2 - a * ((1 + i) ** 2 - 1) / i  # balance after two instalments
    by_hand = [
        a * (d[0] + d[1]) + 90.0 * d[6],
        a * (d[0] + d[1]) + b2 * (1 + i) * d[2],
        a * d[:36].sum(),
        a * d[:5].sum(),
    ]
    assert rebuilt_cash_value(loans, np.tile(d, (4, 1))) == pytest.approx(by_hand)
    with pytest.raises(ValueError, match="stop before"):
        rebuilt_cash_value(loans, ones[:, :30])


def test_r_squared_is_measured_against_the_training_mean():
    y = np.array([0.2, 0.4, 0.6, 0.8])
    assert r_squared(y, y, 0.5) == 1.0
    assert r_squared(y, np.full(4, 0.5), 0.5) == 0.0
    # A constant off the training mean can do worse than it.
    assert r_squared(y, np.full(4, 0.9), 0.5) < 0


def test_the_simplest_lgd_model_within_tolerance_is_chosen():
    assert choose_lgd_model({"mean": 0.0, "segments": 0.004, "regression": 0.009}, 0.01) == "mean"
    assert choose_lgd_model({"mean": 0.0, "segments": 0.03, "regression": 0.035}, 0.01) == (
        "segments"
    )
    assert choose_lgd_model({"mean": 0.0, "segments": 0.01, "regression": 0.05}, 0.01) == (
        "regression"
    )


def test_expected_loss_and_exposure_by_hand():
    months, lag = 36, 3
    h_d = np.zeros((1, months))
    h_d[0, 9] = 0.1  # 10% default in month 10
    h_d[0, 19] = 0.2  # 20% of the rest in month 20
    p = np.array([1000.0])
    flows = expected_cash_flows(
        h_d, np.zeros((1, months)), np.array([36]), p, np.array([0.01]), 0.8, lag
    )
    b = balance_schedule(p, np.array([0.01]), np.array([36]), months)[0]
    in_10, in_20 = 0.1, 0.9 * 0.2
    by_hand = 0.8 * (in_10 * b[6] + in_20 * b[16])
    assert expected_loss(flows, 0.8)[0] == pytest.approx(by_hand)
    assert expected_loss(flows, 0.8, 12)[0] == pytest.approx(0.8 * in_10 * b[6])
    share = (in_10 * b[6] + in_20 * b[16]) / (in_10 + in_20) / 1000.0
    assert expected_exposure_share(flows, p)[0] == pytest.approx(share)

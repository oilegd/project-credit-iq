"""Cash flows and break-even rates against hand calculations and closed forms."""

from __future__ import annotations

import numpy as np
import pytest

from creditiq.risk.cashflows import (
    annuity_payment,
    balance_schedule,
    expected_cash_flows,
    macaulay_duration,
    paying_share,
    weighted_average_life,
)
from creditiq.risk.pricing import PricingWeights, break_even_rate, funding_discount


def flat_discount(n_loans: int, months: int, annual: float) -> np.ndarray:
    return funding_discount(np.full((n_loans, 1), annual), [12], months)


def test_annuity_and_balance_by_hand():
    # 10,000 at 12% a year over 36 months: the textbook payment is 332.14.
    a = annuity_payment(np.array([10_000.0]), np.array([0.01]), np.array([36]))
    assert a[0] == pytest.approx(332.1430981, abs=1e-6)
    b = balance_schedule(np.array([10_000.0]), np.array([0.01]), np.array([36]), 40)[0]
    assert b[0] == pytest.approx(10_000.0)
    assert b[36] == pytest.approx(0.0, abs=1e-8)
    assert (b[37:] == 0).all()
    for k in range(1, 37):  # each instalment pays the month's interest and some principal
        assert b[k] == pytest.approx(b[k - 1] * 1.01 - a[0], abs=1e-8)
    # At a zero rate the loan amortises in equal parts.
    zero = balance_schedule(np.array([1200.0]), np.array([0.0]), np.array([12]), 12)[0]
    assert np.allclose(zero, 1200.0 - 100.0 * np.arange(13))
    assert annuity_payment(np.array([1200.0]), np.array([0.0]), np.array([12]))[0] == 100.0


def test_paying_share_skips_the_months_before_a_default():
    # Only one possible default, in month 6, with probability 0.2; three months past due.
    h_d = np.zeros((1, 8))
    h_d[0, 5] = 0.2
    paying = paying_share(h_d, np.zeros((1, 8)), past_due_months=3)[0]
    # Months 3, 4 and 5 are unpaid by the loans that default in month 6; month 2 is paid.
    assert np.allclose(paying, [1, 1, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])


def test_cash_flows_without_risk_are_the_schedule():
    n, months = 2, 60
    principal = np.array([10_000.0, 5_000.0])
    rate = np.array([0.01, 0.015])
    term = np.array([36, 60])
    zero = np.zeros((n, months))
    flows = expected_cash_flows(zero, zero, term, principal, rate, 0.9, past_due_months=3)
    a = annuity_payment(principal, rate, term)
    for j in range(n):
        assert np.allclose(flows.total[j, : term[j]], a[j])
        assert (flows.total[j, term[j] :] == 0).all()
        assert flows.principal_returned[j].sum() == pytest.approx(principal[j])
    # Weighted-average life by hand for the first loan.
    b = balance_schedule(principal[:1], rate[:1], term[:1], 36)[0]
    by_hand = (np.arange(1, 37) * (b[:-1] - b[1:])).sum() / principal[0] / 12
    assert weighted_average_life(flows)[0] == pytest.approx(by_hand)
    assert macaulay_duration(flows, rate)[0] < weighted_average_life(flows)[0] + 1e-12


def test_a_default_recovers_one_minus_lgd_of_the_balance_left_after_the_last_payment():
    months, lag = 36, 3
    h_d = np.zeros((1, months))
    h_d[0, 9] = 1.0  # every loan defaults in month 10
    flows = expected_cash_flows(
        h_d,
        np.zeros((1, months)),
        np.array([36]),
        np.array([1000.0]),
        np.array([0.01]),
        0.75,
        past_due_months=lag,
    )
    b = balance_schedule(np.array([1000.0]), np.array([0.01]), np.array([36]), months)[0]
    a = annuity_payment(np.array([1000.0]), np.array([0.01]), np.array([36]))[0]
    # Instalments in months 1..6, nothing in 7..9, the recovery in month 10.
    assert np.allclose(flows.instalment[0, :6], a)
    assert np.allclose(flows.instalment[0, 6:], 0)
    assert flows.exposure_at_default[0, 9] == pytest.approx(b[6])
    assert flows.recovery[0, 9] == pytest.approx(0.25 * b[6])
    assert flows.defaults.sum() == pytest.approx(1.0)


def test_funding_discount_interpolates_in_maturity():
    d = funding_discount(np.array([[0.01, 0.02, 0.03]]), [12, 24, 36], 48)[0]
    t = np.arange(1, 49)
    y = np.interp(t, [12, 24, 36], [0.01, 0.02, 0.03])
    assert np.allclose(d, (1 + y / 12) ** -t)
    assert d[5] == pytest.approx((1 + 0.01 / 12) ** -6)  # flat below the first maturity


def test_without_default_and_fee_the_break_even_rate_is_the_funding_rate():
    """Telescoping: any prepayment pattern, a flat funding rate, no default, no fee."""
    rng = np.random.default_rng(0)
    n, months, f = 50, 60, 0.024
    term = rng.choice([36, 60], n)
    h_p = rng.uniform(0, 0.05, (n, months)) * (np.arange(1, months + 1) < term[:, None])
    r = break_even_rate(
        np.zeros((n, months)),
        h_p,
        term,
        rng.uniform(1000, 35000, n),
        0.9,
        flat_discount(n, months, f),
        fee=0.0,
        past_due_months=3,
    )
    assert np.allclose(r, f, atol=1e-10)


def test_constant_default_hazard_has_the_closed_form_break_even():
    """No prepayment, no recovery, no months past due: 1 + i = (1 + f) / (1 - h)."""
    months, f = 36, 0.03
    h = np.array([0.002, 0.01, 0.03])
    n = len(h)
    h_d = np.repeat(h[:, None], months, axis=1)
    r = break_even_rate(
        h_d,
        np.zeros((n, months)),
        np.full(n, 36),
        np.full(n, 10_000.0),
        1.0,
        flat_discount(n, months, f),
        fee=0.0,
        past_due_months=0,
    )
    closed = 12 * ((1 + f / 12) / (1 - h) - 1)
    assert np.allclose(r, closed, atol=1e-10)


def test_the_fee_raises_the_payment_by_its_share():
    """No default and no prepayment: A(r) = P / ((1 - fee) * annuity factor at funding)."""
    months, f, fee = 36, 0.03, 0.01
    zero = np.zeros((1, months))
    r = break_even_rate(
        zero,
        zero,
        np.array([36]),
        np.array([10_000.0]),
        0.9,
        flat_discount(1, months, f),
        fee=fee,
        past_due_months=3,
    )
    factor = ((1 + f / 12) ** -np.arange(1, 37)).sum()
    payment = annuity_payment(np.array([10_000.0]), r / 12, np.array([36]))[0]
    assert payment == pytest.approx(10_000.0 / ((1 - fee) * factor), rel=1e-10)


def test_npv_rises_with_the_rate_and_matches_the_cash_flows():
    rng = np.random.default_rng(1)
    n, months = 20, 60
    term = rng.choice([36, 60], n)
    live = np.arange(1, months + 1) <= term[:, None]
    h_d = rng.uniform(0, 0.01, (n, months)) * live
    h_d[:, :3] = 0
    h_p = rng.uniform(0, 0.03, (n, months)) * (np.arange(1, months + 1) < term[:, None])
    principal = rng.uniform(1000, 35000, n)
    discount = flat_discount(n, months, 0.02)
    w = PricingWeights.build(h_d, h_p, term, principal, 0.85, discount, 0.01, 3)
    rates = [0.05, 0.10, 0.20]
    values = [w.npv(np.full(n, r)) for r in rates]
    assert (np.diff(np.array(values), axis=0) > 0).all()
    flows = expected_cash_flows(h_d, h_p, term, principal, np.full(n, 0.10 / 12), 0.85, 3)
    direct = 0.99 * (flows.total * discount).sum(axis=1) - principal
    assert np.allclose(values[1], direct)

"""Stage 6: the pricing game against hand calculations and properties known in advance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditiq.models.evaluate import gini
from creditiq.risk.competition import (
    Game,
    RealisedBook,
    degrade,
    lifetime_pd,
    perfect_foresight_rate,
    play,
    quote,
    shares,
)
from creditiq.risk.realised import rebuilt_cash_value

RATE, P, TERM, FEE = 0.12, 1000.0, 36, 0.01
MONTHS = 40
DISCOUNT = 1 / 1.004 ** np.arange(1, MONTHS + 1)  # a flat funding rate of 0.4% a month


def _loans(instalment: float | None = None) -> pd.DataFrame:
    i = RATE / 12
    a = P * i / (1 - (1 + i) ** -TERM) if instalment is None else instalment
    return pd.DataFrame(
        {
            "exit_type": ["default", "prepayment", "maturity", "default"],
            "exit_month": pd.array([7, 3, 36, 39], dtype="Int16"),
            "payments_made": [2, 2, 36, 30],
            "funded_amnt": P,
            "int_rate": RATE,
            "term": " 36 months",
            "installment": a,
            "recoveries": [100.0, 0.0, 0.0, 50.0],
            "collection_recovery_fee": [10.0, 0.0, 0.0, 5.0],
        }
    )


def _book(loans: pd.DataFrame | None = None) -> RealisedBook:
    loans = _loans() if loans is None else loans
    return RealisedBook.from_loans(loans, np.tile(DISCOUNT, (len(loans), 1)), FEE)


def test_value_at_the_rate_charged_is_the_rebuilt_value():
    """With the exact annuity as instalment, the game values each loan at the rate charged
    as Stage 5 does."""
    loans = _loans()
    expected = (1 - FEE) * rebuilt_cash_value(loans, np.tile(DISCOUNT, (4, 1))) - P
    np.testing.assert_allclose(_book(loans).value(RATE), expected, rtol=0, atol=1e-9)


def test_value_at_another_rate_by_hand():
    rate = 0.18
    i = rate / 12
    a = P * i / (1 - (1 + i) ** -TERM)
    d = DISCOUNT

    def balance(k: int, j: float = i) -> float:
        aa = P * j / (1 - (1 + j) ** -TERM)
        return P * (1 + j) ** k - aa * ((1 + j) ** k - 1) / j

    share_first = 90.0 / balance(2, RATE / 12)  # recovery as a share of the balance owed
    share_last = 45.0 / balance(30, RATE / 12)
    by_hand = [
        a * d[:2].sum() + share_first * balance(2) * d[6],
        a * d[:2].sum() + balance(2) * (1 + i) * d[2],
        a * d[:36].sum(),
        a * d[:30].sum() + share_last * balance(30) * d[38],
    ]
    np.testing.assert_allclose(
        _book().value(rate), (1 - FEE) * np.array(by_hand) - P, rtol=0, atol=1e-9
    )


def test_value_rises_with_the_rate_whatever_the_exit():
    book = _book()
    rates = np.linspace(0.0, 0.5, 11)
    values = np.array([book.value(r) for r in rates])
    assert (np.diff(values, axis=0) > 0).all()


def test_perfect_foresight_rate_is_the_root_and_never_loses():
    book = _book()
    rate = perfect_foresight_rate(book, high=1.0)
    ok = ~np.isnan(rate)
    assert ok[1] and ok[2]  # loans that were repaid break even at some rate
    assert (book.value(np.where(ok, rate, 0.0))[ok] >= 0).all()
    assert (np.abs(book.value(np.where(ok, rate, 0.0))[ok]) < 1e-9 * P).all()
    assert np.isnan(rate[0])  # two instalments and 9% recovered: no rate below 100% repays it


def test_shares_follow_the_rules():
    reservation = np.array([0.10, 0.10, 0.10, 0.10])
    qa = np.array([0.05, 0.08, 0.07, 0.12])
    qb = np.array([0.06, 0.07, 0.07, 0.11])
    sa, sb = shares(qa, qb, reservation)
    np.testing.assert_array_equal(sa, [1.0, 0.0, 0.5, 0.0])  # lower wins; ties split
    np.testing.assert_array_equal(sb, [0.0, 1.0, 0.5, 0.0])  # nobody above the reservation
    assert np.isinf(quote(np.array([np.nan]), 0.02)).all()  # no break-even rate, no offer


def test_stable_pairs_of_a_known_game():
    # Each lender's payoff is highest when it undercuts; both at margin 0 is the only pair
    # from which neither gains by moving alone.
    profit = np.array([[1.0, 3.0], [0.0, 2.0]])
    game = Game(np.array([0.0, 0.01]), profit, profit.T, profit, profit.T)
    assert game.stable_pairs() == [(0, 0)]
    assert game.chosen_pair() == (0, 0)
    assert game.index(0.01) == 1
    assert game.nearest_pair() == (0, 0)
    assert game.gains()[0, 0] == 0.0
    assert game.best_reply_cycle((1, 1)) == [(0, 0)]  # best replies settle at the stable pair


def test_nearest_pair_and_best_reply_cycle_without_a_stable_pair():
    # Matching pennies on two margins: A does best matching B's margin, B not matching A's,
    # so no pair is stable and best replies go round all four pairs.
    a = np.array([[2.0, 0.0], [0.0, 1.0]])
    b = np.array([[0.0, 1.5], [1.0, 0.0]])
    game = Game(np.array([0.0, 0.01]), a, b, a, b)
    assert game.stable_pairs() == []
    assert game.chosen_pair() is None
    # By hand: at (0, 0) B gains 1.5 by moving; at (0, 1) A gains 1; at (1, 0) A gains 2;
    # at (1, 1) B gains 1.
    np.testing.assert_array_equal(game.gains(), [[1.5, 1.0], [2.0, 1.0]])
    assert game.nearest_pair() == (0, 1)  # ties with (1, 1); the lower sum of margins wins
    assert game.best_reply_cycle((0, 0)) == [(0, 0), (0, 1), (1, 1), (1, 0)]


@pytest.fixture(scope="module")
def market() -> dict[str, np.ndarray]:
    """Many loans with known hazards and outcomes drawn from them."""
    rng = np.random.default_rng(6)
    n, term = 4000, 36
    risk = rng.normal(size=n)
    h_d = np.tile(0.004 * np.exp(0.8 * risk)[:, None], (1, term))
    h_p = np.full((n, term), 0.02)
    draw = rng.uniform(size=(n, term))
    event = np.where(draw < h_d, 1, np.where(draw < h_d + h_p, 2, 0))
    first = np.where((event > 0).any(axis=1), (event > 0).argmax(axis=1) + 1, term)
    kind = np.where((event > 0).any(axis=1), event[np.arange(n), first - 1], 0)
    exit_type = np.select([kind == 1, kind == 2], ["default", "prepayment"], "maturity")
    loans = pd.DataFrame(
        {
            "exit_type": exit_type,
            "exit_month": pd.array(first, dtype="Int16"),
            "payments_made": np.where(kind == 1, np.maximum(first - 4, 0), first),
            "funded_amnt": 10_000.0,
            "int_rate": 0.15,
            "term": " 36 months",
            "installment": 0.0,
            "recoveries": np.where(kind == 1, 500.0, 0.0),
            "collection_recovery_fee": 0.0,
        }
    )
    book = RealisedBook.from_loans(loans, np.tile(DISCOUNT[:term], (n, 1)), FEE)
    return {"book": book, "h_d": h_d, "h_p": h_p, "defaulted": kind == 1}


def test_identical_models_earn_identical_profits(market):
    book = market["book"]
    be = 0.05 + 0.1 * lifetime_pd(market["h_d"], market["h_p"])
    game = play(book, be, be, np.full(len(book), 0.15), np.arange(0.0, 0.05, 0.01))
    np.testing.assert_array_equal(game.profit_a, game.profit_b.T)
    np.testing.assert_array_equal(game.lent_a, game.lent_b.T)


def test_perfect_foresight_never_loses_to_a_noisy_lender(market):
    book = market["book"]
    pf = perfect_foresight_rate(book, high=1.0)
    rng = np.random.default_rng(1)
    noisy = 0.05 * np.exp(0.5 * rng.normal(size=len(book)))
    game = play(book, pf, noisy, np.full(len(book), 0.15), np.arange(0.0, 0.05, 0.01))
    assert (game.profit_a >= 0).all()
    assert (game.profit_b < 0).any()  # the noisy lender is left with what foresight refuses


def test_degrade_keeps_the_mean_pd_and_blurs_the_ranking(market):
    h_d, h_p, y = market["h_d"], market["h_p"], market["defaulted"]
    pd_true = lifetime_pd(h_d, h_p)
    weaker = degrade(h_d, h_p, 1.0, np.random.default_rng(2))
    pd_weak = lifetime_pd(weaker, h_p)
    assert pd_weak.mean() == pytest.approx(pd_true.mean(), rel=1e-9)
    assert gini(y, pd_weak) < gini(y, pd_true) - 0.05
    assert (weaker + h_p < 1).all()

"""Two lenders with different hazard models compete for the same borrowers (Stage 6).

Each lender quotes its own break-even rate (Stage 5) plus a margin. A borrower takes the
lower quote if it is below the rate LendingClub charged, the offer the borrower in fact
accepted; otherwise neither lender makes the loan. Equal quotes split the loan in half. A
lender's profit is the realised value of what it lends at the rate it quoted: the cash each
loan would have paid at that rate, given how the loan actually ended, after the servicing
fee and discounted on the funding curve, minus the amount lent.

The hazards of this project do not depend on the rate (Stage 5), so a loan ends the same way,
in the same month, whichever rate it is lent at; only the instalment and the balances change
with the rate. A recovery is kept as a share of the balance outstanding at default. A lender
that underprices a loan is the one that wins it, which is how a weaker model loses money
(the winner's curse).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_MATURITY,
    EXIT_MONTH_COLUMN,
    EXIT_PREPAYMENT,
    EXIT_TYPE_COLUMN,
)
from creditiq.risk.cashflows import annuity_payment, balance_after, on_book
from creditiq.risk.realised import loan_term, monthly_rate

MATURITY, DEFAULT, PREPAYMENT = 0, 1, 2


@dataclass
class RealisedBook:
    """How each loan of a market actually ended, to value it at any rate.

    ``annuity_factor`` is the sum of the discount factors of the months in which an
    instalment was paid; ``lump_discount`` the discount factor of the exit month, in which a
    prepayment or the recovery of a default falls.
    """

    principal: np.ndarray
    term: np.ndarray
    outcome: np.ndarray  # MATURITY, DEFAULT or PREPAYMENT
    exit_month: np.ndarray
    paid: np.ndarray  # instalments paid before a default (Stage 0 count)
    recovery_share: np.ndarray  # net recovery / scheduled balance after the instalments paid
    recovery_fixed: np.ndarray  # net recovery of a default with nothing scheduled left
    annuity_factor: np.ndarray
    lump_discount: np.ndarray
    fee: float

    @classmethod
    def from_loans(cls, loans: pd.DataFrame, discount: np.ndarray, fee: float) -> RealisedBook:
        """Loans that have ended; ``discount[:, t - 1]`` is each loan's discount factor of
        month ``t`` and must reach the term and the latest exit month. At the rate charged
        the value is that of :func:`creditiq.risk.realised.rebuilt_cash_value` after the fee,
        up to the rounding of the instalment."""
        exit_type = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
        known = {EXIT_MATURITY: MATURITY, EXIT_DEFAULT: DEFAULT, EXIT_PREPAYMENT: PREPAYMENT}
        if not np.isin(exit_type, list(known)).all():
            raise ValueError("Every loan of the market must have ended.")
        outcome = np.array([known[e] for e in exit_type], dtype="int64")
        p = loans["funded_amnt"].astype("float64").to_numpy()
        term = loan_term(loans)
        month = loans[EXIT_MONTH_COLUMN].astype("int64").to_numpy()
        paid = loans["payments_made"].astype("int64").to_numpy()
        discount = np.asarray(discount, dtype="float64")
        n, months = discount.shape
        if n != len(loans):
            raise ValueError("One row of discount factors per loan.")
        if max(int(term.max()), int(month.max())) > months:
            raise ValueError("The discount factors stop before a loan's last cash flow.")
        is_default = outcome == DEFAULT
        n_instalments = np.select(
            [is_default, outcome == PREPAYMENT], [paid, month - 1], default=term
        )
        cumulative = np.concatenate([np.zeros((n, 1)), np.cumsum(discount, axis=1)], axis=1)
        rows = np.arange(n)
        exposure = balance_after(p, monthly_rate(loans), term, paid)
        net = (
            loans["recoveries"].astype("float64").to_numpy()
            - loans["collection_recovery_fee"].astype("float64").to_numpy()
        )
        scaled = is_default & (exposure > 0)
        share = np.zeros(n)
        share[scaled] = net[scaled] / exposure[scaled]
        return cls(
            principal=p,
            term=term,
            outcome=outcome,
            exit_month=month,
            paid=paid,
            recovery_share=share,
            recovery_fixed=np.where(is_default & ~scaled, net, 0.0),
            annuity_factor=cumulative[rows, n_instalments],
            lump_discount=discount[rows, month - 1],
            fee=float(fee),
        )

    def __len__(self) -> int:
        return len(self.principal)

    def value(self, annual_rate: np.ndarray | float) -> np.ndarray:
        """Realised value per loan at ``annual_rate``, after the fee, minus the amount lent."""
        rate = np.broadcast_to(np.asarray(annual_rate, dtype="float64"), (len(self),))
        i = rate / 12.0
        is_default = self.outcome == DEFAULT
        is_prepay = self.outcome == PREPAYMENT
        k = np.select([is_default, is_prepay], [self.paid, self.exit_month - 1], default=0)
        balance = balance_after(self.principal, i, self.term, k)
        lump = np.select(
            [is_default, is_prepay],
            [self.recovery_share * balance + self.recovery_fixed, balance * (1.0 + i)],
            default=0.0,
        )
        pv = (
            annuity_payment(self.principal, i, self.term) * self.annuity_factor
            + lump * self.lump_discount
        )
        return (1.0 - self.fee) * pv - self.principal


def perfect_foresight_rate(book: RealisedBook, high: float, iterations: int = 50) -> np.ndarray:
    """Per loan, the rate at which its realised value is zero; NaN if even ``high`` loses.

    The realised value rises with the rate whatever the exit (the instalment and every
    balance rise with it), so bisection finds the root.
    """
    lo = np.zeros(len(book))
    hi = np.full(len(book), float(high))
    reachable = book.value(hi) >= 0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        above = book.value(mid) >= 0
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.where(reachable, hi, np.nan)


def quote(break_even: np.ndarray, margin: float) -> np.ndarray:
    """Break-even rate plus a margin; a loan without a break-even rate is not offered."""
    be = np.asarray(break_even, dtype="float64")
    return np.where(np.isnan(be), np.inf, be + float(margin))


def shares(
    quote_a: np.ndarray, quote_b: np.ndarray, reservation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Share of each loan that each lender makes: the lower quote wins if it is below the
    borrower's reservation rate; equal quotes split the loan."""
    lend = np.minimum(quote_a, quote_b) < reservation
    tie = quote_a == quote_b
    share_a = np.where(lend, np.where(tie, 0.5, (quote_a < quote_b).astype("float64")), 0.0)
    share_b = np.where(lend, np.where(tie, 0.5, (quote_b < quote_a).astype("float64")), 0.0)
    return share_a, share_b


@dataclass
class Game:
    """Payoffs of two lenders over a grid of margins (rows: lender A, columns: lender B)."""

    margins: np.ndarray
    profit_a: np.ndarray
    profit_b: np.ndarray
    lent_a: np.ndarray
    lent_b: np.ndarray

    def stable_pairs(self, tol: float = 1e-9) -> list[tuple[int, int]]:
        """Margin pairs at which neither lender gains by moving alone (pure-strategy Nash
        equilibria on the grid). ``tol`` is relative to the largest profit."""
        best_a = self.profit_a.max(axis=0, keepdims=True)  # A's best against each column
        best_b = self.profit_b.max(axis=1, keepdims=True)  # B's best against each row
        scale = tol * max(
            1.0, float(np.abs(self.profit_a).max()), float(np.abs(self.profit_b).max())
        )
        ok = (self.profit_a >= best_a - scale) & (self.profit_b >= best_b - scale)
        return [(int(i), int(j)) for i, j in zip(*np.nonzero(ok), strict=True)]

    def chosen_pair(self, tol: float = 1e-9) -> tuple[int, int] | None:
        """The stable pair with the lowest sum of margins (then the lowest margin of A)."""
        pairs = self.stable_pairs(tol)
        return min(pairs, key=lambda ij: (ij[0] + ij[1], ij[0])) if pairs else None

    def gains(self) -> np.ndarray:
        """At each pair, the most that either lender gains by changing its own margin alone
        (zero at a stable pair)."""
        gain_a = self.profit_a.max(axis=0, keepdims=True) - self.profit_a
        gain_b = self.profit_b.max(axis=1, keepdims=True) - self.profit_b
        return np.maximum(gain_a, gain_b)

    def nearest_pair(self, tol: float = 1e-9) -> tuple[int, int]:
        """The chosen stable pair if there is one; otherwise the pair at which the larger
        gain from moving alone is smallest (ties: lowest sum of margins, then lowest A)."""
        chosen = self.chosen_pair(tol)
        if chosen is not None:
            return chosen
        gain = self.gains()
        pairs = zip(*np.nonzero(gain <= gain.min()), strict=True)
        return min(((int(i), int(j)) for i, j in pairs), key=lambda ij: (ij[0] + ij[1], ij[0]))

    def best_reply_cycle(self, start: tuple[int, int]) -> list[tuple[int, int]]:
        """The lenders take turns to move to their best reply, A first, from ``start``.

        Returns the pairs of the cycle this reaches, in order and without repeats in a row:
        a single pair if the moves settle at a stable pair. The moves are deterministic and
        the states (pair, whose turn) finite, so a state repeats within ``2 m^2`` moves.
        """
        reply_a = self.profit_a.argmax(axis=0)  # A's best margin against each margin of B
        reply_b = self.profit_b.argmax(axis=1)  # B's best margin against each margin of A
        states = [(int(start[0]), int(start[1]), 0)]  # (i, j, who moves next: 0 = A)
        while True:
            i, j, turn = states[-1]
            nxt = (int(reply_a[j]), j, 1) if turn == 0 else (i, int(reply_b[i]), 0)
            if nxt in states:
                cycle = states[states.index(nxt) :]
                break
            states.append(nxt)
        pairs: list[tuple[int, int]] = []
        for i, j, _ in cycle:
            if not pairs or pairs[-1] != (i, j):
                pairs.append((i, j))
        if len(pairs) > 1 and pairs[0] == pairs[-1]:
            pairs.pop()
        return pairs

    def index(self, margin: float) -> int:
        """Position of ``margin`` on the grid."""
        hit = np.flatnonzero(np.isclose(self.margins, margin, rtol=0.0, atol=1e-12))
        if len(hit) != 1:
            raise ValueError(f"Margin {margin} is not on the grid.")
        return int(hit[0])


def play(
    book: RealisedBook,
    break_even_a: np.ndarray,
    break_even_b: np.ndarray,
    reservation: np.ndarray,
    margins: np.ndarray,
) -> Game:
    """Profit and amount lent of each lender at every pair of margins."""
    margins = np.asarray(margins, dtype="float64")
    m = len(margins)
    quotes_a = [quote(break_even_a, x) for x in margins]
    quotes_b = [quote(break_even_b, x) for x in margins]
    values_a = [book.value(np.where(np.isfinite(q), q, 0.0)) for q in quotes_a]
    values_b = [book.value(np.where(np.isfinite(q), q, 0.0)) for q in quotes_b]
    out = {k: np.zeros((m, m)) for k in ("profit_a", "profit_b", "lent_a", "lent_b")}
    for i in range(m):
        for j in range(m):
            sa, sb = shares(quotes_a[i], quotes_b[j], reservation)
            out["profit_a"][i, j] = float((sa * values_a[i]).sum())
            out["profit_b"][i, j] = float((sb * values_b[j]).sum())
            out["lent_a"][i, j] = float((sa * book.principal).sum())
            out["lent_b"][i, j] = float((sb * book.principal).sum())
    return Game(margins, **out)


def lifetime_pd(h_d: np.ndarray, h_p: np.ndarray) -> np.ndarray:
    """Probability of default over the hazards' months: sum of ``S(t-1) h_D(t)``."""
    _, before = on_book(h_d, h_p)
    return (before * h_d).sum(axis=1)


def degrade(
    h_d: np.ndarray, h_p: np.ndarray, sd: float, rng: np.random.Generator, iterations: int = 50
) -> np.ndarray:
    """Default hazards of a weaker copy of a model: each loan's hazard times
    ``exp(sd z + c)``, one standard normal ``z`` per loan, with ``c`` set so that the mean
    lifetime PD is that of the model. The copy ranks loans worse at the same average level.
    Hazards stay below ``1 - h_p``."""
    h_d = np.asarray(h_d, dtype="float64")
    z = rng.standard_normal(len(h_d))
    cap = np.maximum(1.0 - np.asarray(h_p, dtype="float64") - 1e-9, 0.0)
    target = float(lifetime_pd(h_d, h_p).mean())

    def copy(shift: float) -> np.ndarray:
        return np.minimum(h_d * np.exp(sd * z + shift)[:, None], cap)

    lo, hi = -10.0 - sd**2, 10.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if lifetime_pd(copy(mid), h_p).mean() < target:
            lo = mid
        else:
            hi = mid
    return copy(0.5 * (lo + hi))


__all__ = [
    "DEFAULT",
    "MATURITY",
    "PREPAYMENT",
    "Game",
    "RealisedBook",
    "degrade",
    "lifetime_pd",
    "perfect_foresight_rate",
    "play",
    "quote",
    "shares",
]

"""Break-even contract rate of a loan.

The break-even rate is the annual contract rate ``r`` (paid monthly at ``i = r / 12``) at which
the loan's expected cash flows, after losses and the servicing fee, discounted on the funding
curve, are worth exactly the amount lent::

    NPV(r) = (1 - fee) * sum_t CF_t(r) D(t) - P = 0

``CF_t(r)`` are the expected cash flows of :mod:`creditiq.risk.cashflows`. Only the instalment
and the balances depend on the rate; the hazards do not (the hazard models have no price
term). So the hazard terms are computed once per loan::

    NPV(i) = (1 - fee) * [ A(i) sum_t w_pay(t)
                           + (1 + i) sum_t w_pre(t) B(t-1; i)
                           + sum_t w_rec(t) B(t-L-1; i) ] - P

with ``w_pay = paying(t) D(t)``, ``w_pre = S(t-1) h_P(t) D(t)`` and
``w_rec = S(t-1) h_D(t) (1 - LGD) D(t)``. ``NPV`` rises with the rate, so each loan's root is
found by bisection.

Two closed forms check the arithmetic (``tests/test_pricing.py``):

* No default and no fee, any prepayment, a flat funding rate ``f`` a month: the break-even
  monthly rate is ``f``. Each month's cash flow is then ``S(t-1) B(t-1)(1+f) - S(t) B(t)``,
  so the discounted sum telescopes to ``P``.
* No prepayment, nothing recovered, a constant default hazard ``h``, no months past due and
  no fee: ``1 + i = (1 + f) / (1 - h)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from creditiq.risk.cashflows import (
    annuity_payment,
    balance_schedule,
    exposure_schedule,
    on_book,
    paying_share,
)

LOAN_CHUNK = 20_000


def funding_discount(yields: np.ndarray, maturities: Sequence[int], months: int) -> np.ndarray:
    """Discount factor ``D(t) = (1 + y(t) / 12)^-t`` for ``t = 1 .. months``, per loan.

    ``yields`` has one row per loan and one column per maturity (in months, ascending), as
    decimals. ``y(t)`` is interpolated linearly in maturity and held flat outside the range.
    """
    yields = np.atleast_2d(np.asarray(yields, dtype="float64"))
    grid = np.asarray(maturities, dtype="float64")
    if np.any(np.diff(grid) <= 0) or yields.shape[1] != len(grid):
        raise ValueError("Maturities must be ascending and match the yield columns.")
    t = np.arange(1, months + 1, dtype="float64")
    pos = np.clip(np.searchsorted(grid, t, side="right") - 1, 0, len(grid) - 1)
    nxt = np.minimum(pos + 1, len(grid) - 1)
    span = np.where(nxt > pos, grid[nxt] - grid[pos], 1.0)
    w = np.where(nxt > pos, np.clip((t - grid[pos]) / span, 0.0, 1.0), 0.0)
    y = yields[:, pos] * (1.0 - w) + yields[:, nxt] * w
    return (1.0 + y / 12.0) ** (-t[None, :])


@dataclass
class PricingWeights:
    """The rate-free part of a loan's NPV (see the module text)."""

    term: np.ndarray
    principal: np.ndarray
    pay: np.ndarray  # sum_t w_pay(t), one per loan
    pre: np.ndarray  # w_pre(t), loans x months
    rec: np.ndarray  # w_rec(t), loans x months
    fee: float
    past_due_months: int

    @classmethod
    def build(
        cls,
        h_d: np.ndarray,
        h_p: np.ndarray,
        term: np.ndarray,
        principal: np.ndarray,
        lgd: np.ndarray | float,
        discount: np.ndarray,
        fee: float,
        past_due_months: int,
    ) -> PricingWeights:
        h_d = np.asarray(h_d, dtype="float64")
        h_p = np.asarray(h_p, dtype="float64")
        n, months = h_d.shape
        term = np.asarray(term).astype("int64")
        if term.max() > months:
            raise ValueError("The hazards stop before the end of the longest term.")
        loss = np.broadcast_to(np.asarray(lgd, dtype="float64"), (n,))
        in_term = np.arange(1, months + 1)[None, :] <= term[:, None]
        _, before = on_book(h_d, h_p)
        paying = np.where(in_term, paying_share(h_d, h_p, past_due_months), 0.0)
        return cls(
            term=term,
            principal=np.asarray(principal, dtype="float64"),
            pay=(paying * discount).sum(axis=1),
            pre=before * h_p * discount,
            rec=before * h_d * (1.0 - loss[:, None]) * discount,
            fee=float(fee),
            past_due_months=int(past_due_months),
        )

    def npv(self, annual_rate: np.ndarray) -> np.ndarray:
        i = np.broadcast_to(np.asarray(annual_rate, dtype="float64"), self.principal.shape) / 12.0
        months = self.pre.shape[1]
        balance = balance_schedule(self.principal, i, self.term, months)
        value = (
            annuity_payment(self.principal, i, self.term) * self.pay
            + (1.0 + i) * (self.pre * balance[:, :-1]).sum(axis=1)
            + (self.rec * exposure_schedule(balance, self.past_due_months)).sum(axis=1)
        )
        return (1.0 - self.fee) * value - self.principal


def break_even_rate(
    h_d: np.ndarray,
    h_p: np.ndarray,
    term: np.ndarray,
    principal: np.ndarray,
    lgd: np.ndarray | float,
    discount: np.ndarray,
    fee: float,
    past_due_months: int,
    high: float = 1.0,
    iterations: int = 50,
) -> np.ndarray:
    """Annual contract rate at which the NPV is zero, per loan; NaN if above ``high``.

    Bisection on ``[0, high]``, in chunks of loans.
    """
    n = len(principal)
    lgd = np.broadcast_to(np.asarray(lgd, dtype="float64"), (n,))
    term = np.asarray(term)
    principal = np.asarray(principal)
    out = np.empty(n)
    for start in range(0, n, LOAN_CHUNK):
        part = slice(start, start + LOAN_CHUNK)
        weights = PricingWeights.build(
            h_d[part],
            h_p[part],
            term[part],
            principal[part],
            lgd[part],
            discount[part],
            fee,
            past_due_months,
        )
        size = len(weights.principal)
        lo = np.zeros(size)
        hi = np.full(size, float(high))
        reachable = weights.npv(hi) >= 0
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            above = weights.npv(mid) >= 0
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid)
        out[part] = np.where(reachable, 0.5 * (lo + hi), np.nan)
    return out


__all__ = ["PricingWeights", "break_even_rate", "funding_discount"]

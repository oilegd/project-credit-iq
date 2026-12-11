"""Expected cash flows of an amortising loan under monthly default and prepayment hazards.

A loan of principal ``P`` at monthly contract rate ``i`` over ``n`` months pays the annuity
``A = P i / (1 - (1 + i)^-n)``; ``B(k)`` is the scheduled balance after ``k`` instalments.
With monthly hazards ``h_D(t)`` and ``h_P(t)``, ``S(t) = prod_{s<=t} (1 - h_D(s) - h_P(s))`` is
the share of the loan still on book after month ``t``:

* **Instalments.** A loan that defaults in month ``T`` made its last payment in month
  ``T - L - 1``, where ``L`` is the number of months past due that defines default (3 under
  the 90-day rule of Stage 0). The instalment of month ``t`` therefore comes from the loans
  still on book after ``t`` that will not default within the next ``L`` months::

      paying(t) = S(t) - sum_{s = t+1}^{min(t+L, n)} S(s-1) h_D(s)

* **Prepayment** in month ``t`` pays the balance with the month's interest,
  ``S(t-1) h_P(t) B(t-1) (1 + i)``.
* **Default** in month ``T`` leaves the exposure ``B(T - L - 1)``, of which ``1 - LGD`` is
  recovered. The file has no recovery dates, so the recovery is placed in month ``T``.

Hazards after the term are zero. Everything is vectorised over loans (rows) and months on
book (columns); the arrays are as wide as the longest term.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SMALL_RATE = 1e-12


def annuity_payment(principal: np.ndarray, monthly_rate: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Level monthly payment that repays ``principal`` over ``n`` months."""
    p = np.asarray(principal, dtype="float64")
    i = np.asarray(monthly_rate, dtype="float64")
    n = np.asarray(n, dtype="float64")
    safe = np.where(i > SMALL_RATE, i, 1.0)
    level = p * safe / -np.expm1(-n * np.log1p(safe))
    return np.where(i > SMALL_RATE, level, p / n)


def balance_after(
    principal: np.ndarray, monthly_rate: np.ndarray, n: np.ndarray, k: np.ndarray
) -> np.ndarray:
    """Scheduled balance after ``k`` instalments (the arguments broadcast); zero after the
    term.

    ``B(k) = P ((1+i)^n - (1+i)^k) / ((1+i)^n - 1)``, or ``P (1 - k/n)`` at a zero rate.
    """
    p = np.asarray(principal, dtype="float64")
    i = np.asarray(monthly_rate, dtype="float64")
    n = np.asarray(n, dtype="float64")
    k = np.asarray(k, dtype="float64")
    safe = np.where(i > SMALL_RATE, i, 1.0)
    growth_k = np.expm1(k * np.log1p(safe))  # (1+i)^k - 1
    growth_n = np.expm1(n * np.log1p(safe))  # (1+i)^n - 1
    out = np.where(i > SMALL_RATE, p * (1.0 - growth_k / growth_n), p * (1.0 - k / n))
    return np.where(k <= n, np.maximum(out, 0.0), 0.0)


def balance_schedule(
    principal: np.ndarray, monthly_rate: np.ndarray, n: np.ndarray, months: int
) -> np.ndarray:
    """Scheduled balance after ``k`` instalments, ``k = 0 .. months``, one row per loan."""
    return balance_after(
        np.asarray(principal, dtype="float64")[:, None],
        np.asarray(monthly_rate, dtype="float64")[:, None],
        np.asarray(n, dtype="float64")[:, None],
        np.arange(months + 1, dtype="float64")[None, :],
    )


def on_book(h_d: np.ndarray, h_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``S(t)`` and ``S(t-1)`` for ``t = 1 .. months``."""
    after = np.cumprod(1.0 - h_d - h_p, axis=1)
    before = np.concatenate([np.ones((len(after), 1)), after[:, :-1]], axis=1)
    return after, before


def paying_share(h_d: np.ndarray, h_p: np.ndarray, past_due_months: int) -> np.ndarray:
    """Share of the loan that pays the instalment of each month (see the module text)."""
    after, before = on_book(h_d, h_p)
    defaults = before * h_d
    soon = np.zeros_like(defaults)
    for lag in range(1, past_due_months + 1):
        soon[:, :-lag] += defaults[:, lag:]
    return np.maximum(after - soon, 0.0)


@dataclass
class CashFlows:
    """Expected cash flows per loan (rows) and month on book (columns), before any fee."""

    instalment: np.ndarray  # scheduled payments received
    prepayment: np.ndarray  # payoffs: the balance plus the month's interest
    recovery: np.ndarray  # recovered after default, net of collection costs
    scheduled_principal: np.ndarray  # principal part of the instalments
    prepaid_principal: np.ndarray  # principal part of the payoffs
    exposure_at_default: np.ndarray  # expected exposure defaulting in each month
    defaults: np.ndarray  # share of the loan defaulting in each month

    @property
    def total(self) -> np.ndarray:
        return self.instalment + self.prepayment + self.recovery

    @property
    def principal_returned(self) -> np.ndarray:
        """Principal coming back each month: scheduled, prepaid and recovered."""
        return self.scheduled_principal + self.prepaid_principal + self.recovery


def exposure_schedule(balance: np.ndarray, past_due_months: int) -> np.ndarray:
    """Exposure of a default in month ``T``: ``B(T - L - 1)``, for ``T = 1 .. months``.

    ``balance`` holds ``B(0) .. B(months)``. Months too early for a default get zero.
    """
    months = balance.shape[1] - 1
    lag = past_due_months + 1
    exposure = np.zeros((balance.shape[0], months))
    if months >= lag:
        exposure[:, lag - 1 :] = balance[:, : months - lag + 1]
    return exposure


def expected_cash_flows(
    h_d: np.ndarray,
    h_p: np.ndarray,
    term: np.ndarray,
    principal: np.ndarray,
    monthly_rate: np.ndarray,
    lgd: np.ndarray | float,
    past_due_months: int,
) -> CashFlows:
    """Expected monthly cash flows of each loan by month on book."""
    h_d = np.asarray(h_d, dtype="float64")
    h_p = np.asarray(h_p, dtype="float64")
    n_loans, months = h_d.shape
    term = np.asarray(term).astype("int64")
    if term.max() > months:
        raise ValueError("The hazards stop before the end of the longest term.")
    i = np.asarray(monthly_rate, dtype="float64")
    loss = np.broadcast_to(np.asarray(lgd, dtype="float64"), (n_loans,))
    balance = balance_schedule(principal, i, term, months)
    payment = annuity_payment(principal, i, term)
    _, before = on_book(h_d, h_p)
    in_term = np.arange(1, months + 1)[None, :] <= term[:, None]
    paying = np.where(in_term, paying_share(h_d, h_p, past_due_months), 0.0)
    b_prev, b_now = balance[:, :-1], balance[:, 1:]
    exposure = exposure_schedule(balance, past_due_months)
    defaults = before * h_d
    prepaying = before * h_p
    return CashFlows(
        instalment=paying * payment[:, None],
        prepayment=prepaying * b_prev * (1.0 + i[:, None]),
        recovery=defaults * exposure * (1.0 - loss[:, None]),
        scheduled_principal=paying * (b_prev - b_now),
        prepaid_principal=prepaying * b_prev,
        exposure_at_default=defaults * exposure,
        defaults=defaults,
    )


def weighted_average_life(flows: CashFlows) -> np.ndarray:
    """Years until the average unit of principal comes back, per loan."""
    principal = flows.principal_returned
    t = np.arange(1, principal.shape[1] + 1)[None, :]
    return (principal * t).sum(axis=1) / principal.sum(axis=1) / 12.0


def macaulay_duration(flows: CashFlows, monthly_rate: np.ndarray) -> np.ndarray:
    """Years, weighting each month by its cash flow discounted at the loan's own rate."""
    cash = flows.total
    t = np.arange(1, cash.shape[1] + 1)[None, :]
    i = np.asarray(monthly_rate, dtype="float64")[:, None]
    pv = cash / (1.0 + i) ** t
    return (pv * t).sum(axis=1) / pv.sum(axis=1) / 12.0


__all__ = [
    "CashFlows",
    "annuity_payment",
    "balance_after",
    "balance_schedule",
    "expected_cash_flows",
    "exposure_schedule",
    "macaulay_duration",
    "on_book",
    "paying_share",
    "weighted_average_life",
]

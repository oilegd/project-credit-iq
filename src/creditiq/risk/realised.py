"""What the loan file records, and the same cash rebuilt from each loan's exit and schedule.

These are the realised counterparts of :mod:`creditiq.risk.cashflows` and
:mod:`creditiq.risk.expected_loss`, used to check them on real and on simulated loans.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_MATURITY,
    EXIT_MONTH_COLUMN,
    EXIT_OPEN,
    EXIT_PREPAYMENT,
    EXIT_TYPE_COLUMN,
    term_months,
)


def monthly_rate(loans: pd.DataFrame) -> np.ndarray:
    """Contract rate a month: the annual ``int_rate`` (a decimal) divided by 12."""
    return loans["int_rate"].astype("float64").to_numpy() / 12.0


def loan_term(loans: pd.DataFrame) -> np.ndarray:
    return term_months(loans["term"]).to_numpy().astype("int64")


def recorded_cash(loans: pd.DataFrame) -> np.ndarray:
    """What the borrower paid: principal, interest and net recoveries.

    ``total_pymnt`` is principal + interest + late fees + recoveries; late fees and the
    collection fee taken out of recoveries are removed.
    """
    return (
        loans["total_pymnt"].astype("float64")
        - loans["total_rec_late_fee"].astype("float64")
        - loans["collection_recovery_fee"].astype("float64")
    ).to_numpy()


def rebuilt_cash(loans: pd.DataFrame) -> np.ndarray:
    """Cash each loan paid by the schedule, given its actual exit (before any fee).

    The instalment ``A`` is the one in the file (the annuity rounded to the cent); the balance
    after ``k`` instalments is ``P (1+i)^k - A ((1+i)^k - 1) / i``.

    * Default: the instalments counted in Stage 0 and the net recovery recorded.
    * Prepayment in month ``m``: ``m - 1`` instalments and the balance with the month's
      interest.
    * Payoff at maturity: every instalment.
    * Still open: the instalments counted so far.
    """
    p = loans["funded_amnt"].astype("float64").to_numpy()
    i = monthly_rate(loans)
    term = loan_term(loans)
    a = loans["installment"].astype("float64").to_numpy()
    k = loans["payments_made"].astype("int64").to_numpy()
    exit_type = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    month = loans[EXIT_MONTH_COLUMN].astype("float64").fillna(1).astype("int64").to_numpy()
    growth = (1.0 + i) ** (month - 1)
    before = np.maximum(p * growth - a * (growth - 1.0) / i, 0.0)  # B(month - 1)
    net_recovery = (
        loans["recoveries"].astype("float64").to_numpy()
        - loans["collection_recovery_fee"].astype("float64").to_numpy()
    )
    return np.select(
        [
            exit_type == EXIT_DEFAULT,
            exit_type == EXIT_PREPAYMENT,
            exit_type == EXIT_MATURITY,
            exit_type == EXIT_OPEN,
        ],
        [k * a + net_recovery, (month - 1) * a + before * (1.0 + i), term * a, k * a],
        default=np.nan,
    )


def rebuilt_cash_value(loans: pd.DataFrame, discount: np.ndarray) -> np.ndarray:
    """Present value of the cash of :func:`rebuilt_cash`, before any fee.

    ``discount[:, t - 1]`` is each loan's discount factor for month ``t``; it must reach the
    term and the latest exit month. Instalments fall in months 1, 2, ...; a prepayment in
    month ``m`` and the net recovery of a default in month ``m`` fall in month ``m`` (the
    file has no recovery dates). With every factor 1 this is :func:`rebuilt_cash`.
    """
    p = loans["funded_amnt"].astype("float64").to_numpy()
    i = monthly_rate(loans)
    term = loan_term(loans)
    a = loans["installment"].astype("float64").to_numpy()
    k = loans["payments_made"].astype("int64").to_numpy()
    exit_type = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    month = loans[EXIT_MONTH_COLUMN].astype("float64").fillna(1).astype("int64").to_numpy()
    discount = np.asarray(discount, dtype="float64")
    n, months = discount.shape
    if n != len(loans):
        raise ValueError("One row of discount factors per loan.")
    if max(int(term.max()), int(month.max())) > months:
        raise ValueError("The discount factors stop before a loan's last cash flow.")
    is_default = exit_type == EXIT_DEFAULT
    is_prepay = exit_type == EXIT_PREPAYMENT
    growth = (1.0 + i) ** (month - 1)
    before = np.maximum(p * growth - a * (growth - 1.0) / i, 0.0)  # B(month - 1)
    net_recovery = (
        loans["recoveries"].astype("float64").to_numpy()
        - loans["collection_recovery_fee"].astype("float64").to_numpy()
    )
    n_instalments = np.select(
        [is_default, is_prepay, exit_type == EXIT_MATURITY, exit_type == EXIT_OPEN],
        [k, month - 1, term, k],
        default=-1,
    )
    if (n_instalments < 0).any():
        raise ValueError("A loan has no exit type.")
    lump = np.select([is_default, is_prepay], [net_recovery, before * (1.0 + i)], default=0.0)
    cumulative = np.concatenate([np.zeros((n, 1)), np.cumsum(discount, axis=1)], axis=1)
    rows = np.arange(n)
    return a * cumulative[rows, n_instalments] + lump * discount[rows, month - 1]


def realised_loss_amount(loans: pd.DataFrame, months: int | None = None) -> np.ndarray:
    """Principal lost per loan: exposure minus net recovery, for a default within the term
    (and within ``months`` of issue if given); zero for every other loan."""
    term = loan_term(loans)
    exit_type = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    month = loans[EXIT_MONTH_COLUMN].astype("float64").to_numpy()
    hit = (exit_type == EXIT_DEFAULT) & (month <= term)
    if months is not None:
        hit &= month <= months
    ead = loans["funded_amnt"].astype("float64") - loans["total_rec_prncp"].astype("float64")
    net = loans["recoveries"].astype("float64") - loans["collection_recovery_fee"].astype("float64")
    return np.where(hit, (ead - net).to_numpy(), 0.0)


__all__ = [
    "loan_term",
    "monthly_rate",
    "realised_loss_amount",
    "rebuilt_cash",
    "rebuilt_cash_value",
    "recorded_cash",
]

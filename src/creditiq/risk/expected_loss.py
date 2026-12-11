"""Expected loss per loan: the chance of defaulting in each month, times the exposure the
schedule leaves at that point, times the LGD, summed over a horizon or the whole term.

    EL(horizon) = LGD * sum_{T <= horizon} S(T-1) h_D(T) B(T - L - 1)

Undiscounted, like the realised LGD it is compared with.
"""

from __future__ import annotations

import numpy as np

from creditiq.risk.cashflows import CashFlows


def expected_loss(
    flows: CashFlows, lgd: np.ndarray | float, months: int | None = None
) -> np.ndarray:
    """Expected loss of each loan over the first ``months`` months (all months if None)."""
    exposure = flows.exposure_at_default
    if months is not None:
        exposure = exposure[:, :months]
    return exposure.sum(axis=1) * np.asarray(lgd, dtype="float64")


def expected_exposure_share(flows: CashFlows, principal: np.ndarray) -> np.ndarray:
    """Exposure at default as a share of the amount lent, given that the loan defaults.

    NaN for a loan that cannot default.
    """
    pd_life = flows.defaults.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return flows.exposure_at_default.sum(axis=1) / pd_life / np.asarray(principal)


__all__ = ["expected_exposure_share", "expected_loss"]

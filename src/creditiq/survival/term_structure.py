"""PD term structure: from monthly hazards to cumulative probabilities per loan.

For a loan with monthly default and prepayment hazards ``h_D(t)`` and ``h_P(t)``:

    S(t)     = prod_{s <= t} (1 - h_D(s) - h_P(s))      still on book after month t
    CIF_D(t) = sum_{s <= t} S(s - 1) h_D(s)             defaulted by month t
    CIF_P(t) = sum_{s <= t} S(s - 1) h_P(s)             prepaid by month t

``CIF_D`` at 12, 24 and 36 months is the model's PD at those horizons, comparable with the
Stage 0 flags; at the end of the term it is the lifetime PD (defaults dated after the last
scheduled month are not included). The expected number of months on book is the sum of
``S(t - 1)`` over the term.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from creditiq.data.simulator import cumulative_incidence


def summarise(
    h_d: np.ndarray,
    h_p: np.ndarray,
    term: np.ndarray,
    horizons: Sequence[int],
    lifetime: bool = True,
) -> pd.DataFrame:
    """Per loan: PD and prepayment probability by each horizon, and over the term.

    ``lifetime=False`` when the hazards stop before the longest term (only the horizon
    columns are then returned).
    """
    cif_d, cif_p = cumulative_incidence(h_d, h_p)
    months = cif_d.shape[1]
    out: dict[str, np.ndarray] = {}
    for h in horizons:
        if h > months:
            raise ValueError(f"Hazards stop at month {months}; horizon {h} asked for.")
        out[f"pd_{h}m"] = cif_d[:, h - 1]
        out[f"prepay_{h}m"] = cif_p[:, h - 1]
    if lifetime:
        term = np.asarray(term).astype("int64")
        if term.max() > months:
            raise ValueError("Hazards stop before the end of the longest term.")
        rows = np.arange(len(term))
        last = term - 1
        out["pd_life"] = cif_d[rows, last]
        out["prepay_life"] = cif_p[rows, last]
        on_book = np.cumprod(1.0 - h_d - h_p, axis=1)
        out["on_book_at_term"] = on_book[rows, last]
        before = np.concatenate([np.ones((len(term), 1)), on_book[:, :-1]], axis=1)
        within = np.arange(1, months + 1)[None, :] <= term[:, None]
        out["expected_months"] = (before * within).sum(axis=1)
    return pd.DataFrame(out)


def mean_curves(h_d: np.ndarray, h_p: np.ndarray, months: Sequence[int]) -> dict[str, list[float]]:
    """Average cumulative default and prepayment probability at ``months``."""
    cif_d, cif_p = cumulative_incidence(h_d, h_p)
    idx = [m - 1 for m in months if m <= cif_d.shape[1]]
    return {
        "months": [m for m in months if m <= cif_d.shape[1]],
        "default": [float(cif_d[:, i].mean()) for i in idx],
        "prepayment": [float(cif_p[:, i].mean()) for i in idx],
    }


__all__ = ["cumulative_incidence", "mean_curves", "summarise"]

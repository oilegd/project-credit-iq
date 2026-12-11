"""Non-parametric competing-risks estimators in discrete (monthly) time.

Each loan has a time, the month on book in which it exited or after which it was
censored, and a cause: 0 = censored (still open at the snapshot), 1, 2, ... = an exit.

* **Aalen-Johansen** cumulative incidence of every cause: the share of loans that exit by
  that cause by month ``t``, with the other exits treated as the competing events they are.
* **Kaplan-Meier** for one cause, with every other exit treated as censoring: what an
  analysis that "censors" prepayments estimates.

With every exit of month ``t`` counted in month ``t``:

    n(t)     = loans on book at the start of month t (time >= t)
    d_k(t)   = exits by cause k in month t
    S(t)     = prod_{s <= t} (1 - sum_k d_k(s) / n(s))           all-cause survival
    CIF_k(t) = sum_{s <= t} S(s - 1) d_k(s) / n(s)                Aalen-Johansen
    KM_k(t)  = prod_{s <= t} (1 - d_k(s) / n(s))                  cause k alone

When nothing is censored up to ``t``, ``CIF_k(t)`` is exactly the share of loans that
exited by cause ``k`` by month ``t``. ``1 - KM_k(t)`` is larger whenever other causes
remove loans first: it answers "what if the other exits did not exist", a question the
data cannot answer without assuming that the causes are independent.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_MATURITY,
    EXIT_OPEN,
    EXIT_PREPAYMENT,
    EXIT_TYPE_COLUMN,
    MONTHS_OBSERVED_COLUMN,
)

# Cause codes: 0 is censoring (a loan still open at the snapshot).
CAUSE_CODES = {EXIT_OPEN: 0, EXIT_DEFAULT: 1, EXIT_PREPAYMENT: 2, EXIT_MATURITY: 3}
EXIT_CAUSES = (1, 2, 3)


def loan_exits(loans: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Time (month of exit, or last month observed) and cause code of each loan."""
    time = loans[MONTHS_OBSERVED_COLUMN].to_numpy().astype("int64")
    cause = loans[EXIT_TYPE_COLUMN].astype("string").map(CAUSE_CODES)
    if cause.isna().any():
        raise ValueError("Unknown exit type.")
    return time, cause.to_numpy().astype("int64")


def _counts(time: np.ndarray, cause: np.ndarray, n_causes: int, max_time: int) -> np.ndarray:
    """``out[t, k]``: loans with time ``t`` and cause ``k`` (``k = 0`` censored), t <= max_time.

    Loans with a later time are counted in row ``max_time + 1``, so they stay at risk
    through ``max_time``.
    """
    t = np.minimum(time, max_time + 1)
    flat = np.bincount(t * (n_causes + 1) + cause, minlength=(max_time + 2) * (n_causes + 1))
    return flat.reshape(max_time + 2, n_causes + 1)


def _estimates(counts: np.ndarray, causes: Sequence[int]) -> dict[str, np.ndarray]:
    total = counts.sum(axis=1)
    at_risk = total[::-1].cumsum()[::-1][1:-1]  # n(t) for t = 1 .. max_time
    exits = counts[1:-1]  # d_k(t), column k
    with np.errstate(divide="ignore", invalid="ignore"):
        hazard = np.where(at_risk[:, None] > 0, exits / at_risk[:, None], 0.0)
    all_cause = hazard[:, list(causes)].sum(axis=1)
    survival = np.cumprod(1.0 - all_cause)
    before = np.concatenate([[1.0], survival[:-1]])
    out = {"at_risk": at_risk, "survival": survival}
    for k in causes:
        out[f"cif_{k}"] = np.cumsum(before * hazard[:, k])
        out[f"km_{k}"] = np.cumprod(1.0 - hazard[:, k])
        out[f"exits_{k}"] = exits[:, k]
    return out


def aalen_johansen(
    time: np.ndarray, cause: np.ndarray, causes: Sequence[int], max_time: int | None = None
) -> pd.DataFrame:
    """Month-by-month risk table with Aalen-Johansen and single-cause Kaplan-Meier curves.

    Columns: ``month``, ``at_risk``, ``survival`` (all causes), and for each cause ``k``:
    ``exits_k``, ``cif_k`` (cumulative incidence) and ``km_k`` (Kaplan-Meier survival with
    every other exit treated as censoring).
    """
    time = np.asarray(time).astype("int64")
    cause = np.asarray(cause).astype("int64")
    if len(time) != len(cause) or (time < 0).any() or (cause < 0).any():
        raise ValueError("time and cause must be non-negative and of equal length.")
    n_causes = int(max(cause.max(initial=0), max(causes)))
    horizon = int(max_time or time.max())
    est = _estimates(_counts(time, cause, n_causes, horizon), causes)
    return pd.DataFrame({"month": np.arange(1, horizon + 1), **est})


def bootstrap_curves(
    time: np.ndarray,
    cause: np.ndarray,
    causes: Sequence[int],
    months: Sequence[int],
    reps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Bootstrap draws (resampling loans) of ``cif_k`` and ``km_k`` at ``months``.

    Returns arrays of shape ``(reps, len(months))`` keyed like the columns of
    :func:`aalen_johansen`.
    """
    time = np.asarray(time).astype("int64")
    cause = np.asarray(cause).astype("int64")
    n_causes = int(max(cause.max(initial=0), max(causes)))
    horizon = int(max(months))
    idx = np.asarray(months) - 1
    rng = np.random.default_rng(seed)
    keys = [f"{kind}_{k}" for k in causes for kind in ("cif", "km")]
    draws = {key: np.empty((reps, len(idx))) for key in keys}
    for r in range(reps):
        pick = rng.integers(0, len(time), len(time))
        est = _estimates(_counts(time[pick], cause[pick], n_causes, horizon), causes)
        for key in keys:
            draws[key][r] = est[key][idx]
    return draws


def curves_at(
    time: np.ndarray,
    cause: np.ndarray,
    causes: Sequence[int],
    months: Sequence[int],
    reps: int,
    seed: int,
) -> pd.DataFrame:
    """``cif_k`` and ``1 - km_k`` at ``months`` with bootstrap standard errors.

    One row per (cause, month): ``cif``, ``cif_se``, ``naive`` (= 1 - KM, the other exits
    censored), ``naive_se``, and ``at_risk``.
    """
    table = aalen_johansen(time, cause, causes, max_time=max(months))
    draws = bootstrap_curves(time, cause, causes, months, reps, seed)
    rows = []
    for k in causes:
        for j, m in enumerate(months):
            rows.append(
                {
                    "cause": k,
                    "month": int(m),
                    "at_risk": int(table["at_risk"].iloc[m - 1]),
                    "cif": float(table[f"cif_{k}"].iloc[m - 1]),
                    "cif_se": float(draws[f"cif_{k}"][:, j].std(ddof=1)),
                    "naive": float(1.0 - table[f"km_{k}"].iloc[m - 1]),
                    "naive_se": float(draws[f"km_{k}"][:, j].std(ddof=1)),
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "CAUSE_CODES",
    "EXIT_CAUSES",
    "aalen_johansen",
    "bootstrap_curves",
    "curves_at",
    "loan_exits",
]

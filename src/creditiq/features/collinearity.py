"""Columns of a linear design that carry a direction of their own.

Columns are taken in order. A column is left out when less than ``min_share`` of its
variance is left unexplained by a constant and the columns kept before it, that is when
the R2 of regressing it on them is above ``1 - min_share``. Without the screen a linear
model has no unique coefficients (exact combinations) or coefficients carried by a handful
of loans (near ones).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

EXACT_SHARE = 1e-9  # below this the combination is exact, up to rounding


def screen_columns(
    encoded: pd.DataFrame, columns: Sequence[str], min_share: float
) -> tuple[list[str], list[dict[str, str]]]:
    """The columns kept, and those left out with the reason."""
    columns = list(columns)
    M = encoded[columns].to_numpy("float64")
    n = len(M)
    full = np.column_stack([np.ones(n), M])
    gram = full.T @ full
    kept = [0]
    dropped: list[dict[str, str]] = []
    for j in range(1, full.shape[1]):
        g = gram[j, kept]
        resid = gram[j, j] - g @ np.linalg.solve(gram[np.ix_(kept, kept)], g)
        total = gram[j, j] - gram[j, 0] ** 2 / n
        if total <= 0:
            dropped.append({"column": columns[j - 1], "reason": "constant"})
        elif resid / total < EXACT_SHARE:
            dropped.append({"column": columns[j - 1], "reason": "linear combination of others"})
        elif resid / total < min_share:
            dropped.append(
                {
                    "column": columns[j - 1],
                    "reason": "nearly a linear combination of others "
                    f"({100 * resid / total:.3f}% of its variance is its own)",
                }
            )
        else:
            kept.append(j)
    return [columns[j - 1] for j in kept[1:]], dropped


__all__ = ["EXACT_SHARE", "screen_columns"]

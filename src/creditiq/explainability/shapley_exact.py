"""Exact Shapley values of a PD model, with groups of raw inputs as the players.

For one loan ``x`` and a coalition ``S`` of groups, the value of ``S`` is the model's
average log-odds when the inputs of the groups in ``S`` come from ``x`` and all other
inputs from a background loan, averaged over a fixed background sample:

    v(S) = mean over background loans b of  logit f(x_S, b_rest)

(the "interventional" value function). The Shapley value of group ``g`` is the average
of its marginal contributions over all orders in which the groups can join:

    phi_g = sum over S not containing g of  |S|! (G - |S| - 1)! / G!  [v(S + g) - v(S)]

It is the only division of ``v(all) - v(none)`` that is efficient (the values add up to
it), symmetric (groups that contribute alike get the same), gives zero to a group that
never changes the value (null player) and is additive across models. Shapley, L. S.
(1952), "A Value for N-Person Games", RAND Corporation paper P-295.

With ``G`` groups every loan needs ``2^G`` coalitions times the background size in model
calls; about seven groups keep this exact computation affordable. SHAP methods
estimate the same quantity for every single feature; TreeSHAP computes it exactly for
tree models, but in its default form with a different value function (the trees' own
training cover instead of a background sample).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import factorial

import numpy as np
import pandas as pd

from creditiq.explainability.ale import Predict, logit

CHUNK_ROWS = 120_000  # hybrid rows per model call


def coalition_masks(n_groups: int) -> np.ndarray:
    return np.arange(2**n_groups, dtype="int64")


def shapley_weights(n_groups: int) -> np.ndarray:
    """Weight of a coalition of size s that a player joins: s! (G - s - 1)! / G!."""
    g = n_groups
    return np.array([factorial(s) * factorial(g - s - 1) / factorial(g) for s in range(g)])


def check_groups(groups: Mapping[str, Sequence[str]], columns: Sequence[str]) -> None:
    """Every input in exactly one group."""
    seen: dict[str, str] = {}
    for name, cols in groups.items():
        for c in cols:
            if c in seen:
                raise ValueError(f"'{c}' is in groups '{seen[c]}' and '{name}'.")
            seen[c] = name
    missing = sorted(set(columns) - set(seen))
    extra = sorted(set(seen) - set(columns))
    if missing or extra:
        raise ValueError(f"Groups do not cover the inputs: missing {missing}, unknown {extra}.")


def hybrid_frame(
    rows: pd.DataFrame,
    background: pd.DataFrame,
    groups: Sequence[Sequence[str]],
) -> pd.DataFrame:
    """Every (loan, coalition, background loan) combination, in that order.

    The inputs of a group in the coalition come from the loan, all others from the
    background loan. Column types are kept.
    """
    n, b, m = len(rows), len(background), 2 ** len(groups)
    combined = pd.concat([background, rows], ignore_index=True)
    loan = np.repeat(np.arange(n), m * b)
    mask = np.tile(np.repeat(np.arange(m), b), n)
    back = np.tile(np.arange(b), n * m)
    parts = []
    for g, cols in enumerate(groups):
        source = np.where((mask >> g) & 1, b + loan, back)
        parts.append(combined[list(cols)].iloc[source].reset_index(drop=True))
    return pd.concat(parts, axis=1)[list(rows.columns)]


def coalition_values(
    predict: Predict,
    rows: pd.DataFrame,
    background: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
) -> np.ndarray:
    """``v[i, S]``: mean log-odds over the background, shape ``(loans, 2^G)``.

    Bit ``g`` of the coalition index ``S`` says whether group ``g`` (in the order of
    ``groups``) comes from the loan.
    """
    check_groups(groups, list(rows.columns))
    if list(background.columns) != list(rows.columns):
        raise ValueError("rows and background must have the same columns.")
    cols = list(groups.values())
    m, b = 2 ** len(cols), len(background)
    per_loan = m * b
    step = max(1, CHUNK_ROWS // per_loan)
    out = np.empty((len(rows), m))
    for start in range(0, len(rows), step):
        part = rows.iloc[start : start + step]
        scores = logit(predict(hybrid_frame(part, background, cols)))
        out[start : start + len(part)] = scores.reshape(len(part), m, b).mean(axis=2)
    return out


def shapley_from_values(values: np.ndarray) -> np.ndarray:
    """Shapley values ``(loans, G)`` from coalition values ``(loans, 2^G)``."""
    m = values.shape[1]
    g = int(round(np.log2(m)))
    if 2**g != m:
        raise ValueError("The number of coalitions must be a power of two.")
    masks = coalition_masks(g)
    size = np.array([bin(int(s)).count("1") for s in masks])
    weights = shapley_weights(g)
    phi = np.zeros((values.shape[0], g))
    for j in range(g):
        bit = 1 << j
        without = masks[(masks & bit) == 0]
        phi[:, j] = ((values[:, without | bit] - values[:, without]) * weights[size[without]]).sum(
            axis=1
        )
    return phi


def exact_shapley(
    predict: Predict,
    rows: pd.DataFrame,
    background: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Shapley values (one column per group, log-odds) and the coalition values.

    ``values[:, -1]`` is the loan's own log-odds and ``values[:, 0]`` the average over the
    background, so each row of Shapley values adds up to their difference.
    """
    values = coalition_values(predict, rows, background, groups)
    phi = shapley_from_values(values)
    return pd.DataFrame(phi, columns=list(groups), index=rows.index), values


def efficiency_gap(phi: pd.DataFrame, values: np.ndarray) -> float:
    """Largest distance between the sum of the values and ``v(all) - v(none)``."""
    return float(np.abs(phi.to_numpy().sum(axis=1) - (values[:, -1] - values[:, 0])).max())


__all__ = [
    "check_groups",
    "coalition_masks",
    "coalition_values",
    "efficiency_gap",
    "exact_shapley",
    "hybrid_frame",
    "shapley_from_values",
    "shapley_weights",
]

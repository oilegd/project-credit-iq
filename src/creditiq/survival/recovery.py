"""Truth recovery on simulated loans: fit the hazard model and compare with planted values."""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditiq.config import Config
from creditiq.data.clean import clean_loans
from creditiq.data.panel import (
    EVENT_COLUMN,
    MONTH_COLUMN,
    build_loan_month_panel,
    default_allowed,
    prepayment_allowed,
)
from creditiq.data.simulator import DRIVERS, Simulation, SimulationSpec
from creditiq.data.target import LOAN_ID_COLUMN, build_loan_outcomes
from creditiq.survival.mnlogit import MultinomialLogitFit, fit_multinomial_logit

COEF_NAMES = ["intercept", "log_age", "age", *DRIVERS]
FACTOR_NAME = "calendar_factor"


def simulated_outcomes(sim: Simulation, cfg: Config) -> pd.DataFrame:
    """Run simulated loans through the same cleaning and exit rules as real loans."""
    hz = cfg["target"]["horizon"]
    if (
        int(hz["default_days_past_due"]) != sim.spec.default_days_past_due
        or int(hz["prepayment_min_months_early"]) != sim.spec.prepayment_min_months_early
    ):
        raise ValueError("The simulator and the configuration use different exit rules.")
    clean, _ = clean_loans(sim.loans, cfg["data"])
    if len(clean) != len(sim.loans):
        raise ValueError("Cleaning dropped simulated loans; the truth would be misaligned.")
    return build_loan_outcomes(clean, cfg["target"])


def simulated_horizon_loans(sim: Simulation, cfg: Config) -> pd.DataFrame:
    """Simulated loans with the Stage 0 outcome columns and the split, row-aligned with
    ``sim.truth``, so any model built for the real loans can be fitted on them."""
    from creditiq.data.pipeline import build_horizon_dataset

    clean, _ = clean_loans(sim.loans, cfg["data"])
    loans = build_horizon_dataset(clean, cfg).loans
    same = (
        len(loans) == len(sim.truth)
        and (
            loans["exit_type"].astype("string").to_numpy() == sim.truth["exit_type"].to_numpy()
        ).all()
    )
    if not same:
        raise ValueError("Simulated loans and their truth are not aligned.")
    return loans.reset_index(drop=True)


def fit_simulated_hazards(
    sim: Simulation,
    cfg: Config,
    use_choice_set: bool = True,
    factor: np.ndarray | None = None,
) -> MultinomialLogitFit:
    """Discrete-time competing-risks hazard model on the simulated loan-month panel.

    The design holds exactly the terms of the data-generating process: intercept,
    log of loan age, loan age, the planted drivers and, if given, the calendar factor.
    ``use_choice_set=False`` reproduces the fault of leaving months in which an outcome
    is impossible (default before the past-due period has run, prepayment in the final
    month) in that outcome's likelihood.
    """
    panel = build_loan_month_panel(simulated_outcomes(sim, cfg))
    ids = panel[LOAN_ID_COLUMN].to_numpy()
    month = panel[MONTH_COLUMN].to_numpy().astype("float64")
    columns = [np.ones(len(month)), np.log(month), month, sim.truth[list(DRIVERS)].to_numpy()[ids]]
    if factor is not None:
        calendar = sim.truth["issue_index"].to_numpy()[ids] + panel[MONTH_COLUMN].to_numpy()
        columns.append(np.asarray(factor, dtype="float64")[calendar])
    available = None
    if use_choice_set:
        hz = cfg["target"]["horizon"]
        term = sim.truth["term_months"].to_numpy()[ids]
        available = np.column_stack(
            [
                default_allowed(month, int(hz["default_days_past_due"]) // 30),
                prepayment_allowed(month, term, hz["prepayment_min_months_early"]),
            ]
        )
    return fit_multinomial_logit(
        np.column_stack(columns), panel[EVENT_COLUMN].to_numpy(), n_classes=3, available=available
    )


def recovery_table(
    fit: MultinomialLogitFit,
    spec: SimulationSpec,
    factor_loadings: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Planted value, estimate, standard error and z-score for every coefficient."""
    rows = []
    for j, (cause, truth) in enumerate(
        (("default", spec.default), ("prepayment", spec.prepayment))
    ):
        planted = [truth.intercept, truth.log_age, truth.age, *truth.beta_vector()]
        names = list(COEF_NAMES)
        if factor_loadings is not None:
            planted.append(factor_loadings[j])
            names.append(FACTOR_NAME)
        for name, value, est, se in zip(names, planted, fit.coef[j], fit.se[j], strict=True):
            rows.append(
                {
                    "hazard": cause,
                    "coefficient": name,
                    "planted": float(value),
                    "estimate": float(est),
                    "se": float(se),
                    "z": float((est - value) / se),
                }
            )
    return pd.DataFrame(rows)

"""Loan simulator with planted truth.

Real data never tells us the true default probability of a loan, so an estimator cannot
be checked against it. This simulator produces loans whose monthly default and
prepayment hazards are *chosen*, in the same raw schema as the Lending Club export.
Every estimator of the build is run on it first and has to recover the planted values.

Data-generating process, for loan ``i`` in month on book ``t`` (calendar month ``c``):

    eta_D = a_D + g_D * log(t) + d_D * t + beta_D . x_i + lam_D * f_c + kap_D * u_i
    eta_P = a_P + g_P * log(t) + d_P * t + beta_P . x_i + lam_P * f_c + kap_P * u_i

    P(default)    = exp(eta_D) / (1 + exp(eta_D) + exp(eta_P))
    P(prepayment) = exp(eta_P) / (1 + exp(eta_D) + exp(eta_P))

``x_i`` are standardised borrower drivers, ``f_c`` an optional calendar-time factor
(zero unless supplied) and ``u_i`` an optional unobserved borrower effect (zero unless
``frailty_sd`` > 0). A loan that survives to the end of its term is repaid at maturity.

"Default" means reaching ``default_days_past_due`` days past due, as in
:mod:`creditiq.data.target`: a borrower who defaults in month ``T`` made their last
payment in month ``T - 1 - default_days_past_due / 30``. So no default is possible in
the first ``default_days_past_due / 30`` months, and no prepayment in the last
``prepayment_min_months_early`` months. The lender charges the loan off
``chargeoff_lag_months`` after default; until then its status is still "Late".

All figures produced here are SYNTHETIC.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from creditiq.data.synthetic import GRADES, make_synthetic_loans

DRIVERS = ("dti_z", "util_z", "inq_c", "log_inc_z", "term60")
# Raw inputs the drivers are built from; no other input affects the planted hazards.
DRIVER_INPUTS = ("dti", "revol_util", "inq_last_6mths", "annual_inc", "term")


@dataclass(frozen=True)
class HazardTruth:
    """Planted coefficients of one cause-specific monthly hazard (log-odds scale)."""

    intercept: float
    log_age: float
    age: float
    betas: dict[str, float]
    calendar_loading: float = 0.0
    frailty_loading: float = 0.0

    def beta_vector(self) -> np.ndarray:
        return np.array([self.betas[name] for name in DRIVERS], dtype="float64")


@dataclass(frozen=True)
class SimulationSpec:
    """Everything that is planted. Values are chosen, not estimated."""

    default: HazardTruth = field(
        default_factory=lambda: HazardTruth(
            intercept=-8.4,
            log_age=1.6,
            age=-0.065,
            betas={
                "dti_z": 0.25,
                "util_z": 0.20,
                "inq_c": 0.15,
                "log_inc_z": -0.30,
                "term60": 0.35,
            },
            calendar_loading=1.0,
        )
    )
    prepayment: HazardTruth = field(
        default_factory=lambda: HazardTruth(
            intercept=-4.9,
            log_age=0.5,
            age=-0.012,
            betas={
                "dti_z": -0.10,
                "util_z": -0.15,
                "inq_c": 0.0,
                "log_inc_z": 0.20,
                "term60": -0.10,
            },
        )
    )
    # Loss given default: a share of defaults recovers nothing; the rest draw a Beta loss.
    lgd_zero_recovery_share: float = 0.18
    lgd_beta_mean: float = 0.86
    lgd_beta_concentration: float = 40.0
    recovery_fee_rate: float = 0.18
    # Unobserved borrower effect shared by both hazards (0 = risks independent given x).
    frailty_sd: float = 0.0
    # Last month of observation; later events are not seen and the loan is still open.
    snapshot: str = "2019-03-01"
    prepayment_min_months_early: int = 1
    default_days_past_due: int = 90
    # Months from default (90 days past due) to charge-off (about 150 days past due).
    chargeoff_lag_months: int = 2
    # Planted fault: add a column that is built from the outcome.
    leak: bool = False

    @property
    def past_due_months(self) -> int:
        return self.default_days_past_due // 30

    @property
    def lgd_mean(self) -> float:
        share = self.lgd_zero_recovery_share
        return share + (1 - share) * self.lgd_beta_mean


def dependent_risk_spec(base: SimulationSpec | None = None) -> SimulationSpec:
    """Planted fault: an unobserved effect raises default risk and lowers prepayment."""
    base = base or SimulationSpec()
    return replace(
        base,
        frailty_sd=1.0,
        default=replace(base.default, frailty_loading=1.0),
        prepayment=replace(base.prepayment, frailty_loading=-0.7),
    )


@dataclass
class Simulation:
    """Simulated loans in the raw schema, with the truth for each loan (row-aligned)."""

    loans: pd.DataFrame
    truth: pd.DataFrame
    spec: SimulationSpec
    hazard_default: np.ndarray  # (n_loans, max_term): true monthly default probability
    hazard_prepayment: np.ndarray  # (n_loans, max_term): true monthly prepayment probability
    issue_months: pd.PeriodIndex  # calendar axis of the factor: index 0 = first issue month


def driver_matrix(loans: pd.DataFrame) -> pd.DataFrame:
    """Standardised risk drivers used by the planted hazards."""
    term = pd.to_numeric(
        loans["term"].astype("string").str.extract(r"(\d+)", expand=False), errors="raise"
    )
    return pd.DataFrame(
        {
            "dti_z": (loans["dti"].to_numpy() - 17.0) / 8.0,
            "util_z": (loans["revol_util"].to_numpy() - 0.55) / 0.22,
            "inq_c": loans["inq_last_6mths"].to_numpy() - 0.8,
            "log_inc_z": (np.log(loans["annual_inc"].to_numpy()) - 11.1) / 0.5,
            "term60": (term.to_numpy() == 60).astype("float64"),
        },
        index=loans.index,
    )[list(DRIVERS)]


def hazard_matrices(
    x: np.ndarray,
    term: np.ndarray,
    issue_index: np.ndarray,
    spec: SimulationSpec,
    frailty: np.ndarray | None = None,
    calendar_factor: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """True monthly default and prepayment probabilities, shape ``(n, max_term)``.

    Column ``t - 1`` holds month on book ``t``. Months beyond a loan's term are zero.
    ``calendar_factor[k]`` applies to calendar month ``k`` counted from the first issue
    month; a loan issued in month ``j`` is in calendar month ``j + t`` at age ``t``.
    """
    n, max_term = len(term), int(term.max())
    t = np.arange(1, max_term + 1, dtype="float64")
    u = np.zeros(n) if frailty is None else frailty
    if calendar_factor is None:
        f = np.zeros((n, max_term))
    else:
        factor = np.asarray(calendar_factor, dtype="float64")
        cal = issue_index[:, None] + np.arange(1, max_term + 1)[None, :]
        f = np.where(cal < len(factor), factor[np.minimum(cal, len(factor) - 1)], 0.0)

    def eta(h: HazardTruth) -> np.ndarray:
        base = h.intercept + h.log_age * np.log(t) + h.age * t
        return (
            base[None, :]
            + (x @ h.beta_vector())[:, None]
            + h.calendar_loading * f
            + h.frailty_loading * u[:, None]
        )

    e_d, e_p = np.exp(eta(spec.default)), np.exp(eta(spec.prepayment))
    month = np.arange(1, max_term + 1)[None, :]
    can_default = (month > spec.past_due_months) & (month <= term[:, None])
    can_prepay = month <= (term[:, None] - spec.prepayment_min_months_early)
    e_d = np.where(can_default, e_d, 0.0)
    e_p = np.where(can_prepay, e_p, 0.0)
    denom = 1.0 + e_d + e_p
    return e_d / denom, e_p / denom


def cumulative_incidence(
    hazard_default: np.ndarray, hazard_prepayment: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """True cumulative probability of default and of prepayment by each month.

    ``CIF_D(t) = sum_{s<=t} S(s-1) * h_D(s)`` with ``S(s) = prod_{r<=s} (1 - h_D - h_P)``.
    """
    stay = 1.0 - hazard_default - hazard_prepayment
    survival_before = np.concatenate(
        [np.ones((len(stay), 1)), np.cumprod(stay, axis=1)[:, :-1]], axis=1
    )
    return (
        np.cumsum(survival_before * hazard_default, axis=1),
        np.cumsum(survival_before * hazard_prepayment, axis=1),
    )


def planted_default_probability(
    loans: pd.DataFrame, spec: SimulationSpec, months: int
) -> np.ndarray:
    """True probability that a loan with these raw inputs defaults within ``months``.

    Computed from the planted hazards (no calendar factor, no unobserved effect), so it
    can be evaluated at any input values: it is the model that every estimator would
    recover with unlimited data. Inputs other than the drivers have no effect on it.
    """
    x = driver_matrix(loans).to_numpy()
    term = pd.to_numeric(
        loans["term"].astype("string").str.extract(r"(\d+)", expand=False), errors="raise"
    ).to_numpy()
    h_d, h_p = hazard_matrices(x, term, np.zeros(len(loans), dtype="int64"), spec)
    cif_d, _ = cumulative_incidence(h_d, h_p)
    return cif_d[:, months - 1]


def net_default_probability(hazard_default: np.ndarray) -> np.ndarray:
    """Cumulative default probability if prepayment did not exist: ``1 - prod(1 - h_D)``.

    This is what ``1 - Kaplan-Meier`` estimates when prepayments are treated as
    censoring and the two risks are independent. When loan characteristics move both
    hazards the match is only approximate: prepayment changes which loans are still at
    risk. It is larger than the cumulative incidence, which is the share of loans that
    actually default.
    """
    return 1.0 - np.cumprod(1.0 - hazard_default, axis=1)


def scheduled_balance(principal: np.ndarray, monthly_rate: np.ndarray, payment: np.ndarray, k):
    """Outstanding principal after ``k`` scheduled payments of an amortising loan."""
    growth = (1.0 + monthly_rate) ** k
    return principal * growth - payment * (growth - 1.0) / monthly_rate


@dataclass
class Exits:
    """How each loan ended, and what the snapshot shows of it."""

    event: np.ndarray  # what happened: default, prepayment or maturity
    event_month: np.ndarray  # month on book of the event (the term for maturity)
    exit_type: np.ndarray  # what the snapshot shows: the event, or open
    payments: np.ndarray  # instalments paid by the snapshot (k)
    months_observed: np.ndarray
    delinquent: np.ndarray  # open, but in default before the snapshot and not yet charged off


def draw_exits(
    hazard_default: np.ndarray,
    hazard_prepayment: np.ndarray,
    term: np.ndarray,
    issue_period: pd.PeriodIndex,
    spec: SimulationSpec,
    rng: np.random.Generator,
) -> Exits:
    """Draw the first month in which each loan defaults or prepays from its monthly hazards
    (a loan that does neither is repaid at maturity), then apply the snapshot."""
    n, max_term = hazard_default.shape
    draw = rng.uniform(size=(n, max_term))
    is_default = draw < hazard_default
    is_prepay = (draw >= hazard_default) & (draw < hazard_default + hazard_prepayment)
    any_event = is_default | is_prepay
    first = np.where(any_event.any(axis=1), any_event.argmax(axis=1) + 1, max_term + 1)
    rows = np.arange(n)
    hit = first <= term
    event = np.full(n, "maturity", dtype=object)
    event[hit & is_default[rows, np.minimum(first, max_term) - 1]] = "default"
    event[hit & is_prepay[rows, np.minimum(first, max_term) - 1]] = "prepayment"
    event_month = np.where(hit, first, term)

    # What the snapshot lets us see.
    snapshot = pd.Period(spec.snapshot, freq="M")
    months_to_snapshot = np.asarray(
        (snapshot.year - issue_period.year) * 12 + (snapshot.month - issue_period.month),
        dtype="int64",
    )
    months_to_snapshot = np.maximum(months_to_snapshot, 0)
    # A default is only recorded once the loan has been charged off.
    seen_by = np.where(event == "default", event_month + spec.chargeoff_lag_months, event_month)
    observed = seen_by <= months_to_snapshot
    exit_type = np.where(observed, event, "open")
    # Payments made. A borrower who defaults in month T stopped paying after month
    # T - 1 - past_due_months, whether or not the snapshot lets us see the default.
    stopped_after = np.maximum(event_month - 1 - spec.past_due_months, 0)
    k = np.where(
        event == "default",
        np.minimum(stopped_after, months_to_snapshot),
        np.minimum(event_month, months_to_snapshot),
    )
    return Exits(
        event=event,
        event_month=event_month,
        exit_type=exit_type,
        payments=k,
        months_observed=np.where(observed, event_month, k),
        delinquent=(exit_type == "open") & (event == "default") & (k < months_to_snapshot),
    )


def repayment_columns(
    principal: np.ndarray,
    int_rate: np.ndarray,
    term: np.ndarray,
    payment: np.ndarray,
    exits: Exits,
    lgd: np.ndarray,
    issue_period: pd.PeriodIndex,
    spec: SimulationSpec,
    index: pd.Index,
) -> tuple[dict[str, object], np.ndarray]:
    """The loan file's repayment fields for loans that ended as ``exits`` says, and each
    loan's balance after the instalments it paid (the exposure of a default).

    A prepaying borrower makes ``k - 1`` scheduled payments and then clears the balance;
    a default recovers ``1 - lgd`` of that balance, gross of the collection fee.
    """
    r = int_rate / 12.0
    k = exits.payments
    exit_type = exits.exit_type
    balance = np.maximum(scheduled_balance(principal, r, payment, k), 0.0)
    paid_off = np.isin(exit_type, ["prepayment", "maturity"])
    rec_prncp = np.where(paid_off, principal, principal - balance)
    balance_before = np.maximum(scheduled_balance(principal, r, payment, np.maximum(k - 1, 0)), 0)
    interest_prepay = (k - 1) * payment + balance_before * (1 + r) - principal
    interest_sched = k * payment - (principal - balance)
    rec_int = np.where(
        exit_type == "prepayment",
        interest_prepay,
        np.where(exit_type == "maturity", term * payment - principal, interest_sched),
    )
    rec_int = np.maximum(rec_int, 0.0)

    defaulted = exit_type == "default"
    net_recovery = np.where(defaulted, (1 - lgd) * balance, 0.0)
    recoveries = net_recovery / (1 - spec.recovery_fee_rate)
    fee = recoveries - net_recovery

    last_pay = (issue_period + k).to_timestamp()
    last_pay = pd.Series(last_pay).where(k > 0, pd.NaT)
    status = np.select(
        [defaulted, paid_off, exits.delinquent],
        ["Charged Off", "Fully Paid", "Late (31-120 days)"],
        default="Current",
    ).astype(object)
    snapshot = pd.Period(spec.snapshot, freq="M")
    total_rec_prncp = np.round(rec_prncp, 2)
    total_rec_int = np.round(rec_int, 2)
    total_rec_late_fee = np.zeros(len(principal))
    rounded_recoveries = np.round(recoveries, 2)
    out_prncp = np.where(exit_type == "open", np.round(balance, 2), 0.0)
    total_pymnt = total_rec_prncp + total_rec_int + total_rec_late_fee + rounded_recoveries
    columns: dict[str, object] = {
        "loan_status": status,
        "last_pymnt_d": last_pay.to_numpy(),
        "last_pymnt_amnt": np.where(k > 0, payment, 0.0),
        "next_pymnt_d": pd.Series(pd.NaT, index=index).where(
            exit_type != "open", (snapshot + 1).to_timestamp()
        ),
        "total_rec_prncp": total_rec_prncp,
        "total_rec_int": total_rec_int,
        "total_rec_late_fee": total_rec_late_fee,
        "recoveries": rounded_recoveries,
        "collection_recovery_fee": np.round(fee, 2),
        "out_prncp": out_prncp,
        "out_prncp_inv": out_prncp,
        "total_pymnt": total_pymnt,
        "total_pymnt_inv": total_pymnt,
    }
    return columns, balance


def simulate_loans(
    n: int = 20000,
    seed: int = 0,
    spec: SimulationSpec | None = None,
    calendar_factor: np.ndarray | None = None,
) -> Simulation:
    """Simulate ``n`` loans with planted hazards, in the raw workbook schema."""
    spec = spec or SimulationSpec()
    loans = make_synthetic_loans(n, seed)
    rng = np.random.default_rng([seed, 2])

    x_frame = driver_matrix(loans)
    x = x_frame.to_numpy()
    term = (x_frame["term60"].to_numpy() * 24 + 36).astype(int)
    issue_period = pd.PeriodIndex(loans["issue_d"], freq="M")
    issue_months = pd.period_range(issue_period.min(), issue_period.max(), freq="M")
    issue_index = (issue_period.year - issue_months[0].year) * 12 + (
        issue_period.month - issue_months[0].month
    )
    issue_index = np.asarray(issue_index, dtype="int64")
    frailty = rng.normal(0.0, spec.frailty_sd, size=n) if spec.frailty_sd > 0 else np.zeros(n)

    h_d, h_p = hazard_matrices(x, term, issue_index, spec, frailty, calendar_factor)
    rows = np.arange(n)
    exits = draw_exits(h_d, h_p, term, issue_period, spec, rng)

    # Pricing fields follow the planted default risk, so that grade is informative.
    risk_index = x @ spec.default.beta_vector() + rng.normal(0, 0.25, size=n)
    cuts = np.quantile(risk_index, [0.15, 0.42, 0.68, 0.84, 0.93, 0.98])
    grade_idx = np.digitize(risk_index, cuts)
    int_rate = np.round(0.065 + 0.03 * grade_idx + rng.normal(0, 0.004, n), 4).clip(0.05, 0.3)
    r = int_rate / 12.0
    principal = loans["loan_amnt"].to_numpy().astype("float64")
    payment = np.round(principal * r / (1 - (1 + r) ** (-term)), 2)

    # Loss given default on the balance at default.
    zero_rec = rng.uniform(size=n) < spec.lgd_zero_recovery_share
    a = spec.lgd_beta_mean * spec.lgd_beta_concentration
    b = (1 - spec.lgd_beta_mean) * spec.lgd_beta_concentration
    lgd = np.where(zero_rec, 1.0, rng.beta(a, b, size=n))
    repayment, balance = repayment_columns(
        principal, int_rate, term, payment, exits, lgd, issue_period, spec, loans.index
    )
    defaulted = exits.exit_type == "default"

    sub_grade = np.char.add(
        np.array(GRADES)[grade_idx].astype(str), rng.integers(1, 6, size=n).astype(str)
    )
    out = loans.copy()
    out["grade"] = np.array(GRADES)[grade_idx]
    out["sub_grade"] = sub_grade
    out["int_rate"] = int_rate
    out["installment"] = payment
    for column, values in repayment.items():
        out[column] = values
    if spec.leak:
        # Planted fault: collection calls are only logged once a loan has gone bad.
        out["collection_calls"] = np.where(
            defaulted, rng.poisson(4.0, size=n) + 1, rng.poisson(0.05, size=n)
        )

    cif_d, _ = cumulative_incidence(h_d, h_p)
    truth = x_frame.copy()
    truth["term_months"] = term
    truth["issue_index"] = issue_index
    truth["frailty"] = frailty
    truth["event_type"] = exits.event
    truth["event_month"] = exits.event_month
    truth["exit_type"] = exits.exit_type
    truth["months_observed"] = exits.months_observed
    for h in (12, 24, 36):
        truth[f"pd_true_{h}m"] = cif_d[:, h - 1]
    truth["pd_true_lifetime"] = cif_d[rows, term - 1]
    truth["lgd_true"] = lgd
    truth["ead_true"] = np.where(defaulted, balance, np.nan)
    return Simulation(
        loans=out,
        truth=truth,
        spec=spec,
        hazard_default=h_d,
        hazard_prepayment=h_p,
        issue_months=issue_months,
    )

"""Planted-truth tests: estimators must recover values that were chosen, not estimated.

The simulator (``creditiq.data.simulator``) produces loans whose monthly default and
prepayment hazards, loss given default and calendar factor are known. Each test fits
or measures something on simulated data and compares it with the planted value, using
tolerances fixed in ``config.yaml`` (``simulator.tolerance``) before the estimator saw
real data. Two planted faults check that the tests have teeth.

Later stages add their estimators to this file.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from creditiq.data.clean import clean_loans
from creditiq.data.pipeline import build_horizon_dataset
from creditiq.data.simulator import (
    DRIVERS,
    Simulation,
    SimulationSpec,
    cumulative_incidence,
    dependent_risk_spec,
    hazard_matrices,
    net_default_probability,
    simulate_loans,
)
from creditiq.features.build_features import resolve_feature_spec
from creditiq.features.leakage_checks import (
    LeakageError,
    uncatalogued_columns,
    univariate_auc_screen,
)
from creditiq.models.evaluate import risk_metrics
from creditiq.survival.mnlogit import MultinomialLogitFit
from creditiq.survival.recovery import (
    fit_simulated_hazards,
    recovery_table,
    simulated_outcomes,
)


def _outcomes(sim: Simulation, cfg) -> pd.DataFrame:
    return simulated_outcomes(sim, cfg)


def _fit_hazards(sim: Simulation, cfg, **kwargs) -> MultinomialLogitFit:
    fit = fit_simulated_hazards(sim, cfg, **kwargs)
    assert fit.converged
    return fit


def _z_scores(fit: MultinomialLogitFit, spec: SimulationSpec, extra=None) -> pd.DataFrame:
    """Distance of each estimate from its planted value, in standard errors."""
    table = recovery_table(fit, spec, factor_loadings=extra)
    return table.pivot(index="coefficient", columns="hazard", values="z")


@pytest.fixture(scope="module")
def tol(cfg) -> dict[str, float]:
    return cfg["simulator"]["tolerance"]


@pytest.fixture(scope="module")
def sim(cfg) -> Simulation:
    return simulate_loans(cfg["simulator"]["n_loans"], seed=cfg["simulator"]["seed"])


@pytest.fixture(scope="module")
def base_fit(sim, cfg) -> MultinomialLogitFit:
    return _fit_hazards(sim, cfg)


# --- the simulator is consistent with itself and with the pipeline's rules ----------------


@pytest.mark.parametrize("snapshot", ["2019-03-01", "2015-06-01"])
def test_pipeline_rules_reproduce_the_simulated_exits(cfg, snapshot):
    """Exit type and month derived from dates and statuses equal what was simulated."""
    spec = replace(SimulationSpec(), snapshot=snapshot)
    s = simulate_loans(5000, seed=3, spec=spec)
    out = _outcomes(s, cfg)
    assert (out["exit_type"].astype("string").to_numpy() == s.truth["exit_type"].to_numpy()).all()
    assert (out["months_observed"].to_numpy() == s.truth["months_observed"].to_numpy()).all()
    if snapshot == "2015-06-01":
        assert (s.truth["exit_type"] == "open").mean() > 0.3
        # Borrowers who had stopped paying at the snapshot are shown as late, not charged off.
        late = s.loans["loan_status"] == "Late (31-120 days)"
        assert late.sum() > 0
        assert (s.truth.loc[late, "event_type"] == "default").all()
        assert (out.loc[late, "exit_type"] == "open").all()
        with pytest.raises(ValueError, match="cannot be observed"):
            build_horizon_dataset(clean_loans(s.loans, cfg["data"])[0], cfg)


def test_default_rates_match_the_true_pd(sim, tol):
    truth = sim.truth
    for h in (12, 24, 36):
        p = truth[f"pd_true_{h}m"].to_numpy()
        observed = ((truth["event_type"] == "default") & (truth["event_month"] <= h)).mean()
        se = np.sqrt((p * (1 - p)).sum()) / len(p)
        assert abs(observed - p.mean()) <= tol["z_max"] * se
    # Cumulative incidence is below the probability in a world without prepayment.
    net = net_default_probability(sim.hazard_default)[:, 35]
    assert (net >= truth["pd_true_36m"].to_numpy() - 1e-12).all()
    assert net.mean() > 1.1 * truth["pd_true_36m"].mean()


def test_true_hazards_respect_term_and_prepayment_window(sim):
    term = sim.truth["term_months"].to_numpy()
    month = np.arange(1, sim.hazard_default.shape[1] + 1)[None, :]
    assert (sim.hazard_default[month > term[:, None]] == 0).all()
    assert (sim.hazard_default[:, : sim.spec.past_due_months] == 0).all()
    assert (sim.hazard_default[:, sim.spec.past_due_months] > 0).all()
    assert (sim.hazard_prepayment[month > term[:, None] - 1] == 0).all()
    final_month_prepay = sim.hazard_prepayment[np.arange(len(term)), term - 2]
    assert (final_month_prepay > 0).all()
    cif_d, cif_p = cumulative_incidence(sim.hazard_default, sim.hazard_prepayment)
    assert ((cif_d[:, -1] + cif_p[:, -1]) < 1).all()
    assert (np.diff(cif_d, axis=1) >= 0).all()


def test_money_fields_are_coherent(sim, cfg, tol):
    loans, truth = sim.loans, sim.truth
    parts = ["total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries"]
    assert np.allclose(loans["total_pymnt"], loans[parts].sum(axis=1), atol=0.011)
    r = loans["int_rate"] / 12
    term = truth["term_months"]
    assert np.allclose(
        loans["installment"], loans["loan_amnt"] * r / (1 - (1 + r) ** (-term)), atol=0.006
    )
    paid = loans["loan_status"] == "Fully Paid"
    assert np.allclose(loans.loc[paid, "total_rec_prncp"], loans.loc[paid, "loan_amnt"])
    assert (loans["total_rec_int"] >= 0).all()

    bad = loans["loan_status"] == "Charged Off"
    exposure = loans.loc[bad, "loan_amnt"] - loans.loc[bad, "total_rec_prncp"]
    assert np.allclose(exposure, truth.loc[bad, "ead_true"], atol=0.011)
    net_recovery = loans.loc[bad, "recoveries"] - loans.loc[bad, "collection_recovery_fee"]
    realised_lgd = 1 - net_recovery / exposure
    assert abs(realised_lgd.mean() - sim.spec.lgd_mean) <= tol["lgd_mean_abs"]
    assert np.allclose(realised_lgd, truth.loc[bad, "lgd_true"], atol=1e-3)


# --- estimators recover the planted values -------------------------------------------------


def test_hazard_model_recovers_planted_coefficients(base_fit, sim, tol):
    z = _z_scores(base_fit, sim.spec)
    assert z.abs().to_numpy().max() <= tol["z_max"], z.round(2).to_string()
    slopes = base_fit.se[:, 3:]
    assert slopes.max() <= tol["slope_se_max"]


def test_recovery_survives_an_early_snapshot(cfg, tol):
    """Loans cut off by the snapshot are censored; the estimates must not move."""
    spec = replace(SimulationSpec(), snapshot="2015-06-01")
    s = simulate_loans(cfg["simulator"]["n_loans"], seed=cfg["simulator"]["seed"], spec=spec)
    z = _z_scores(_fit_hazards(s, cfg), s.spec)
    assert z.abs().to_numpy().max() <= tol["z_max"], z.round(2).to_string()


def test_calendar_factor_loading_is_recovered_and_zero_factor_changes_nothing(cfg, tol):
    months = 36 + 61
    k = np.arange(months)
    factor = 0.6 * np.sin(2 * np.pi * k / 30) + np.where((k >= 20) & (k < 32), 0.8, 0.0)
    n, seed = cfg["simulator"]["n_loans"], cfg["simulator"]["seed"]
    s = simulate_loans(n, seed=seed, calendar_factor=factor)
    z = _z_scores(_fit_hazards(s, cfg, factor=factor), s.spec, extra=(1.0, 0.0))
    assert z.abs().to_numpy().max() <= tol["z_max"], z.round(2).to_string()

    plain = simulate_loans(3000, seed=4)
    zero = simulate_loans(3000, seed=4, calendar_factor=np.zeros(months))
    assert plain.loans.equals(zero.loans)
    assert np.array_equal(plain.hazard_default, zero.hazard_default)


def test_true_pd_passes_the_calibration_metrics(tol):
    """The Stage 0 metrics must call the true PD calibrated."""
    s = simulate_loans(100_000, seed=21)
    y = ((s.truth["event_type"] == "default") & (s.truth["event_month"] <= 12)).to_numpy()
    m = risk_metrics(y.astype(int), s.truth["pd_true_12m"].to_numpy())
    assert abs(m["calibration_slope"] - 1) <= tol["calibration_slope_abs"]
    assert abs(m["calibration_in_the_large"]) <= tol["calibration_slope_abs"]
    assert m["gini"] > 0.2


# --- planted faults: the checks must catch them --------------------------------------------


def test_leaked_outcome_feature_is_caught(cfg):
    s = simulate_loans(6000, seed=8, spec=replace(SimulationSpec(), leak=True))
    out = _outcomes(s, cfg)
    assert "collection_calls" in out.columns
    # 1. It is not in the availability catalogue, so no feature set may use it.
    assert uncatalogued_columns(["collection_calls", "dti"], cfg["feature_catalog"]) == [
        "collection_calls"
    ]
    leaky = {
        "features": {"sets": {"applicant": {"numeric": ["collection_calls"]}}},
    }
    with pytest.raises(LeakageError, match="collection_calls"):
        resolve_feature_spec(cfg.with_overrides(leaky).raw, "applicant")
    # 2. The empirical screen ranks it above every genuine driver.
    numeric = ["collection_calls", "dti", "revol_util", "inq_last_6mths", "annual_inc"]
    screen = univariate_auc_screen(out, "default_36m", numeric)
    assert screen.iloc[0]["column"] == "collection_calls"
    assert screen.iloc[0]["separation"] > 0.8
    assert screen.iloc[1]["separation"] < 0.3


def test_hidden_dependence_between_default_and_prepayment_is_caught(cfg, tol):
    """Fault in the data: an unobserved effect drives default up and prepayment down."""
    n, seed = cfg["simulator"]["n_loans"], cfg["simulator"]["seed"]
    s = simulate_loans(n, seed=seed, spec=dependent_risk_spec())
    truth = s.truth
    # Outcome-level truth still holds: default rates equal the mean true PD.
    p = truth["pd_true_12m"].to_numpy()
    observed = ((truth["event_type"] == "default") & (truth["event_month"] <= 12)).mean()
    assert abs(observed - p.mean()) <= tol["z_max"] * np.sqrt((p * (1 - p)).sum()) / len(p)
    # A hazard model that cannot see the hidden effect no longer recovers the coefficients.
    z = _z_scores(_fit_hazards(s, cfg), s.spec)
    assert z["default"].abs().max() > tol["z_max"]
    assert z["prepayment"].abs().max() > tol["z_max"]
    # The true marginal hazards are not the planted conditional ones either: the same
    # loans without the hidden effect have a lower default probability.
    x = truth[list(DRIVERS)].to_numpy()
    h_d, h_p = hazard_matrices(
        x, truth["term_months"].to_numpy(), truth["issue_index"].to_numpy(), s.spec
    )
    without_effect = cumulative_incidence(h_d, h_p)[0][:, 11].mean()
    assert p.mean() > 1.2 * without_effect


# --- Stage 2: PD models rank simulated loans close to the planted PD -----------------------


def test_pd_models_rank_close_to_the_planted_pd(cfg):
    """A PD model fitted on simulated loans cannot beat the planted PD and must come close.

    The scorecard and the monotone boosting run here; ``scripts/build_pd_models.py`` runs
    all four models through the same comparison.
    """
    from creditiq.models.evaluate import gini
    from creditiq.models.pd_models import feature_directions, fit_gbm_pd, fit_scorecard_pd
    from creditiq.survival.recovery import simulated_horizon_loans

    pcfg = cfg["pd_models"]
    s = simulate_loans(int(pcfg["planted_truth"]["n_loans"]), seed=cfg["simulator"]["seed"])
    loans = simulated_horizon_loans(s, cfg)
    horizon = int(pcfg["horizons"][0])
    target = f"default_{horizon}m"
    split = loans["split"].astype("string").to_numpy()
    train, valid, test = (loans[split == k] for k in ("train", "validation", "test"))
    true_pd = s.truth[f"pd_true_{horizon}m"].to_numpy()[split == "test"]
    y = test[target].to_numpy()
    spec = resolve_feature_spec(cfg.raw, pcfg["feature_set"])
    directions = feature_directions(spec, pcfg["monotone"])
    truth_gini = gini(y, true_pd)
    assert truth_gini > 0.2  # there is a signal to find
    for model in (
        fit_scorecard_pd(train, target, spec, cfg, directions),
        fit_gbm_pd(train, valid, target, spec, cfg, directions),
    ):
        p = model.predict_proba(test)
        assert abs(truth_gini - gini(y, p)) <= pcfg["planted_truth"]["gini_gap_max"], model.name
        assert pd.Series(p).rank().corr(pd.Series(true_pd).rank()) > 0.8, model.name
        # The mean PD on later loans stays near the planted mean (no drift is simulated).
        assert abs(p.mean() - true_pd.mean()) < 0.005, model.name


# --- Stage 4: competing risks ---------------------------------------------------------------


def test_aalen_johansen_recovers_the_planted_incidence_even_with_hidden_dependence(cfg, tol):
    """The share of loans that default by month t needs no assumption about the exits.

    With an unobserved effect that raises default and lowers prepayment, Aalen-Johansen still
    recovers the planted cumulative incidence, while 1 - Kaplan-Meier with prepayments
    censored lies well above it.
    """
    from creditiq.survival.nonparametric import curves_at, loan_exits
    from creditiq.survival.recovery import simulated_horizon_loans

    s = simulate_loans(
        cfg["simulator"]["n_loans"], seed=cfg["simulator"]["seed"], spec=dependent_risk_spec()
    )
    time, cause = loan_exits(simulated_horizon_loans(s, cfg))
    cif_d, cif_p = cumulative_incidence(s.hazard_default, s.hazard_prepayment)
    curves = curves_at(time, cause, (1, 2), [12, 36], reps=50, seed=0)
    for r in curves.to_dict("records"):
        truth = (cif_d if r["cause"] == 1 else cif_p)[:, r["month"] - 1].mean()
        assert abs(r["cif"] - truth) <= tol["z_max"] * r["cif_se"], (r["cause"], r["month"])
    d36 = curves[(curves["cause"] == 1) & (curves["month"] == 36)].iloc[0]
    assert d36["naive"] > d36["cif"] + tol["z_max"] * d36["naive_se"]


def test_hazard_term_structure_comes_close_to_the_planted_pd(cfg):
    """PD at 12 and 36 months from the multinomial-logit hazard model, against the planted PD.

    ``scripts/build_survival.py`` runs the boosting hazard model through the same comparison.
    """
    from creditiq.data.panel import build_loan_month_panel
    from creditiq.models.evaluate import gini
    from creditiq.models.pd_models import feature_directions
    from creditiq.survival.hazard import fit_hazard_mnl, loan_terms
    from creditiq.survival.recovery import simulated_horizon_loans
    from creditiq.survival.term_structure import summarise

    scfg = cfg["survival"]
    limits = scfg["tolerance"]
    s = simulate_loans(int(scfg["planted_truth"]["n_loans"]), seed=cfg["simulator"]["seed"])
    loans = simulated_horizon_loans(s, cfg)
    split = loans["split"].astype("string").to_numpy()
    train, test = loans[split == "train"], loans[split == "test"]
    spec = resolve_feature_spec(cfg.raw, scfg["feature_set"])
    directions = feature_directions(spec, cfg["pd_models"]["monotone"])
    model = fit_hazard_mnl(train, build_loan_month_panel(train), spec, cfg, directions)
    h_d, h_p = model.hazards(test)
    ts = summarise(h_d, h_p, loan_terms(test), (12, 36), lifetime=False)
    for h in (12, 36):
        y = test[f"default_{h}m"].to_numpy()
        truth = s.truth[f"pd_true_{h}m"].to_numpy()[split == "test"]
        p = ts[f"pd_{h}m"].to_numpy()
        assert abs(gini(y, truth) - gini(y, p)) <= limits["gini_gap_max"], h
        assert abs(p.mean() / truth.mean() - 1) <= limits["mean_rel_max"], h


# --- Stage 5: expected cash flows and loss --------------------------------------------------


def test_expected_cash_and_loss_match_what_simulated_loans_paid_and_lost(cfg):
    """Cash, loss and value from the planted hazards and LGD, with the Stage 5 arithmetic,
    against the simulated money fields; and each loan's cash rebuilt from its exit, exactly."""
    from creditiq.risk.cashflows import expected_cash_flows
    from creditiq.risk.expected_loss import expected_loss
    from creditiq.risk.pricing import PricingWeights
    from creditiq.risk.realised import (
        loan_term,
        monthly_rate,
        realised_loss_amount,
        rebuilt_cash,
        rebuilt_cash_value,
        recorded_cash,
    )
    from creditiq.survival.recovery import simulated_horizon_loans

    lcfg = cfg["loss_pricing"]
    spec = replace(SimulationSpec(), snapshot=str(lcfg["planted_truth"]["snapshot"]))
    s = simulate_loans(cfg["simulator"]["n_loans"], seed=cfg["simulator"]["seed"], spec=spec)
    loans = simulated_horizon_loans(s, cfg)
    assert (loans["exit_type"].astype("string") != "open").all()  # every loan has ended
    p = loans["funded_amnt"].to_numpy().astype("float64")
    paid = recorded_cash(loans)
    assert np.max(np.abs(rebuilt_cash(loans) - paid) / p) < 1e-4  # cents
    flows = expected_cash_flows(
        s.hazard_default,
        s.hazard_prepayment,
        loan_term(loans),
        p,
        monthly_rate(loans),
        spec.lgd_mean,
        spec.past_due_months,
    )
    # Value at the rate charged on a flat funding rate of 0.2% a month, after the fee.
    months = s.hazard_default.shape[1]
    disc = np.tile(1.002 ** -np.arange(1, months + 1), (len(loans), 1))
    fee = lcfg["servicing_fee"]
    weights = PricingWeights.build(
        s.hazard_default,
        s.hazard_prepayment,
        loan_term(loans),
        p,
        spec.lgd_mean,
        disc,
        fee,
        spec.past_due_months,
    )
    value_expected = weights.npv(loans["int_rate"].to_numpy().astype("float64"))
    value_realised = (1 - fee) * rebuilt_cash_value(loans, disc) - p
    for expected, realised in (
        (flows.total.sum(axis=1), paid),
        (expected_loss(flows, spec.lgd_mean), realised_loss_amount(loans)),
        (value_expected, value_realised),
    ):
        diff = (realised - expected) / p
        z = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
        assert abs(z) <= lcfg["tolerance"]["z_max"]


# --- Stage 6: the pricing game ----------------------------------------------------------------


def test_a_lender_with_the_true_hazards_expects_no_loss_and_gets_what_it_expects(cfg):
    """Against a noisy copy of the true hazards: at every pair of margins the lender that
    knows the planted hazards expects a profit of at least zero, and at the reference
    margins its realised profit on the simulated loans matches the expected one."""
    from creditiq.risk.competition import RealisedBook, degrade, play, quote, shares
    from creditiq.risk.pricing import PricingWeights, break_even_rate
    from creditiq.risk.realised import loan_term
    from creditiq.survival.recovery import simulated_horizon_loans

    lcfg, gcfg = cfg["loss_pricing"], cfg["pricing_game"]
    spec = replace(SimulationSpec(), snapshot=str(lcfg["planted_truth"]["snapshot"]))
    s = simulate_loans(cfg["simulator"]["n_loans"], seed=cfg["simulator"]["seed"], spec=spec)
    loans = simulated_horizon_loans(s, cfg)
    h_d, h_p = s.hazard_default, s.hazard_prepayment
    months = h_d.shape[1]
    horizon = max(months, int(loans["exit_month"].max()))
    disc = np.tile(1.002 ** -np.arange(1, horizon + 1), (len(loans), 1))
    fee = lcfg["servicing_fee"]
    p = loans["funded_amnt"].to_numpy().astype("float64")
    term = loan_term(loans)
    args = (term, p, spec.lgd_mean, disc[:, :months], fee, spec.past_due_months)
    be_true = break_even_rate(h_d, h_p, *args)
    noisy = degrade(h_d, h_p, gcfg["planted_truth"]["noise_sd"], np.random.default_rng(0))
    be_noisy = break_even_rate(noisy, h_p, *args)
    book = RealisedBook.from_loans(loans, disc, fee)
    reservation = loans["int_rate"].to_numpy().astype("float64")
    margins = np.array([0.0, gcfg["reference_margin"], 0.05])
    weights = PricingWeights.build(h_d, h_p, *args)
    for mi in margins:
        qa = quote(be_true, mi)
        expected = weights.npv(np.where(np.isfinite(qa), qa, 0.0))
        for mj in margins:
            sa, _ = shares(qa, quote(be_noisy, mj), reservation)
            assert (sa * expected).sum() >= -1e-9 * p.sum()
    game = play(book, be_true, be_noisy, reservation, margins)
    qa, qb = quote(be_true, margins[1]), quote(be_noisy, margins[1])
    sa, _ = shares(qa, qb, reservation)
    diff = sa * (book.value(np.where(sa > 0, qa, 0.0)) - weights.npv(np.where(sa > 0, qa, 0.0)))
    assert game.profit_a[1, 1] == pytest.approx((sa * book.value(np.where(sa > 0, qa, 0.0))).sum())
    assert abs(diff.sum() / np.sqrt((diff**2).sum())) <= gcfg["tolerance"]["z_max"]

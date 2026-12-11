"""Stage 4: competing-risks estimators, hazard-model design and the PD term structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditiq.data.panel import build_loan_month_panel
from creditiq.data.simulator import simulate_loans
from creditiq.features.build_features import resolve_feature_spec
from creditiq.models.pd_models import feature_directions
from creditiq.survival.hazard import (
    DEFAULT,
    PREPAYMENT,
    ExitRules,
    bands,
    choose_covariates,
    fit_hazard_mnl,
    merge_sparse_bands,
    panel_positions,
)
from creditiq.survival.nonparametric import aalen_johansen, curves_at, loan_exits
from creditiq.survival.recovery import simulated_horizon_loans
from creditiq.survival.term_structure import summarise

# --- non-parametric estimators ---------------------------------------------------------------


def test_aalen_johansen_by_hand():
    # Six loans: two defaults (months 2, 3), one prepayment (month 2), one censored at month 2,
    # two still on book after month 3.
    time = np.array([2, 3, 2, 2, 5, 6])
    cause = np.array([1, 1, 2, 0, 0, 0])
    t = aalen_johansen(time, cause, causes=(1, 2), max_time=3).set_index("month")
    assert t["at_risk"].tolist() == [6, 6, 3]
    # Month 2: 6 at risk, 1 default, 1 prepayment. Month 3: 3 at risk, 1 default.
    s2 = 1 - 2 / 6
    assert t.loc[2, "cif_1"] == pytest.approx(1 / 6)
    assert t.loc[2, "cif_2"] == pytest.approx(1 / 6)
    assert t.loc[3, "cif_1"] == pytest.approx(1 / 6 + s2 * 1 / 3)
    assert t.loc[3, "survival"] == pytest.approx(s2 * (1 - 1 / 3))
    # Kaplan-Meier for default alone, the prepayment treated as censoring.
    assert 1 - t.loc[3, "km_1"] == pytest.approx(1 - (1 - 1 / 6) * (1 - 1 / 3))
    assert 1 - t.loc[3, "km_1"] > t.loc[3, "cif_1"]


def test_without_censoring_the_incidence_is_the_observed_share():
    rng = np.random.default_rng(0)
    n = 5000
    time = rng.integers(1, 40, size=n)
    cause = rng.choice([1, 2, 3], size=n, p=[0.2, 0.5, 0.3])
    t = aalen_johansen(time, cause, causes=(1, 2, 3), max_time=40).set_index("month")
    for m in (6, 12, 24, 39):
        assert t.loc[m, "cif_1"] == pytest.approx(((cause == 1) & (time <= m)).mean(), abs=1e-12)
        assert t.loc[m, "cif_2"] == pytest.approx(((cause == 2) & (time <= m)).mean(), abs=1e-12)
    total = t.loc[39, ["cif_1", "cif_2", "cif_3"]].sum() + t.loc[39, "survival"]
    assert total == pytest.approx(1.0)


def test_bootstrap_standard_error_is_close_to_the_binomial_one():
    rng = np.random.default_rng(1)
    n = 20_000
    time = rng.integers(1, 30, size=n)
    cause = rng.choice([1, 2], size=n, p=[0.3, 0.7])
    out = curves_at(time, cause, causes=(1, 2), months=[12], reps=200, seed=3)
    row = out[(out["cause"] == 1) & (out["month"] == 12)].iloc[0]
    binomial = np.sqrt(row["cif"] * (1 - row["cif"]) / n)
    assert row["cif_se"] == pytest.approx(binomial, rel=0.25)


def test_loan_exits_codes():
    loans = pd.DataFrame(
        {
            "months_observed": [5, 10, 36, 50],
            "exit_type": pd.Categorical(["default", "prepayment", "maturity", "open"]),
        }
    )
    time, cause = loan_exits(loans)
    assert time.tolist() == [5, 10, 36, 50] and cause.tolist() == [1, 2, 3, 0]


# --- design ------------------------------------------------------------------------------------


def test_bands_cover_the_months_exactly():
    assert bands([4, 7, 10, 13, 25, 37], 4, 36) == [(4, 6), (7, 9), (10, 12), (13, 24), (25, 36)]
    assert bands([1, 4, 31, 37], 1, 35) == [(1, 3), (4, 30), (31, 35)]
    with pytest.raises(ValueError):
        bands([5, 10], 4, 36)


def test_sparse_bands_merge_into_their_neighbour():
    candidate = [(4, 6), (7, 9), (10, 12), (13, 36)]
    events = np.array([4] * 30 + [8] * 5 + [11] * 25 + [20] * 3)
    assert merge_sparse_bands(candidate, events, 20) == [(4, 9), (10, 36)]
    assert merge_sparse_bands(candidate, np.array([], dtype=int), 20) == [(4, 36)]
    assert merge_sparse_bands(candidate, events, 1) == candidate


def test_exit_rules_follow_stage0(cfg):
    rules = ExitRules.from_config(cfg)
    month = np.array([1, 3, 4, 35, 36, 37])
    term = np.full(6, 36)
    avail = rules.available(month, term)
    assert avail[:, 0].tolist() == [False, False, True, True, True, False]
    assert avail[:, 1].tolist() == [True, True, True, True, False, False]
    assert rules.first_month(DEFAULT) == 4 and rules.last_month(PREPAYMENT, 60) == 59


def test_covariate_choice_drops_reference_levels_and_exact_combinations():
    class Spec:
        nominal_categoricals = ("purpose",)

    rng = np.random.default_rng(2)
    n = 1000
    a = rng.normal(size=n)
    level = rng.choice(["car", "debt", "home"], size=n, p=[0.2, 0.6, 0.2])
    encoded = pd.DataFrame(
        {
            "a": a,
            "a_twice": 2 * a + 1,
            "term_months": rng.choice([36.0, 60.0], size=n),
            "flag": (a > 0).astype(float),
            "purpose_car": (level == "car").astype(float),
            "purpose_debt": (level == "debt").astype(float),
            "purpose_home": (level == "home").astype(float),
        }
    )
    kept, dropped = choose_covariates(encoded, Spec())
    assert kept == ["a", "flag", "purpose_car", "purpose_home"]
    reasons = {d["column"]: d["reason"] for d in dropped}
    assert reasons["purpose_debt"] == "reference level"
    assert reasons["a_twice"] == "linear combination of others"
    assert reasons["term_months"] == "carried by the baselines"


def test_covariate_choice_drops_a_near_duplicate_but_keeps_a_rare_indicator():
    class Spec:
        nominal_categoricals = ()

    rng = np.random.default_rng(3)
    n = 20_000
    history = (rng.random(n) < 0.4).astype(float)
    missing_date = 1.0 - history
    missing_date[np.flatnonzero(history == 1)[:3]] = 1.0  # a history but no date: 3 loans
    rare = np.zeros(n)
    rare[:15] = 1.0  # a rare flag that duplicates nothing
    encoded = pd.DataFrame({"history": history, "missing_date": missing_date, "rare": rare})
    kept, dropped = choose_covariates(encoded, Spec(), min_share=1e-3)
    assert kept == ["history", "rare"]
    assert [d["column"] for d in dropped] == ["missing_date"]
    assert dropped[0]["reason"].startswith("nearly a linear combination of others")
    kept_exact_only, _ = choose_covariates(encoded, Spec(), min_share=1e-6)
    assert kept_exact_only == ["history", "missing_date", "rare"]


# --- the hazard model on simulated loans -------------------------------------------------------


@pytest.fixture(scope="module")
def small_fit(cfg):
    sim = simulate_loans(8000, seed=5)
    loans = simulated_horizon_loans(sim, cfg)
    train = loans[loans["split"].astype("string") == "train"]
    panel = build_loan_month_panel(train)
    spec = resolve_feature_spec(cfg.raw, cfg["survival"]["feature_set"])
    directions = feature_directions(spec, cfg["pd_models"]["monotone"])
    model = fit_hazard_mnl(train, panel, spec, cfg, directions)
    return model, loans, directions


def test_hazards_are_zero_where_an_exit_is_impossible(small_fit):
    model, loans, _ = small_fit
    h_d, h_p = model.hazards(loans)
    term = np.where(loans["term"].astype("string").str.contains("60"), 60, 36)
    month = np.arange(1, h_d.shape[1] + 1)[None, :]
    assert (h_d[:, :3] == 0).all()
    assert (h_d[month > term[:, None]] == 0).all()
    assert (h_p[month >= term[:, None]] == 0).all()
    assert (h_d[:, 3] > 0).all() and (h_p[:, 0] > 0).all()
    assert ((h_d + h_p) < 1).all()


def test_sign_rule_leaves_only_declared_signs_in_the_default_equation(small_fit):
    model, _, directions = small_fit
    coefs = model.coefficients().set_index(["cause", "covariate"])
    for name in model.covariates:
        sign = directions.get(name, 0)
        value = coefs.loc[("default", name), "coefficient"]
        if sign and value is not None and not pd.isna(value):
            assert sign * value >= 0, name
        # The prepayment equation keeps every covariate.
        assert not pd.isna(coefs.loc[("prepayment", name), "coefficient"])
    for r in model.removed:
        assert r["declared"] * r["coefficient"] < 0
        assert pd.isna(coefs.loc[("default", r["covariate"]), "coefficient"])


def test_term_structure_by_hand():
    h_d = np.full((2, 36), 0.01)
    h_p = np.full((2, 36), 0.02)
    out = summarise(h_d, h_p, term=np.array([36, 36]), horizons=[12, 36])
    stay = 0.97
    assert out.loc[0, "pd_12m"] == pytest.approx(0.01 / 0.03 * (1 - stay**12))
    assert out.loc[0, "prepay_36m"] == pytest.approx(0.02 / 0.03 * (1 - stay**36))
    assert out.loc[0, "pd_life"] == pytest.approx(out.loc[0, "pd_36m"])
    assert out.loc[0, "expected_months"] == pytest.approx((1 - stay**36) / (1 - stay))
    with pytest.raises(ValueError):
        summarise(h_d, h_p, term=np.array([60, 60]), horizons=[12])


def test_panel_positions_finds_each_loan():
    loans = pd.DataFrame({"loan_id": [7, 3, 9]})
    panel = pd.DataFrame({"loan_id": [3, 3, 9, 7]})
    assert panel_positions(loans, panel).tolist() == [1, 1, 2, 0]
    with pytest.raises(ValueError):
        panel_positions(loans, pd.DataFrame({"loan_id": [4]}))

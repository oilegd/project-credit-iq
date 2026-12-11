"""Stage 7: the Gaussian copula, the twin's columns and rules, its measures, and a small twin
built from simulated loans. No test reads the Lending Club file."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from creditiq.data.clean import clean_loans
from creditiq.data.panel import build_loan_month_panel
from creditiq.data.pipeline import build_horizon_dataset
from creditiq.data.simulator import SimulationSpec, simulate_loans
from creditiq.features.build_features import SUB_GRADES, resolve_feature_spec
from creditiq.models.pd_models import feature_directions
from creditiq.risk.lgd import realised_loss
from creditiq.survival.hazard import fit_hazard_mnl, loan_terms
from creditiq.survival.recovery import simulated_horizon_loans
from creditiq.synth.copula import (
    ContinuousMarginal,
    GaussianCopula,
    OrdinalMarginal,
    bvn_cdf,
    cell_probabilities,
    correlation_z,
    nearest_correlation,
    ordered_classes,
    polychoric,
)
from creditiq.synth.evaluate import (
    DistanceSpace,
    cramers_v,
    exact_matches,
    family_z_limit,
    ks_distance,
    missing_patterns,
    nearest_distances,
    pattern_distance,
    spearman,
    tv_distance,
)
from creditiq.synth.twin import (
    ENFORCED_RULES,
    NOMINAL,
    TWIN_COLUMNS,
    RateCard,
    TwinGenerator,
    apply_rules,
    delinquency_state,
    determined_columns,
    first_issue_month,
    fit_strata,
    holdout_mask,
    issue_years,
    loan_counts,
    number_levels,
    order_keys,
    privacy_frame,
    refit_hazards,
    relative_columns,
    risk_orders,
    rule_shares,
    state_shares,
    stratum_name,
    text_levels,
    twin_source,
)

# --- the bivariate normal and the polychoric correlation ----------------------------------------


@pytest.mark.parametrize("rho", [-0.9, -0.3, 0.0, 0.5, 0.95])
def test_bivariate_normal_cdf_matches_scipy(rho):
    mvn = multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
    for h, k in [(-1.2, 0.4), (0.0, 0.0), (0.7, -2.0), (1.5, 1.1), (0.0, 1.3)]:
        assert bvn_cdf(np.array(h), np.array(k), rho) == pytest.approx(mvn.cdf([h, k]), abs=2e-5)


def test_bivariate_normal_cdf_closed_forms():
    for rho in (-0.7, 0.2, 0.8):
        # P(X <= 0, Y <= 0) = 1/4 + arcsin(rho) / (2 pi)
        expected = 0.25 + np.arcsin(rho) / (2 * np.pi)
        assert bvn_cdf(np.array(0.0), np.array(0.0), rho) == pytest.approx(expected, abs=1e-9)
    h, k = np.array([-1.0, 0.5, 2.0]), np.array([0.3, -0.4, 1.0])
    assert np.allclose(bvn_cdf(h, k, 0.0), ndtr(h) * ndtr(k), atol=1e-12)
    assert np.allclose(bvn_cdf(np.inf, k, 0.6), ndtr(k))
    assert np.allclose(bvn_cdf(h, np.inf, 0.6), ndtr(h))
    assert (bvn_cdf(-np.inf, k, 0.6) == 0).all()


def test_polychoric_recovers_rho_from_exact_cells():
    for rho in (-0.6, 0.0, 0.45, 0.9):
        tx = np.array([-np.inf, -0.8, 0.1, 1.2, np.inf])
        ty = np.array([-np.inf, -0.5, 0.6, np.inf])
        table = cell_probabilities(tx, ty, rho) * 1e6
        assert polychoric(table).rho == pytest.approx(rho, abs=1e-4)


def test_polychoric_standard_error_covers_the_truth():
    rng = np.random.default_rng(11)
    rho, n, reps = 0.4, 2000, 200
    cuts_x, cuts_y = [-1.0, 0.0, 0.8, 1.5], [-0.5, 0.5, 1.2]
    z = []
    for _ in range(reps):
        xy = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], size=n)
        cx, cy = np.digitize(xy[:, 0], cuts_x), np.digitize(xy[:, 1], cuts_y)
        est = polychoric(np.bincount(cx * 4 + cy, minlength=20).reshape(5, 4))
        z.append((est.rho - rho) / est.se)
    z = np.asarray(z)
    assert abs(z.mean()) < 0.25
    assert 0.8 < z.std() < 1.2
    assert 0.90 <= float((np.abs(z) < 1.96).mean()) <= 0.99


def test_polychoric_of_a_single_class_is_zero_without_standard_error():
    est = polychoric(np.array([[10.0, 0.0], [5.0, 0.0]]))
    assert est.rho == 0.0 and np.isnan(est.se)


def test_nearest_correlation_repairs_an_invalid_matrix_and_keeps_a_valid_one():
    bad = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    fixed, least = nearest_correlation(bad, 1e-6)
    assert least < 0
    assert np.allclose(np.diag(fixed), 1.0) and np.allclose(fixed, fixed.T)
    np.linalg.cholesky(fixed)
    good = np.array([[1.0, 0.3], [0.3, 1.0]])
    same, least = nearest_correlation(good, 1e-6)
    assert np.array_equal(same, good) and least == pytest.approx(0.7)


def test_ordered_classes_keep_ties_together_and_reject_missing_values():
    keys = np.array([0.0] * 6 + [1, 2, 3, 4, 5, 6, 7, 8, 9, np.inf])
    cls = ordered_classes(keys, 4)
    assert cls.max() <= 3 and len(set(cls[:6])) == 1
    assert (np.diff(cls) >= 0).all()
    with pytest.raises(ValueError):
        ordered_classes(np.array([1.0, np.nan]), 3)


# --- marginals and the copula -------------------------------------------------------------------


def test_continuous_marginal_keeps_missing_share_units_and_range():
    rng = np.random.default_rng(3)
    x = rng.lognormal(10, 0.5, 5000)
    x[:500] = np.nan
    m = ContinuousMarginal.fit(x, 200, missing_at="top", unit=25.0)
    v = m.from_uniform((np.arange(10000) + 0.5) / 10000)
    assert np.isnan(v).mean() == pytest.approx(0.1, abs=1e-3)
    assert np.isnan(v[-1]) and not np.isnan(v[0])
    present = v[~np.isnan(v)]
    assert (present % 25 == 0).all()
    assert present.min() >= m.quantiles[0] - 12.5 and present.max() <= m.quantiles[-1] + 12.5
    assert np.median(present) == pytest.approx(np.nanmedian(x), rel=0.02)
    assert m.sort_keys(np.array([np.nan, 3.0])).tolist() == [np.inf, 3.0]


def test_continuous_marginal_codes_its_tails_so_min_tail_loans_lie_beyond():
    m = ContinuousMarginal.fit(np.arange(1.0, 101.0), 1000, min_tail=20)
    drawn = m.from_uniform(np.array([0.0, 1e-9, 0.5, 1.0]))
    # 1..20 lie at or below the lowest value that can be drawn, 81..100 at or above the highest
    assert drawn[0] == drawn[1] == 20.0 and drawn[-1] == 81.0
    assert 20.0 < drawn[2] < 81.0
    # too few loans for two ends of 20: the middle value alone
    few = ContinuousMarginal.fit(np.arange(30.0), 100, min_tail=20)
    assert np.unique(few.quantiles).tolist() == [15.0]
    # without min_tail the grid reaches into the tails
    assert ContinuousMarginal.fit(np.arange(1.0, 101.0), 1000).quantiles[0] < 2.0


def test_ordinal_marginal_reproduces_shares():
    m = OrdinalMarginal.fit(np.array([0] * 50 + [1] * 30 + [2] * 20), 4)
    out = m.from_uniform((np.arange(1000) + 0.5) / 1000)
    assert np.bincount(out, minlength=4).tolist() == [500, 300, 200, 0]
    lower, upper = m.bounds(np.array([1]))
    assert lower[0] == pytest.approx(0.5) and upper[0] == pytest.approx(0.8)


@pytest.fixture(scope="module")
def planted_copula():
    rng = np.random.default_rng(8)
    corr = np.array([[1.0, 0.5, -0.3], [0.5, 1.0, 0.2], [-0.3, 0.2, 1.0]])
    z = rng.multivariate_normal(np.zeros(3), corr, size=20000)
    columns = {
        "a": np.exp(z[:, 0]),
        "b": np.digitize(z[:, 1], [-1.0, 0.0, 1.0]),
        "c": np.where(z[:, 2] > 1.2, np.nan, np.round(z[:, 2], 2)),
    }
    marginals = {
        "a": ContinuousMarginal.fit(columns["a"], 500),
        "b": OrdinalMarginal.fit(columns["b"], 4),
        "c": ContinuousMarginal.fit(columns["c"], 500, "top", 0.01),
    }
    return corr, GaussianCopula.fit(columns, marginals, 20, 1e-6), marginals


def test_copula_recovers_planted_correlations(planted_copula):
    corr, cop, _ = planted_copula
    assert cop.names == ["a", "b", "c"]
    assert np.nanmax(np.abs(correlation_z(cop, corr, cop.names))) < 4


def test_conditional_draw_keeps_the_given_column_and_the_correlations(planted_copula):
    _, cop, marginals = planted_copula
    n_level = np.round(8000 * marginals["b"].shares).astype(int)
    codes = np.repeat(np.arange(4), n_level)
    draw = cop.sample(np.random.default_rng(9), given=("b", codes))
    assert np.array_equal(draw["b"], codes)
    refit = GaussianCopula.fit(
        draw,
        {"a": marginals["a"], "b": OrdinalMarginal.fit(codes, 4), "c": marginals["c"]},
        20,
        1e-6,
    )
    assert np.nanmax(np.abs(correlation_z(refit, cop.corr, cop.names))) < 4
    empty = GaussianCopula.fit(
        {"b": np.array([0, 0, 1, 1]), "x": np.array([1.0, 2, 3, 4])},
        {
            "b": OrdinalMarginal.fit(np.array([0, 0, 1, 1]), 3),
            "x": ContinuousMarginal.fit(np.arange(4.0), 4),
        },
        5,
        1e-6,
    )
    with pytest.raises(ValueError):
        empty.sample(np.random.default_rng(0), given=("b", np.array([2])))


# --- levels, rules and the rate card ------------------------------------------------------------


def test_number_levels_pool_both_tails():
    values = np.array([0.0] * 5 + [1] * 30 + [2] * 40 + [3] * 25 + [7] * 3 + [9] * 2 + [np.nan] * 4)
    lv = number_levels(values, "top", 20)
    assert lv.values == [1.0, 2.0, 3.0, None] and (lv.low, lv.high) == (1.0, 3.0)
    codes = lv.encode(pd.Series([0.0, 2.0, 9.0, np.nan]))
    assert codes.tolist() == [0, 1, 2, 3]
    assert np.array_equal(lv.decode(codes), np.array([1.0, 2.0, 3.0, np.nan]), equal_nan=True)
    with pytest.raises(ValueError):
        lv.encode(pd.Series([2.5]))


def test_number_levels_with_too_few_values_for_two_tails_keep_one_level():
    # 22 values: the bottom tail of 20 ends above where the top tail of 20 starts
    values = np.array([float(v) for v in range(1, 23)] + [np.nan] * 5)
    lv = number_levels(values, "top", 20)
    assert lv.values == [12.0, None] and (lv.low, lv.high) == (12.0, 12.0)
    assert lv.encode(pd.Series([1.0, 22.0, np.nan])).tolist() == [0, 0, 1]
    assert number_levels(np.array([3.0, 5.0, 9.0]), None, 20).values == [5.0]


def test_number_levels_of_a_column_never_on_file():
    lv = number_levels(np.array([np.nan, np.nan, np.nan]), "top", 20)
    assert lv.values == [None]
    assert lv.encode(pd.Series([np.nan, np.nan])).tolist() == [0, 0]
    assert np.isnan(lv.decode(np.array([0, 0]))).all()
    with pytest.raises(ValueError):
        lv.encode(pd.Series([4.0]))


def test_delinquency_record_and_the_gap_to_the_major_derogatory():
    source = pd.DataFrame(
        {
            "mths_since_last_delinq": [np.nan, 12.0, 12.0, 30.0, np.nan],
            "mths_since_last_major_derog": [np.nan, np.nan, 40.0, 20.0, 15.0],
        }
    )
    assert delinquency_state(source).tolist() == ["none", "delinquency", "major", "major", "none"]
    rel = relative_columns(source)
    # months after the last delinquency, at least 0; unchanged without a delinquency on file
    assert np.array_equal(
        rel["mths_since_last_major_derog"].to_numpy(),
        np.array([np.nan, np.nan, 28.0, 0.0, 15.0]),
        equal_nan=True,
    )
    assert rel["mths_since_last_delinq"].equals(source["mths_since_last_delinq"])


def test_strata_keys_years_and_state_shares():
    assert stratum_name(36, 2013, "major") == "36|2013|major"
    assert stratum_name(60, None, "none") == "60|all|none"
    assert issue_years(np.array([0, 11, 12, 35]), pd.Period("2012-01", "M")).tolist() == [
        2012,
        2012,
        2013,
        2014,
    ]
    source = pd.DataFrame(
        {
            "issue_month": [0, 0, 0, 0, 1],
            "mths_since_last_delinq": [np.nan, 3.0, 3.0, 3.0, np.nan],
            "mths_since_last_major_derog": [np.nan, np.nan, 9.0, 9.0, np.nan],
        }
    )
    shares = state_shares(source, np.array([36, 36, 36, 36, 36]))
    assert shares.loc[(36, 0)].tolist() == [0.25, 0.25, 0.5]
    assert shares.loc[(36, 1)].tolist() == [1.0, 0.0, 0.0]


def test_text_levels_merge_rare_levels_into_a_neighbour():
    values = pd.Series(["a"] * 30 + ["b"] * 3 + ["c"] * 25 + ["d"] * 2 + [None] * 5, dtype=object)
    lv = text_levels(values, ["d", "a", "b", "c"], "bottom", 20)
    assert lv.values == [None, "a", "c"] and lv.merged == {"d": "a", "b": "a"}
    assert lv.encode(pd.Series(["d", "b", "c", None], dtype=object)).tolist() == [1, 1, 2, 0]
    with pytest.raises(ValueError):
        text_levels(pd.Series(["z"], dtype=object), ["a"], None, 1)


def test_rules_restore_the_links_of_the_file():
    draw = pd.DataFrame(
        {
            "mths_since_last_delinq": [5.0, 30.0, np.nan, 23.0],
            "delinq_2yrs": [0.0, 2.0, 1.0, 3.0],
            "mths_since_last_record": [np.nan, 40.0, np.nan, 10.0],
            "pub_rec": [1.0, 0.0, 0.0, 2.0],
            "revol_bal": [0.0, 100.0, 0.0, 5.0],
            "revol_util": [0.3, 0.5, 0.0, np.nan],
        }
    )
    changes = apply_rules(draw, 23)
    assert draw["delinq_2yrs"].tolist() == [1.0, 0.0, 0.0, 3.0]
    assert draw["pub_rec"].tolist() == [0.0, 1.0, 0.0, 2.0]
    assert draw["revol_util"].tolist()[:3] == [0.0, 0.5, 0.0]
    assert (changes.delinq_2yrs, changes.pub_rec, changes.revol_util) == (3, 2, 1)


def test_rate_card_takes_the_median_and_fills_months_without_loans():
    rows = [("2012-02-01", g, 0.10 + 0.005 * i) for i, g in enumerate(SUB_GRADES)]
    rows += [("2012-01-01", "A1", 0.06), ("2012-01-01", "A1", 0.07), ("2012-01-01", "A1", 0.09)]
    loans = pd.DataFrame(rows, columns=["issue_d", "sub_grade", "int_rate"])
    loans["issue_d"] = pd.to_datetime(loans["issue_d"])
    card = RateCard.fit(loans, pd.Period("2012-01", freq="M"), 3)
    got = card.rate(np.array(["A1", "A1", "A1", "B2", "B2"]), np.array([0, 1, 2, 0, 2]))
    assert got.tolist() == pytest.approx([0.07, 0.10, 0.10, 0.13, 0.13])
    with pytest.raises(ValueError):
        RateCard.fit(loans[loans["sub_grade"] != "G5"], pd.Period("2012-01", freq="M"), 3)


def test_holdout_takes_the_share_within_every_cell():
    loans = pd.DataFrame(
        {
            "term": ["36 months"] * 10 + ["60 months"] * 5 + ["36 months"] * 7,
            "issue_d": pd.to_datetime(["2012-01-01"] * 15 + ["2012-02-01"] * 7),
        }
    )
    mask = holdout_mask(loans, 0.2, np.random.default_rng(0))
    assert mask[:10].sum() == 2 and mask[10:15].sum() == 1 and mask[15:].sum() == 1
    assert np.array_equal(mask, holdout_mask(loans, 0.2, np.random.default_rng(0)))


# --- fidelity and privacy measures --------------------------------------------------------------


def test_distances_between_two_samples():
    a = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    assert ks_distance(a, np.array([3.0, 4.0, 5.0, 6.0])) == pytest.approx(0.5)
    x = pd.Series(["x", "x", "y", None], dtype=object)
    assert tv_distance(x, pd.Series(["x", "y", "y", "y"], dtype=object)) == pytest.approx(0.5)


def test_association_measures():
    x = np.repeat([0, 1, 2], 4)
    assert cramers_v(x, x) == pytest.approx(1.0)
    assert cramers_v(np.tile([0, 1], 6), np.repeat([0, 1, 2], 4)) == pytest.approx(0.0)
    keys = np.column_stack([np.arange(10.0), np.arange(10.0) ** 3, -np.arange(10.0)])
    assert np.allclose(spearman(keys), [[1, 1, -1], [1, 1, -1], [-1, -1, 1]])


def test_missing_patterns_and_their_distance():
    real = pd.DataFrame({"u": [1.0, np.nan, np.nan, 4.0], "v": [np.nan, np.nan, 3.0, 4.0]})
    twin = pd.DataFrame({"u": [1.0, 2.0, np.nan, 4.0], "v": [1.0, np.nan, 3.0, 4.0]})
    shares = missing_patterns(real, ["u", "v"])
    assert shares.to_dict() == {"v": 0.25, "u + v": 0.25, "u": 0.25, "none": 0.25}
    tvd, rows = pattern_distance(shares, missing_patterns(twin, ["u", "v"]))
    assert tvd == pytest.approx(0.25) and len(rows) == 4


def test_exact_matches_count_missing_as_equal():
    ref = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, 3.0], "c": ["x", "y"]})
    query = pd.DataFrame({"a": [1.0, 1.0, 2.0], "b": [np.nan, 5.0, 3.0], "c": ["x", "x", "z"]})
    assert exact_matches(query, ref) == 1


def test_nearest_distances_match_brute_force():
    rng = np.random.default_rng(4)
    query, reference = rng.normal(size=(50, 6)), rng.normal(size=(300, 6))
    expected = cdist(query, reference).min(axis=1)
    assert np.allclose(nearest_distances(query, reference, chunk=7), expected, atol=1e-9)
    # a copied row is at distance exactly 0: on rows like the privacy encoding (mid-ranks and
    # scaled indicators) the expanded square alone leaves many copies at about 1e-8
    rng = np.random.default_rng(0)
    ranks = (rng.integers(0, 5000, size=(400, 22)) + 0.5) / 5000
    encoded = np.hstack([ranks, np.eye(13)[rng.integers(0, 13, 400)] / np.sqrt(2)])
    assert (nearest_distances(encoded[:100], encoded) == 0.0).all()


def test_distance_space_uses_mid_ranks_and_unit_category_mismatch():
    ref = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "g": ["p", "q", "p", "q"]})
    space = DistanceSpace.fit(ref, ["x"], ["g"], {})
    enc = space.encode(pd.DataFrame({"x": [2.5, 2.0, 2.0], "g": ["p", "p", "q"]}))
    assert enc[:, 0].tolist() == [0.5, 0.375, 0.375]
    assert np.linalg.norm(enc[1] - enc[2]) == pytest.approx(1.0)


# --- a small twin of simulated loans ------------------------------------------------------------


@pytest.fixture(scope="module")
def small_twin(cfg):
    sim = simulate_loans(8000, seed=5)
    loans = simulated_horizon_loans(sim, cfg)
    train = loans[loans["split"].astype("string") == "train"]
    spec = resolve_feature_spec(cfg.raw, cfg["survival"]["feature_set"])
    directions = feature_directions(spec, cfg["pd_models"]["monotone"])
    hazard = fit_hazard_mnl(train, build_loan_month_panel(train), spec, cfg, directions)
    first = first_issue_month(loans)
    orders = risk_orders(train, "default_12m")
    for name in NOMINAL:
        orders[name] += sorted(set(loans[name].astype(str)) - set(orders[name]))
    source = twin_source(loans, first)
    term = loan_terms(loans)
    # 300 loans at least per term, year and record, else the years are pooled
    strata = fit_strata(source, term, first, orders, 200, 20, 10, 1e-6, 300)
    added = {"loan_id", "split", "exit_type", "exit_month", "months_observed", "payments_made"}
    columns = [c for c in loans.columns if c not in added and not c.startswith("default_")]
    gen = TwinGenerator(
        strata=strata,
        state_shares=state_shares(source, term),
        card=RateCard.fit(loans, first, int(source["issue_month"].max()) + 1),
        lgd=ContinuousMarginal.fit(realised_loss(loans)["lgd"].clip(0, 1).to_numpy(), 200),
        hazard_model=hazard,
        spec=SimulationSpec(snapshot="2019-03-01"),
        first_month=first,
        recent_delinquency_months=23,
        columns=columns,
        orders=orders,
    )
    counts = loan_counts(loans, first)
    app, raw, changes = gen.draw(counts, np.random.default_rng(1))
    twin_file, truth = gen.outcomes(app, np.random.default_rng(2))
    clean, _ = clean_loans(twin_file, cfg["data"])
    hd = build_horizon_dataset(clean, cfg)
    return {
        "loans": loans,
        "gen": gen,
        "counts": counts,
        "raw": raw,
        "twin_file": twin_file,
        "truth": truth,
        "clean": clean,
        "twin": hd.loans,
    }


def test_twin_has_the_file_columns_and_the_real_counts(small_twin):
    tw, twin = small_twin, small_twin["twin"]
    assert list(tw["twin_file"].columns) == tw["gen"].columns
    assert len(tw["clean"]) == len(tw["twin_file"])
    assert loan_counts(twin, tw["gen"].first_month).equals(tw["counts"])


def test_stage0_finds_the_exit_drawn_for_every_twin_loan(small_twin):
    twin, truth = small_twin["twin"], small_twin["truth"]
    exit_now = twin["exit_type"].astype("string").to_numpy()
    assert (exit_now == truth.exit_type.astype(str)).all()
    exited = exit_now != "open"
    month = twin["exit_month"].to_numpy(dtype="float64", na_value=np.nan)
    assert (month[exited] == truth.event_month[exited]).all()
    assert {"default", "prepayment", "maturity"} <= set(exit_now)


def test_every_twin_loan_keeps_every_rule(small_twin):
    gen = small_twin["gen"]
    shares = rule_shares(small_twin["twin"], gen.card, gen.first_month, 23)
    assert min(shares[k] for k in ENFORCED_RULES) == 1.0, shares


def test_strata_cover_term_year_and_record_and_draw_their_own_record(small_twin):
    gen, raw = small_twin["gen"], small_twin["raw"]
    keys = set(gen.strata)
    assert {k.split("|")[2] for k in keys} == {"none", "delinquency", "major"}
    # years pooled only where a term and record have a small year
    assert any(k.split("|")[1] != "all" for k in keys)
    for key, values in raw.items():
        model = gen.strata[key]
        assert key == stratum_name(
            model.term, model.years[0] if len(model.years) == 1 else None, model.state
        )
        draw = model.decode(values)
        assert (delinquency_state(draw) == model.state).all(), key
    assert set(gen.stratum_keys(small_twin["twin"])) <= keys


def test_cleaning_leaves_the_hazard_covariates_unchanged(small_twin):
    model = small_twin["gen"].hazard_model
    before = model.covariate_matrix(small_twin["twin_file"])
    after = model.covariate_matrix(small_twin["twin"])
    assert np.abs(before - after).max() <= 1e-9


def test_order_keys_need_no_fitted_levels(small_twin):
    gen = small_twin["gen"]
    src = twin_source(small_twin["loans"].head(3).copy(), gen.first_month)
    src["purpose"] = ["not_a_level", src["purpose"].iloc[1], src["purpose"].iloc[2]]
    src["emp_length"] = [None, "< 1 year", "10+ years"]
    keys = order_keys(src, gen.orders)
    names = [c.name for c in TWIN_COLUMNS]
    assert keys.shape == (3, len(names))
    assert keys[0, names.index("purpose")] == len(gen.orders["purpose"])
    assert keys[:, names.index("emp_length")].tolist() == [-np.inf, 0.0, 10.0]


def test_privacy_frame_counts_in_units(small_twin):
    frame = privacy_frame(small_twin["twin"], small_twin["gen"].first_month)
    assert list(frame.columns) == [c.name for c in TWIN_COLUMNS] + ["term"]
    amount = small_twin["twin"]["loan_amnt"].to_numpy("float64")
    assert np.array_equal(frame["loan_amnt"].to_numpy(), amount / 25)
    assert exact_matches(frame.head(50), frame) == 50


def test_planted_truth_the_copula_returns_its_correlations(small_twin):
    gen = small_twin["gen"]
    for key, values in small_twin["raw"].items():
        cop = gen.strata[key].copula
        marginals = {
            name: OrdinalMarginal.fit(values[name], m.n_levels)
            if isinstance(m, OrdinalMarginal)
            else m
            for name, m in zip(cop.names, cop.marginals, strict=True)
        }
        refit = GaussianCopula.fit({n: values[n] for n in cop.names}, marginals, 10, 1e-6)
        assert np.nanmax(np.abs(correlation_z(refit, cop.corr, cop.names))) <= 4


def test_planted_truth_the_hazard_model_returns_its_coefficients(small_twin):
    gen, twin = small_twin["gen"], small_twin["twin"]
    train = twin[twin["split"].astype("string") == "train"]
    refit = refit_hazards(gen.hazard_model, train, build_loan_month_panel(train), 50)
    assert refit.fit.converged
    model = gen.hazard_model
    z = (refit.fit.coef - model.fit.coef)[refit.free] / refit.fit.se[refit.free]
    assert np.abs(z).max() <= 4
    for held in refit.held:
        j = len(model.baseline) + model.covariates.index(held["covariate"])
        assert not refit.free[:, j].any()


def test_family_z_limit_is_the_bonferroni_bound_above_a_floor():
    assert family_z_limit(462, 0.05, 4.0) == 4.0  # bound 3.87
    z = family_z_limit(3800, 0.05, 4.0)
    assert 2 * 3800 * (1 - ndtr(z)) == pytest.approx(0.05)
    assert z == pytest.approx(4.357, abs=1e-3)


def test_determined_columns_are_those_a_constant_and_earlier_columns_give():
    rng = np.random.default_rng(4)
    a, b, c = rng.normal(size=(3, 500))
    X = np.column_stack([a, b, 2.0 * a - b + 3.0, np.full(500, 7.0), c])
    assert determined_columns(X, [0, 1, 2, 3, 4]) == [2, 3]
    # of two equal columns, the later one in the order given is held
    assert determined_columns(np.column_stack([a, a]), [1, 0]) == [0]
    assert determined_columns(np.column_stack([a, b]), [0, 1]) == []

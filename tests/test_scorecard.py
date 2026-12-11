"""Scorecard: weight of evidence, monotone bins, regression signs and points (synthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditiq.data.simulator import simulate_loans
from creditiq.features.build_features import resolve_feature_spec
from creditiq.models.pd_models import feature_directions, input_grid, wrong_way_steps
from creditiq.models.scorecard import (
    MISSING_LABEL,
    OTHER_LABEL,
    bin_categorical,
    bin_numeric,
    fit_scorecard,
    information_value,
    monotone_blocks,
    weight_of_evidence,
)
from creditiq.survival.recovery import simulated_horizon_loans

SC = {
    "fine_bins": 20,
    "max_bins": 6,
    "min_bin_share": 0.05,
    "min_missing_share": 0.01,
    "min_iv": 0.02,
    "significance": 0.05,
    "points_to_double_odds": 20,
    "base_score": 600,
    "base_odds": 50,
}


def test_weight_of_evidence_and_information_value_by_hand():
    good, bad = np.array([80.0, 20.0]), np.array([10.0, 10.0])
    woe = weight_of_evidence(good, bad, 100.0, 20.0)
    expected = np.log([(80.5 / 100) / (10.5 / 20), (20.5 / 100) / (10.5 / 20)])
    assert woe == pytest.approx(expected)
    assert woe[0] > 0 > woe[1]  # the first bin is safer than the portfolio
    iv = information_value(good, bad, 100.0, 20.0)
    assert iv == pytest.approx([(0.8 - 0.5) * expected[0], (0.2 - 0.5) * expected[1]])
    assert (iv > 0).all()


@pytest.mark.parametrize("direction", [1, -1])
def test_monotone_blocks_pool_violators_and_keep_every_loan(direction):
    rates = np.array([0.02, 0.05, 0.03, 0.06, 0.04, 0.10])
    if direction == -1:
        rates = rates[::-1]
    n = np.full(6, 1000.0)
    bad = rates * n
    groups = monotone_blocks(bad, n, direction, 0.0, 10, n.sum() - bad.sum(), bad.sum())
    assert sorted(i for g in groups for i in g) == list(range(6))
    pooled = np.array([bad[g].sum() / n[g].sum() for g in groups])
    assert (np.diff(pooled) * direction > 0).all()
    assert len(groups) == 4  # two violating pairs were pooled


def test_monotone_blocks_respect_minimum_size_and_maximum_number():
    n = np.array([50.0, 1000, 1000, 1000, 1000, 1000, 1000, 1000])
    bad = n * np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08])
    groups = monotone_blocks(bad, n, 1, 500.0, 4, n.sum() - bad.sum(), bad.sum())
    assert len(groups) == 4
    assert all(n[g].sum() >= 500 for g in groups)
    pooled = [bad[g].sum() / n[g].sum() for g in groups]
    assert pooled == sorted(pooled)


def _monotone_sample(n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(3.5 - 2.5 * x))).astype(int)
    return pd.Series(x), y


def test_numeric_bins_follow_the_data_and_find_the_direction():
    x, y = _monotone_sample()
    b = bin_numeric("x", x, y, SC)
    assert b.direction == 1
    assert 3 <= len(b.table) <= SC["max_bins"]
    assert (np.diff(b.table["default_rate"]) > 0).all()
    assert (np.diff(b.woe) < 0).all()
    assert b.table["n"].sum() == len(y)
    assert b.table["n"].min() >= SC["min_bin_share"] * len(y)
    assert b.iv > 0.1
    # Values are placed by the cut points; a value on a cut belongs to the lower bin.
    assert b.woe_values(pd.Series([b.cuts[0]]))[0] == b.woe[0]
    assert b.woe_values(pd.Series([b.cuts[0] + 1e-9]))[0] == b.woe[1]
    assert b.woe_values(pd.Series([-5.0, 5.0])).tolist() == [b.woe[0], b.woe[-1]]


def test_a_declared_direction_the_data_contradict_leaves_one_bin():
    x, y = _monotone_sample()
    b = bin_numeric("x", x, y, SC, direction=-1)
    assert len(b.table) == 1
    assert b.iv == pytest.approx(0.0, abs=1e-12)


def test_missing_values_get_a_bin_only_when_there_are_enough():
    x, y = _monotone_sample()
    many = x.copy()
    many.iloc[:4000] = np.nan  # 10% missing
    b = bin_numeric("x", many, y, SC)
    assert b.table["bin"].iloc[-1] == MISSING_LABEL
    assert b.woe_values(pd.Series([np.nan]))[0] == pytest.approx(b.table["woe"].iloc[-1])
    few = x.copy()
    few.iloc[:100] = np.nan  # 0.25% missing: scored as the portfolio average
    b = bin_numeric("x", few, y, SC)
    assert MISSING_LABEL not in set(b.table["bin"])
    assert b.woe_values(pd.Series([np.nan]))[0] == 0.0


def test_categorical_levels_pool_when_rare_and_unseen_levels_are_handled():
    rng = np.random.default_rng(1)
    n = 20_000
    level = rng.choice(["a", "b", "c", "rare1", "rare2"], size=n, p=[0.5, 0.3, 0.17, 0.02, 0.01])
    p = pd.Series(level).map({"a": 0.02, "b": 0.05, "c": 0.10, "rare1": 0.2, "rare2": 0.2})
    y = (rng.uniform(size=n) < p).astype(int)
    b = bin_categorical("level", pd.Series(level), y, SC)
    assert list(b.table["bin"]) == ["a", "b", "c", OTHER_LABEL]
    woe = dict(zip(b.table["bin"], b.table["woe"], strict=True))
    assert woe["a"] > woe["b"] > woe["c"] > woe[OTHER_LABEL]
    got = b.woe_values(pd.Series(["a", "rare1", "rare2", "never seen", None]))
    assert got[0] == pytest.approx(woe["a"])
    assert got[1] == got[2] == got[3] == pytest.approx(woe[OTHER_LABEL])
    assert got[4] == 0.0  # no missing level in training: portfolio average


@pytest.fixture(scope="module")
def fitted(cfg):
    sim = simulate_loans(20_000, seed=5)
    loans = simulated_horizon_loans(sim, cfg)
    spec = resolve_feature_spec(cfg.raw, cfg["pd_models"]["feature_set"])
    directions = feature_directions(spec, cfg["pd_models"]["monotone"])
    train = loans[loans["split"] == "train"]
    card = fit_scorecard(train, "default_36m", spec, cfg["pd_models"]["scorecard"], directions)
    return card, loans, train


def test_scorecard_coefficients_are_negative_and_significant(fitted, cfg):
    card, _, _ = fitted
    coef = card.inference[card.inference["term"] != "const"]
    assert len(coef) == len(card.features) >= 3
    assert (coef["coefficient"] < 0).all()
    assert (coef["p_value"] <= cfg["pd_models"]["scorecard"]["significance"]).all()
    assert (coef["std_error"] > 0).all()
    assert card.fit_stats["converged"]
    # The planted drivers are found; every candidate is either used or listed as dropped.
    assert {"dti", "log_annual_inc", "term_months"} <= set(card.features)
    dropped = {d["feature"] for d in card.dropped}
    assert dropped | set(card.features) == set(card.binnings)


def test_points_add_up_to_the_score_and_the_score_to_the_pd(fitted):
    card, loans, _ = fitted
    sample = loans.sample(500, random_state=0)
    score = card.score(sample)
    pd_hat = card.predict_proba(sample)
    factor, offset = card.scaling["factor"], card.scaling["offset"]
    assert score == pytest.approx(offset + factor * np.log((1 - pd_hat) / pd_hat))
    # Doubling the odds of repayment adds the stated number of points.
    assert factor * np.log(2) == pytest.approx(card.scaling["points_to_double_odds"])
    assert offset + factor * np.log(card.scaling["base_odds"]) == pytest.approx(
        card.scaling["base_score"]
    )
    # Sum of the per-bin points in the published table equals the score.
    points = card.points_table()
    woe = card.woe_frame(sample)
    total = np.zeros(len(sample))
    for f in card.features:
        rows = points[points["feature"] == f]
        lookup = dict(zip(rows["woe"].round(12), rows["points"], strict=True))
        total += woe[f].round(12).map(lookup).to_numpy()
    assert total == pytest.approx(score)
    rounded = card.score(sample, rounded=True)
    assert np.abs(rounded - score).max() <= 0.5 * len(card.features)


def test_scorecard_never_moves_against_a_declared_direction(fitted, cfg):
    card, loans, train = fitted
    sample = loans[loans["split"] == "test"].sample(100, random_state=0)
    for raw, direction in cfg["pd_models"]["monotone"].items():
        grid = input_grid(train[raw], 15)
        res = wrong_way_steps(card.predict_proba, sample, raw, int(direction), grid)
        assert res["share_wrong_steps"] == 0.0, raw


def test_scorecard_uses_training_bins_for_new_data(fitted):
    card, loans, _ = fitted
    odd = loans.head(5).copy()
    odd["purpose"] = "a purpose never seen"
    odd["dti"] = np.nan
    odd["annual_inc"] = 1e9
    p = card.predict_proba(odd)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()

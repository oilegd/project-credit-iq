"""Stage 2 PD models: declared directions, selection rule and comparison tools (synthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditiq.data.simulator import simulate_loans
from creditiq.features.build_features import resolve_feature_spec
from creditiq.features.leakage_checks import forbidden_columns
from creditiq.models.pd_models import (
    EBM,
    MLP,
    MONOTONE_GBM,
    NO_SINGLE_DIRECTION,
    SCORECARD,
    feature_directions,
    fit_ebm_pd,
    fit_gbm_pd,
    fit_mlp_pd,
    grouped_bootstrap_difference,
    input_grid,
    rank_agreement,
    select_simplest,
    wrong_way_steps,
)
from creditiq.survival.recovery import simulated_horizon_loans

TARGET = "default_36m"  # more defaults than the 12-month flag: steadier small-sample tests


@pytest.fixture(scope="module")
def spec(cfg):
    return resolve_feature_spec(cfg.raw, cfg["pd_models"]["feature_set"])


@pytest.fixture(scope="module")
def frames(cfg):
    loans = simulated_horizon_loans(simulate_loans(12_000, seed=5), cfg)
    return {s: loans[loans["split"] == s] for s in ("train", "validation", "test")}


# --- declared directions ------------------------------------------------------------------


def test_directions_reach_every_transform_of_a_raw_input(spec):
    d = feature_directions(spec, {"annual_inc": -1, "earliest_cr_line": 1, "delinq_2yrs": 1})
    assert d == {
        "log_annual_inc": -1,
        "loan_to_income": 1,  # the ratio falls when income rises
        "revol_bal_to_income": 1,
        "credit_history_months": -1,  # a later first credit line is a shorter record
        "delinq_2yrs": 1,
        "has_delinq_history": 1,
    }


def test_the_registered_directions_are_valid_and_use_no_forbidden_input(spec, cfg):
    monotone = cfg["pd_models"]["monotone"]
    d = feature_directions(spec, monotone)
    assert set(d.values()) <= {1, -1}
    assert not set(monotone) & forbidden_columns(cfg["feature_catalog"])
    assert not set(spec.model_input_columns) & forbidden_columns(cfg["feature_catalog"])


def test_directions_that_cannot_hold_are_refused(spec):
    with pytest.raises(ValueError, match="Conflicting"):
        # Through loan_to_income, "safer with income" and "safer with amount" disagree.
        feature_directions(spec, {"annual_inc": -1, "loan_amnt": -1})
    with pytest.raises(ValueError, match="no one direction"):
        feature_directions(spec, {next(iter(NO_SINGLE_DIRECTION)): 1})
    with pytest.raises(ValueError, match=r"\+1 or -1"):
        feature_directions(spec, {"dti": 0})
    with pytest.raises(KeyError):
        feature_directions(spec, {"int_rate": 1})  # not an applicant input
    with pytest.raises(ValueError, match="No sign recorded"):
        feature_directions(spec, {"term": 1})


# --- selection rule ---------------------------------------------------------------------------


def test_the_simplest_model_within_tolerance_is_chosen():
    order = [SCORECARD, EBM, MONOTONE_GBM, MLP]
    scores = {SCORECARD: 0.290, EBM: 0.320, MONOTONE_GBM: 0.325, MLP: 0.322}
    assert select_simplest(scores, order, 0.01) == EBM
    assert select_simplest(scores, order, 0.04) == SCORECARD
    assert select_simplest(scores, order, 0.0) == MONOTONE_GBM
    assert select_simplest(scores, order, 0.004) == MONOTONE_GBM
    # The order decides, not the order of the dictionary.
    assert select_simplest(dict(reversed(scores.items())), order, 0.01) == EBM
    with pytest.raises(ValueError):
        select_simplest({}, order, 0.01)


def test_with_eligibility_the_best_eligible_model_sets_the_bar():
    order = [SCORECARD, EBM, MONOTONE_GBM, MLP]
    scores = {SCORECARD: 0.290, EBM: 0.321, MONOTONE_GBM: 0.321, MLP: 0.340}
    assert select_simplest(scores, order, 0.01) == MLP
    eligible = {SCORECARD, MONOTONE_GBM}
    assert select_simplest(scores, order, 0.01, eligible=eligible) == MONOTONE_GBM
    assert select_simplest(scores, order, 0.04, eligible=eligible) == SCORECARD
    with pytest.raises(ValueError):
        select_simplest(scores, order, 0.01, eligible=set())


# --- comparison tools -------------------------------------------------------------------------


def test_bootstrap_difference_is_zero_for_equal_models_and_signed_otherwise():
    rng = np.random.default_rng(0)
    n = 6000
    signal = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(2 - signal))).astype(int)
    groups = rng.integers(0, 6, size=n)
    strong, weak = signal, signal + rng.normal(scale=2.0, size=n)
    same = grouped_bootstrap_difference(y, strong, strong, groups, reps=50)
    assert same["point"] == 0.0 and same["std_error"] == 0.0
    better = grouped_bootstrap_difference(y, strong, weak, groups, reps=50)
    worse = grouped_bootstrap_difference(y, weak, strong, groups, reps=50)
    assert better["lower"] > 0 and better["n_groups"] == 6
    assert worse["point"] == pytest.approx(-better["point"])
    assert worse["upper"] < 0


def test_rank_agreement_extremes():
    p = np.linspace(0.01, 0.5, 200)
    spearman, overlap = rank_agreement({"a": p, "same": p * 2, "reversed": -p}, top_share=0.1)
    assert spearman.loc["a", "same"] == pytest.approx(1.0)
    assert spearman.loc["a", "reversed"] == pytest.approx(-1.0)
    assert overlap.loc["a", "same"] == 1.0
    assert overlap.loc["a", "reversed"] == 0.0


def test_wrong_way_steps_counts_moves_against_the_direction():
    loans = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [0.0, 1.0, 2.0]})
    grid = [0.0, 1.0, 2.0, 3.0]

    def rising(frame: pd.DataFrame) -> np.ndarray:
        return 0.1 * frame["x"].to_numpy() + 0.01 * frame["z"].to_numpy()

    def bump(frame: pd.DataFrame) -> np.ndarray:  # falls once, between x = 1 and x = 2
        x = frame["x"].to_numpy()
        return np.where(x == 2.0, 0.0, 0.1 * x)

    assert wrong_way_steps(rising, loans, "x", 1, grid)["share_wrong_steps"] == 0.0
    assert wrong_way_steps(rising, loans, "x", -1, grid)["share_wrong_steps"] == 1.0
    res = wrong_way_steps(bump, loans, "x", 1, grid)
    assert res["share_wrong_steps"] == pytest.approx(1 / 3)
    assert res["share_loans_with_wrong_step"] == 1.0
    assert res["largest_wrong_move"] == pytest.approx(0.1)
    assert loans["x"].tolist() == [1.0, 2.0, 3.0]  # the input frame is left untouched


# --- fitted models ----------------------------------------------------------------------------


def test_monotone_boosting_takes_no_wrong_way_step(frames, spec, cfg):
    directions = feature_directions(spec, cfg["pd_models"]["monotone"])
    model = fit_gbm_pd(frames["train"], frames["validation"], TARGET, spec, cfg, directions)
    assert model.name == MONOTONE_GBM
    sample = frames["test"].sample(150, random_state=0)
    p = model.predict_proba(sample)
    assert p.shape == (150,) and ((p > 0) & (p < 1)).all()
    for raw, direction in cfg["pd_models"]["monotone"].items():
        grid = input_grid(frames["train"][raw], 15)
        assert len(grid) >= 2, raw
        res = wrong_way_steps(model.predict_proba, sample, raw, int(direction), grid)
        assert res["share_wrong_steps"] == 0.0, raw
    # The constraint is what does it: the model reacts to the inputs at all.
    moved = sample.assign(dti=sample["dti"] + 15.0)
    assert (model.predict_proba(moved) >= p).all()
    assert (model.predict_proba(moved) > p).any()


def test_explainable_boosting_machine_fits_and_predicts(frames, spec, cfg):
    pytest.importorskip("interpret")
    small = cfg.with_overrides({"pd_models": {"ebm": {"interactions": 2, "outer_bags": 2}}})
    model = fit_ebm_pd(frames["train"].head(4000), TARGET, spec, small)
    p = model.predict_proba(frames["test"].head(300))
    assert p.shape == (300,) and ((p > 0) & (p < 1)).all()
    assert len(model.details["interactions"]) == 2
    assert model.details["n_terms"] == len(model.details["term_importance"])


def test_network_benchmark_is_reproducible_for_a_seed(frames, spec, cfg):
    pytest.importorskip("torch")
    small = cfg.with_overrides({"pd_models": {"mlp": {"n_seeds": 2, "max_epochs": 3}}})
    train, valid = frames["train"].head(4000), frames["validation"]
    first = fit_mlp_pd(train, valid, TARGET, spec, small)
    second = fit_mlp_pd(train, valid, TARGET, spec, small)
    sample = frames["test"].head(300)
    p = first.predict_proba(sample)
    assert p.shape == (300,) and ((p > 0) & (p < 1)).all()
    assert np.array_equal(p, second.predict_proba(sample))
    each = first.model.predict_each(sample)
    assert each.shape == (300, 2)
    assert not np.allclose(each[:, 0], each[:, 1])  # the two seeds are different networks
    assert p == pytest.approx(each.mean(axis=1))
    assert len(first.details["history"]) == 2


def test_input_grid_takes_every_value_of_a_count_and_quantiles_otherwise():
    counts = pd.Series([0] * 900 + [1] * 80 + [2] * 15 + [3] * 4 + [9])
    assert input_grid(counts, 25) == [0, 1, 2, 3]  # 9 lies above the 99.9th percentile
    rng = np.random.default_rng(0)
    smooth = pd.Series(rng.normal(size=5000))
    grid = input_grid(smooth, 25)
    assert len(grid) == 25 and grid == sorted(grid)
    assert grid[0] == smooth.min() and grid[-1] < smooth.max()
    dates = pd.Series(pd.date_range("1990-01-01", periods=400, freq="MS"))
    dgrid = input_grid(dates, 25)
    assert len(dgrid) == 25 and dgrid[0] == dates.min()
    assert input_grid(pd.Series([np.nan, 2.0, 2.0]), 25) == [2.0]

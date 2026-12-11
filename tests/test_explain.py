"""Stage 3: model-agnostic explanations checked against answers known in advance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditiq.data.simulator import planted_default_probability, simulate_loans
from creditiq.explainability.ale import (
    ale,
    ale_edges,
    logit,
    partial_dependence,
    set_column,
    to_axis,
    wrong_way_share,
)
from creditiq.explainability.shapley_exact import (
    efficiency_gap,
    exact_shapley,
    hybrid_frame,
    shapley_weights,
)
from creditiq.explainability.surrogate import fidelity


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 3000
    a = rng.normal(size=n)
    return pd.DataFrame(
        {
            "a": a,
            "b": 0.6 * a + rng.normal(size=n),  # correlated with a
            "c": rng.integers(0, 4, size=n),
            "kind": pd.Categorical(rng.choice(["x", "y", "z"], size=n)),
            "when": pd.to_datetime("2000-01-01")
            + pd.to_timedelta(rng.integers(0, 3000, size=n), unit="D"),
        }
    )


def additive(df: pd.DataFrame) -> np.ndarray:
    kind = df["kind"].astype("string").map({"x": 0.0, "y": 0.4, "z": -0.2}).to_numpy()
    return _sigmoid(-3 + 0.3 * df["a"].to_numpy() + np.sin(df["b"].to_numpy()) + kind)


def interacting(df: pd.DataFrame) -> np.ndarray:
    return _sigmoid(-3 + 0.3 * df["a"].to_numpy() * df["b"].to_numpy())


def test_ale_of_an_additive_model_is_its_own_component(frame):
    edges = ale_edges(to_axis(frame["a"]), 10)
    curve = ale(additive, frame, "a", edges)
    np.testing.assert_allclose(np.diff(curve.effect), 0.3 * np.diff(edges), atol=1e-9)
    # centred: the mean over the loans, each at the middle of its bin, is zero
    middle = (curve.effect[:-1] + curve.effect[1:]) / 2
    assert abs((middle * curve.counts).sum() / curve.counts.sum()) < 1e-12
    assert curve.counts.sum() == curve.n_used == len(frame)


def test_ale_of_a_nonlinear_component_follows_its_shape(frame):
    edges = ale_edges(to_axis(frame["b"]), 12)
    curve = ale(additive, frame, "b", edges)
    np.testing.assert_allclose(np.diff(curve.effect), np.diff(np.sin(edges)), atol=1e-9)


def test_ale_on_a_count_uses_every_value_and_a_date_works(frame):
    assert list(ale_edges(to_axis(frame["c"]), 20)) == [0, 1, 2, 3]
    edges = ale_edges(to_axis(frame["when"]), 8)
    assert np.all(edges == np.round(edges))
    moved = set_column(frame.iloc[:3], "when", edges[2])
    assert moved["when"].dtype == frame["when"].dtype
    assert (to_axis(moved["when"]) == edges[2]).all()


def test_wrong_way_share_counts_loans_in_falling_bins(frame):
    edges = ale_edges(to_axis(frame["b"]), 12)
    curve = ale(additive, frame, "b", edges)
    falling = np.diff(np.sin(edges)) < 0
    expected = (curve.counts * falling).sum() / curve.counts.sum()
    assert wrong_way_share(curve, 1) == pytest.approx(expected)
    assert wrong_way_share(curve, -1) == pytest.approx(1 - expected)


def test_ice_spread_is_zero_without_interaction_and_positive_with_one(frame):
    grid = list(ale_edges(to_axis(frame["a"]), 6))
    flat = partial_dependence(additive, frame.iloc[:300], "a", grid)
    assert flat.spread() < 1e-9
    np.testing.assert_allclose(np.diff(flat.pdp.effect), 0.3 * np.diff(grid), atol=1e-9)
    # the average curve of an additive input is its own component, centred over the grid
    assert flat.average_size() == pytest.approx(0.3 * np.std(grid), abs=1e-9)
    # 0.3 * a * b: each loan's slope is 0.3 * b, which averages to about zero
    mixed = partial_dependence(interacting, frame.iloc[:300], "a", grid)
    assert mixed.spread() > 0.3
    assert mixed.spread() > 3 * mixed.average_size()


def test_partial_dependence_of_a_categorical_input(frame):
    curves = partial_dependence(additive, frame.iloc[:200], "kind", ["x", "y", "z"])
    effect = curves.pdp.effect
    assert effect[1] - effect[0] == pytest.approx(0.4)
    assert effect[2] - effect[0] == pytest.approx(-0.2)
    # A loan without a level is set to every level like the others, and counted apart.
    gaps = frame.iloc[:200].copy()
    gaps["kind"] = gaps["kind"].astype(object)
    gaps.loc[gaps.index[:7], "kind"] = None
    curves = partial_dependence(additive, gaps, "kind", ["x", "y", "z"])
    assert curves.pdp.n_missing == 7
    assert curves.pdp.counts.sum() == 200 - 7
    assert curves.pdp.effect[1] - curves.pdp.effect[0] == pytest.approx(0.4)


def test_hybrid_frame_takes_each_group_from_the_right_loan(frame):
    rows, back = frame.iloc[:2], frame.iloc[10:13]
    out = hybrid_frame(rows, back, [["a", "b"], ["c", "kind", "when"]])
    assert len(out) == 2 * 4 * 3
    assert out["kind"].dtype == frame["kind"].dtype
    # loan 1, coalition 2 (second group only), background loan 0
    r = out.iloc[1 * 12 + 2 * 3 + 0]
    assert r["a"] == back["a"].iloc[0] and r["c"] == rows["c"].iloc[1]
    assert r["when"] == rows["when"].iloc[1]


def test_exact_shapley_axioms(frame):
    rows, back = frame.iloc[:20], frame.iloc[100:160]
    groups = {"ab": ["a", "b"], "c": ["c"], "kind": ["kind"], "when": ["when"]}
    phi, values = exact_shapley(additive, rows, back, groups)
    assert efficiency_gap(phi, values) < 1e-12
    # null players: the model ignores c and when
    assert phi[["c", "when"]].abs().to_numpy().max() < 1e-12
    # additive model: a group's value is its effect when added alone
    alone = values[:, [1, 2, 4, 8]] - values[:, [0]]
    np.testing.assert_allclose(phi.to_numpy(), alone, atol=1e-12)
    # symmetry: two groups that enter a function the same way get the same value
    sym = frame[["a", "b"]].copy()
    sym["b"] = sym["a"]

    def symmetric(df: pd.DataFrame) -> np.ndarray:
        return _sigmoid(df["a"].to_numpy() * df["b"].to_numpy())

    phi_s, _ = exact_shapley(symmetric, sym.iloc[:10], sym.iloc[50:80], {"a": ["a"], "b": ["b"]})
    np.testing.assert_allclose(phi_s["a"], phi_s["b"], atol=1e-12)


def test_shapley_weights_sum_to_one_over_coalition_sizes():
    for g in (2, 5, 7):
        from math import comb

        w = shapley_weights(g)
        assert sum(comb(g - 1, s) * w[s] for s in range(g)) == pytest.approx(1.0)


def test_exact_shapley_equals_treeshap_with_the_same_background():
    lgb = pytest.importorskip("lightgbm")
    shap = pytest.importorskip("shap")
    rng = np.random.default_rng(4)
    n = 3000
    X = pd.DataFrame(
        {"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.integers(0, 5, n) * 1.0}
    )
    z = 0.8 * X["a"] - 0.5 * X["b"] * (X["c"] >= 2) + 0.3 * (X["c"] == 4)
    y = (rng.random(n) < _sigmoid(z.to_numpy())).astype(int)
    clf = lgb.LGBMClassifier(
        n_estimators=30, num_leaves=8, verbose=-1, deterministic=True, force_row_wise=True
    )
    clf.fit(X, y)
    booster = clf.booster_

    def predict(df: pd.DataFrame) -> np.ndarray:
        return _sigmoid(booster.predict(df, raw_score=True))

    rows, back = X.iloc[100:110], X.iloc[:40]
    phi, _ = exact_shapley(predict, rows, back, {c: [c] for c in X.columns})
    explainer = shap.TreeExplainer(
        booster, data=back, feature_perturbation="interventional", model_output="raw"
    )
    np.testing.assert_allclose(phi.to_numpy(), explainer.shap_values(rows), atol=1e-6)


def test_planted_default_probability_matches_the_simulated_truth():
    sim = simulate_loans(500, seed=5)
    for months in (12, 36):
        np.testing.assert_allclose(
            planted_default_probability(sim.loans, sim.spec, months),
            sim.truth[f"pd_true_{months}m"].to_numpy(),
            rtol=1e-10,
        )


def test_fidelity_of_a_perfect_and_of_a_constant_imitation():
    y = np.linspace(-4, -1, 50)
    perfect = fidelity(y, y)
    assert perfect["r2"] == 1.0 and perfect["spearman"] == pytest.approx(1.0)
    assert fidelity(y, np.full(50, y.mean()))["r2"] == pytest.approx(0.0)


def test_logit_inverts_the_sigmoid():
    z = np.linspace(-15, 15, 31)
    np.testing.assert_allclose(logit(_sigmoid(z)), z, atol=1e-6)

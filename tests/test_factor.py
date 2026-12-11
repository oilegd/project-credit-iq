"""Stage 8: calendar factors and scenario calendars."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from creditiq.data.simulator import SimulationSpec, draw_exits, simulate_loans
from creditiq.models.evaluate import gini
from creditiq.synth.evaluate import family_z_limit
from creditiq.synth.factor import (
    NEUTRAL,
    apply_path,
    calendar_index,
    estimate_path,
    fit_path,
    move,
    retail_correlation,
    shift_pd,
)
from creditiq.synth.scenarios import (
    expected_gini,
    monthly_ratio,
    months_from_first,
    ratio_to_base,
    read_quarterly_series,
)


def test_retail_correlation_runs_from_16_to_3_percent():
    assert retail_correlation(0.0) == pytest.approx(0.16, abs=1e-15)
    assert retail_correlation(1.0) == pytest.approx(0.03, abs=1e-15)
    p = np.linspace(0.0, 0.5, 51)
    assert np.all(np.diff(retail_correlation(p)) < 0)
    # the same function written as 0.03 + 0.13 exp(-35 PD) / (1 - exp(-35)) - small term
    for pd_ in (0.005, 0.02, 0.1):
        w = (1 - math.exp(-35 * pd_)) / (1 - math.exp(-35))
        assert retail_correlation(pd_) == pytest.approx(0.03 * w + 0.16 * (1 - w), rel=1e-12)
        assert retail_correlation(pd_) == pytest.approx(
            0.03 + 0.13 * math.exp(-35 * pd_), abs=1e-14
        )


def test_shift_pd_is_vasicek_and_averages_back_to_the_unconditional_pd():
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()
    for p, r in ((0.01, 0.12), (0.05, 0.05), (0.2, 0.03)):
        at_mean = ndtr(ndtri(p) / math.sqrt(1 - r))
        conditional = shift_pd(at_mean, nodes, r)
        assert conditional == pytest.approx(
            ndtr((ndtri(p) + math.sqrt(r) * nodes) / math.sqrt(1 - r))
        )
        assert float((weights * conditional).sum()) == pytest.approx(p, rel=1e-9)


def test_move_is_neutral_at_its_neutral_value_and_shifts_the_probit_of_the_one_year_pd():
    rng = np.random.default_rng(1)
    h = rng.uniform(0.0, 0.03, size=(50, 12))
    h[:, :3] = 0.0
    r = retail_correlation(rng.uniform(0.01, 0.3, size=(50, 1)))
    for kind in ("proportional", "one_factor"):
        assert np.array_equal(move(h, NEUTRAL[kind], kind, r), h)
    assert np.allclose(move(h, 2.5, "proportional"), 2.5 * h)
    up = move(h, 1.0, "one_factor", r)
    assert np.all(up[:, 3:] > h[:, 3:]) and np.all(up[:, :3] == 0.0)
    assert np.all(move(h, -1.0, "one_factor", r)[:, 3:] < h[:, 3:])
    year = 1 - (1 - h[:, 3:]) ** 12
    year_up = 1 - (1 - up[:, 3:]) ** 12
    assert ndtri(year_up) - ndtri(year) == pytest.approx(
        np.broadcast_to(np.sqrt(r / (1 - r)), year.shape), rel=1e-7
    )
    with pytest.raises(ValueError):
        move(h, 0.5, "one_factor")


def test_apply_path_moves_each_calendar_month_by_its_own_value():
    h = np.full((3, 4), 0.01)
    issue = np.array([0, 1, 5])
    path = np.array([9.0, 2.0, 3.0, 4.0, 5.0])  # calendar months 0..4
    out = apply_path(h, issue, path, "proportional")
    # calendar month of (loan, t) is issue + t
    assert np.array_equal(calendar_index(issue, 4)[1], [2, 3, 4, 5])
    assert np.allclose(out[0], 0.01 * np.array([2.0, 3.0, 4.0, 5.0]))
    assert np.allclose(out[1], 0.01 * np.array([3.0, 4.0, 5.0, 1.0]))  # month 5: off the path
    assert np.allclose(out[2], 0.01)


@pytest.fixture(scope="module")
def small_book():
    rng = np.random.default_rng(7)
    n, months = 400, 24
    age = np.arange(1, months + 1)
    base = 0.002 + 0.004 * np.exp(-(((age - 10) / 6.0) ** 2))
    h_d = base[None, :] * np.exp(rng.normal(0, 0.6, size=(n, 1)))
    h_d[:, :3] = 0.0
    h_p = np.full((n, months), 0.02)
    balance = np.linspace(1.0, 0.1, months)[None, :] * rng.uniform(5, 30, size=(n, 1))
    ead = np.concatenate([np.zeros((n, 4)), balance[:, :-4]], axis=1)
    issue = rng.integers(0, 6, size=n)
    one_year = 1 - np.prod(1 - h_d[:, :12], axis=1)
    return h_d, h_p, balance, ead, issue, retail_correlation(one_year)


def test_fit_path_with_ratio_one_returns_the_hazards_unmoved(small_book):
    h_d, h_p, balance, ead, issue, r = small_book
    n_cal = 6 + 24
    prop = fit_path(h_d, h_p, balance, ead, issue, np.ones(n_cal), "proportional")
    # neutral up to the rounding of sums taken in a different order
    assert np.abs(prop.theta - 1.0).max() < 1e-12
    assert np.allclose(prop.rate, prop.base_rate, rtol=1e-12, atol=0)
    one = fit_path(h_d, h_p, balance, ead, issue, np.ones(n_cal), "one_factor", r)
    assert np.abs(one.theta).max() < 1e-9


@pytest.mark.parametrize("kind", ["proportional", "one_factor"])
def test_fit_path_reaches_every_monthly_target(small_book, kind):
    h_d, h_p, balance, ead, issue, r = small_book
    n_cal = 6 + 24
    ratio = 1.0 + 2.0 * np.exp(-(((np.arange(n_cal) - 14) / 5.0) ** 2))
    fitted = fit_path(h_d, h_p, balance, ead, issue, ratio, kind, r)
    has = fitted.base_rate > 0
    assert has.sum() > 20
    assert np.allclose(fitted.rate[has], ratio[has] * fitted.base_rate[has], rtol=1e-8, atol=0)
    assert np.all(fitted.theta[~has] == NEUTRAL[kind])
    # a stress lowers the exposure still on book
    assert np.all(fitted.exposure[1:] <= fitted.base_exposure[1:] * (1 + 1e-12))


def _planted_recovery(kind: str, seed: int):
    sim = simulate_loans(30000, seed=seed, spec=SimulationSpec())
    h_d, h_p = sim.hazard_default, sim.hazard_prepayment
    issue_period = pd.PeriodIndex(sim.loans["issue_d"], freq="M")
    issue = months_from_first(issue_period)
    term = np.where(sim.loans["term"].astype("string").str.contains("60"), 60, 36)
    n_cal = int(issue.max()) + h_d.shape[1] + 1
    c = np.arange(n_cal)
    bump = np.exp(-(((c - 30) / 8.0) ** 2))
    path = 1.0 + 1.5 * bump if kind == "proportional" else 1.2 * bump
    year = 1 - np.prod(1 - h_d[:, :12], axis=1)
    r = retail_correlation(year)
    moved = apply_path(h_d, issue, path, kind, r)
    exits = draw_exits(moved, h_p, term, issue_period, sim.spec, np.random.default_rng([seed, 8]))
    t = np.arange(1, h_d.shape[1] + 1)[None, :]
    on_book = (t <= exits.event_month[:, None]) & (t <= term[:, None])
    defaulted = (exits.event == "default")[:, None] & (t == exits.event_month[:, None])
    est = estimate_path(h_d, issue, on_book, defaulted, n_cal, kind, r)
    return path, est


@pytest.mark.parametrize("kind", ["proportional", "one_factor"])
def test_a_planted_path_is_recovered_from_simulated_defaults(kind):
    path, est = _planted_recovery(kind, seed=11)
    use = est.expected_neutral >= 50
    assert use.sum() >= 40
    z = (est.theta[use] - path[use]) / est.se[use]
    assert np.abs(z).max() <= family_z_limit(int(use.sum()), 0.05, 4.0)
    assert abs(float(z.mean())) < 4.0 / math.sqrt(use.sum())


def test_expected_gini_is_the_ordinary_gini_for_known_outcomes_and_the_mean_over_draws():
    rng = np.random.default_rng(3)
    score = rng.normal(size=2000)
    y = rng.uniform(size=2000) < 1 / (1 + np.exp(-(score - 2)))
    assert expected_gini(score, y.astype(float)) == pytest.approx(gini(y, score), abs=1e-12)
    rounded = np.round(score, 1)  # ties count one half
    assert expected_gini(rounded, y.astype(float)) == pytest.approx(gini(y, rounded), abs=1e-12)
    p = 1 / (1 + np.exp(-(score - 2)))
    draws = [gini(rng.uniform(size=2000) < p, score) for _ in range(400)]
    assert expected_gini(score, p) == pytest.approx(np.mean(draws), abs=0.01)
    assert expected_gini(np.zeros(2000), p) == pytest.approx(0.0, abs=1e-12)


def test_series_ratio_and_months(tmp_path):
    path = tmp_path / "SERIES.csv"
    rows = ["observation_date,SERIES"]
    for year in (2011, 2012, 2013, 2014, 2015):
        for q, month in enumerate(("01", "04", "07", "10")):
            rows.append(f"{year}-{month}-01,{1.0 + (year - 2012) + 0.1 * q}")
    rows.append("2016-01-01,.")
    path.write_text("\n".join(rows) + "\n")
    series = read_quarterly_series(path)
    assert series.index[-1] == pd.Period("2015Q4", freq="Q")
    ratio, mean = ratio_to_base(series, (2012, 2014))
    assert mean == pytest.approx(2.15)
    months = monthly_ratio(ratio, pd.Period("2014-11", freq="M"), 5)
    assert months == pytest.approx(np.array([3.3, 3.3, 4.0, 4.0, 4.0]) / 2.15)
    with pytest.raises(ValueError):
        monthly_ratio(ratio, pd.Period("2015-12", freq="M"), 2)
    with pytest.raises(ValueError):
        ratio_to_base(series, (2010, 2012))
    issue = pd.PeriodIndex(["2014-04", "2014-06", "2014-12"], freq="M")
    assert months_from_first(issue).tolist() == [0, 2, 8]

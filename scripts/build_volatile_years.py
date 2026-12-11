"""Stage 8: the Stage 6 market met in years far less calm than 2012-2014.

Question: what would this portfolio, these models and these prices have looked like in
volatile years?

Reads ``data/processed/loans_horizon.parquet``, the Stage 4 hazard models
(``scripts/build_survival.py``), the Stage 5 LGD and break-even rates
(``scripts/build_loss_pricing.py``) and the public series in ``data/external/``.

1. The portfolio: the Stage 6 market, 36-month loans issued April to December 2014, all
   ended, with the Stage 4 logit's hazards and the Stage 5 LGD, fee and past-due rule.
2. Scenarios keep the loans and move their issue months: into 2008 (the 2009 credit
   crisis), 2019 (the 2020 shock) and 2022 (the rate rise); a fourth keeps 2014, to be set
   against what the loans did. Each calendar month's expected default rate of exposure is
   the unmoved rate times the ratio of the anchor loss series in its quarter to the series'
   2012-2014 mean. Two generators reach it (``src/creditiq/synth/factor.py``): every hazard
   times one number, or one common factor with the Basel asset correlation. Funding is the
   Treasury curve of the new issue month.
3. The scenario book: PD, expected loss and break-even rate by grade against the rate
   charged; the value at the rate charged; the timing of the cash; how the calm-year PD
   ranks and how far it falls short; the Stage 6 lenders, each pricing with its own calm
   model on the year's funding curve.
4. Sensitivity: another anchor (all consumer loans), and 2020 as unemployment implies.
5. Checks: the neutral generator leaves the hazards and Stage 5's break-even rates as they
   are; every month reaches its target; on simulated loans a planted path is recovered.

Every scenario figure is SYNTHETIC: what these loans would have done in that year under the
generator's assumptions.

Usage (from the repository root):
    python scripts/build_volatile_years.py
    python scripts/build_volatile_years.py --report-only
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

from creditiq.cli import base_parser, config_from_args, require_file
from creditiq.config import Config
from creditiq.data.simulator import draw_exits, simulate_loans
from creditiq.data.split import SPLIT_COLUMN
from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_MONTH_COLUMN,
    EXIT_OPEN,
    EXIT_TYPE_COLUMN,
    LOAN_ID_COLUMN,
)
from creditiq.models.artifacts import read_json, write_json
from creditiq.models.evaluate import gini
from creditiq.reporting.stage_reports import write_stage8_report
from creditiq.risk.cashflows import (
    balance_schedule,
    expected_cash_flows,
    exposure_schedule,
    on_book,
    weighted_average_life,
)
from creditiq.risk.competition import lifetime_pd, quote, shares
from creditiq.risk.expected_loss import expected_loss
from creditiq.risk.funding import maturities, monthly_yields
from creditiq.risk.pricing import PricingWeights, break_even_rate, funding_discount
from creditiq.survival.hazard import ExitRules, loan_terms
from creditiq.synth.evaluate import family_z_limit
from creditiq.synth.factor import (
    KINDS,
    NEUTRAL,
    FittedPath,
    apply_path,
    calendar_index,
    estimate_path,
    fit_path,
    retail_correlation,
)
from creditiq.synth.scenarios import (
    Scenario,
    expected_gini,
    monthly_ratio,
    months_from_first,
    ratio_to_base,
    read_quarterly_series,
)

logger = logging.getLogger("build_volatile_years")

HORIZON_FILE = "loans_horizon.parquet"
HAZARD_FILE = "survival/hazard_models.joblib"
LOSS_FILE = "loss_pricing.parquet"
PLANTED_STREAM = 800  # random stream of the planted draws, with the generator's position
GRADE_ALL = "All"
LENDERS = ("L", "B")


@dataclass
class Portfolio:
    """The market's loans with everything a scenario needs, row-aligned."""

    loans: pd.DataFrame
    grade: np.ndarray
    principal: np.ndarray
    term: np.ndarray
    rate: np.ndarray  # charged, a year
    lgd: np.ndarray
    issue: pd.PeriodIndex  # real issue months
    index: np.ndarray  # months after the first issue month
    h_d: np.ndarray
    h_p: np.ndarray
    balance: np.ndarray  # B(t-1), t = 1 .. months
    ead: np.ndarray  # exposure of a default in month t
    pd12: np.ndarray
    correlation: np.ndarray
    exit_month: np.ndarray
    defaulted: np.ndarray  # within the term, as it happened

    @property
    def months(self) -> int:
        return self.h_d.shape[1]

    @property
    def n_cal(self) -> int:
        """Calendar months from the first issue month to the last month on book."""
        return int(self.index.max()) + self.months + 1


def build_portfolio(
    loans: pd.DataFrame, models: dict, lgd: pd.Series, cfg: Config, past_due: int
) -> Portfolio:
    gcfg = cfg["pricing_game"]
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    term = loan_terms(loans)
    sel = np.isin(split, list(gcfg["market_splits"])) & (term == int(gcfg["market_term"]))
    m = loans[sel].reset_index(drop=True)
    exit_type = m[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    if (exit_type == EXIT_OPEN).any():
        raise ValueError("A loan of the market is still open.")
    loss = m[LOAN_ID_COLUMN].map(lgd).astype("float64").to_numpy()
    if np.isnan(loss).any():
        raise ValueError("A loan of the market has no Stage 5 LGD.")
    months = int(gcfg["market_term"])
    h_d, h_p = models["mnl"].hazards(m, max_month=months)
    p = m["funded_amnt"].astype("float64").to_numpy()
    rate = m["int_rate"].astype("float64").to_numpy()
    t = loan_terms(m)
    full = balance_schedule(p, rate / 12.0, t, months)
    _, before = on_book(h_d, h_p)
    pd12 = (before * h_d)[:, : int(cfg["volatile_years"]["correlation_pd_months"])].sum(axis=1)
    issue = pd.PeriodIndex(m[cfg["split"]["date_column"]].dt.to_period("M"))
    exit_month = m[EXIT_MONTH_COLUMN].astype("float64").to_numpy()
    return Portfolio(
        loans=m,
        grade=m["grade"].astype("string").to_numpy(),
        principal=p,
        term=t,
        rate=rate,
        lgd=loss,
        issue=issue,
        index=months_from_first(issue),
        h_d=h_d,
        h_p=h_p,
        balance=full[:, :months],
        ead=exposure_schedule(full, past_due),
        pd12=pd12,
        correlation=retail_correlation(pd12),
        exit_month=exit_month,
        defaulted=(exit_type == EXIT_DEFAULT) & (exit_month <= t),
    )


def discount_for(
    pf: Portfolio, first_issue: pd.Period, curve: pd.DataFrame, cfg: Config
) -> tuple[np.ndarray, np.ndarray]:
    """Funding discount factors of each loan once its issue month is moved, and the yields."""
    calendar = pd.period_range(first_issue, periods=pf.n_cal, freq="M")
    months = calendar[pf.index]
    missing = sorted(set(months.astype(str)) - set(curve.index.astype(str)))
    if missing:
        raise ValueError(f"No funding curve for issue months {missing[:3]} ...")
    yields = curve.reindex(months).to_numpy()
    return funding_discount(yields, maturities(cfg), pf.months), yields


def _amount_mean(values: np.ndarray, weights: np.ndarray) -> float | None:
    ok = ~np.isnan(values)
    return float((values[ok] * weights[ok]).sum() / weights[ok].sum()) if ok.any() else None


# --- the scenario book --------------------------------------------------------------------


def book(
    pf: Portfolio, h_d: np.ndarray, disc: np.ndarray, cfg: Config, past_due: int
) -> tuple[dict[str, np.ndarray], PricingWeights]:
    """Per loan, under default hazards ``h_d`` and funding ``disc``: lifetime PD, expected
    loss, the cash of each year on book, the average life, the break-even rate and the value
    at the rate charged. Also the rate-free part of the value, for other rates."""
    lcfg = cfg["loss_pricing"]
    fee = float(lcfg["servicing_fee"])
    flows = expected_cash_flows(
        h_d, pf.h_p, pf.term, pf.principal, pf.rate / 12.0, pf.lgd, past_due
    )
    weights = PricingWeights.build(h_d, pf.h_p, pf.term, pf.principal, pf.lgd, disc, fee, past_due)
    out = {
        "pd_life": flows.defaults.sum(axis=1),
        "el": expected_loss(flows, pf.lgd),
        "el_12m": expected_loss(flows, pf.lgd, 12),
        "wal": weighted_average_life(flows),
        "cash_year": flows.total.reshape(len(pf.principal), -1, 12).sum(axis=2),
        "break_even": break_even_rate(
            h_d,
            pf.h_p,
            pf.term,
            pf.principal,
            pf.lgd,
            disc,
            fee,
            past_due,
            high=float(lcfg["max_rate"]),
        ),
        "value": weights.npv(pf.rate),
    }
    return out, weights


def by_grade(pf: Portfolio, b: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Totals by grade and for all loans."""
    rows = []
    for g in [*sorted(set(pf.grade)), GRADE_ALL]:
        sel = np.ones(len(pf.grade), bool) if g == GRADE_ALL else pf.grade == g
        p = pf.principal[sel]
        lent = float(p.sum())
        rows.append(
            {
                "grade": g,
                "n": int(sel.sum()),
                "lent": lent,
                "rate_charged": _amount_mean(pf.rate[sel], p),
                "realised_default_share": float(pf.defaulted[sel].mean()),
                "pd_life": float(b["pd_life"][sel].mean()),
                "el_per_100": float(100 * b["el"][sel].sum() / lent),
                "el_12m_per_100": float(100 * b["el_12m"][sel].sum() / lent),
                "break_even": _amount_mean(b["break_even"][sel], p),
                "n_no_break_even": int(np.isnan(b["break_even"][sel]).sum()),
                "value_per_100": float(100 * b["value"][sel].sum() / lent),
                "wal_years": _amount_mean(b["wal"][sel], p),
                "cash_by_year_per_100": [
                    float(100 * x / lent) for x in b["cash_year"][sel].sum(axis=0)
                ],
            }
        )
    return rows


def fit(pf: Portfolio, ratio: np.ndarray, kind: str) -> tuple[FittedPath, np.ndarray]:
    f = fit_path(pf.h_d, pf.h_p, pf.balance, pf.ead, pf.index, ratio, kind, pf.correlation)
    return f, apply_path(pf.h_d, pf.index, f.theta, kind, pf.correlation)


def target_gap(f: FittedPath) -> float:
    """Largest relative gap between a month's rate and its target."""
    use = f.base_rate > 0
    return float(np.abs(f.rate[use] / (f.ratio[use] * f.base_rate[use]) - 1.0).max())


def realised_monthly(pf: Portfolio) -> tuple[np.ndarray, np.ndarray]:
    """What the loans did, per calendar month: defaulted exposure and scheduled balance on
    book, with the same exposure rule as the hazards."""
    t = np.arange(1, pf.months + 1)[None, :]
    on = t <= np.minimum(pf.exit_month, pf.term)[:, None]
    dflt = pf.defaulted[:, None] & (t == pf.exit_month[:, None])
    cal = calendar_index(pf.index, pf.months)
    return (
        np.bincount(cal[dflt], pf.ead[dflt], minlength=pf.n_cal),
        np.bincount(cal[on], pf.balance[on], minlength=pf.n_cal),
    )


def years_table(
    fitted: dict[str, FittedPath],
    first_issue: pd.Period,
    anchor_mean: float,
    realised: tuple[np.ndarray, np.ndarray] | None,
) -> list[dict[str, Any]]:
    """Per calendar year: the anchor, the unmoved default rate of exposure and the rate each
    generator reached against its target, a year (12 times the monthly rate)."""
    any_fit = fitted[KINDS[0]]
    year = pd.period_range(first_issue, periods=len(any_fit.ratio), freq="M").year.to_numpy()
    rows = []
    for y in np.unique(year):
        sel = (year == y) & (any_fit.base_exposure > 0)
        if not sel.any():
            continue
        base_e = any_fit.base_exposure[sel]
        row: dict[str, Any] = {
            "year": int(y),
            "months": int(sel.sum()),
            "anchor": float(any_fit.ratio[sel].mean() * anchor_mean),
            "ratio": float(any_fit.ratio[sel].mean()),
            "unmoved_rate": float(12 * (any_fit.base_rate[sel] * base_e).sum() / base_e.sum()),
        }
        if realised is not None:
            row["realised_rate"] = float(12 * realised[0][sel].sum() / realised[1][sel].sum())
        for kind, f in fitted.items():
            e = f.exposure[sel]
            rate = float(12 * (f.rate[sel] * e).sum() / e.sum())
            target = float(12 * (f.ratio[sel] * f.base_rate[sel] * e).sum() / e.sum())
            row[kind] = {
                "rate": rate,
                "target": target,
                "gap": rate / target - 1.0,
                "theta_low": float(f.theta[sel].min()),
                "theta_high": float(f.theta[sel].max()),
            }
        rows.append(row)
    return rows


def won_summary(pf: Portfolio, share: np.ndarray, rate: np.ndarray) -> dict[str, Any]:
    lent = share * pf.principal
    won = share > 0
    return {
        "n": int(won.sum()),
        "lent": float(lent.sum()),
        "rate_quoted": _amount_mean(rate[won], lent[won]),
        "rate_charged": _amount_mean(pf.rate[won], lent[won]),
        "worlds": {},
    }


def value_won(
    game: dict[str, Any],
    world: str,
    lender: str,
    share: np.ndarray,
    rate: np.ndarray,
    weights: PricingWeights,
    pd_life: np.ndarray,
    principal: np.ndarray,
) -> None:
    """Value per 100 lent and mean lifetime PD of the loans a lender won, in one world."""
    lent = float((share * principal).sum())
    game[lender]["worlds"][world] = {
        "value_per_100": float(100 * (share * weights.npv(rate)).sum() / lent) if lent else None,
        "pd_life": float((share * pd_life).sum() / share.sum()) if share.sum() else None,
    }


def run_scenario(
    pf: Portfolio,
    sc: Scenario,
    ratio_q: pd.Series,
    anchor_mean: float,
    curve: pd.DataFrame,
    h_b: tuple[np.ndarray, np.ndarray],
    cfg: Config,
    past_due: int,
    realised: tuple[np.ndarray, np.ndarray] | None,
) -> dict[str, Any]:
    lcfg = cfg["loss_pricing"]
    fee, high = float(lcfg["servicing_fee"]), float(lcfg["max_rate"])
    margin = float(cfg["pricing_game"]["reference_margin"])
    ratio = monthly_ratio(ratio_q, sc.first_issue, pf.n_cal)
    disc, yields = discount_for(pf, sc.first_issue, curve, cfg)
    calm, calm_w = book(pf, pf.h_d, disc, cfg, past_due)

    # The Stage 6 lenders: each prices with its own calm model on this year's funding curve.
    be_b = break_even_rate(*h_b, pf.term, pf.principal, pf.lgd, disc, fee, past_due, high=high)
    quotes = {"L": quote(calm["break_even"], margin), "B": quote(be_b, margin)}
    won = dict(zip(LENDERS, shares(quotes["L"], quotes["B"], pf.rate), strict=True))
    rates = {k: np.where(won[k] > 0, quotes[k], 0.0) for k in LENDERS}
    game = {k: won_summary(pf, won[k], rates[k]) for k in LENDERS}
    own_b = PricingWeights.build(*h_b, pf.term, pf.principal, pf.lgd, disc, fee, past_due)
    value_won(game, "own", "L", won["L"], rates["L"], calm_w, calm["pd_life"], pf.principal)
    value_won(game, "own", "B", won["B"], rates["B"], own_b, lifetime_pd(*h_b), pf.principal)
    del own_b
    for k in LENDERS:
        value_won(game, "calm", k, won[k], rates[k], calm_w, calm["pd_life"], pf.principal)
    del calm_w

    out: dict[str, Any] = {
        "name": sc.name,
        "label": sc.label,
        "first_issue": str(sc.first_issue),
        "last_issue": str(sc.first_issue + int(pf.index.max())),
        "last_month": str(sc.first_issue + pf.n_cal - 1),
        "funding_3y": _amount_mean(yields[:, maturities(cfg).index(36)], pf.principal),
        "ratio": [float(x) for x in ratio],
        "calm": {"by_grade": by_grade(pf, calm)},
        "generators": {},
    }
    fitted = {}
    for kind in KINDS:
        f, h_d = fit(pf, ratio, kind)
        fitted[kind] = f
        b, w = book(pf, h_d, disc, cfg, past_due)
        for k in LENDERS:
            value_won(game, kind, k, won[k], rates[k], w, b["pd_life"], pf.principal)
        del w, h_d
        out["generators"][kind] = {
            "theta": [float(x) for x in f.theta],
            "max_gap": target_gap(f),
            "by_grade": by_grade(pf, b),
            # How the calm PD ranks the moved outcomes, and how the moved PD itself would.
            "gini_calm_pd": expected_gini(calm["pd_life"], b["pd_life"]),
            "gini_moved_pd": expected_gini(b["pd_life"], b["pd_life"]),
        }
        if realised is not None:  # the loans' own years: rank what they did
            out["generators"][kind]["realised_gini"] = gini(pf.defaulted, b["pd_life"])
    out["game"] = game
    out["years"] = years_table(fitted, sc.first_issue, anchor_mean, realised)
    return out


def scenario_totals(
    pf: Portfolio,
    ratio: np.ndarray,
    first_issue: pd.Period,
    curve: pd.DataFrame,
    cfg: Config,
    past_due: int,
) -> dict[str, Any]:
    """Both generators on one ratio path: the book by grade and how well the path was met."""
    disc, _ = discount_for(pf, first_issue, curve, cfg)
    out: dict[str, Any] = {"ratio_low": float(ratio.min()), "ratio_high": float(ratio.max())}
    for kind in KINDS:
        f, h_d = fit(pf, ratio, kind)
        b, _ = book(pf, h_d, disc, cfg, past_due)
        out[kind] = {
            "max_gap": target_gap(f),
            "theta_low": float(f.theta.min()),
            "theta_high": float(f.theta.max()),
            "by_grade": by_grade(pf, b),
        }
    return out


# --- sensitivity ---------------------------------------------------------------------------


def unemployment_relation(cfg: Config, anchor: pd.Series) -> tuple[dict[str, Any], pd.Series]:
    """The anchor on the quarterly mean unemployment rate, by least squares over the relation
    years. Returns the fit and the anchor it implies in every quarter with three months of
    unemployment."""
    vcfg = cfg["volatile_years"]
    path = require_file(
        cfg.path("external_dir") / vcfg["unemployment"], "See data/external/SOURCES.md"
    )
    monthly = pd.read_csv(path, dtype=str)
    if monthly.shape[1] != 2 or monthly.columns[0] != "observation_date":
        raise ValueError(f"{path.name}: expected the columns observation_date and one series.")
    quarter = pd.to_datetime(monthly["observation_date"], format="%Y-%m-%d").dt.to_period("Q")
    rate = pd.to_numeric(monthly.iloc[:, 1], errors="coerce")
    by_q = rate.groupby(quarter).agg(["mean", "count"])
    unemp = by_q.loc[by_q["count"] == 3, "mean"]
    unemp.index = pd.PeriodIndex(unemp.index, freq="Q")
    first, last = (int(y) for y in vcfg["relation_years"])
    both = pd.concat({"y": anchor, "u": unemp}, axis=1).dropna()
    used = both[(both.index.year >= first) & (both.index.year <= last)]
    x = np.column_stack([np.ones(len(used)), used["u"].to_numpy()])
    y = used["y"].to_numpy()
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    implied = (coef[0] + coef[1] * unemp).rename(f"{anchor.name} implied by unemployment")
    fit_ = {
        "series": str(monthly.columns[1]),
        "coef": [float(c) for c in coef],
        "r2": float(1.0 - (resid**2).sum() / ((y - y.mean()) ** 2).sum()),
        "resid_sd": float(np.sqrt((resid**2).sum() / (len(y) - 2))),
        "n_quarters": int(len(used)),
        "first_quarter": str(used.index.min()),
        "last_quarter": str(used.index.max()),
    }
    return fit_, implied


# --- planted truth ------------------------------------------------------------------------


def planted_truth(cfg: Config) -> dict[str, Any]:
    """On simulated loans: a path planted with each generator, drawn, and estimated back."""
    vcfg = cfg["volatile_years"]
    pcfg = vcfg["planted_truth"]
    tol = vcfg["tolerance"]
    seed = int(cfg["simulator"]["seed"])
    sim = simulate_loans(int(pcfg["n_loans"]), seed=seed)
    h_d, h_p = sim.hazard_default, sim.hazard_prepayment
    issue = sim.truth["issue_index"].to_numpy().astype("int64")
    term = sim.truth["term_months"].to_numpy().astype("int64")
    issue_period = pd.PeriodIndex(sim.loans["issue_d"], freq="M")
    n_cal = int(issue.max()) + h_d.shape[1] + 1
    _, before = on_book(h_d, h_p)
    corr = retail_correlation((before * h_d)[:, : int(vcfg["correlation_pd_months"])].sum(axis=1))
    c = np.arange(n_cal)
    bump = np.exp(-(((c - n_cal / 2.0) / float(pcfg["bump_width_months"])) ** 2))
    paths = {
        "proportional": 1.0 + (float(pcfg["proportional_peak"]) - 1.0) * bump,
        "one_factor": float(pcfg["one_factor_peak"]) * bump,
    }
    peak = int(np.argmax(bump))
    t = np.arange(1, h_d.shape[1] + 1)[None, :]
    out: dict[str, Any] = {
        "n_loans": int(len(term)),
        "seed": seed,
        "n_calendar_months": n_cal,
        "min_expected_defaults": float(pcfg["min_expected_defaults"]),
        "generators": {},
    }
    for k, kind in enumerate(KINDS):
        moved = apply_path(h_d, issue, paths[kind], kind, corr)
        rng = np.random.default_rng([seed, PLANTED_STREAM, k])
        exits = draw_exits(moved, h_p, term, issue_period, sim.spec, rng)
        on = (t <= exits.event_month[:, None]) & (t <= term[:, None])
        dflt = (exits.event == "default")[:, None] & (t == exits.event_month[:, None])
        est = estimate_path(h_d, issue, on, dflt, n_cal, kind, corr)
        use = (est.expected_neutral >= float(pcfg["min_expected_defaults"])) & np.isfinite(
            est.theta
        )
        z = (est.theta[use] - paths[kind][use]) / est.se[use]
        n = int(use.sum())
        out["generators"][kind] = {
            "n_months": n,
            "neutral": NEUTRAL[kind],
            "peak_month": peak,
            "planted_peak": float(paths[kind][peak]),
            "months": [
                {
                    "c": int(i),
                    "planted": float(paths[kind][i]),
                    "estimate": float(est.theta[i]),
                    "se": float(est.se[i]),
                }
                for i in np.flatnonzero(use)
            ],
            "max_abs_z": float(np.abs(z).max()),
            "mean_z": float(z.mean()),
            "mean_limit": float(tol["z_max"]) / float(np.sqrt(n)),
            "limit": family_z_limit(n, float(tol["family_error"]), float(tol["z_max"])),
            "defaults": int(est.defaults[use].sum()),
        }
    return out


# --- checks --------------------------------------------------------------------------------


def stage8_checks(payload: dict[str, Any], cfg: Config) -> list[dict[str, Any]]:
    tol = cfg["volatile_years"]["tolerance"]
    neutral = payload["neutral"]
    gaps = [g["max_gap"] for sc in payload["scenarios"] for g in sc["generators"].values()]
    gaps += [row[kind]["max_gap"] for row in payload["sensitivity"]["anchor"] for kind in KINDS]
    unemp_book = payload["sensitivity"]["unemployment_2020"]["book"]
    gaps += [unemp_book[kind]["max_gap"] for kind in KINDS]
    pt = payload["planted_truth"]["generators"]
    checks = [
        {
            "check": "At its neutral value each generator leaves every hazard as it is",
            "passed": all(neutral["hazards_equal"].values()),
            "detail": ", ".join(
                f"{k.replace('_', '-')}: {'equal' if v else 'DIFFERENT'}"
                for k, v in neutral["hazards_equal"].items()
            ),
        },
        {
            "check": "Unmoved, the 2014 book has Stage 5's break-even rates",
            "passed": neutral["same_missing"]
            and neutral["break_even_max_abs_diff"] <= float(tol["break_even_abs_max"]),
            "detail": f"largest difference {neutral['break_even_max_abs_diff']:.1e} over "
            f"{neutral['n_compared']:,} loans (limit {float(tol['break_even_abs_max']):.0e})"
            + ("" if neutral["same_missing"] else "; missing rates differ"),
        },
        {
            "check": "Every calendar month of every path reaches its target default rate of "
            "exposure",
            "passed": max(gaps) <= float(tol["target_rel_max"]),
            "detail": f"largest relative gap {max(gaps):.1e} over {len(gaps)} paths "
            f"(limit {float(tol['target_rel_max']):.0e})",
        },
    ]
    for kind in KINDS:
        g = pt[kind]
        checks.append(
            {
                "check": f"Planted truth: a {kind.replace('_', '-')} path is recovered from "
                "simulated defaults",
                "passed": g["max_abs_z"] <= g["limit"] and abs(g["mean_z"]) <= g["mean_limit"],
                "detail": f"largest distance {g['max_abs_z']:.2f} standard errors over "
                f"{g['n_months']} months (limit {g['limit']:.2f}); mean {g['mean_z']:+.2f} "
                f"(limit {g['mean_limit']:.2f})",
            }
        )
    return checks


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rewrite the report from the saved metrics file; computes nothing.",
    )
    args = parser.parse_args()
    cfg = config_from_args(args)
    metrics_path = cfg.path("metrics_dir") / "stage8_volatile_years.json"
    report_path = cfg.path("reports_dir") / "stages" / "08_volatile_years.md"
    if args.report_only:
        saved = read_json(require_file(metrics_path, "Run without --report-only first"))
        logger.info("Wrote %s", write_stage8_report(report_path, saved))
        return

    vcfg = cfg["volatile_years"]
    lcfg = cfg["loss_pricing"]
    past_due = ExitRules.from_config(cfg).past_due_months
    processed = cfg.path("processed_dir")
    external = cfg.path("external_dir")
    loans = pd.read_parquet(
        require_file(processed / HORIZON_FILE, "Run: python scripts/build_horizon_data.py")
    )
    models = joblib.load(
        require_file(cfg.path("models_dir") / HAZARD_FILE, "Run: python scripts/build_survival.py")
    )
    stage5 = pd.read_parquet(
        require_file(processed / LOSS_FILE, "Run: python scripts/build_loss_pricing.py"),
        columns=[LOAN_ID_COLUMN, "lgd", "review_break_even"],
    ).set_index(LOAN_ID_COLUMN)
    curve = monthly_yields(cfg, [*lcfg["funding"]["files"], *vcfg["funding_files"]])
    base_years = (int(vcfg["base_years"][0]), int(vcfg["base_years"][1]))
    hint = "See data/external/SOURCES.md"
    anchor = read_quarterly_series(require_file(external / vcfg["anchor"], hint))
    other = read_quarterly_series(require_file(external / vcfg["sensitivity_anchor"], hint))
    anchor_ratio, anchor_mean = ratio_to_base(anchor, base_years)
    other_ratio, other_mean = ratio_to_base(other, base_years)
    scenarios = [Scenario.from_config(k, v) for k, v in vcfg["scenarios"].items()]

    t0 = time.perf_counter()
    pf = build_portfolio(loans, models, stage5["lgd"], cfg, past_due)
    del loans
    real_first = pf.issue.min()
    logger.info(
        "Portfolio of %s loans issued %s to %s",
        f"{len(pf.principal):,}",
        real_first,
        pf.issue.max(),
    )
    if not any(sc.first_issue == real_first for sc in scenarios):
        raise ValueError(f"No scenario keeps the real first issue month {real_first}.")
    h_b = models["gbm"].hazards(pf.loans, pf.months)
    del models

    # The calm book: hazards unmoved, the funding of the real issue months.
    disc_real, _ = discount_for(pf, real_first, curve, cfg)
    base, _ = book(pf, pf.h_d, disc_real, cfg, past_due)
    stage5_be = pf.loans[LOAN_ID_COLUMN].map(stage5["review_break_even"]).to_numpy()
    both = ~np.isnan(stage5_be) & ~np.isnan(base["break_even"])
    neutral = {
        "hazards_equal": {
            kind: bool(
                np.array_equal(
                    apply_path(
                        pf.h_d, pf.index, np.full(pf.n_cal, NEUTRAL[kind]), kind, pf.correlation
                    ),
                    pf.h_d,
                )
            )
            for kind in KINDS
        },
        "same_missing": bool((np.isnan(stage5_be) == np.isnan(base["break_even"])).all()),
        "n_compared": int(both.sum()),
        "break_even_max_abs_diff": float(np.abs(stage5_be[both] - base["break_even"][both]).max()),
    }
    realised = realised_monthly(pf)

    payload: dict[str, Any] = {
        "settings": {
            "anchor": vcfg["anchor"],
            "sensitivity_anchor": vcfg["sensitivity_anchor"],
            "unemployment": vcfg["unemployment"],
            "base_years": list(base_years),
            "relation_years": [int(y) for y in vcfg["relation_years"]],
            "correlation_pd_months": int(vcfg["correlation_pd_months"]),
            "reference_margin": float(cfg["pricing_game"]["reference_margin"]),
            "servicing_fee": float(lcfg["servicing_fee"]),
            "past_due_months": past_due,
            "tolerance": dict(vcfg["tolerance"]),
            "planted_truth": dict(vcfg["planted_truth"]),
        },
        "portfolio": {
            "n": int(len(pf.principal)),
            "lent": float(pf.principal.sum()),
            "issue_first": str(real_first),
            "issue_last": str(pf.issue.max()),
            "n_calendar_months": pf.n_cal,
            "rate_charged": _amount_mean(pf.rate, pf.principal),
            "lgd_mean": float(pf.lgd.mean()),
            "pd12": {
                "mean": float(pf.pd12.mean()),
                "q05": float(np.quantile(pf.pd12, 0.05)),
                "q95": float(np.quantile(pf.pd12, 0.95)),
            },
            "correlation": {
                "low": float(pf.correlation.min()),
                "median": float(np.median(pf.correlation)),
                "high": float(pf.correlation.max()),
            },
            "realised_default_share": float(pf.defaulted.mean()),
            "realised_gini_calm_pd": gini(pf.defaulted, base["pd_life"]),
            "expected_gini_calm_pd": expected_gini(base["pd_life"], base["pd_life"]),
        },
        "anchors": {
            "anchor": {
                "series": str(anchor.name),
                "base_mean": anchor_mean,
                "first": str(anchor.index[0]),
                "last": str(anchor.index[-1]),
            },
            "sensitivity": {
                "series": str(other.name),
                "base_mean": other_mean,
                "first": str(other.index[0]),
                "last": str(other.index[-1]),
            },
        },
        "neutral": neutral,
    }

    payload["scenarios"] = []
    for sc in scenarios:
        logger.info("Scenario: %s", sc.label)
        payload["scenarios"].append(
            run_scenario(
                pf,
                sc,
                anchor_ratio,
                anchor_mean,
                curve,
                h_b,
                cfg,
                past_due,
                realised if sc.first_issue == real_first else None,
            )
        )
    logger.info("Scenarios done in %.0f s", time.perf_counter() - t0)

    # Sensitivity: the other anchor; 2020 as unemployment implies.
    logger.info("Sensitivity")
    sens = []
    for sc in scenarios:
        ratio = monthly_ratio(other_ratio, sc.first_issue, pf.n_cal)
        sens.append(
            {"name": sc.name, "label": sc.label}
            | scenario_totals(pf, ratio, sc.first_issue, curve, cfg, past_due)
        )
    rel, implied = unemployment_relation(cfg, anchor)
    implied_ratio, implied_mean = ratio_to_base(implied, base_years)
    shock = next(sc for sc in scenarios if sc.name == "shock_2020")
    ratio = monthly_ratio(implied_ratio, shock.first_issue, pf.n_cal)
    rel["implied_base_mean"] = implied_mean
    rel["book"] = scenario_totals(pf, ratio, shock.first_issue, curve, cfg, past_due)
    quarters = pd.period_range(
        shock.first_issue.asfreq("Q"), (shock.first_issue + pf.n_cal - 1).asfreq("Q"), freq="Q"
    )
    rel["quarters"] = [
        {
            "quarter": str(q),
            "observed": float(anchor[q]),
            "implied": float(implied[q]),
            "observed_ratio": float(anchor_ratio[q]),
            "implied_ratio": float(implied_ratio[q]),
        }
        for q in quarters
    ]
    payload["sensitivity"] = {"anchor": sens, "unemployment_2020": rel}

    logger.info("Planted truth")
    payload["planted_truth"] = planted_truth(cfg)
    payload["checks"] = stage8_checks(payload, cfg)
    for c in payload["checks"]:
        logger.info("%s: %s (%s)", "PASS" if c["passed"] else "FAIL", c["check"], c["detail"])
    logger.info("Stage 8 computed in %.0f s", time.perf_counter() - t0)

    write_json(payload, metrics_path)
    logger.info("Wrote %s", write_stage8_report(report_path, read_json(metrics_path)))
    if not all(c["passed"] for c in payload["checks"]):
        raise SystemExit("Stage 8 checks failed.")


if __name__ == "__main__":
    main()

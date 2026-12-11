"""Stage 6: two lenders with different hazard models price the same loans.

Question: what is a better model worth in money when lenders compete?

Reads ``data/processed/loans_horizon.parquet``, the Stage 4 hazard models
(``scripts/build_survival.py``), the Stage 5 LGD of each loan
(``scripts/build_loss_pricing.py``) and the Treasury yields in ``data/external/``.

1. The market: the loans of ``pricing_game.market_splits`` with the term
   ``pricing_game.market_term``, all ended. Lender L prices them with the Stage 4
   multinomial logit, lender B with the Stage 4 boosting; both use the Stage 5 LGD, funding
   curve, servicing fee and past-due rule.
2. Each lender quotes its break-even rate plus a margin; the borrower takes the lower quote
   if it is below the rate LendingClub charged. A lender's profit is the realised value of
   the loans it wins, at the rate it quoted. Payoffs over a grid of margins and the stable
   pairs on it.
3. The winner's curse: what each lender expected of the loans it won, against what they did.
4. Profit against the Gini gap: lender B against weaker copies of itself, against itself, and
   against a lender that knew how every loan would end.
5. On simulated loans: a lender with the true hazards against a noisy copy of them.

Usage (from the repository root):
    python scripts/build_pricing_game.py
    python scripts/build_pricing_game.py --report-only
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

import joblib
import numpy as np
import pandas as pd

from creditiq.cli import base_parser, config_from_args, require_file
from creditiq.config import Config
from creditiq.data.simulator import SimulationSpec, simulate_loans
from creditiq.data.split import SPLIT_COLUMN
from creditiq.data.target import (
    EXIT_DEFAULT,
    EXIT_MATURITY,
    EXIT_MONTH_COLUMN,
    EXIT_OPEN,
    EXIT_PREPAYMENT,
    EXIT_TYPE_COLUMN,
    LOAN_ID_COLUMN,
)
from creditiq.models.artifacts import read_json, write_json
from creditiq.models.evaluate import gini
from creditiq.reporting.stage_reports import write_stage6_report
from creditiq.risk.cashflows import annuity_payment
from creditiq.risk.competition import (
    Game,
    RealisedBook,
    degrade,
    lifetime_pd,
    perfect_foresight_rate,
    play,
    quote,
    shares,
)
from creditiq.risk.funding import loan_yields, maturities, monthly_yields
from creditiq.risk.pricing import LOAN_CHUNK, PricingWeights, break_even_rate, funding_discount
from creditiq.risk.realised import rebuilt_cash_value
from creditiq.survival.hazard import ExitRules, loan_terms
from creditiq.survival.recovery import simulated_horizon_loans

logger = logging.getLogger("build_pricing_game")

HORIZON_FILE = "loans_horizon.parquet"
HAZARD_FILE = "survival/hazard_models.joblib"
LOSS_FILE = "loss_pricing.parquet"
NOISE_STREAM = 600  # random stream of the first weaker copy; copy k uses NOISE_STREAM + k
PLANTED_STREAM = 699


def margin_grid(cfg: Config) -> np.ndarray:
    g = cfg["pricing_game"]["margin_grid"]
    start, stop, step = float(g["start"]), float(g["stop"]), float(g["step"])
    return np.round(start + step * np.arange(int(round((stop - start) / step)) + 1), 10)


@dataclass
class Pricing:
    """What one lender knows: its break-even rate and lifetime PD of every loan."""

    name: str
    label: str
    break_even: np.ndarray
    pd_life: np.ndarray | None


@dataclass
class Market:
    loans: pd.DataFrame
    book: RealisedBook
    principal: np.ndarray
    term: np.ndarray
    reservation: np.ndarray
    defaulted: np.ndarray  # within the term, as in the hazards
    lgd: np.ndarray
    discount: np.ndarray  # months 1 .. term, for pricing
    full_discount: np.ndarray  # months 1 .. the latest exit, for realised values


def make_market(
    loans: pd.DataFrame, curve: pd.DataFrame, lgd: np.ndarray, cfg: Config, months: int
) -> Market:
    """A market of ended loans; ``months`` is the hazards' width."""
    exit_type = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    if (exit_type == EXIT_OPEN).any():
        raise ValueError("A loan of the market is still open.")
    month = loans[EXIT_MONTH_COLUMN].astype("float64").to_numpy()
    term = loan_terms(loans)
    horizon = int(max(months, int(term.max()), np.nanmax(month)))
    disc = funding_discount(loan_yields(loans, curve, cfg), maturities(cfg), horizon)
    return Market(
        loans=loans,
        book=RealisedBook.from_loans(loans, disc, float(cfg["loss_pricing"]["servicing_fee"])),
        principal=loans["funded_amnt"].astype("float64").to_numpy(),
        term=term,
        reservation=loans["int_rate"].astype("float64").to_numpy(),
        defaulted=(exit_type == EXIT_DEFAULT) & (month <= term),
        lgd=np.asarray(lgd, dtype="float64"),
        discount=disc[:, :months],
        full_discount=disc,
    )


class ExpectedValue:
    """Each loan's value at a rate under one lender's hazards (Stage 5 arithmetic); the
    rate-free part is built once, in chunks of loans."""

    def __init__(
        self, h_d: np.ndarray, h_p: np.ndarray, market: Market, cfg: Config, past_due: int
    ) -> None:
        fee = float(cfg["loss_pricing"]["servicing_fee"])
        self.n = len(market.principal)
        self.parts = [
            (
                part,
                PricingWeights.build(
                    h_d[part],
                    h_p[part],
                    market.term[part],
                    market.principal[part],
                    market.lgd[part],
                    market.discount[part],
                    fee,
                    past_due,
                ),
            )
            for part in (slice(s, s + LOAN_CHUNK) for s in range(0, self.n, LOAN_CHUNK))
        ]

    def __call__(self, rate: np.ndarray) -> np.ndarray:
        rate = np.where(np.isfinite(rate), rate, 0.0)
        out = np.empty(self.n)
        for part, weights in self.parts:
            out[part] = weights.npv(rate[part])
        return out


def price(
    name: str,
    label: str,
    h_d: np.ndarray,
    h_p: np.ndarray,
    market: Market,
    cfg: Config,
    past_due: int,
) -> Pricing:
    lcfg = cfg["loss_pricing"]
    be = break_even_rate(
        h_d,
        h_p,
        market.term,
        market.principal,
        market.lgd,
        market.discount,
        float(lcfg["servicing_fee"]),
        past_due,
        high=float(lcfg["max_rate"]),
    )
    return Pricing(name, label, be, lifetime_pd(h_d, h_p))


def game_payload(game: Game, ref: int) -> dict[str, Any]:
    """Payoffs, stable pairs, the pair nearest to stable and the best-reply cycle reached
    from the reference pair."""
    chosen = game.chosen_pair()
    nearest = game.nearest_pair()
    return {
        "profit_a": game.profit_a.tolist(),
        "profit_b": game.profit_b.tolist(),
        "lent_a": game.lent_a.tolist(),
        "lent_b": game.lent_b.tolist(),
        "stable_pairs": [list(p) for p in game.stable_pairs()],
        "chosen": list(chosen) if chosen else None,
        "nearest": list(nearest),
        "nearest_gain": float(game.gains()[nearest]),
        "reply_cycle": [list(p) for p in game.best_reply_cycle((ref, ref))],
    }


def amount_mean(values: np.ndarray, weights: np.ndarray) -> float | None:
    w = np.asarray(weights, dtype="float64")
    return float((np.asarray(values, dtype="float64") * w).sum() / w.sum()) if w.sum() else None


def won_summary(
    market: Market,
    lender: Pricing,
    share: np.ndarray,
    quoted: np.ndarray,
    expected: np.ndarray | None,
) -> dict[str, Any]:
    """The loans a lender wins (``share`` of each): what it expected and what happened."""
    p = market.principal
    lent = share * p
    n = int((share > 0).sum())
    out: dict[str, Any] = {
        "lender": lender.name,
        "label": lender.label,
        "n": n,
        "loans": float(share.sum()),
        "lent": float(lent.sum()),
        "market_share": float(lent.sum() / p.sum()),
    }
    if n == 0:
        return out
    rate = np.where(share > 0, quoted, 0.0)
    realised = market.book.value(rate)
    ratio = float((share * realised).sum() / lent.sum())
    resid = share * (realised - ratio * p)
    se = float(np.sqrt((resid**2).sum() * n / max(n - 1, 1)) / lent.sum())
    out |= {
        "rate_quoted": amount_mean(rate, lent),
        "rate_charged": amount_mean(market.reservation, lent),
        "default_share": float((share * market.defaulted).sum() / share.sum()),
        "pd_expected": (
            float((share * lender.pd_life).sum() / share.sum())
            if lender.pd_life is not None
            else None
        ),
        "value_per_100": 100 * ratio,
        "value_per_100_se": 100 * se,
        "expected_value_per_100": (
            float(100 * (share * expected).sum() / lent.sum()) if expected is not None else None
        ),
    }
    return out


def challenger_row(
    challenger: Pricing,
    rival: Pricing,
    market: Market,
    game: Game,
    ref: int,
    gini_rival: float,
) -> dict[str, Any]:
    """One challenger against lender B: Gini gap, stable pair and the reference pair."""
    chosen = game.chosen_pair()
    g = gini(market.defaulted, challenger.pd_life) if challenger.pd_life is not None else None
    row: dict[str, Any] = {
        "name": challenger.name,
        "label": challenger.label,
        "gini": g,
        "gini_gap": (gini_rival - g) if g is not None else None,
        "pd_mean": float(challenger.pd_life.mean()) if challenger.pd_life is not None else None,
        "n_missing": int(np.isnan(challenger.break_even).sum()),
        "n_stable": len(game.stable_pairs()),
        "chosen": list(chosen) if chosen else None,
        "game": game_payload(game, ref),
    }
    qa = quote(challenger.break_even, game.margins[ref])
    qb = quote(rival.break_even, game.margins[ref])
    sa, sb = shares(qa, qb, market.reservation)
    row["reference"] = {
        "challenger": won_summary(market, challenger, sa, qa, None),
        "rival": won_summary(market, rival, sb, qb, None),
    }
    return row


def build_market(loans: pd.DataFrame, cfg: Config, curve: pd.DataFrame, lgd: pd.Series) -> Market:
    """The real market: loans of the market splits and term, with their Stage 5 LGD."""
    gcfg = cfg["pricing_game"]
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    term = loan_terms(loans)
    sel = np.isin(split, list(gcfg["market_splits"])) & (term == int(gcfg["market_term"]))
    m = loans[sel].reset_index(drop=True)
    loss = m[LOAN_ID_COLUMN].map(lgd).astype("float64").to_numpy()
    if np.isnan(loss).any():
        raise ValueError("A loan of the market has no Stage 5 LGD.")
    return make_market(m, curve, loss, cfg, int(gcfg["market_term"]))


# --- planted truth ------------------------------------------------------------------------


def planted_truth(
    cfg: Config, curve: pd.DataFrame, past_due: int, margins: np.ndarray
) -> dict[str, Any]:
    """A lender with the true hazards against a noisy copy of them, on simulated loans."""
    lcfg = cfg["loss_pricing"]
    gcfg = cfg["pricing_game"]
    pcfg = lcfg["planted_truth"]
    seed = int(cfg["simulator"]["seed"])
    spec = replace(SimulationSpec(), snapshot=str(pcfg["snapshot"]))
    sim = simulate_loans(int(pcfg["n_loans"]), seed=seed, spec=spec)
    loans = simulated_horizon_loans(sim, cfg)
    h_d, h_p = sim.hazard_default, sim.hazard_prepayment
    market = make_market(loans, curve, np.full(len(loans), spec.lgd_mean), cfg, h_d.shape[1])
    sd = float(gcfg["planted_truth"]["noise_sd"])
    h_noisy = degrade(h_d, h_p, sd, np.random.default_rng([seed, PLANTED_STREAM]))
    true = price("true", "True hazards", h_d, h_p, market, cfg, past_due)
    noisy = price("noisy", f"True hazards with noise {sd}", h_noisy, h_p, market, cfg, past_due)
    game = play(market.book, true.break_even, noisy.break_even, market.reservation, margins)

    # Expected profit of the true lender under the true hazards, at every pair of margins.
    value_true = ExpectedValue(h_d, h_p, market, cfg, past_due)
    expected_true = [value_true(quote(true.break_even, m)) for m in margins]
    expected_a = np.zeros_like(game.profit_a)
    for i, mi in enumerate(margins):
        qa = quote(true.break_even, mi)
        for j, mj in enumerate(margins):
            sa, _ = shares(qa, quote(noisy.break_even, mj), market.reservation)
            expected_a[i, j] = float((sa * expected_true[i]).sum())

    ref = game.index(float(gcfg["reference_margin"]))
    qa = quote(true.break_even, margins[ref])
    qb = quote(noisy.break_even, margins[ref])
    sa, sb = shares(qa, qb, market.reservation)
    realised_a = market.book.value(np.where(sa > 0, qa, 0.0))
    diff = sa * (realised_a - expected_true[ref])
    z = float(diff.sum() / np.sqrt((diff**2).sum()))
    noisy_rate = np.where(sb > 0, qb, 0.0)
    noisy_own = ExpectedValue(h_noisy, h_p, market, cfg, past_due)(noisy_rate)
    noisy_true = value_true(noisy_rate)
    return {
        "n_loans": int(len(loans)),
        "seed": seed,
        "snapshot": str(pcfg["snapshot"]),
        "noise_sd": sd,
        "lent": float(market.principal.sum()),
        "gini_true": gini(market.defaulted, true.pd_life),
        "gini_noisy": gini(market.defaulted, noisy.pd_life),
        "pd_mean_true": float(true.pd_life.mean()),
        "pd_mean_noisy": float(noisy.pd_life.mean()),
        "expected_min": float(expected_a.min()),
        "expected_min_pair": [
            int(v) for v in np.unravel_index(expected_a.argmin(), expected_a.shape)
        ],
        "reference_margin": float(margins[ref]),
        "true": won_summary(market, true, sa, qa, expected_true[ref]),
        "noisy": won_summary(market, noisy, sb, qb, noisy_own),
        "true_profit_realised": float((sa * realised_a).sum()),
        "true_profit_expected": float((sa * expected_true[ref]).sum()),
        "true_z": z,
        "noisy_expected_true_hazards_per_100": float(
            100 * (sb * noisy_true).sum() / (sb * market.principal).sum()
        ),
        "game": game_payload(game, ref),
    }


# --- main -------------------------------------------------------------------------------------


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rewrite the report from the saved metrics file; computes nothing.",
    )
    args = parser.parse_args()
    cfg = config_from_args(args)
    metrics_path = cfg.path("metrics_dir") / "stage6_pricing_game.json"
    report_path = cfg.path("reports_dir") / "stages" / "06_pricing_game.md"
    if args.report_only:
        saved = read_json(require_file(metrics_path, "Run without --report-only first"))
        logger.info("Wrote %s", write_stage6_report(report_path, saved))
        return

    gcfg = cfg["pricing_game"]
    lcfg = cfg["loss_pricing"]
    tol = gcfg["tolerance"]
    past_due = ExitRules.from_config(cfg).past_due_months
    processed = cfg.path("processed_dir")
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
    curve = monthly_yields(cfg)
    margins = margin_grid(cfg)
    market = build_market(loans, cfg, curve, stage5["lgd"])
    n_months = int(market.term.max())
    p = market.principal
    exit_type = market.loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    exit_month = market.loans[EXIT_MONTH_COLUMN].astype("float64").to_numpy()
    fee = float(lcfg["servicing_fee"])

    payload: dict[str, Any] = {
        "settings": {
            "market_term": int(gcfg["market_term"]),
            "market_splits": list(gcfg["market_splits"]),
            "margins": [float(m) for m in margins],
            "report_margins": [float(m) for m in gcfg["report_margins"]],
            "reference_margin": float(gcfg["reference_margin"]),
            "noise_sd": [float(s) for s in gcfg["noise_sd"]],
            "servicing_fee": fee,
            "max_rate": float(lcfg["max_rate"]),
            "past_due_months": past_due,
            "tolerance": dict(tol),
        },
        "market": {
            "n": int(len(p)),
            "lent": float(p.sum()),
            "issue_first": str(market.loans[cfg["split"]["date_column"]].min())[:7],
            "issue_last": str(market.loans[cfg["split"]["date_column"]].max())[:7],
            "n_default": int(market.defaulted.sum()),
            "n_default_after_term": int(
                ((exit_type == EXIT_DEFAULT) & (exit_month > market.term)).sum()
            ),
            "n_prepayment": int((exit_type == EXIT_PREPAYMENT).sum()),
            "n_maturity": int((exit_type == EXIT_MATURITY).sum()),
            "rate_charged": amount_mean(market.reservation, p),
            "lgd_mean": float(market.lgd.mean()),
        },
    }

    # Lenders L and B.
    logger.info("Hazards and break-even rates of %s loans", f"{len(p):,}")
    hazards = {
        "mnl": models["mnl"].hazards(market.loans, max_month=n_months),
        "gbm": models["gbm"].hazards(market.loans, n_months),
    }
    lender_l = price("mnl", "Lender L (multinomial logit)", *hazards["mnl"], market, cfg, past_due)
    lender_b = price("gbm", "Lender B (boosting)", *hazards["gbm"], market, cfg, past_due)
    stage5_be = market.loans[LOAN_ID_COLUMN].map(stage5["review_break_even"]).to_numpy()
    both = ~np.isnan(stage5_be) & ~np.isnan(lender_l.break_even)
    same_missing = bool((np.isnan(stage5_be) == np.isnan(lender_l.break_even)).all())
    be_gap = float(np.abs(stage5_be[both] - lender_l.break_even[both]).max())
    gini_b = gini(market.defaulted, lender_b.pd_life)
    payload["lenders"] = {
        lender.name: {
            "label": lender.label,
            "gini": gini(market.defaulted, lender.pd_life),
            "pd_mean": float(lender.pd_life.mean()),
            "break_even": amount_mean(np.nan_to_num(lender.break_even), p),
            "n_missing": int(np.isnan(lender.break_even).sum()),
            "share_cheaper": float(
                (
                    np.nan_to_num(lender.break_even, nan=np.inf)
                    < np.nan_to_num(other.break_even, nan=np.inf)
                ).mean()
            ),
        }
        for lender, other in ((lender_l, lender_b), (lender_b, lender_l))
    }
    payload["market"]["default_share"] = float(market.defaulted.mean())

    # Value at the rate charged against Stage 5's rebuilt cash.
    at_charged = market.book.value(market.reservation)
    stage5_value = (1.0 - fee) * rebuilt_cash_value(market.loans, market.full_discount) - p
    gap = at_charged - stage5_value
    # Stage 5 uses the file's instalment, the game the schedule at the rate; they differ
    # where the file's instalment is not the schedule of the loan's own rate and amount.
    schedule = annuity_payment(p, market.reservation / 12.0, market.term)
    instalment_off = np.abs(market.loans["installment"].astype("float64").to_numpy() - schedule)
    payload["value_check"] = {
        "total_rel_gap": float(abs(gap.sum()) / p.sum()),
        "max_loan_rel_gap": float(np.max(np.abs(gap) / p)),
        "p99_loan_rel_gap": float(np.quantile(np.abs(gap) / p, 0.99)),
        "n_loan_gap_above_1pct": int((np.abs(gap) / p > 0.01).sum()),
        "n_instalment_off": int((instalment_off > 1.0).sum()),
        "value_per_100_at_charged": float(100 * at_charged.sum() / p.sum()),
    }

    # The main game, and lender B against itself and against perfect foresight.
    logger.info("Games over %d x %d margins", len(margins), len(margins))
    main_game = play(
        market.book, lender_l.break_even, lender_b.break_even, market.reservation, margins
    )
    ref = main_game.index(float(gcfg["reference_margin"]))
    rows = [challenger_row(lender_l, lender_b, market, main_game, ref, gini_b)]
    self_game = play(
        market.book, lender_b.break_even, lender_b.break_even, market.reservation, margins
    )
    twin = Pricing(
        "gbm_twin", "Lender B's twin (the same model)", lender_b.break_even, lender_b.pd_life
    )
    rows.append(challenger_row(twin, lender_b, market, self_game, ref, gini_b))

    for k, sd in enumerate(gcfg["noise_sd"]):
        logger.info("Weaker copy of lender B, noise %.2f", float(sd))
        rng = np.random.default_rng([cfg.seed, NOISE_STREAM + k])
        h_copy = degrade(hazards["gbm"][0], hazards["gbm"][1], float(sd), rng)
        copy = price(
            f"copy_{sd}",
            f"Lender B with noise {sd}",
            h_copy,
            hazards["gbm"][1],
            market,
            cfg,
            past_due,
        )
        del h_copy
        game = play(market.book, copy.break_even, lender_b.break_even, market.reservation, margins)
        rows.append(challenger_row(copy, lender_b, market, game, ref, gini_b))

    logger.info("Perfect foresight")
    foresight = Pricing(
        "foresight",
        "Perfect foresight",
        perfect_foresight_rate(market.book, float(lcfg["max_rate"])),
        None,
    )
    pf_game = play(
        market.book, foresight.break_even, lender_b.break_even, market.reservation, margins
    )
    rows.append(challenger_row(foresight, lender_b, market, pf_game, ref, gini_b))
    payload["challengers"] = rows

    # The winner's curse in the main game. "alone": the lender at the reference margin with
    # no rival, so any gap between expected and realised value is its error on these loans;
    # "reference": both at the reference margin; "nearest": the pair nearest to stable.
    logger.info("Winner's curse")
    absent = np.full(len(p), np.inf)
    conditions: list[tuple[str, int | None, int | None]] = [
        ("alone", ref, None),
        ("alone", None, ref),
        ("reference", ref, ref),
    ]
    nearest = main_game.nearest_pair()
    if nearest != (ref, ref):
        conditions.append(("nearest", *nearest))
    curse = []
    for lender in (lender_l, lender_b):
        own = ExpectedValue(*hazards[lender.name], market, cfg, past_due)
        for kind, i, j in conditions:
            if (i is None and lender is lender_l) or (j is None and lender is lender_b):
                continue  # this lender is the absent one
            qa = absent if i is None else quote(lender_l.break_even, margins[i])
            qb = absent if j is None else quote(lender_b.break_even, margins[j])
            sa, sb = shares(qa, qb, market.reservation)
            share, q = (sa, qa) if lender is lender_l else (sb, qb)
            curse.append(
                {
                    "condition": kind,
                    "margins": [
                        None if i is None else float(margins[i]),
                        None if j is None else float(margins[j]),
                    ],
                }
                | won_summary(market, lender, share, q, own(np.where(share > 0, q, 0.0)))
            )
        del own
    payload["winners_curse"] = curse

    logger.info("Planted truth")
    payload["planted_truth"] = planted_truth(cfg, curve, past_due, margins)

    # --- checks --------------------------------------------------------------------------
    pt = payload["planted_truth"]
    self_gap = float(np.abs(self_game.profit_a - self_game.profit_b.T).max())
    pf_min = float(pf_game.profit_a.min())
    checks = [
        {
            "check": f"Every {gcfg['market_term']}-month loan of the market has ended",
            "passed": True,
            "detail": f"{len(p):,} loans, none open",
        },
        {
            "check": "Lender L's break-even rates equal those of Stage 5",
            "passed": same_missing and be_gap <= float(tol["break_even_abs_max"]),
            "detail": f"largest difference {be_gap:.1e}"
            + ("" if same_missing else "; missing rates differ"),
        },
        {
            "check": "At the rate charged, the realised value equals Stage 5's value of the "
            "rebuilt cash",
            "passed": payload["value_check"]["total_rel_gap"] <= float(tol["value_rel_max"]),
            "detail": f"total gap {payload['value_check']['total_rel_gap']:.1e} of the amount lent "
            f"(limit {float(tol['value_rel_max'])}); largest for one loan "
            f"{payload['value_check']['max_loan_rel_gap']:.1e}",
        },
        {
            "check": "Two lenders with the same model earn the same profit at mirrored margins",
            "passed": self_gap <= 1e-9 * float(p.sum()),
            "detail": f"largest difference {self_gap:.1e}",
        },
        {
            "check": "A lender with perfect foresight never loses, whatever the margins",
            "passed": pf_min >= 0.0,
            "detail": f"lowest profit {pf_min:,.0f}",
        },
        {
            "check": "Simulated loans: the lender with the true hazards expects no loss at any "
            "pair of margins",
            "passed": pt["expected_min"] >= -1e-9 * pt["lent"],
            "detail": f"lowest expected profit {pt['expected_min']:,.2f}",
        },
        {
            "check": "Simulated loans: its realised profit matches the expected profit",
            "passed": abs(pt["true_z"]) <= float(tol["z_max"]),
            "detail": f"z = {pt['true_z']:+.2f} (limit {float(tol['z_max'])})",
        },
    ]
    payload["checks"] = checks
    for c in checks:
        logger.info("%s: %s (%s)", "PASS" if c["passed"] else "FAIL", c["check"], c["detail"])
    write_json(payload, metrics_path)
    logger.info("Wrote %s", write_stage6_report(report_path, read_json(metrics_path)))
    if not all(c["passed"] for c in checks):
        raise SystemExit("Stage 6 checks failed.")


if __name__ == "__main__":
    main()

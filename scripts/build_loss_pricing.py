"""Stage 5: loss given default, expected loss, break-even rate and cash flows.

Reads ``data/processed/loans_horizon.parquet`` (``scripts/build_horizon_data.py``), the
Stage 4 hazard model (``scripts/build_survival.py``) and the Treasury yields in
``data/external/``.

1. LGD and exposure at default on charged-off loans; three LGD models compared out of time.
2. Expected cash flows and expected loss of every loan from the Stage 4 logit's hazards. The
   cash rebuilt from each loan's actual exit is compared with what the file records, and
   expected loss and cash with the realised ones by issue quarter.
3. Break-even rate of the 2014 loans against the rate charged, by grade; the cash-flow
   profile, weighted-average life and duration, with a prepayment sensitivity. The 36-month
   loans of 2014 have all ended: their realised defaults and value, on the same funding
   curve and after the same fee, are set against the expected ones by grade.
4. The same arithmetic on simulated loans with planted hazards and LGD.

Usage (from the repository root):
    python scripts/build_loss_pricing.py
    python scripts/build_loss_pricing.py --report-only
"""

from __future__ import annotations

import logging
from dataclasses import replace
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
from creditiq.features.build_features import resolve_feature_spec
from creditiq.models.artifacts import read_json, write_json
from creditiq.reporting.stage_reports import write_stage5_report
from creditiq.risk.cashflows import (
    annuity_payment,
    balance_schedule,
    expected_cash_flows,
    macaulay_duration,
    weighted_average_life,
)
from creditiq.risk.expected_loss import expected_exposure_share, expected_loss
from creditiq.risk.funding import loan_yields, monthly_yields
from creditiq.risk.lgd import (
    LGD_LABELS,
    LGD_MODELS,
    choose_lgd_model,
    fit_lgd_models,
    r_squared,
    realised_loss,
)
from creditiq.risk.pricing import PricingWeights, break_even_rate, funding_discount
from creditiq.risk.realised import (
    monthly_rate,
    realised_loss_amount,
    rebuilt_cash,
    rebuilt_cash_value,
    recorded_cash,
)
from creditiq.survival.hazard import ExitRules, HazardMNL, loan_terms
from creditiq.survival.recovery import simulated_horizon_loans

logger = logging.getLogger("build_loss_pricing")

HORIZON_FILE = "loans_horizon.parquet"
HAZARD_FILE = "survival/hazard_models.joblib"
OUT_FILE = "loss_pricing.parquet"
LOAN_CHUNK = 20_000
CENT_REL = 1e-4  # simulated cash is rounded to the cent; rebuilt cash must agree within this
EAD_GAP_REPORTED = 0.05  # schedule exposure gaps above this share of the amount lent are counted


# --- 1. LGD and EAD --------------------------------------------------------------------------


def lgd_section(loans: pd.DataFrame, cfg: Config) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    """Realised LGD, the three LGD models and the chosen one."""
    lcfg = cfg["loss_pricing"]
    spec = resolve_feature_spec(cfg.raw, lcfg["feature_set"])
    clip = [float(v) for v in lcfg["lgd"]["clip"]]
    real = realised_loss(loans)
    defaults = loans.loc[real.index]
    split = defaults[SPLIT_COLUMN].astype("string").to_numpy()
    y = real["lgd"].clip(*clip).to_numpy()
    fit_mask = split == "train"
    eval_mask = np.isin(split, list(lcfg["review_splits"]))
    models, ftest = fit_lgd_models(
        defaults[fit_mask],
        y[fit_mask],
        spec,
        str(lcfg["lgd"]["segment"]),
        clip,
        list(cfg["survival"]["clip_quantiles"]),
        float(lcfg["lgd"]["collinear_share"]),
    )
    reference = float(y[fit_mask].mean())
    r2 = {
        name: r_squared(y[eval_mask], models[name].predict(defaults[eval_mask]), reference)
        for name in LGD_MODELS
    }
    r2_train = {
        name: r_squared(y[fit_mask], models[name].predict(defaults[fit_mask]), reference)
        for name in LGD_MODELS
    }
    chosen = choose_lgd_model(r2, float(lcfg["lgd"]["r2_tolerance"]))

    term = loan_terms(defaults)
    issue = defaults[cfg["split"]["date_column"]]
    # Calendar year of the default month (issue month plus months to default).
    year = (
        issue.dt.year.to_numpy() * 12
        + issue.dt.month.to_numpy()
        - 1
        + defaults[EXIT_MONTH_COLUMN].astype("int64").to_numpy()
    ) // 12

    def group_rows(keys: np.ndarray, label: str) -> list[dict[str, Any]]:
        rows = []
        for k in sorted(np.unique(keys)):
            sel = keys == k
            rows.append(
                {
                    label: str(k),
                    "n": int(sel.sum()),
                    "lgd_mean": float(y[sel].mean()),
                    "no_recovery_share": float((y[sel] >= 1.0).mean()),
                    "ead_share_mean": float(real["ead_share"].to_numpy()[sel].mean()),
                }
            )
        return rows

    # The exposure the schedule leaves after the payments counted in Stage 0.
    sched = balance_schedule(
        defaults["funded_amnt"].astype("float64").to_numpy(),
        monthly_rate(defaults),
        term,
        int(term.max()),
    )
    paid = defaults["payments_made"].astype("int64").to_numpy()
    sched_ead = sched[np.arange(len(defaults)), paid]
    gap = (sched_ead - real["ead"].to_numpy()) / defaults["funded_amnt"].astype("float64")
    payload = {
        "n_defaults": int(len(real)),
        "n_train": int(fit_mask.sum()),
        "n_eval": int(eval_mask.sum()),
        "lgd_mean_raw": float(real["lgd"].mean()),
        "lgd_median_raw": float(real["lgd"].median()),
        "n_below_zero": int((real["lgd"] < clip[0]).sum()),
        "n_above_one": int((real["lgd"] > clip[1]).sum()),
        "lgd_mean": float(y.mean()),
        "lgd_mean_train": reference,
        "lgd_mean_eval": float(y[eval_mask].mean()),
        "no_recovery_share": float((y >= 1.0).mean()),
        "ead_share_mean": float(real["ead_share"].mean()),
        "ead_share_by_term": {
            str(t): float(real["ead_share"].to_numpy()[term == t].mean()) for t in np.unique(term)
        },
        "schedule_ead_gap_mean_abs": float(np.abs(gap).mean()),
        "schedule_ead_gap_max_abs": float(np.abs(gap).max()),
        "schedule_ead_gap_cut": EAD_GAP_REPORTED,
        "schedule_ead_gap_n_above": int((np.abs(gap) > EAD_GAP_REPORTED).sum()),
        # The schedule leaves more owed than was: principal repaid ahead of the schedule.
        "schedule_ead_gap_n_above_ahead": int((gap > EAD_GAP_REPORTED).sum()),
        "by_grade": group_rows(defaults["grade"].astype("string").to_numpy(), "grade"),
        "by_term": group_rows(term, "term"),
        "by_default_year": group_rows(year, "year"),
        "models": [
            {
                "model": name,
                "label": LGD_LABELS[name],
                "r2_train": r2_train[name],
                "r2_out_of_time": r2[name],
            }
            for name in LGD_MODELS
        ],
        "chosen": chosen,
        "f_test": ftest,
        "segment_means": models["segments"].segment_means,
    }
    lgd_all = models[chosen].predict(loans)
    real_out = real.assign(lgd_clipped=y)
    return lgd_all, payload, real_out


# --- 2. expected and rebuilt cash flows ------------------------------------------------------


def loan_summaries(
    model: HazardMNL,
    loans: pd.DataFrame,
    lgd: np.ndarray,
    past_due: int,
    profile_mask: np.ndarray,
    profile_months: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Per loan: expected cash, loss, PD, exposure share, life and duration; and the summed
    monthly cash flows of the loans in ``profile_mask``, by term."""
    term_all = loan_terms(loans)
    rows = []
    profile: dict[str, np.ndarray] = {}
    for start in range(0, len(loans), LOAN_CHUNK):
        part = loans.iloc[start : start + LOAN_CHUNK]
        h_d, h_p = model.hazards(part, max_month=profile_months)
        term = term_all[start : start + LOAN_CHUNK]
        p = part["funded_amnt"].astype("float64").to_numpy()
        i = monthly_rate(part)
        loss = lgd[start : start + LOAN_CHUNK]
        flows = expected_cash_flows(h_d, h_p, term, p, i, loss, past_due)
        rows.append(
            pd.DataFrame(
                {
                    "expected_cash": flows.total.sum(axis=1),
                    "el_12m": expected_loss(flows, loss, 12),
                    "el_life": expected_loss(flows, loss),
                    "pd_life": flows.defaults.sum(axis=1),
                    "ead_share_given_default": expected_exposure_share(flows, p),
                    "wal_years": weighted_average_life(flows),
                    "duration_years": macaulay_duration(flows, i),
                }
            )
        )
        sel = profile_mask[start : start + LOAN_CHUNK]
        for t in np.unique(term[sel]):
            pick = sel & (term == t)
            key = str(int(t))
            parts = {
                "principal": np.full(profile_months, p[pick].sum()),
                "instalment": flows.instalment[pick].sum(axis=0),
                "prepayment": flows.prepayment[pick].sum(axis=0),
                "recovery": flows.recovery[pick].sum(axis=0),
                "exposure_at_default": flows.exposure_at_default[pick].sum(axis=0),
            }
            for name, values in parts.items():
                full = f"{key}_{name}"
                profile[full] = profile.get(full, 0.0) + values
    return pd.concat(rows, ignore_index=True), profile


def quarter_table(
    loans: pd.DataFrame,
    summary: pd.DataFrame,
    rebuilt: np.ndarray,
    recorded: np.ndarray,
    cfg: Config,
) -> list[dict[str, Any]]:
    """By issue quarter: expected against realised loss (all loans) and cash (36-month loans)."""
    quarter = loans[cfg["split"]["date_column"]].dt.to_period("Q").astype(str).to_numpy()
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    term = loan_terms(loans)
    funded = loans["funded_amnt"].astype("float64").to_numpy()
    loss = realised_loss_amount(loans)
    rows = []
    for q in sorted(np.unique(quarter)):
        sel = quarter == q
        short = sel & (term == term.min())
        rows.append(
            {
                "quarter": q,
                "split": str(split[sel][0]),
                "n": int(sel.sum()),
                "funded": float(funded[sel].sum()),
                "realised_loss": float(loss[sel].sum()),
                "expected_loss": float(summary.loc[sel, "el_life"].sum()),
                "loss_ratio": float(loss[sel].sum() / summary.loc[sel, "el_life"].sum()),
                "n_short": int(short.sum()),
                "recorded_cash_short": float(recorded[short].sum()),
                "rebuilt_cash_short": float(rebuilt[short].sum()),
                "expected_cash_short": float(summary.loc[short, "expected_cash"].sum()),
                "funded_short": float(funded[short].sum()),
            }
        )
    return rows


# --- 3. pricing ---------------------------------------------------------------------------


def pricing(
    model: HazardMNL,
    loans: pd.DataFrame,
    lgd: np.ndarray,
    curve: pd.DataFrame,
    cfg: Config,
    past_due: int,
) -> pd.DataFrame:
    """Break-even rates of ``loans``: as fitted, without default, and with prepayment scaled."""
    lcfg = cfg["loss_pricing"]
    fee = float(lcfg["servicing_fee"])
    high = float(lcfg["max_rate"])
    maturities = [int(m) for m in lcfg["funding"]["maturities"]]
    out: dict[str, list[np.ndarray]] = {}
    term_all = loan_terms(loans)
    months = int(term_all.max())
    for start in range(0, len(loans), LOAN_CHUNK):
        part = loans.iloc[start : start + LOAN_CHUNK]
        term = term_all[start : start + LOAN_CHUNK]
        p = part["funded_amnt"].astype("float64").to_numpy()
        loss = lgd[start : start + LOAN_CHUNK]
        h_d, h_p = model.hazards(part, max_month=months)
        disc = funding_discount(loan_yields(part, curve, cfg), maturities, months)
        charged = part["int_rate"].astype("float64").to_numpy()
        cases = {"break_even": (h_d, h_p), "break_even_no_default": (np.zeros_like(h_d), h_p)}
        for scale in lcfg["prepayment_scale"]:
            scaled = h_p * float(scale)
            if (h_d + scaled).max() >= 1.0:
                raise ValueError(f"Prepayment scaled by {scale} leaves no room for survival.")
            cases[f"break_even_prepay_x{scale}"] = (h_d, scaled)
        for name, (hd, hp) in cases.items():
            out.setdefault(name, []).append(
                break_even_rate(hd, hp, term, p, loss, disc, fee, past_due, high=high)
            )
        weights = PricingWeights.build(h_d, h_p, term, p, loss, disc, fee, past_due)
        out.setdefault("npv_per_100_at_charged", []).append(100 * weights.npv(charged) / p)
        flows = expected_cash_flows(h_d, h_p, term, p, charged / 12.0, loss, past_due)
        out.setdefault("wal_years", []).append(weighted_average_life(flows))
        for scale in lcfg["prepayment_scale"]:
            scaled = expected_cash_flows(
                h_d, h_p * float(scale), term, p, charged / 12.0, loss, past_due
            )
            out.setdefault(f"wal_years_prepay_x{scale}", []).append(weighted_average_life(scaled))
            out.setdefault(f"duration_years_prepay_x{scale}", []).append(
                macaulay_duration(scaled, charged / 12.0)
            )
        out.setdefault("funding_3y", []).append(loan_yields(part, curve, cfg)[:, 2])
    return pd.DataFrame({k: np.concatenate(v) for k, v in out.items()}, index=loans.index)


def amount_mean(values: Any, funded: np.ndarray) -> float:
    """Mean weighted by amount lent; loans without a value (NaN) are left out."""
    v = np.asarray(values, dtype="float64")
    w = np.asarray(funded, dtype="float64")
    ok = ~np.isnan(v)
    return float((v[ok] * w[ok]).sum() / w[ok].sum())


def grade_review(loans: pd.DataFrame, priced: pd.DataFrame, summary: pd.DataFrame) -> list[dict]:
    """By grade: the rate charged against the break-even rate and its parts.

    Rates, values and losses weight loans by amount lent; the PD is a share of loans.
    """
    grade = loans["grade"].astype("string").to_numpy()
    funded = loans["funded_amnt"].astype("float64").to_numpy()
    rate = loans["int_rate"].astype("float64").to_numpy()
    rows = []
    for g in sorted(np.unique(grade)):
        sel = grade == g
        f = funded[sel]
        be = priced.loc[sel, "break_even"].to_numpy()
        rows.append(
            {
                "grade": str(g),
                "n": int(sel.sum()),
                "rate_charged": amount_mean(rate[sel], f),
                "break_even": amount_mean(be, f),
                "break_even_no_default": amount_mean(
                    priced.loc[sel, "break_even_no_default"].to_numpy(), f
                ),
                "margin": amount_mean(rate[sel] - be, f),
                "share_below_break_even": float((rate[sel] < be).mean()),
                "n_missing": int(np.isnan(be).sum()),
                "npv_per_100": amount_mean(priced.loc[sel, "npv_per_100_at_charged"], f),
                "pd_life": float(summary.loc[sel, "pd_life"].mean()),
                "el_life_per_100": float(100 * summary.loc[sel, "el_life"].sum() / f.sum()),
            }
        )
    return rows


def realised_by_grade(
    loans: pd.DataFrame,
    summary: pd.DataFrame,
    priced: pd.DataFrame,
    recorded: np.ndarray,
    value: np.ndarray,
    fee: float,
) -> list[dict[str, Any]]:
    """By grade, for loans that have ended: defaults, cash and value, realised and expected.

    ``value`` is the present value of each loan's rebuilt cash on its funding curve, before
    the fee. The realised value per 100 lent is ``100 ((1 - fee) value - P) / P`` weighted by
    amount lent, as the expected value at the rate charged is; its standard error is that of
    a ratio of sums over loans. A default counts if it came within the term, as in the
    hazards.
    """
    grade = loans["grade"].astype("string").to_numpy()
    funded = loans["funded_amnt"].astype("float64").to_numpy()
    rate = loans["int_rate"].astype("float64").to_numpy()
    term = loan_terms(loans)
    exit_type = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    month = loans[EXIT_MONTH_COLUMN].astype("float64").to_numpy()
    defaulted = (exit_type == EXIT_DEFAULT) & (month <= term)
    gain = (1.0 - fee) * np.asarray(value, dtype="float64") - funded
    expected_gain = priced["npv_per_100_at_charged"].to_numpy() * funded / 100.0
    rows = []
    for g in sorted(np.unique(grade)):
        sel = grade == g
        n = int(sel.sum())
        total = funded[sel].sum()
        ratio = gain[sel].sum() / total
        resid = gain[sel] - ratio * funded[sel]
        se = np.sqrt((resid**2).sum() * n / max(n - 1, 1)) / total
        rows.append(
            {
                "grade": str(g),
                "n": n,
                "rate_charged": amount_mean(rate[sel], funded[sel]),
                "default_share": float(defaulted[sel].mean()),
                "pd_life": float(summary.loc[sel, "pd_life"].mean()),
                "recorded_multiple": float(recorded[sel].sum() / total),
                "expected_multiple": float(summary.loc[sel, "expected_cash"].sum() / total),
                "value_per_100": float(100 * ratio),
                "value_per_100_se": float(100 * se),
                "expected_value_per_100": float(100 * expected_gain[sel].sum() / total),
            }
        )
    return rows


# --- 4. planted truth ----------------------------------------------------------------------


def planted_truth(cfg: Config, curve: pd.DataFrame, past_due: int) -> dict[str, Any]:
    """Expected cash, loss and value from the planted hazards and LGD against simulated
    outcomes."""
    lcfg = cfg["loss_pricing"]
    pcfg = lcfg["planted_truth"]
    spec = replace(SimulationSpec(), snapshot=str(pcfg["snapshot"]))
    sim = simulate_loans(int(pcfg["n_loans"]), seed=int(cfg["simulator"]["seed"]), spec=spec)
    loans = simulated_horizon_loans(sim, cfg)
    open_left = int((loans[EXIT_TYPE_COLUMN].astype("string") == EXIT_OPEN).sum())
    term = loan_terms(loans)
    p = loans["funded_amnt"].astype("float64").to_numpy()
    i = monthly_rate(loans)
    planted_lgd = spec.lgd_mean
    flows = expected_cash_flows(
        sim.hazard_default, sim.hazard_prepayment, term, p, i, planted_lgd, past_due
    )
    recorded = recorded_cash(loans)
    rebuilt = rebuilt_cash(loans)
    loss = realised_loss_amount(loans)
    # Value at the rate charged on the Treasury curve of the issue month, after the fee.
    fee = float(lcfg["servicing_fee"])
    months = sim.hazard_default.shape[1]
    horizon = max(months, int(np.nanmax(loans[EXIT_MONTH_COLUMN].astype("float64"))))
    disc = funding_discount(
        loan_yields(loans, curve, cfg), [int(m) for m in lcfg["funding"]["maturities"]], horizon
    )
    weights = PricingWeights.build(
        sim.hazard_default,
        sim.hazard_prepayment,
        term,
        p,
        planted_lgd,
        disc[:, :months],
        fee,
        past_due,
    )
    value_expected = weights.npv(loans["int_rate"].astype("float64").to_numpy())
    value_realised = (1.0 - fee) * rebuilt_cash_value(loans, disc) - p
    out: dict[str, Any] = {
        "n_loans": int(len(loans)),
        "seed": int(cfg["simulator"]["seed"]),
        "snapshot": str(pcfg["snapshot"]),
        "open_left": open_left,
        "planted_lgd_mean": float(planted_lgd),
        "rebuilt_max_rel_gap": float(np.max(np.abs(rebuilt - recorded) / p)),
        "rows": [],
    }
    for name, expected, realised in (
        ("Cash paid, per unit lent", flows.total.sum(axis=1), recorded),
        ("Loss, per unit lent", expected_loss(flows, planted_lgd), loss),
        (
            "Loss in the first 12 months, per unit lent",
            expected_loss(flows, planted_lgd, 12),
            realised_loss_amount(loans, 12),
        ),
        (
            "Value above the amount lent at the rate charged, per unit lent",
            value_expected,
            value_realised,
        ),
    ):
        diff = (realised - expected) / p
        se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        out["rows"].append(
            {
                "quantity": name,
                "expected": float((expected / p).mean()),
                "realised": float((realised / p).mean()),
                "se": se,
                "z": float(diff.mean() / se),
            }
        )
    return out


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
    metrics_path = cfg.path("metrics_dir") / "stage5_loss_pricing.json"
    report_path = cfg.path("reports_dir") / "stages" / "05_loss_pricing.md"
    if args.report_only:
        saved = read_json(require_file(metrics_path, "Run without --report-only first"))
        logger.info("Wrote %s", write_stage5_report(report_path, saved))
        return

    lcfg = cfg["loss_pricing"]
    past_due = ExitRules.from_config(cfg).past_due_months
    processed = cfg.path("processed_dir")
    loans = pd.read_parquet(
        require_file(processed / HORIZON_FILE, "Run: python scripts/build_horizon_data.py")
    )
    hazard_path = require_file(
        cfg.path("models_dir") / HAZARD_FILE, "Run: python scripts/build_survival.py"
    )
    model: HazardMNL = joblib.load(hazard_path)["mnl"]
    curve = monthly_yields(cfg)
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    review = np.isin(split, list(lcfg["review_splits"]))
    term = loan_terms(loans)
    months = int(term.max())

    payload: dict[str, Any] = {
        "settings": {
            "servicing_fee": float(lcfg["servicing_fee"]),
            "past_due_months": past_due,
            "review_splits": list(lcfg["review_splits"]),
            "prepayment_scale": [float(s) for s in lcfg["prepayment_scale"]],
            "lgd_clip": [float(v) for v in lcfg["lgd"]["clip"]],
            "lgd_segment": str(lcfg["lgd"]["segment"]),
            "r2_tolerance": float(lcfg["lgd"]["r2_tolerance"]),
            "tolerance": dict(lcfg["tolerance"]),
            "funding_columns": list(lcfg["funding"]["columns"]),
            "report_months": [int(m) for m in cfg["survival"]["report_months"]],
        },
        "n_loans": int(len(loans)),
        "n_review": int(review.sum()),
    }

    # Data identities the cash-flow arithmetic rests on.
    p = loans["funded_amnt"].astype("float64").to_numpy()
    a = annuity_payment(p, monthly_rate(loans), term)
    inst_gap = np.abs(a / loans["installment"].astype("float64").to_numpy() - 1)
    parts = loans[["total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries"]].sum(
        axis=1
    )
    pymnt_gap = np.abs(loans["total_pymnt"].astype("float64") - parts).to_numpy()
    payload["identities"] = {
        "instalment_median_rel_gap": float(np.median(inst_gap)),
        "instalment_share_within_half_pct": float((inst_gap <= 0.005).mean()),
        "total_pymnt_max_gap": float(pymnt_gap.max()),
    }

    curve_out = curve.copy()
    curve_out.index = curve_out.index.astype(str)
    payload["funding_curve"] = {
        "maturities": [int(c) for c in curve.columns],
        "by_quarter": [
            {"quarter": str(q), **{str(c): float(v) for c, v in row.items()}}
            for q, row in curve.groupby(curve.index.asfreq("Q")).mean().iterrows()
        ],
    }

    logger.info("LGD and EAD")
    lgd_all, payload["lgd"], _ = lgd_section(loans, cfg)

    logger.info("Expected cash flows of %s loans", f"{len(loans):,}")
    summary, profile = loan_summaries(model, loans, lgd_all, past_due, review, months)
    rebuilt = rebuilt_cash(loans)
    recorded = recorded_cash(loans)
    train = split == "train"
    payload["rebuild"] = {
        split_name: {
            "n": int(sel.sum()),
            "rebuilt": float(rebuilt[sel].sum()),
            "recorded": float(recorded[sel].sum()),
            "ratio": float(rebuilt[sel].sum() / recorded[sel].sum()),
        }
        for split_name, sel in [("train", train), ("review", review), ("all", np.ones_like(train))]
    }
    by_exit = []
    exit_type = loans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    for e in (EXIT_DEFAULT, EXIT_PREPAYMENT, EXIT_MATURITY, EXIT_OPEN):
        sel = train & (exit_type == e)
        by_exit.append(
            {
                "exit": e,
                "n": int(sel.sum()),
                "ratio": float(rebuilt[sel].sum() / recorded[sel].sum()),
            }
        )
    payload["rebuild"]["train_by_exit"] = by_exit
    payload["quarters"] = quarter_table(loans, summary, rebuilt, recorded, cfg)
    ead_rows = []
    for t in np.unique(term):
        sel = term == t
        w = summary.loc[sel, "pd_life"].to_numpy()
        ead_rows.append(
            {
                "term": int(t),
                "expected_given_default": float(
                    np.nansum(summary.loc[sel, "ead_share_given_default"].to_numpy() * w) / w.sum()
                ),
                "realised": payload["lgd"]["ead_share_by_term"][str(int(t))],
            }
        )
    payload["ead_expected"] = ead_rows
    payload["profile"] = {
        str(int(t)): {
            "principal": float(profile[f"{int(t)}_principal"][0]),
            "months": list(range(1, months + 1)),
            **{
                name: [float(v) for v in profile[f"{int(t)}_{name}"]]
                for name in ("instalment", "prepayment", "recovery", "exposure_at_default")
            },
        }
        for t in np.unique(term[review])
    }

    logger.info("Break-even rates of %s loans", f"{review.sum():,}")
    priced = pricing(model, loans[review], lgd_all[review], curve, cfg, past_due)
    rsum = summary[review].reset_index(drop=True)
    rloans = loans[review].reset_index(drop=True)
    priced = priced.reset_index(drop=True)
    payload["review_by_grade"] = grade_review(rloans, priced, rsum)
    rterm = loan_terms(rloans)
    rfunded = rloans["funded_amnt"].astype("float64").to_numpy()
    rgrade = rloans["grade"].astype("string").to_numpy()
    scales = list(lcfg["prepayment_scale"])

    def by_amount(frame: pd.DataFrame, column: str, sel: np.ndarray) -> float:
        return amount_mean(frame.loc[sel, column].to_numpy(), rfunded[sel])

    payload["review_by_term"] = [
        {
            "term": int(t),
            "n": int((rterm == t).sum()),
            "rate_charged": by_amount(rloans, "int_rate", rterm == t),
            "break_even": by_amount(priced, "break_even", rterm == t),
            "funding_3y": by_amount(priced, "funding_3y", rterm == t),
            "wal_years": by_amount(rsum, "wal_years", rterm == t),
            "duration_years": by_amount(rsum, "duration_years", rterm == t),
            **{
                f"{name}_prepay_x{s}": by_amount(priced, f"{name}_prepay_x{s}", rterm == t)
                for name in ("wal_years", "duration_years", "break_even")
                for s in scales
            },
        }
        for t in np.unique(rterm)
    ]
    payload["sensitivity_by_grade"] = [
        {
            "grade": str(g),
            "break_even": by_amount(priced, "break_even", rgrade == g),
            **{
                f"break_even_prepay_x{s}": by_amount(priced, f"break_even_prepay_x{s}", rgrade == g)
                for s in scales
            },
        }
        for g in sorted(np.unique(rgrade))
    ]

    # Realised against expected, by grade, on the 2014 loans whose term is over (36 months).
    ended = rterm == int(term.min())
    eloans = rloans[ended].reset_index(drop=True)
    e_exit = eloans[EXIT_TYPE_COLUMN].astype("string").to_numpy()
    e_months = eloans[EXIT_MONTH_COLUMN].astype("float64").to_numpy()
    horizon = int(max(int(term.min()), np.nanmax(e_months)))
    e_disc = funding_discount(
        loan_yields(eloans, curve, cfg),
        [int(m) for m in lcfg["funding"]["maturities"]],
        horizon,
    )
    payload["realised_by_grade"] = realised_by_grade(
        eloans,
        rsum[ended].reset_index(drop=True),
        priced[ended].reset_index(drop=True),
        recorded[review][ended],
        rebuilt_cash_value(eloans, e_disc),
        float(lcfg["servicing_fee"]),
    )
    payload["realised_settings"] = {
        "term": int(term.min()),
        "n": int(ended.sum()),
        "n_open": int((e_exit == EXIT_OPEN).sum()),
        "n_default_after_term": int(((e_exit == EXIT_DEFAULT) & (e_months > term.min())).sum()),
    }

    logger.info("Planted truth")
    payload["planted_truth"] = planted_truth(cfg, curve, past_due)

    # --- checks --------------------------------------------------------------------------
    tol = lcfg["tolerance"]
    pt = payload["planted_truth"]
    train_ratio = payload["rebuild"]["train"]["ratio"]
    checks = [
        {
            "check": "Every loan's total payments add up to principal, interest, late fees and "
            "recoveries",
            "passed": payload["identities"]["total_pymnt_max_gap"] < 0.02,
            "detail": f"largest gap {payload['identities']['total_pymnt_max_gap']:.2f}",
        },
        {
            "check": "Cash rebuilt from each loan's exit and the schedule matches what was paid "
            "(training split)",
            "passed": abs(train_ratio - 1) <= float(tol["cash_rel_max"]),
            "detail": f"rebuilt / paid = {train_ratio:.4f} (limit 1 +- {tol['cash_rel_max']})",
        },
        {
            "check": "Simulated loans: the rebuilt cash equals the simulated cash",
            "passed": pt["rebuilt_max_rel_gap"] < CENT_REL,
            "detail": f"largest gap {pt['rebuilt_max_rel_gap']:.1e} of the amount lent",
        },
        {
            "check": "Simulated loans: expected cash and loss from the planted hazards match the "
            "realised ones",
            "passed": max(abs(r["z"]) for r in pt["rows"]) <= float(tol["z_max"]),
            "detail": "z = " + ", ".join(f"{r['z']:+.2f}" for r in pt["rows"]),
        },
        {
            "check": "Every 2014 loan has a break-even rate below the search limit",
            "passed": int(priced["break_even"].isna().sum()) == 0,
            "detail": f"{int(priced['break_even'].isna().sum())} missing",
        },
        {
            "check": f"Every {payload['realised_settings']['term']}-month loan issued in 2014 "
            "has ended, so its realised value is complete",
            "passed": payload["realised_settings"]["n_open"] == 0,
            "detail": f"{payload['realised_settings']['n_open']} still open",
        },
    ]
    payload["checks"] = checks
    for c in checks:
        logger.info("%s: %s (%s)", "PASS" if c["passed"] else "FAIL", c["check"], c["detail"])

    out = pd.concat(
        [
            loans[[LOAN_ID_COLUMN, SPLIT_COLUMN]].reset_index(drop=True),
            pd.Series(lgd_all, name="lgd"),
            summary,
        ],
        axis=1,
    )
    review_cols = priced.add_prefix("review_")
    review_cols.index = np.flatnonzero(review)
    out = out.join(review_cols)
    out.to_parquet(processed / OUT_FILE, index=False)
    write_json(payload, metrics_path)
    logger.info("Wrote %s", write_stage5_report(report_path, read_json(metrics_path)))
    if not all(c["passed"] for c in checks):
        raise SystemExit("Stage 5 checks failed.")


if __name__ == "__main__":
    main()

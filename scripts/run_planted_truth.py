"""Stage 1: simulate loans with planted truth and check that it is recovered.

Uses no real data. All figures are SYNTHETIC.

Usage (from the repository root):
    python scripts/run_planted_truth.py
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np

from creditiq.cli import base_parser, config_from_args
from creditiq.data.simulator import (
    SimulationSpec,
    dependent_risk_spec,
    simulate_loans,
)
from creditiq.features.leakage_checks import uncatalogued_columns, univariate_auc_screen
from creditiq.models.artifacts import write_json
from creditiq.reporting.stage_reports import write_stage1_report
from creditiq.survival.recovery import (
    FACTOR_NAME,
    fit_simulated_hazards,
    recovery_table,
    simulated_outcomes,
)

logger = logging.getLogger("run_planted_truth")

EARLY_SNAPSHOT = "2015-06-01"
LEAK_COLUMN = "collection_calls"


def main() -> None:
    parser = base_parser(__doc__)
    args = parser.parse_args()
    cfg = config_from_args(args)
    n, seed = int(cfg["simulator"]["n_loans"]), int(cfg["simulator"]["seed"])
    tol = cfg["simulator"]["tolerance"]
    z_max = float(tol["z_max"])

    # --- base simulation ------------------------------------------------------------
    sim = simulate_loans(n, seed=seed)
    truth = sim.truth
    out = simulated_outcomes(sim, cfg)
    round_trip = float(
        (
            (out["exit_type"].astype("string").to_numpy() == truth["exit_type"].to_numpy())
            & (out["months_observed"].to_numpy() == truth["months_observed"].to_numpy())
        ).mean()
    )
    rates = []
    for h in cfg["target"]["horizon"]["months"]:
        p = truth[f"pd_true_{h}m"].to_numpy()
        observed = float(((truth["event_type"] == "default") & (truth["event_month"] <= h)).mean())
        se = float(np.sqrt((p * (1 - p)).sum()) / len(p))
        rates.append(
            {
                "horizon": int(h),
                "observed": observed,
                "true_mean": float(p.mean()),
                "z": (observed - float(p.mean())) / se,
            }
        )
    bad = sim.loans["loan_status"] == "Charged Off"
    exposure = sim.loans.loc[bad, "loan_amnt"] - sim.loans.loc[bad, "total_rec_prncp"]
    net_recovery = sim.loans.loc[bad, "recoveries"] - sim.loans.loc[bad, "collection_recovery_fee"]
    lgd_realised = float((1 - net_recovery / exposure).mean())
    exit_counts = truth["exit_type"].value_counts()

    fit = fit_simulated_hazards(sim, cfg)
    table = recovery_table(fit, sim.spec)
    max_z = float(table["z"].abs().max())
    slope_se = float(
        table.loc[~table["coefficient"].isin(["intercept", "log_age", "age"]), "se"].max()
    )

    # --- robustness -----------------------------------------------------------------
    early = simulate_loans(n, seed=seed, spec=replace(SimulationSpec(), snapshot=EARLY_SNAPSHOT))
    early_z = float(recovery_table(fit_simulated_hazards(early, cfg), early.spec)["z"].abs().max())

    months = 36 + 61
    k = np.arange(months)
    factor = 0.6 * np.sin(2 * np.pi * k / 30) + np.where((k >= 20) & (k < 32), 0.8, 0.0)
    with_factor = simulate_loans(n, seed=seed, calendar_factor=factor)
    factor_table = recovery_table(
        fit_simulated_hazards(with_factor, cfg, factor=factor),
        with_factor.spec,
        factor_loadings=(1.0, 0.0),
    )
    loading = factor_table[factor_table["coefficient"] == FACTOR_NAME].set_index("hazard")
    factor_z = float(factor_table["z"].abs().max())
    zero = simulate_loans(n, seed=seed, calendar_factor=np.zeros(months))
    zero_identical = bool(
        zero.loans.equals(sim.loans) and np.array_equal(zero.hazard_default, sim.hazard_default)
    )

    # --- planted faults ---------------------------------------------------------------
    leak = simulate_loans(n, seed=seed, spec=replace(SimulationSpec(), leak=True))
    leak_out = simulated_outcomes(leak, cfg)
    screen = univariate_auc_screen(
        leak_out, "default_36m", [LEAK_COLUMN, "dti", "revol_util", "inq_last_6mths", "annual_inc"]
    )
    leak_sep = float(screen.loc[screen["column"] == LEAK_COLUMN, "separation"].iloc[0])
    next_sep = float(screen.loc[screen["column"] != LEAK_COLUMN, "separation"].max())
    leak_uncatalogued = LEAK_COLUMN in uncatalogued_columns(
        leak.loans.columns, cfg["feature_catalog"]
    )

    # Not a fault test: how far the fit moves if impossible outcomes stay in the likelihood.
    unmasked = recovery_table(fit_simulated_hazards(sim, cfg, use_choice_set=False), sim.spec)
    unmasked_z = float(unmasked["z"].abs().max())

    dep = simulate_loans(n, seed=seed, spec=dependent_risk_spec())
    dep_table = recovery_table(fit_simulated_hazards(dep, cfg), dep.spec)
    dep_z = float(dep_table["z"].abs().max())

    faults = [
        {
            "fault": f"A feature built from the outcome (`{LEAK_COLUMN}`)",
            "caught_by": "Feature catalogue (column not classified) and the single-feature screen",
            "evidence": (
                f"separation {leak_sep:.2f} against {next_sep:.2f} for the best genuine driver"
            ),
            "caught": bool(leak_uncatalogued and leak_sep > 0.8 and next_sep < 0.3),
        },
        {
            "fault": "Unobserved effect that raises default and lowers prepayment",
            "caught_by": "Coefficient recovery",
            "evidence": f"coefficient off by {dep_z:.1f} standard errors",
            "caught": bool(dep_z > z_max),
        },
    ]
    checks = [
        {
            "check": "Stage 0 rules reproduce the simulated exits",
            "passed": round_trip == 1.0,
            "detail": f"{100 * round_trip:.1f}% of loans",
        },
        {
            "check": "Observed default rates equal the mean true PD",
            "passed": all(abs(r["z"]) <= z_max for r in rates),
            "detail": "largest distance "
            + f"{max(abs(r['z']) for r in rates):.2f} standard errors (limit {z_max:.0f})",
        },
        {
            "check": "Mean realised LGD equals the planted mean",
            "passed": abs(lgd_realised - sim.spec.lgd_mean) <= float(tol["lgd_mean_abs"]),
            "detail": f"difference {abs(lgd_realised - sim.spec.lgd_mean):.4f} "
            f"(limit {tol['lgd_mean_abs']})",
        },
        {
            "check": "Hazard coefficients recovered",
            "passed": bool(fit.converged and max_z <= z_max),
            "detail": f"largest distance {max_z:.2f} standard errors (limit {z_max:.0f})",
        },
        {
            "check": "The recovery test has power",
            "passed": slope_se <= float(tol["slope_se_max"]),
            "detail": f"largest driver standard error {slope_se:.3f} (limit {tol['slope_se_max']})",
        },
        {
            "check": "Recovery survives an early snapshot",
            "passed": early_z <= z_max,
            "detail": f"largest distance {early_z:.2f} standard errors",
        },
        {
            "check": "Calendar factor loading recovered; zero factor changes nothing",
            "passed": bool(factor_z <= z_max and zero_identical),
            "detail": f"largest distance {factor_z:.2f} standard errors",
        },
        {
            "check": "Every planted fault is caught",
            "passed": all(f["caught"] for f in faults),
            "detail": f"{sum(f['caught'] for f in faults)} of {len(faults)}",
        },
    ]

    payload = {
        "tolerance": dict(tol),
        "prepayment_min_months_early": int(sim.spec.prepayment_min_months_early),
        "default_days_past_due": int(sim.spec.default_days_past_due),
        "chargeoff_lag_months": int(sim.spec.chargeoff_lag_months),
        "without_choice_set_max_abs_z": unmasked_z,
        "simulation": {
            "n_loans": n,
            "seed": seed,
            "exit_shares": [
                {"exit_type": key, "n_loans": int(v), "share": float(v / n)}
                for key, v in exit_counts.items()
            ],
            "rates": rates,
            "n_defaults": int(bad.sum()),
            "lgd_realised_mean": lgd_realised,
            "lgd_planted_mean": float(sim.spec.lgd_mean),
            "lgd_zero_share": float(sim.spec.lgd_zero_recovery_share),
            "round_trip_share": round_trip,
            "panel_rows": int(fit.n_obs),
        },
        "recovery": table.to_dict("records"),
        "recovery_max_abs_z": max_z,
        "early_snapshot": {
            "snapshot": EARLY_SNAPSHOT[:7],
            "open_share": float((early.truth["exit_type"] == "open").mean()),
            "max_abs_z": early_z,
        },
        "calendar_factor": {
            "default_loading": float(loading.loc["default", "estimate"]),
            "prepayment_loading": float(loading.loc["prepayment", "estimate"]),
            "max_abs_z": factor_z,
            "zero_identical": zero_identical,
        },
        "faults": faults,
        "checks": checks,
    }
    write_json(payload, cfg.path("metrics_dir") / "stage1_simulator.json")
    report = write_stage1_report(cfg.path("reports_dir") / "stages" / "01_simulator.md", payload)

    print("\nRecovery of planted coefficients:\n", table.round(4).to_string(index=False))
    print("\nPlanted faults:")
    for f in faults:
        print(f"  [{'caught' if f['caught'] else 'MISSED'}] {f['fault']}: {f['evidence']}")
    print("\nChecks:")
    for c in checks:
        print(f"  [{'ok' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    print(f"\nReport: {report}")
    if not all(c["passed"] for c in checks):
        raise SystemExit("Stage 1 checks failed.")


if __name__ == "__main__":
    main()

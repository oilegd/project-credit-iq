"""Stage 3: model-agnostic explanations of the four Stage 2 models.

Question: do four different models tell the same story about risk?

Reads ``data/processed/loans_horizon.parquet`` and the Stage 2 models of the 12-month
target (``scripts/build_pd_models.py``). Every method needs only a model's predictions,
so it applies to all four alike; effects are on the log-odds of each model's PD before
the calibration mapping.

1. Exact Shapley values with groups of raw inputs as players, for test loans.
2. The same for the monotone boosting against LightGBM's own TreeSHAP values.
3. Loans on which two models disagree, and which groups make them disagree.
4. Accumulated local effects of each numeric input; partial dependence of each
   categorical one; ICE curves of the inputs with a declared direction.
5. Shallow surrogate trees and how much of each model they reproduce.
6. On simulated loans: exact values against TreeSHAP, the null-player property on the
   planted PD, and accumulated local effects against the planted ones.

Usage (from the repository root):
    python scripts/build_explanations.py
    python scripts/build_explanations.py --report-only
"""

from __future__ import annotations

import logging
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from creditiq.cli import base_parser, config_from_args, require_file
from creditiq.config import Config
from creditiq.data.simulator import (
    DRIVER_INPUTS,
    planted_default_probability,
    simulate_loans,
)
from creditiq.data.split import SPLIT_COLUMN
from creditiq.data.target import horizon_target_name
from creditiq.explainability.ale import (
    EffectCurve,
    ale,
    ale_edges,
    logit,
    partial_dependence,
    to_axis,
    wrong_way_share,
)
from creditiq.explainability.shapley_exact import (
    check_groups,
    efficiency_gap,
    exact_shapley,
)
from creditiq.explainability.surrogate import fidelity, fit_surrogate
from creditiq.features.build_features import (
    FeatureSpec,
    feature_raw_sources,
    resolve_feature_spec,
)
from creditiq.models.artifacts import read_json, write_json
from creditiq.models.evaluate import gini
from creditiq.models.pd_models import (
    MODEL_LABELS,
    MONOTONE_GBM,
    SCORECARD,
    feature_directions,
    fit_gbm_pd,
    fit_scorecard_pd,
)
from creditiq.reporting.stage_reports import write_stage3_report
from creditiq.survival.recovery import simulated_horizon_loans

logger = logging.getLogger("build_explanations")

HORIZON_FILE = "loans_horizon.parquet"


def sample(frame: pd.DataFrame, n: int, seed: int, stream: int) -> pd.DataFrame:
    """``n`` rows in their original order, from a random stream of its own."""
    rng = np.random.default_rng([seed, stream])
    idx = np.sort(rng.choice(len(frame), size=min(n, len(frame)), replace=False))
    return frame.iloc[idx]


def curve_payload(curve: EffectCurve) -> dict[str, Any]:
    grid = curve.grid
    return {
        "grid": [str(g) for g in grid] if grid.dtype == object else [float(g) for g in grid],
        "effect": [float(v) for v in curve.effect],
        "counts": [int(c) for c in curve.counts],
        "n_used": curve.n_used,
        "n_missing": curve.n_missing,
        "spread": curve.spread,
    }


# --- 1-3. Shapley values ---------------------------------------------------------------------


def importance_rows(phi: pd.DataFrame) -> list[dict[str, Any]]:
    mean_abs = phi.abs().mean()
    se = phi.abs().std(ddof=1) / np.sqrt(len(phi))
    total = float(mean_abs.sum())
    return [
        {
            "group": g,
            "mean_abs": float(mean_abs[g]),
            "se": float(se[g]),
            "share": float(mean_abs[g] / total),
            "mean": float(phi[g].mean()),
        }
        for g in phi.columns
    ]


def shapley_section(
    models: dict[str, Any],
    explain: pd.DataFrame,
    background: pd.DataFrame,
    groups: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    out: dict[str, Any] = {"models": {}}
    phis: dict[str, pd.DataFrame] = {}
    for name, model in models.items():
        logger.info("Exact Shapley values: %s", name)
        phi, values = exact_shapley(model.predict_proba, explain, background, groups)
        phis[name] = phi
        alone = values[:, [1 << g for g in range(len(groups))]] - values[:, [0]]
        out["models"][name] = {
            "importance": importance_rows(phi),
            "efficiency_gap": efficiency_gap(phi, values),
            "additivity_gap": float(np.abs(phi.to_numpy() - alone).max()),
            "background_mean_logit": float(values[:, 0].mean()),
            "top_group_share": {
                g: float((phi.abs().idxmax(axis=1) == g).mean()) for g in phi.columns
            },
        }
    names = list(models)
    imp = pd.DataFrame({m: phis[m].abs().mean() for m in names})
    out["importance_rank_correlation"] = {
        a: {b: float(imp[a].rank().corr(imp[b].rank())) for b in names} for a in names
    }
    top = {m: phis[m].abs().idxmax(axis=1) for m in names}
    out["top_group_agreement"] = {
        a: {b: float((top[a] == top[b]).mean()) for b in names} for a in names
    }
    out["loan_level_correlation"] = {
        a: {
            b: float(
                np.mean(
                    [
                        phis[a][g].corr(phis[b][g])
                        for g in groups
                        if phis[a][g].std() > 0 and phis[b][g].std() > 0
                    ]
                )
            )
            for b in names
        }
        for a in names
    }
    return out, phis


def treeshap_by_group(
    model: Any, rows: pd.DataFrame, spec: FeatureSpec, groups: dict[str, list[str]]
) -> tuple[pd.DataFrame, float]:
    """LightGBM's own SHAP values (TreeSHAP, path-dependent) summed by group, and their
    base value."""
    pipe = model.model.pipeline
    X = pipe.named_steps["prep"].transform(rows)
    contrib = pipe.named_steps["model"].predict(X, pred_contrib=True)
    owner = {c: g for g, cols in groups.items() for c in cols}
    out = pd.DataFrame(0.0, index=rows.index, columns=list(groups))
    for j, feature in enumerate(X.columns):
        owners = {owner[s] for s in feature_raw_sources(feature, spec)}
        if len(owners) != 1:
            raise ValueError(f"Feature '{feature}' spans groups {sorted(owners)}.")
        out[owners.pop()] += contrib[:, j]
    return out, float(contrib[:, -1].mean())


def shap_comparison(exact: pd.DataFrame, shap: pd.DataFrame, base: float) -> dict[str, Any]:
    rows = []
    for g in exact.columns:
        a, b = exact[g].to_numpy(), shap[g].to_numpy()
        rows.append(
            {
                "group": g,
                "exact_mean_abs": float(np.abs(a).mean()),
                "shap_mean_abs": float(np.abs(b).mean()),
                "correlation": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 else float("nan"),
                "mean_abs_difference": float(np.abs(a - b).mean()),
            }
        )
    diff = (exact.to_numpy() - shap.to_numpy()).ravel()
    return {
        "rows": rows,
        "relative_difference": float(np.abs(diff).mean() / np.abs(exact.to_numpy()).mean()),
        "shap_base_value": base,
        "rank_correlation_of_importance": float(
            exact.abs().mean().rank().corr(shap.abs().mean().rank())
        ),
    }


def disagreement_section(
    models: dict[str, Any],
    test: pd.DataFrame,
    inputs: list[str],
    background: pd.DataFrame,
    groups: dict[str, list[str]],
    cfg: Config,
) -> list[dict[str, Any]]:
    acfg = cfg["agnostic"]
    share = float(cfg["pd_models"]["agreement"]["top_share"])
    n = int(acfg["shapley"]["n_disagreement"])
    scores = {
        m: logit(models[m].predict_proba(test))
        for m in {x for p in acfg["disagreement_pairs"] for x in p}
    }
    out = []
    for k, (a, b) in enumerate(acfg["disagreement_pairs"]):
        top_a = scores[a] >= np.quantile(scores[a], 1 - share)
        top_b = scores[b] >= np.quantile(scores[b], 1 - share)
        row: dict[str, Any] = {
            "a": a,
            "b": b,
            "n_test": int(len(test)),
            "n_top_a": int(top_a.sum()),
            "n_only_a": int((top_a & ~top_b).sum()),
            "n_only_b": int((top_b & ~top_a).sum()),
            "sides": [],
        }
        for side, mask in (("only_a", top_a & ~top_b), ("only_b", top_b & ~top_a)):
            rows = sample(test[mask][inputs], n, cfg.seed, 100 + 2 * k + (side == "only_b"))
            phi_a, _ = exact_shapley(models[a].predict_proba, rows, background, groups)
            phi_b, _ = exact_shapley(models[b].predict_proba, rows, background, groups)
            diff = phi_a - phi_b
            row["sides"].append(
                {
                    "side": side,
                    "n": int(len(rows)),
                    "mean_logit_difference": float(
                        (
                            logit(models[a].predict_proba(rows))
                            - logit(models[b].predict_proba(rows))
                        ).mean()
                    ),
                    "groups": {
                        g: {
                            "mean_difference": float(diff[g].mean()),
                            "se": float(diff[g].std(ddof=1) / np.sqrt(len(diff))),
                        }
                        for g in groups
                    },
                }
            )
        out.append(row)
    return out


# --- 4. effects -----------------------------------------------------------------------------


def effects_section(
    models: dict[str, Any],
    ale_rows: pd.DataFrame,
    ice_rows: pd.DataFrame,
    spec: FeatureSpec,
    directions: dict[str, int],
    cfg: Config,
) -> dict[str, Any]:
    acfg = cfg["agnostic"]
    n_bins, upper = int(acfg["ale"]["n_bins"]), float(acfg["ale"]["upper_quantile"])
    n_points = int(acfg["ice"]["n_points"])
    out: dict[str, Any] = {"ale": {}, "categorical": {}, "ice": {}}
    for col in [*spec.numeric, *spec.date]:
        edges = ale_edges(to_axis(ale_rows[col]), n_bins, upper)
        if len(edges) < 2:
            continue
        entry: dict[str, Any] = {"direction": int(directions.get(col, 0)), "models": {}}
        for name, model in models.items():
            curve = ale(model.predict_proba, ale_rows, col, edges)
            payload = curve_payload(curve)
            if entry["direction"]:
                payload["wrong_way_share"] = wrong_way_share(curve, entry["direction"])
            entry["models"][name] = payload
        effects = np.array([entry["models"][m]["effect"] for m in models])
        entry["largest_gap_between_models"] = float(
            (effects.max(axis=0) - effects.min(axis=0)).max()
        )
        out["ale"][col] = entry
        logger.info("ALE: %s", col)
    for col in spec.categorical:
        levels = [str(v) for v in pd.Series(ice_rows[col]).dropna().astype("string").unique()]
        levels.sort()
        entry = {"models": {}}
        for name, model in models.items():
            entry["models"][name] = curve_payload(
                partial_dependence(model.predict_proba, ice_rows, col, levels).pdp
            )
        out["categorical"][col] = entry
    for col, direction in directions.items():
        grid = ale_edges(to_axis(ice_rows[col]), n_points - 1, upper)
        if len(grid) < 2:
            continue
        entry = {"direction": int(direction), "models": {}}
        for name, model in models.items():
            curves = partial_dependence(model.predict_proba, ice_rows, col, list(grid))
            entry["models"][name] = {
                "pdp": curve_payload(curves.pdp),
                "average_size": curves.average_size(),
                "spread": curves.spread(),
            }
        out["ice"][col] = entry
    return out


# --- 5. surrogates --------------------------------------------------------------------------


def surrogate_section(
    models: dict[str, Any],
    fit_rows: pd.DataFrame,
    eval_rows: pd.DataFrame,
    spec: FeatureSpec,
    target: str,
    chosen: str,
    cfg: Config,
) -> dict[str, Any]:
    scfg = cfg["agnostic"]["surrogate"]
    y = eval_rows[target].to_numpy().astype(int)
    out: dict[str, Any] = {"models": {}, "rules_depth": 3}
    for name, model in models.items():
        fit_scores = logit(model.predict_proba(fit_rows))
        eval_scores = logit(model.predict_proba(eval_rows))
        rows = []
        for depth in scfg["depths"]:
            tree = fit_surrogate(
                fit_rows, fit_scores, spec, int(depth), float(scfg["min_leaf_share"]), cfg.seed
            )
            pred = tree.predict(eval_rows)
            rows.append(
                {
                    "depth": int(depth),
                    "leaves": tree.n_leaves,
                    **fidelity(eval_scores, pred),
                    "gini_surrogate": gini(y, pred),
                }
            )
            if name == chosen and int(depth) == out["rules_depth"]:
                out["rules"] = tree.rules()
        out["models"][name] = {"gini_model": gini(y, eval_scores), "depths": rows}
    return out


# --- 6. planted truth -----------------------------------------------------------------------


def planted_truth(
    cfg: Config,
    spec: FeatureSpec,
    directions: dict[str, int],
    inputs: list[str],
    groups: dict[str, list[str]],
    chosen: str,
) -> dict[str, Any]:
    import shap

    acfg = cfg["agnostic"]
    pcfg = acfg["planted_truth"]
    h = int(acfg["horizon"])
    target = horizon_target_name(h)
    seed = int(cfg["simulator"]["seed"])
    sim = simulate_loans(int(pcfg["n_loans"]), seed=seed)
    loans = simulated_horizon_loans(sim, cfg)
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    train, valid, test = (loans[split == s] for s in ("train", "validation", "test"))
    out: dict[str, Any] = {
        "n_loans": int(len(loans)),
        "seed": seed,
        "n_train": int(len(train)),
        "n_train_defaults": int(train[target].sum()),
    }

    def oracle(df: pd.DataFrame) -> np.ndarray:
        return planted_default_probability(df, sim.spec, h)

    # (a) exact Shapley values against TreeSHAP with the same background.
    def numeric(df: pd.DataFrame) -> pd.DataFrame:
        term = pd.to_numeric(
            df["term"].astype("string").str.extract(r"(\d+)", expand=False), errors="raise"
        )
        return pd.DataFrame(
            {
                "dti": df["dti"].astype("float64").to_numpy(),
                "revol_util": df["revol_util"].astype("float64").to_numpy(),
                "inq_last_6mths": df["inq_last_6mths"].astype("float64").to_numpy(),
                "log_annual_inc": np.log(df["annual_inc"].astype("float64").to_numpy()),
                "term60": (term.to_numpy() == 60).astype("float64"),
            },
            index=df.index,
        )

    mcfg = pcfg["shap_model"]
    clf = lgb.LGBMClassifier(
        n_estimators=int(mcfg["n_estimators"]),
        num_leaves=int(mcfg["num_leaves"]),
        learning_rate=float(mcfg["learning_rate"]),
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    clf.fit(numeric(train), train[target].to_numpy())
    booster = clf.booster_

    def boosted(df: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-booster.predict(df, raw_score=True)))

    rows_n = numeric(sample(test, int(pcfg["n_shap_loans"]), seed, 201))
    back_n = numeric(sample(train, int(pcfg["n_shap_background"]), seed, 202))
    phi, _ = exact_shapley(boosted, rows_n, back_n, {c: [c] for c in rows_n.columns})
    explainer = shap.TreeExplainer(
        booster, data=back_n, feature_perturbation="interventional", model_output="raw"
    )
    tree_values = np.asarray(explainer.shap_values(rows_n))
    out["exact_vs_treeshap"] = {
        "n_loans": int(len(rows_n)),
        "n_background": int(len(back_n)),
        "max_abs_difference": float(np.abs(phi.to_numpy() - tree_values).max()),
        "max_abs_value": float(np.abs(phi.to_numpy()).max()),
    }

    # (b) the planted PD ignores every input outside the drivers: null players.
    rows_r = sample(test, int(pcfg["n_shap_loans"]), seed, 203)[inputs]
    back_r = sample(train, int(pcfg["n_shap_background"]), seed, 204)[inputs]
    phi_o, values_o = exact_shapley(oracle, rows_r, back_r, groups)
    null = [g for g, cols in groups.items() if not set(cols) & set(DRIVER_INPUTS)]
    out["null_player"] = {
        "null_groups": null,
        "max_abs_null": float(phi_o[null].abs().to_numpy().max()) if null else 0.0,
        "importance": importance_rows(phi_o),
        "efficiency_gap": efficiency_gap(phi_o, values_o),
    }

    # (c) accumulated local effects of a fitted model against those of the planted PD.
    if chosen == MONOTONE_GBM:
        fitted = fit_gbm_pd(train, valid, target, spec, cfg, directions)
    elif chosen == SCORECARD:
        fitted = fit_scorecard_pd(train, target, spec, cfg, directions)
    else:
        raise ValueError(f"No planted check for the chosen model '{chosen}'.")
    ale_rows = sample(test, int(acfg["ale"]["n_loans"]), seed, 205)
    lo_q, hi_q = (float(q) for q in pcfg["ale_quantiles"])
    rows = []
    for col in [c for c in DRIVER_INPUTS if c != "term"]:
        axis = to_axis(ale_rows[col])
        edges = ale_edges(axis, int(acfg["ale"]["n_bins"]), float(acfg["ale"]["upper_quantile"]))
        a_fit = ale(fitted.predict_proba, ale_rows, col, edges)
        a_true = ale(oracle, ale_rows, col, edges)
        lo, hi = np.nanquantile(axis, [lo_q, hi_q])
        inside = (edges >= lo) & (edges <= hi)
        f = a_fit.effect[inside] - a_fit.effect[inside].mean()
        t = a_true.effect[inside] - a_true.effect[inside].mean()
        rows.append(
            {
                "input": col,
                "edges_inside": int(inside.sum()),
                "planted_spread": float(t.max() - t.min()),
                "fitted_spread": float(f.max() - f.min()),
                "largest_gap": float(np.abs(f - t).max()),
                "grid": [float(v) for v in edges[inside]],
                "planted": [float(v) for v in t],
                "fitted": [float(v) for v in f],
            }
        )
    out["ale"] = {"model": chosen, "rows": rows}
    return out


# --- main -----------------------------------------------------------------------------------


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rewrite the report from the saved metrics file; computes nothing.",
    )
    args = parser.parse_args()
    cfg = config_from_args(args)
    metrics_path = cfg.path("metrics_dir") / "stage3_explanations.json"
    report_path = cfg.path("reports_dir") / "stages" / "03_explanations.md"
    if args.report_only:
        saved = read_json(require_file(metrics_path, "Run without --report-only first"))
        logger.info("Wrote %s", write_stage3_report(report_path, saved))
        return

    acfg = cfg["agnostic"]
    h = int(acfg["horizon"])
    target = horizon_target_name(h)
    spec = resolve_feature_spec(cfg.raw, cfg["pd_models"]["feature_set"])
    inputs = list(spec.input_columns)
    groups = {g: list(cols) for g, cols in acfg["groups"].items()}
    check_groups(groups, inputs)
    directions = feature_directions(spec, cfg["pd_models"]["monotone"])
    raw_directions = {k: int(v) for k, v in cfg["pd_models"]["monotone"].items()}

    loans = pd.read_parquet(
        require_file(cfg.path("processed_dir") / HORIZON_FILE, "Run build_horizon_data.py")
    )
    bundle = joblib.load(
        require_file(
            cfg.path("models_dir") / "pd_models" / f"{target}.joblib",
            "Run: python scripts/build_pd_models.py",
        )
    )
    order = list(cfg["pd_models"]["selection"]["complexity_order"])
    models = {m: bundle["models"][m] for m in order}
    chosen = str(bundle["chosen"])
    split = loans[SPLIT_COLUMN].astype("string").to_numpy()
    train, test = loans[split == "train"], loans[split == "test"]
    seed = cfg.seed

    explain = sample(test, int(acfg["shapley"]["n_loans"]), seed, 1)[inputs]
    background = sample(train, int(acfg["shapley"]["n_background"]), seed, 2)[inputs]
    ale_rows = sample(test, int(acfg["ale"]["n_loans"]), seed, 3)
    ice_rows = sample(test, int(acfg["ice"]["n_loans"]), seed, 4)
    fit_rows = sample(train, int(acfg["surrogate"]["n_fit"]), seed, 5)

    payload: dict[str, Any] = {
        "target": target,
        "chosen": chosen,
        "models": order,
        "labels": {m: MODEL_LABELS[m] for m in order},
        "groups": groups,
        "directions": raw_directions,
        "settings": {
            "shapley": dict(acfg["shapley"]),
            "ale": dict(acfg["ale"]),
            "ice": dict(acfg["ice"]),
            "surrogate": {k: v for k, v in acfg["surrogate"].items()},
            "tolerance": dict(acfg["tolerance"]),
            "top_share": float(cfg["pd_models"]["agreement"]["top_share"]),
            "disagreement_pairs": [list(p) for p in acfg["disagreement_pairs"]],
        },
        "n_test": int(len(test)),
    }

    shap_out, phis = shapley_section(models, explain, background, groups)
    payload["shapley"] = shap_out
    tree_phi, base = treeshap_by_group(models[MONOTONE_GBM], explain, spec, groups)
    payload["shap_check"] = shap_comparison(phis[MONOTONE_GBM], tree_phi, base)
    logger.info("Disagreement")
    payload["disagreement"] = disagreement_section(models, test, inputs, background, groups, cfg)
    logger.info("Effects")
    payload["effects"] = effects_section(
        models, ale_rows[inputs], ice_rows[inputs], spec, raw_directions, cfg
    )
    logger.info("Surrogates")
    payload["surrogate"] = surrogate_section(models, fit_rows, ale_rows, spec, target, chosen, cfg)
    logger.info("Planted truth")
    payload["planted_truth"] = planted_truth(cfg, spec, directions, inputs, groups, chosen)

    tol = acfg["tolerance"]
    pt = payload["planted_truth"]
    eff = max(v["efficiency_gap"] for v in shap_out["models"].values())
    add = shap_out["models"][SCORECARD]["additivity_gap"]
    gaps = {r["input"]: r["largest_gap"] for r in pt["ale"]["rows"]}
    payload["checks"] = [
        {
            "check": "Every input of the feature set is in exactly one group",
            "passed": True,
            "detail": f"{len(inputs)} inputs in {len(groups)} groups",
        },
        {
            "check": "Shapley values add up to the change in log-odds (every model)",
            "passed": eff <= float(tol["efficiency"]),
            "detail": f"largest gap {eff:.1e}",
        },
        {
            "check": "Scorecard: each group's value equals its effect when added alone",
            "passed": add <= float(tol["additive"]),
            "detail": f"largest gap {add:.1e}",
        },
        {
            "check": "Simulated loans: exact values equal TreeSHAP with the same background",
            "passed": pt["exact_vs_treeshap"]["max_abs_difference"] <= float(tol["exact_vs_shap"]),
            "detail": f"largest difference {pt['exact_vs_treeshap']['max_abs_difference']:.1e}",
        },
        {
            "check": "Simulated loans: groups the planted PD ignores get zero",
            "passed": pt["null_player"]["max_abs_null"] <= float(tol["efficiency"]),
            "detail": f"largest value {pt['null_player']['max_abs_null']:.1e}",
        },
        {
            "check": "Simulated loans: the fitted model's ALE follows the planted one",
            "passed": max(gaps.values()) <= float(tol["ale_gap"]),
            "detail": ", ".join(f"{k} {v:.3f}" for k, v in gaps.items())
            + f" (limit {float(tol['ale_gap'])})",
        },
    ]
    for c in payload["checks"]:
        logger.info("%s: %s (%s)", "PASS" if c["passed"] else "FAIL", c["check"], c["detail"])
    write_json(payload, metrics_path)
    logger.info("Wrote %s", write_stage3_report(report_path, read_json(metrics_path)))
    if not all(c["passed"] for c in payload["checks"]):
        raise SystemExit("Stage 3 checks failed.")


if __name__ == "__main__":
    main()

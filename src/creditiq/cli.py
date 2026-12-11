"""Shared command-line helpers for the scripts in ``scripts/``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from creditiq.config import Config, load_config, setup_logging

logger = logging.getLogger(__name__)

SYNTHETIC_PATH_OVERRIDES = {
    "raw_file": "data/synthetic/synthetic_loans.csv",
    "interim_dir": "data/synthetic/interim",
    "processed_dir": "data/synthetic/processed",
    "models_dir": "data/synthetic/models",
    "reports_dir": "data/synthetic/reports",
    "figures_dir": "data/synthetic/reports/figures",
    "metrics_dir": "data/synthetic/reports/metrics",
}

# Stage 7's synthetic twin of the loan file (scripts/build_twin.py), in ``paths.twin_dir``.
TWIN_FILE = "twin_loans.parquet"


def twin_path_overrides(twin_dir: str) -> dict[str, str]:
    """The twin as the source, with every output under the twin's folder."""
    return {
        "raw_file": f"{twin_dir}/{TWIN_FILE}",
        "interim_dir": f"{twin_dir}/interim",
        "processed_dir": f"{twin_dir}/processed",
        "models_dir": f"{twin_dir}/models",
        "reports_dir": f"{twin_dir}/reports",
        "figures_dir": f"{twin_dir}/reports/figures",
        "metrics_dir": f"{twin_dir}/reports/metrics",
    }


PROCESSED_FILE = "loans_model.parquet"
CLEAN_ALL_FILE = "loans_clean_all_statuses.parquet"


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=None, help="Path to config YAML.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use SYNTHETIC data; all outputs go to data/synthetic/ (never real artifacts).",
    )
    parser.add_argument(
        "--twin",
        action="store_true",
        help="Use the Stage 7 synthetic twin (scripts/build_twin.py); all outputs go to "
        "data/synthetic/twin/.",
    )
    parser.add_argument("--log-level", default=None, help="Logging level (default INFO).")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    setup_logging(args.log_level)
    cfg = load_config(args.config)
    synthetic, twin = getattr(args, "synthetic", False), getattr(args, "twin", False)
    if synthetic and twin:
        raise SystemExit("Choose --synthetic or --twin, not both.")
    if synthetic:
        cfg = cfg.with_overrides({"paths": SYNTHETIC_PATH_OVERRIDES})
        logger.warning("SYNTHETIC MODE: outputs are written under data/synthetic/ only.")
    if twin:
        twin_dir = str(cfg["paths"]["twin_dir"]).rstrip("/")
        cfg = cfg.with_overrides({"paths": twin_path_overrides(twin_dir)})
        logger.warning("TWIN MODE: the Stage 7 synthetic twin; outputs under %s/.", twin_dir)
    return cfg


def feature_sets_from_arg(cfg: Config, value: str | None) -> list[str]:
    if value in (None, ""):
        return [cfg["features"]["default_set"]]
    if value == "all":
        return list(cfg["features"]["sets"].keys())
    return [value]


def processed_path(cfg: Config) -> Path:
    return cfg.path("processed_dir") / PROCESSED_FILE


def clean_all_path(cfg: Config) -> Path:
    return cfg.path("interim_dir") / CLEAN_ALL_FILE


def require_file(path: Path, hint: str) -> Path:
    if not path.is_file():
        raise SystemExit(f"Required file not found: {path}\n-> {hint}")
    return path


def ensure_synthetic_source(path: Path, n: int, seed: int) -> None:
    """Write a SYNTHETIC CSV source (only used with ``--synthetic``) if it does not exist."""
    from creditiq.data.synthetic import make_synthetic_loans

    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        make_synthetic_loans(n, seed).to_csv(path, index=False)
        logger.warning("Wrote SYNTHETIC source file %s (%s rows)", path, f"{n:,}")

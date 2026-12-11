"""Funding curve: U.S. Treasury par yields by issue month (``data/external/SOURCES.md``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditiq.cli import require_file
from creditiq.config import Config


def monthly_yields(cfg: Config, files: list[str] | None = None) -> pd.DataFrame:
    """Average daily par yield by month (rows) and maturity in months (columns), as decimals.

    Columns and maturities are ``loss_pricing.funding`` in the configuration, and so are the
    files unless ``files`` names others in the same folder.
    """
    fcfg = cfg["loss_pricing"]["funding"]
    folder = cfg.path("external_dir")
    frames = [
        pd.read_csv(require_file(folder / f, "See data/external/SOURCES.md"), dtype=str)
        for f in (fcfg["files"] if files is None else files)
    ]
    daily = pd.concat(frames, ignore_index=True)
    month = pd.to_datetime(daily["Date"], format="%m/%d/%Y").dt.to_period("M")
    values = daily[list(fcfg["columns"])].astype("float64") / 100.0
    out = values.groupby(month.astype(str).to_numpy()).mean()
    out.index = pd.PeriodIndex(out.index, freq="M")
    out.columns = [int(m) for m in fcfg["maturities"]]
    return out.sort_index()


def loan_yields(loans: pd.DataFrame, curve: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Funding curve at each loan's issue month, one column per maturity."""
    months = pd.PeriodIndex(loans[cfg["split"]["date_column"]].dt.to_period("M"))
    missing = sorted(set(months.astype(str)) - set(curve.index.astype(str)))
    if missing:
        raise ValueError(f"No funding curve for issue months {missing[:3]} ...")
    return curve.reindex(months).to_numpy()


def maturities(cfg: Config) -> list[int]:
    return [int(m) for m in cfg["loss_pricing"]["funding"]["maturities"]]


__all__ = ["loan_yields", "maturities", "monthly_yields"]

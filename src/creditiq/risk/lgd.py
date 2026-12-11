"""Loss given default and exposure at default, measured on charged-off loans.

For a charged-off loan the file gives, in money:

    exposure at default (EAD) = funded_amnt - total_rec_prncp     principal still owed
    net recovery              = recoveries - collection_recovery_fee
    LGD                       = 1 - net recovery / EAD

The file has no recovery dates, so LGD is undiscounted. Recoveries keep arriving after the
charge-off, so loans charged off shortly before the snapshot may show too little recovered.

Three LGD models are compared on loans that defaulted out of time, from the simplest: one
mean, means by segment, and a linear regression on the applicant's features. The simplest
whose out-of-time R2 is within a registered tolerance of the best is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from creditiq.data.target import EXIT_DEFAULT, EXIT_TYPE_COLUMN
from creditiq.features.build_features import FeatureSpec, make_preprocessor
from creditiq.features.collinearity import screen_columns

LGD_MODELS = ("mean", "segments", "regression")
LGD_LABELS = {
    "mean": "One mean",
    "segments": "Mean by segment",
    "regression": "Linear regression on features",
}


def realised_loss(loans: pd.DataFrame) -> pd.DataFrame:
    """Exposure, recovery, LGD and loss of every defaulted loan (index kept)."""
    part = loans[loans[EXIT_TYPE_COLUMN].astype("string") == EXIT_DEFAULT]
    funded = part["funded_amnt"].astype("float64")
    ead = funded - part["total_rec_prncp"].astype("float64")
    if (ead <= 0).any():
        raise ValueError("A defaulted loan has no principal outstanding.")
    net = part["recoveries"].astype("float64") - part["collection_recovery_fee"].astype("float64")
    lgd = 1.0 - net / ead
    return pd.DataFrame(
        {
            "ead": ead,
            "ead_share": ead / funded,
            "net_recovery": net,
            "lgd": lgd,
            "loss": ead - net,
        },
        index=part.index,
    )


def r_squared(y: np.ndarray, pred: np.ndarray, reference: float) -> float:
    """``1 - SSE(pred) / SSE(reference)``: the share of squared error removed against a
    constant ``reference`` (the training mean), on the same loans."""
    y = np.asarray(y, dtype="float64")
    return float(1.0 - ((y - pred) ** 2).sum() / ((y - reference) ** 2).sum())


@dataclass
class LGDModel:
    """One of the three LGD models, fitted on the training defaults."""

    name: str
    mean: float
    clip: tuple[float, float]
    segment: str | None = None
    segment_means: dict[str, float] = field(default_factory=dict)
    preprocessor: Any = None
    columns: list[str] = field(default_factory=list)
    coef: np.ndarray | None = None
    intercept: float = 0.0

    def predict(self, loans: pd.DataFrame) -> np.ndarray:
        if self.name == "mean":
            out = np.full(len(loans), self.mean)
        elif self.name == "segments":
            keys = loans[self.segment].astype("string")
            out = keys.map(self.segment_means).astype("float64").fillna(self.mean).to_numpy()
        else:
            X = self.preprocessor.transform(loans)[self.columns].to_numpy("float64")
            out = self.intercept + X @ self.coef
        return np.clip(out, *self.clip)


def fit_lgd_models(
    defaults: pd.DataFrame,
    lgd: np.ndarray,
    spec: FeatureSpec,
    segment: str,
    clip: Sequence[float],
    clip_quantiles: Sequence[float],
    collinear_share: float,
) -> tuple[dict[str, LGDModel], dict[str, Any]]:
    """The three models, and an F-test of the regression against the single mean.

    ``lgd`` is the clipped realised LGD of ``defaults``, row-aligned. The regression leaves
    out the most frequent level of each categorical (the reference) and every column that
    is constant or (nearly) a linear combination of the others
    (``creditiq.features.collinearity``), so its coefficients are unique.
    """
    import statsmodels.api as sm

    y = np.asarray(lgd, dtype="float64")
    bounds = (float(clip[0]), float(clip[1]))
    mean = float(y.mean())
    keys = defaults[segment].astype("string")
    seg_means = pd.Series(y, index=defaults.index).groupby(keys.to_numpy()).mean()
    pre = make_preprocessor("linear", spec, {"clip_quantiles": list(clip_quantiles)})
    encoded = pre.fit_transform(defaults)
    columns = list(encoded.columns)
    left_out: list[dict[str, str]] = []
    for cat in spec.nominal_categoricals:
        group = [c for c in columns if c.startswith(f"{cat}_")]
        if group:
            ref = max(group, key=lambda c: (float(encoded[c].mean()), c))
            columns.remove(ref)
            left_out.append({"column": ref, "reason": "reference level"})
    columns, screened = screen_columns(encoded, columns, collinear_share)
    left_out += screened
    X = encoded[columns].to_numpy("float64")
    ols = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
    models = {
        "mean": LGDModel("mean", mean, bounds),
        "segments": LGDModel(
            "segments",
            mean,
            bounds,
            segment=segment,
            segment_means={str(k): float(v) for k, v in seg_means.items()},
        ),
        "regression": LGDModel(
            "regression",
            mean,
            bounds,
            preprocessor=pre,
            columns=columns,
            coef=np.asarray(ols.params[1:]),
            intercept=float(ols.params[0]),
        ),
    }
    test = {
        "n": int(len(y)),
        "n_features": len(columns),
        "left_out": left_out,
        "r2_in_sample": float(ols.rsquared),
        "f_statistic": float(ols.fvalue),
        "f_p_value": float(ols.f_pvalue),
    }
    return models, test


def choose_lgd_model(r2: dict[str, float], tolerance: float) -> str:
    """The simplest model whose out-of-time R2 is within ``tolerance`` of the best."""
    best = max(r2.values())
    for name in LGD_MODELS:
        if r2[name] >= best - tolerance:
            return name
    raise ValueError("No LGD model scored.")


__all__ = [
    "LGDModel",
    "LGD_LABELS",
    "LGD_MODELS",
    "choose_lgd_model",
    "fit_lgd_models",
    "r_squared",
    "realised_loss",
]

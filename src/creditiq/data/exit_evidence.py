"""Evidence behind the two dating rules: when a default is dated and what counts as a prepayment.

Nothing here feeds a model. The functions measure, on the loan file itself, how the
rules in :mod:`creditiq.data.target` compare with their alternatives.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from creditiq.data.target import (
    DAYS_PER_INSTALMENT,
    PAYMENTS_MADE_COLUMN,
    months_between,
    term_months,
)

EARLIER_RULE = "Month after the last payment (earlier rule)"


def _basics(loans: pd.DataFrame, target_cfg: Mapping[str, Any]) -> dict[str, np.ndarray]:
    hz = target_cfg["horizon"]
    status = loans[target_cfg["status_column"]].astype("string").str.strip()
    last_payment = pd.to_datetime(loans[hz["last_payment_date_column"]])
    snapshot = last_payment.max()
    issue = pd.to_datetime(loans[hz["issue_date_column"]])
    return {
        "is_default": status.isin(target_cfg["positive_statuses"]).to_numpy(),
        "is_paid": status.isin(target_cfg["negative_statuses"]).to_numpy(),
        "is_open": status.isin(target_cfg["excluded_statuses"]).to_numpy(),
        "status": status.to_numpy(),
        "last_payment_month": months_between(issue, last_payment).fillna(0).to_numpy(),
        "months_to_snapshot": months_between(
            issue, pd.Series(snapshot, index=loans.index)
        ).to_numpy(),
        "payments": loans[PAYMENTS_MADE_COLUMN].to_numpy().astype("float64"),
        "term": term_months(loans["term"]).to_numpy(),
        "snapshot": snapshot,
    }


def default_date_evidence(loans: pd.DataFrame, target_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """How the payment count changes the dating of defaults, and a check that it is right.

    The check uses the snapshot. A loan is charged off only after several months without
    payment, so a charged-off loan whose first missed payment is dated less than three
    months before the snapshot is dated too late. The fewer such loans, the better the rule.
    """
    b = _basics(loans, target_cfg)
    bad = b["is_default"]
    behind = (b["last_payment_month"] - b["payments"])[bad]
    bands = [
        ("None: stopped paying after the last payment", behind == 0),
        ("1 instalment", behind == 1),
        ("2 or 3 instalments", (behind >= 2) & (behind <= 3)),
        ("4 or more instalments", behind >= 4),
    ]
    lag_last_payment = b["months_to_snapshot"] - (b["last_payment_month"] + 1)
    lag_payment_count = b["months_to_snapshot"] - (b["payments"] + 1)
    typical = [int((bad & (lag_payment_count == g)).sum()) for g in range(7, 13)]
    past_due_months = int(target_cfg["horizon"]["default_days_past_due"]) // DAYS_PER_INSTALMENT
    open_90 = b["is_open"] & (b["payments"] + 1 + past_due_months <= b["months_to_snapshot"])
    late_status = np.char.startswith(b["status"].astype(str), "Late")
    return {
        "snapshot": str(pd.Timestamp(b["snapshot"]).to_period("M")),
        "n_defaults": int(bad.sum()),
        "instalments_behind": [
            {"behind": label, "n_loans": int(mask.sum()), "share": float(mask.mean())}
            for label, mask in bands
        ],
        "too_late_last_payment_rule": int((bad & (lag_last_payment < 3)).sum()),
        "too_late_payment_count_rule": int((bad & (lag_payment_count < 3)).sum()),
        "typical_defaults_per_month": float(np.mean(typical)),
        "lag_to_snapshot_payment_count": [
            {"months": g, "n_loans": int((bad & (lag_payment_count == g)).sum())}
            for g in range(0, 9)
        ],
        "open_loans_past_due": int(open_90.sum()),
        "open_loans_past_due_late_status": int((open_90 & late_status).sum()),
    }


def default_date_sensitivity(
    loans: pd.DataFrame,
    target_cfg: Mapping[str, Any],
    days_grid: Sequence[int] = (0, 30, 60, 90, 120, 150),
) -> list[dict[str, Any]]:
    """Default rate at each horizon when default is dated at other points of delinquency."""
    b = _basics(loans, target_cfg)
    horizons = [int(h) for h in target_cfg["horizon"]["months"]]
    chosen = int(target_cfg["horizon"]["default_days_past_due"])
    rows = [
        {
            "rule": EARLIER_RULE,
            "chosen": False,
            **{
                f"default_rate_{h}m": float(
                    (b["is_default"] & (b["last_payment_month"] + 1 <= h)).mean()
                )
                for h in horizons
            },
        }
    ]
    for days in days_grid:
        month = b["payments"] + 1 + days // DAYS_PER_INSTALMENT
        label = "First unpaid instalment falls due" if days == 0 else f"{days} days past due"
        rows.append(
            {
                "rule": label,
                "chosen": days == chosen,
                **{
                    f"default_rate_{h}m": float((b["is_default"] & (month <= h)).mean())
                    for h in horizons
                },
            }
        )
    return rows


def prepayment_evidence(
    loans: pd.DataFrame, target_cfg: Mapping[str, Any], max_months: int = 7
) -> dict[str, Any]:
    """Size of the final payment, in instalments, by how early a repaid loan ended.

    A loan that runs to schedule ends with a payment of about one instalment. A loan
    that is paid off early ends with a lump sum of roughly one instalment per month
    saved, plus one.
    """
    hz = target_cfg["horizon"]
    b = _basics(loans, target_cfg)
    paid = b["is_paid"]
    early = (b["term"] - np.maximum(b["last_payment_month"], 1))[paid]
    ratio = (loans["last_pymnt_amnt"].to_numpy() / loans[hz["installment_column"]].to_numpy())[paid]
    groups = [
        ("After the final scheduled month", early < 0),
        ("In the final scheduled month", early == 0),
    ]
    groups += [(f"{k} month{'s' if k > 1 else ''} early", early == k) for k in range(1, max_months)]
    groups.append((f"{max_months} or more months early", early >= max_months))
    rows = [
        {
            "ended": label,
            "n_loans": int(mask.sum()),
            "median_final_payment_in_instalments": float(np.median(ratio[mask])),
            "share_lump_sum": float((ratio[mask] > 1.5).mean()),
        }
        for label, mask in groups
        if mask.any()
    ]
    cutoffs = [
        {
            "months_early": c,
            "chosen": c == int(hz["prepayment_min_months_early"]),
            "n_prepayments": int((early >= c).sum()),
            "share_of_all_loans": float((early >= c).sum() / len(loans)),
        }
        for c in (1, 2, 3)
    ]
    return {"n_repaid": int(paid.sum()), "by_timing": rows, "cutoffs": cutoffs}

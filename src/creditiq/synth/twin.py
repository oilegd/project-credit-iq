"""The synthetic twin of the loan file: what it holds and how each column is made.

The twin has the columns of the cleaned loan file. They come from four sources:

1. **Gaussian copulas** (:mod:`creditiq.synth.copula`) for 22 application and origination
   columns, :data:`TWIN_COLUMNS`: one per term, issue year and delinquency record
   (:func:`fit_strata`). The record is nested (a major derogatory is a delinquency), so no
   single correlation can hold it; the years keep each year's mix in every column. Four
   columns are recoded so that rules hold by construction: the issue month as months from
   the first, the credit history as months before the issue month, the closed accounts
   (``total_acc - open_acc``), and the last major derogatory as months after the last
   delinquency where both are on file.
2. **Rules** for the columns that are functions of others: the grade is the first letter of
   the sub-grade; the rate is LendingClub's rate for the sub-grade in the issue month (the
   median of the real loans); the instalment is the annuity of amount, rate and term; and
   three links the copula would break are restored (:func:`apply_rules`).
3. **The Stage 4 hazard model** for how each loan ends: monthly default and prepayment
   hazards of the twin's own columns, exits drawn from them, and the repayment fields of the
   file written as the Stage 1 simulator writes them (:func:`add_outcomes`).
4. **Fixed values** for fields no model uses: no state, no late fees, no payment plan.

Every number is synthetic. A twin loan is drawn from distributions fitted on real loans; it is
not a real loan with noise added.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from creditiq.data.clean import EMP_LENGTH_CANONICAL
from creditiq.data.panel import EVENT_COLUMN, MONTH_COLUMN
from creditiq.data.simulator import (
    SimulationSpec,
    cumulative_incidence,
    draw_exits,
    repayment_columns,
)
from creditiq.data.target import LOAN_ID_COLUMN
from creditiq.features.build_features import SUB_GRADES
from creditiq.risk.cashflows import annuity_payment
from creditiq.survival.hazard import HazardMNL, _design, loan_terms, panel_positions
from creditiq.survival.mnlogit import MultinomialLogitFit, fit_multinomial_logit
from creditiq.synth.copula import ContinuousMarginal, GaussianCopula, OrdinalMarginal

ISSUE_COLUMN = "issue_d"
MISSING_LABEL = "<missing>"


@dataclass(frozen=True)
class TwinColumn:
    """One column of the copula.

    ``kind``: ``continuous`` (quantile grid), ``number`` (ordered numeric levels) or ``text``
    (levels in a stated order). ``order``: for text, ``natural`` (the listed levels) or
    ``risk`` (by the 12-month default rate of the fitting loans, lowest first). ``after``:
    where the named column is also on file, the copula holds this column's months after it
    (at least 0), so that this one is never the more recent.
    """

    name: str
    kind: str
    missing_at: str | None = None
    unit: float | None = None
    order: str | None = None
    levels: tuple[str, ...] = ()
    pool: bool = True  # pool levels held by too few loans
    label: str = ""
    after: str | None = None


TWIN_COLUMNS: tuple[TwinColumn, ...] = (
    TwinColumn("issue_month", "number", pool=False, label="Issue month (months from the first)"),
    TwinColumn("loan_amnt", "continuous", unit=25.0, label="Loan amount"),
    TwinColumn("annual_inc", "continuous", unit=1.0, label="Annual income"),
    TwinColumn("dti", "continuous", unit=0.01, label="Debt-to-income"),
    TwinColumn("revol_bal", "continuous", unit=1.0, label="Revolving balance"),
    TwinColumn(
        "revol_util", "continuous", missing_at="bottom", unit=0.001, label="Revolving utilisation"
    ),
    TwinColumn("credit_history_months", "number", label="Credit history (months)"),
    TwinColumn("open_acc", "number", label="Open accounts"),
    TwinColumn("closed_acc", "number", label="Closed accounts (total minus open)"),
    TwinColumn("delinq_2yrs", "number", label="Delinquencies, 2 years"),
    TwinColumn("inq_last_6mths", "number", label="Inquiries, 6 months"),
    TwinColumn("pub_rec", "number", label="Public records"),
    TwinColumn("collections_12_mths_ex_med", "number", label="Collections, 12 months"),
    TwinColumn(
        "mths_since_last_delinq",
        "number",
        missing_at="top",
        label="Months since last delinquency",
    ),
    TwinColumn(
        "mths_since_last_record", "number", missing_at="top", label="Months since last record"
    ),
    TwinColumn(
        "mths_since_last_major_derog",
        "number",
        missing_at="top",
        label="Months since last major derogatory",
        after="mths_since_last_delinq",
    ),
    TwinColumn(
        "emp_length",
        "text",
        missing_at="bottom",
        order="natural",
        levels=tuple(EMP_LENGTH_CANONICAL),
        label="Employment length",
    ),
    TwinColumn("sub_grade", "text", order="natural", levels=tuple(SUB_GRADES), label="Sub-grade"),
    TwinColumn("home_ownership", "text", order="risk", label="Home ownership"),
    TwinColumn("purpose", "text", order="risk", label="Purpose"),
    TwinColumn("verification_status", "text", order="risk", label="Income verification"),
    TwinColumn("initial_list_status", "text", order="risk", label="Initial listing"),
)
COLUMN_BY_NAME = {c.name: c for c in TWIN_COLUMNS}
NOMINAL = tuple(c.name for c in TWIN_COLUMNS if c.order == "risk")
WITH_MISSING = tuple(c.name for c in TWIN_COLUMNS if c.missing_at)

# The delinquency record, nested: a major derogatory (90 days or worse) is a delinquency.
STATES = ("none", "delinquency", "major")
STATE_TEXT = {
    "none": "no delinquency on file",
    "delinquency": "a delinquency, no major derogatory",
    "major": "a delinquency and a major derogatory",
}


def first_issue_month(loans: pd.DataFrame) -> pd.Period:
    return loans[ISSUE_COLUMN].min().to_period("M")


def issue_years(issue_month: np.ndarray, first_month: pd.Period) -> np.ndarray:
    """Calendar year of each issue month counted from ``first_month``."""
    first = first_month.year * 12 + first_month.month - 1
    return (first + np.asarray(issue_month, dtype="int64")) // 12


def delinquency_state(source: pd.DataFrame) -> np.ndarray:
    """Each loan's delinquency record: ``none`` on file, a ``delinquency`` without a major
    derogatory, or a ``major`` derogatory as well. A major derogatory without a delinquency
    on file (0.7% of the real loans) counts as ``none``."""
    d = source["mths_since_last_delinq"].notna().to_numpy()
    m = source["mths_since_last_major_derog"].notna().to_numpy()
    return np.where(~d, "none", np.where(m, "major", "delinquency")).astype(object)


def stratum_name(term: int, year: int | None, state: str) -> str:
    """Key of a stratum: term, issue year (``all`` for one copula over every year) and record."""
    return f"{int(term)}|{'all' if year is None else int(year)}|{state}"


def holdout_mask(loans: pd.DataFrame, share: float, rng: np.random.Generator) -> np.ndarray:
    """A random ``share`` of the loans of every term and issue month (rounded to whole loans)."""
    cell = (
        loans["term"].astype(str) + "|" + loans[ISSUE_COLUMN].dt.to_period("M").astype(str)
    ).to_numpy()
    out = np.zeros(len(loans), dtype=bool)
    groups = pd.Series(np.arange(len(loans))).groupby(cell).indices
    for key in sorted(groups):
        idx = groups[key]
        out[rng.choice(idx, size=int(round(share * len(idx))), replace=False)] = True
    return out


def loan_counts(loans: pd.DataFrame, first_month: pd.Period) -> pd.DataFrame:
    """Loans of each term and issue month (columns ``term``, ``issue_month``, ``n``)."""
    issue = loans[ISSUE_COLUMN].dt.to_period("M")
    month = (issue.dt.year - first_month.year) * 12 + (issue.dt.month - first_month.month)
    counts = pd.DataFrame({"term": loan_terms(loans), "issue_month": month.to_numpy("int64")})
    return (
        counts.value_counts()
        .rename("n")
        .reset_index()
        .sort_values(["term", "issue_month"])
        .reset_index(drop=True)
    )


def twin_source(loans: pd.DataFrame, first_month: pd.Period) -> pd.DataFrame:
    """The copula's columns of real (or twin) loans, with the three recoded columns."""
    issue = loans[ISSUE_COLUMN].dt.to_period("M")
    first_cr = loans["earliest_cr_line"].dt.to_period("M")
    out = pd.DataFrame(index=loans.index)
    for col in TWIN_COLUMNS:
        if col.name == "issue_month":
            out[col.name] = (issue.dt.year - first_month.year) * 12 + (
                issue.dt.month - first_month.month
            )
        elif col.name == "credit_history_months":
            out[col.name] = (issue.dt.year - first_cr.dt.year) * 12 + (
                issue.dt.month - first_cr.dt.month
            )
        elif col.name == "closed_acc":
            out[col.name] = loans["total_acc"].astype("float64") - loans["open_acc"].astype(
                "float64"
            )
        elif col.kind == "text":
            s = loans[col.name].astype("string")
            out[col.name] = s.astype(object).where(s.notna(), None)
        else:
            out[col.name] = pd.to_numeric(loans[col.name], errors="coerce").astype("float64")
    return out


# --- levels of ordered columns ----------------------------------------------------------------


@dataclass
class Levels:
    """The levels of an ordered column in their order; ``None`` is the missing level.

    Numbers beyond ``low`` or ``high`` are coded as those levels (bottom- and top-coding);
    a rare text level is coded as the level ``merged`` names.
    """

    kind: str  # "number" or "text"
    values: list[Any]
    low: float | None = None
    high: float | None = None
    merged: dict[str, str] = field(default_factory=dict)

    @property
    def missing_code(self) -> int | None:
        return self.values.index(None) if None in self.values else None

    def encode(self, column: pd.Series) -> np.ndarray:
        miss_code = self.missing_code
        if self.kind == "number":
            x = pd.to_numeric(column, errors="coerce").to_numpy("float64")
            missing = np.isnan(x)
            numbers = np.array([v for v in self.values if v is not None], dtype="float64")
            codes = np.empty(len(x), dtype="int64")
            if (~missing).any():
                if numbers.size == 0:
                    raise ValueError("A value is not one of the column's levels.")
                clipped = np.clip(x[~missing], self.low, self.high)
                pos = np.searchsorted(numbers, clipped)
                if not np.array_equal(numbers[np.minimum(pos, len(numbers) - 1)], clipped):
                    raise ValueError("A value is not one of the column's levels.")
                codes[~missing] = pos + (1 if miss_code == 0 else 0)
        else:
            s = column.astype(object)
            missing = s.isna().to_numpy()
            mapping = {v: i for i, v in enumerate(self.values) if v is not None}
            mapped = s[~missing].map(lambda v: mapping.get(self.merged.get(v, v), -1))
            codes = np.empty(len(s), dtype="int64")
            codes[~missing] = mapped.to_numpy("int64")
            if (codes[~missing] < 0).any():
                raise ValueError("A text value is not one of the column's levels.")
        if missing.any():
            if miss_code is None:
                raise ValueError("A missing value in a column without a missing level.")
            codes[missing] = miss_code
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        if self.kind == "number":
            table = np.array([np.nan if v is None else v for v in self.values], dtype="float64")
        else:
            table = np.array(self.values, dtype=object)
        return table[np.asarray(codes, dtype="int64")]


def number_levels(values: np.ndarray, missing_at: str | None, min_count: int) -> Levels:
    """Distinct values in order; the tails are top- and bottom-coded so that the first and
    last levels each hold at least ``min_count`` loans."""
    x = np.asarray(values, dtype="float64")
    present = x[~np.isnan(x)]
    if present.size == 0:  # never on file in these loans: one level, the missing one
        if missing_at not in ("bottom", "top"):
            raise ValueError("A column with missing values needs missing_at.")
        return Levels("number", [None])
    distinct, counts = np.unique(present, return_counts=True)
    low, high = float(distinct[0]), float(distinct[-1])
    if min_count > 1:
        if counts.sum() >= min_count:
            at_or_above = np.cumsum(counts[::-1])[::-1]
            at_or_below = np.cumsum(counts)
            high = float(distinct[at_or_above >= min_count].max())
            low = float(distinct[at_or_below >= min_count].min())
        if counts.sum() < min_count or low > high:
            # too few values for two tails of min_count each: one level, the middle value
            low = high = float(np.sort(present)[len(present) // 2])
    kept = [float(v) for v in distinct if low <= v <= high]
    if np.isnan(x).any():
        if missing_at not in ("bottom", "top"):
            raise ValueError("A column with missing values needs missing_at.")
        kept = [None, *kept] if missing_at == "bottom" else [*kept, None]
    return Levels("number", kept, low=low, high=high)


def text_levels(
    values: pd.Series, order: Sequence[str], missing_at: str | None, min_count: int
) -> Levels:
    """Levels present in ``values`` in the given order; a level held by fewer than
    ``min_count`` loans joins its neighbour in the order (the one before it, if any)."""
    counts = values.dropna().astype(str).value_counts()
    unknown = sorted(set(counts.index) - set(order))
    if unknown:
        raise ValueError(f"Levels without a place in the order: {unknown}")
    present = [v for v in order if counts.get(v, 0) > 0]
    kept = [v for v in present if counts[v] >= min_count] or present[:1]
    merged = {}
    for v in present:
        if v in kept:
            continue
        i = present.index(v)
        before = [w for w in present[:i] if w in kept]
        after = [w for w in present[i + 1 :] if w in kept]
        merged[v] = before[-1] if before else after[0]
    ordered: list[Any] = list(kept)
    if values.isna().any():
        if missing_at not in ("bottom", "top"):
            raise ValueError("A column with missing values needs missing_at.")
        ordered = [None, *ordered] if missing_at == "bottom" else [*ordered, None]
    return Levels("text", ordered, merged=merged)


def risk_orders(loans: pd.DataFrame, target: str) -> dict[str, list[str]]:
    """Levels of each unordered column by their default rate, lowest first (ties by name)."""
    out = {}
    for name in NOMINAL:
        rates = loans.groupby(loans[name].astype(str), observed=True)[target].mean()
        out[name] = sorted(rates.index, key=lambda v: (float(rates[v]), v))
    return out


# --- the copulas --------------------------------------------------------------------------------


def order_keys(source: pd.DataFrame, orders: Mapping[str, Sequence[str]]) -> np.ndarray:
    """Each column of :data:`TWIN_COLUMNS` as numbers in its order, a missing value at the end
    ``missing_at`` names. A text level is its position in the column's order (a level outside
    the order comes after it). Unlike the copula's codes, this needs no fitted levels, so it
    applies to any loans, including real loans held out of the fit."""
    out = []
    for col in TWIN_COLUMNS:
        if col.kind == "text":
            order = list(col.levels) if col.order == "natural" else list(orders[col.name])
            position = {v: float(i) for i, v in enumerate(order)}
            x = np.array(
                [np.nan if pd.isna(v) else position.get(v, len(order)) for v in source[col.name]],
                dtype="float64",
            )
        else:
            x = source[col.name].to_numpy("float64")
        fill = -np.inf if col.missing_at == "bottom" else np.inf
        out.append(np.where(np.isnan(x), fill, x))
    return np.column_stack(out)


def relative_columns(source: pd.DataFrame) -> pd.DataFrame:
    """The source columns as the copula holds them: a column with ``after`` becomes its months
    after that column, at least 0, where both are on file."""
    out = source.copy()
    for col in TWIN_COLUMNS:
        if col.after:
            x = out[col.name].to_numpy("float64").copy()
            a = out[col.after].to_numpy("float64")
            both = ~np.isnan(x) & ~np.isnan(a)
            x[both] = np.maximum(x[both] - a[both], 0.0)
            out[col.name] = x
    return out


@dataclass
class StratumModel:
    """The copula of the loans of one term, issue years and delinquency record, and how its
    columns are coded."""

    term: int
    levels: dict[str, Levels]
    copula: GaussianCopula
    n_fit: int
    years: tuple[int, ...] = ()
    state: str = ""

    def decode(self, values: Mapping[str, np.ndarray]) -> pd.DataFrame:
        """Copula output as a frame of the source columns."""
        out = {}
        for col in TWIN_COLUMNS:
            v = values[col.name]
            out[col.name] = v if col.kind == "continuous" else self.levels[col.name].decode(v)
        for col in TWIN_COLUMNS:
            if col.after:
                x = np.asarray(out[col.name], dtype="float64").copy()
                a = np.asarray(out[col.after], dtype="float64")
                both = ~np.isnan(x) & ~np.isnan(a)
                x[both] += a[both]
                out[col.name] = x
        return pd.DataFrame(out)


def fit_stratum(
    source: pd.DataFrame,
    term: int,
    orders: Mapping[str, Sequence[str]],
    points: int,
    min_count: int,
    max_classes: int,
    eigen_floor: float,
    years: tuple[int, ...] = (),
    state: str = "",
) -> StratumModel:
    source = relative_columns(source)
    levels: dict[str, Levels] = {}
    columns: dict[str, np.ndarray] = {}
    marginals: dict[str, ContinuousMarginal | OrdinalMarginal] = {}
    for col in TWIN_COLUMNS:
        count = min_count if col.pool else 1
        if col.kind == "continuous":
            x = source[col.name].to_numpy("float64")
            columns[col.name] = x
            marginals[col.name] = ContinuousMarginal.fit(
                x, points, col.missing_at, col.unit, min_tail=count
            )
            continue
        if col.kind == "number":
            lv = number_levels(source[col.name].to_numpy("float64"), col.missing_at, count)
        else:
            order = list(col.levels) if col.order == "natural" else list(orders[col.name])
            lv = text_levels(source[col.name], order, col.missing_at, count)
        levels[col.name] = lv
        codes = lv.encode(source[col.name])
        columns[col.name] = codes
        marginals[col.name] = OrdinalMarginal.fit(codes, len(lv.values))
    copula = GaussianCopula.fit(columns, marginals, max_classes, eigen_floor)
    return StratumModel(
        term=term,
        levels=levels,
        copula=copula,
        n_fit=int(len(source)),
        years=tuple(int(y) for y in years),
        state=state,
    )


def fit_strata(
    source: pd.DataFrame,
    term: np.ndarray,
    first_month: pd.Period,
    orders: Mapping[str, Sequence[str]],
    points: int,
    min_count: int,
    max_classes: int,
    eigen_floor: float,
    min_loans: int,
) -> dict[str, StratumModel]:
    """One copula per term, issue year and delinquency record. A term and record whose
    smallest year has fewer than ``min_loans`` loans get one copula over all their years."""
    year = issue_years(source["issue_month"].to_numpy("int64"), first_month)
    state = delinquency_state(source)
    out: dict[str, StratumModel] = {}
    for t in sorted(int(v) for v in np.unique(term)):
        for s in STATES:
            sel = (term == t) & (state == s)
            if not sel.any():
                continue
            years = sorted(int(y) for y in np.unique(year[sel]))
            groups = [(y, sel & (year == y)) for y in years]
            if min(int(g.sum()) for _, g in groups) < min_loans:
                groups = [(None, sel)]
            for y, rows in groups:
                out[stratum_name(t, y, s)] = fit_stratum(
                    source[rows],
                    t,
                    orders,
                    points,
                    min_count,
                    max_classes,
                    eigen_floor,
                    years=tuple(years) if y is None else (y,),
                    state=s,
                )
    return out


def state_shares(source: pd.DataFrame, term: np.ndarray) -> pd.DataFrame:
    """Share of each delinquency record among the loans of each term and issue month."""
    frame = pd.DataFrame(
        {
            "term": np.asarray(term, dtype="int64"),
            "issue_month": source["issue_month"].to_numpy("int64"),
            "state": delinquency_state(source),
        }
    )
    table = pd.crosstab([frame["term"], frame["issue_month"]], frame["state"], normalize="index")
    return table.reindex(columns=list(STATES), fill_value=0.0)


# --- rate card and rules ----------------------------------------------------------------------


@dataclass
class RateCard:
    """Median rate of the real loans of each sub-grade in each issue month."""

    rates: np.ndarray  # (sub-grades, months)
    first_month: pd.Period

    @classmethod
    def fit(cls, loans: pd.DataFrame, first_month: pd.Period, n_months: int) -> RateCard:
        issue = loans[ISSUE_COLUMN].dt.to_period("M")
        month = (issue.dt.year - first_month.year) * 12 + (issue.dt.month - first_month.month)
        table = (
            loans.assign(_m=month.to_numpy(), _g=loans["sub_grade"].astype(str))
            .groupby(["_g", "_m"])["int_rate"]
            .median()
            .unstack()
            .reindex(index=list(SUB_GRADES), columns=range(n_months))
        )
        filled = table.ffill(axis=1).bfill(axis=1)
        if filled.isna().any().any():
            raise ValueError("A sub-grade has no rate in any month.")
        return cls(filled.to_numpy("float64"), first_month)

    def rate(self, sub_grade: np.ndarray, month: np.ndarray) -> np.ndarray:
        row = pd.Index(SUB_GRADES).get_indexer(pd.Index(sub_grade.astype(str)))
        if (row < 0).any():
            raise ValueError("Unknown sub-grade.")
        return self.rates[row, np.asarray(month, dtype="int64")]


ENFORCED_RULES = (
    "delinquency",
    "delinquency_order",
    "public_record",
    "revolving",
    "accounts",
    "history",
    "grade",
    "rate_card",
    "instalment",
    "funded",
)


def rule_shares(
    loans: pd.DataFrame, card: RateCard, first_month: pd.Period, recent_months: int
) -> dict[str, float]:
    """Share of the loans of a cleaned file that keep each rule: those the twin is built to
    keep (:data:`ENFORCED_RULES`) and ``major_with_delinquency``, which the twin keeps at about
    the real file's rate."""
    msld = loans["mths_since_last_delinq"].astype("float64")
    term = loan_terms(loans)
    amount = loans["funded_amnt"].astype("float64").to_numpy()
    rate = loans["int_rate"].astype("float64").to_numpy()
    schedule = np.round(annuity_payment(amount, rate / 12.0, term), 2)
    issue = loans[ISSUE_COLUMN].dt.to_period("M")
    month = (issue.dt.year - first_month.year) * 12 + (issue.dt.month - first_month.month)
    util = loans["revol_util"].astype("float64")
    sub_grade = loans["sub_grade"].astype(str)
    instalment_gap = np.abs(loans["installment"].astype("float64").to_numpy() - schedule)
    card_rate = card.rate(sub_grade.to_numpy(), month.to_numpy("int64"))
    major = loans["mths_since_last_major_derog"].astype("float64")
    both = msld.notna() & major.notna()
    return {
        "delinquency": float(((loans["delinq_2yrs"] > 0) == (msld <= recent_months)).mean()),
        "delinquency_order": float((~both | (msld <= major)).mean()),
        "major_with_delinquency": float((~(major.notna() & msld.isna())).mean()),
        "public_record": float(
            ((loans["pub_rec"] > 0) == loans["mths_since_last_record"].notna()).mean()
        ),
        "revolving": float((~((loans["revol_bal"] == 0) & (util > 0))).mean()),
        "accounts": float((loans["open_acc"] <= loans["total_acc"]).mean()),
        "history": float((loans["earliest_cr_line"] < loans[ISSUE_COLUMN]).mean()),
        "grade": float((loans["grade"].astype(str) == sub_grade.str[0]).mean()),
        "rate_card": float(np.isclose(rate, card_rate, rtol=0, atol=1e-12).mean()),
        "instalment": float((instalment_gap <= 0.011).mean()),
        "funded": float((loans["funded_amnt"] == loans["loan_amnt"]).mean()),
    }


@dataclass
class RuleChanges:
    """How many twin loans each rule changed."""

    delinq_2yrs: int = 0
    pub_rec: int = 0
    revol_util: int = 0


def apply_rules(draw: pd.DataFrame, recent_months: int) -> RuleChanges:
    """Restore three links of the real file that a copula cannot hold exactly (in place).

    * A delinquency in the last 2 years (``delinq_2yrs > 0``) exactly when the last one was
      at most ``recent_months`` ago.
    * A public record (``pub_rec > 0``) exactly when its month is on file.
    * No utilisation without a balance: ``revol_bal = 0`` gives ``revol_util = 0``.

    The count is set to 0, or raised to 1, to agree with the months; utilisation follows the
    balance.
    """
    out = RuleChanges()
    recent = (draw["mths_since_last_delinq"] <= recent_months).to_numpy()
    d = draw["delinq_2yrs"].to_numpy("float64")
    new = np.where(recent, np.maximum(d, 1.0), 0.0)
    out.delinq_2yrs = int((new != d).sum())
    draw["delinq_2yrs"] = new
    on_file = draw["mths_since_last_record"].notna().to_numpy()
    p = draw["pub_rec"].to_numpy("float64")
    new = np.where(on_file, np.maximum(p, 1.0), 0.0)
    out.pub_rec = int((new != p).sum())
    draw["pub_rec"] = new
    util = draw["revol_util"].to_numpy("float64")
    fix = (draw["revol_bal"].to_numpy("float64") == 0.0) & (util > 0.0)
    out.revol_util = int(fix.sum())
    draw.loc[fix, "revol_util"] = 0.0
    return out


def loan_file_columns(
    draw: pd.DataFrame, term: int, first_month: pd.Period, card: RateCard
) -> pd.DataFrame:
    """The cleaned file's application and origination columns of twin loans."""
    issue = pd.PeriodIndex([first_month + int(m) for m in draw["issue_month"].to_numpy()], freq="M")
    history = draw["credit_history_months"].to_numpy("int64")
    amount = draw["loan_amnt"].to_numpy("float64")
    sub_grade = draw["sub_grade"].to_numpy().astype(str)
    rate = card.rate(sub_grade, draw["issue_month"].to_numpy())
    payment = np.round(annuity_payment(amount, rate / 12.0, np.full(len(draw), term)), 2)
    emp = pd.Series(draw["emp_length"].to_numpy(), dtype="string")
    out = pd.DataFrame(
        {
            "loan_amnt": amount.astype("int64"),
            "funded_amnt": amount.astype("int64"),
            "funded_amnt_inv": amount,
            "term": f"{term} months",
            "int_rate": rate,
            "installment": payment,
            "grade": pd.Series(sub_grade, dtype="string").str[0].to_numpy(dtype=object),
            "sub_grade": sub_grade,
            "emp_length": emp,
            "home_ownership": draw["home_ownership"].to_numpy().astype(str),
            "annual_inc": draw["annual_inc"].to_numpy("float64"),
            "verification_status": draw["verification_status"].to_numpy().astype(str),
            "issue_d": issue.to_timestamp(),
            "pymnt_plan": "n",
            "purpose": draw["purpose"].to_numpy().astype(str),
            "addr_state": pd.Series(pd.NA, index=range(len(draw)), dtype="string"),
            "dti": draw["dti"].to_numpy("float64"),
            "delinq_2yrs": draw["delinq_2yrs"].to_numpy("int64"),
            "earliest_cr_line": (issue - history).to_timestamp(),
            "inq_last_6mths": draw["inq_last_6mths"].to_numpy("int64"),
            "mths_since_last_delinq": draw["mths_since_last_delinq"].to_numpy("float64"),
            "mths_since_last_record": draw["mths_since_last_record"].to_numpy("float64"),
            "open_acc": draw["open_acc"].to_numpy("int64"),
            "pub_rec": draw["pub_rec"].to_numpy("int64"),
            "revol_bal": draw["revol_bal"].to_numpy("int64"),
            "revol_util": draw["revol_util"].to_numpy("float64"),
            "total_acc": (draw["open_acc"] + draw["closed_acc"]).to_numpy("int64"),
            "initial_list_status": draw["initial_list_status"].to_numpy().astype(str),
            "collections_12_mths_ex_med": draw["collections_12_mths_ex_med"].to_numpy("int64"),
            "mths_since_last_major_derog": draw["mths_since_last_major_derog"].to_numpy("float64"),
            "policy_code": 1,
            "application_type": "Individual",
        }
    )
    return out


# --- outcomes ---------------------------------------------------------------------------------


@dataclass
class Outcomes:
    """What the hazard model drew for each twin loan (row-aligned with the twin)."""

    event: np.ndarray
    event_month: np.ndarray
    exit_type: np.ndarray
    pd_12m: np.ndarray
    pd_life: np.ndarray
    lgd: np.ndarray


def add_outcomes(
    loans: pd.DataFrame,
    model: HazardMNL,
    lgd: ContinuousMarginal,
    spec: SimulationSpec,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, Outcomes]:
    """Draw how every loan ends from ``model``'s hazards and write the repayment fields.

    Loans are taken term by term, shortest first. ``loans`` must have a default index.
    """
    term = loan_terms(loans)
    issue = pd.PeriodIndex(loans[ISSUE_COLUMN], freq="M")
    parts = []
    n = len(loans)
    event = np.empty(n, dtype=object)
    event_month = np.zeros(n, dtype="int64")
    exit_type = np.empty(n, dtype=object)
    pd_12m = np.zeros(n)
    pd_life = np.zeros(n)
    lgd_all = np.zeros(n)
    for t in sorted(int(v) for v in np.unique(term)):
        rows = np.flatnonzero(term == t)
        part = loans.iloc[rows]
        h_d, h_p = model.hazards(part, max_month=t)
        exits = draw_exits(h_d, h_p, term[rows], issue[rows], spec, rng)
        cif_d, _ = cumulative_incidence(h_d, h_p)
        loss = lgd.from_uniform(rng.uniform(size=len(rows)))
        columns, _ = repayment_columns(
            part["funded_amnt"].to_numpy("float64"),
            part["int_rate"].to_numpy("float64"),
            term[rows],
            part["installment"].to_numpy("float64"),
            exits,
            loss,
            issue[rows],
            spec,
            part.index,
        )
        part = part.copy()
        for name, values in columns.items():
            part[name] = values.to_numpy() if isinstance(values, pd.Series) else values
        parts.append(part)
        event[rows] = exits.event
        event_month[rows] = exits.event_month
        exit_type[rows] = exits.exit_type
        pd_12m[rows] = cif_d[:, 11]
        pd_life[rows] = cif_d[:, t - 1]
        lgd_all[rows] = loss
    out = pd.concat(parts).sort_index()
    out["last_credit_pull_d"] = pd.Period(spec.snapshot, freq="M").to_timestamp()
    return out, Outcomes(event, event_month, exit_type, pd_12m, pd_life, lgd_all)


# --- the generator ----------------------------------------------------------------------------


@dataclass
class TwinGenerator:
    """Everything needed to draw a twin: no real loan is stored in it."""

    strata: dict[str, StratumModel]  # by :func:`stratum_name`
    state_shares: pd.DataFrame  # delinquency records by term and issue month (fitting loans)
    card: RateCard
    lgd: ContinuousMarginal
    hazard_model: HazardMNL
    spec: SimulationSpec
    first_month: pd.Period
    recent_delinquency_months: int
    columns: list[str]  # the cleaned file's columns, in order
    orders: dict[str, list[str]]  # levels of each unordered column, lowest default rate first

    def stratum_key(self, term: int, issue_month: int, state: str) -> str:
        """The stratum that draws loans of this term, issue month and delinquency record."""
        year = int(issue_years(np.array([issue_month]), self.first_month)[0])
        key = stratum_name(term, year, state)
        return key if key in self.strata else stratum_name(term, None, state)

    def stratum_keys(self, loans: pd.DataFrame) -> np.ndarray:
        """The stratum of each loan of a cleaned file."""
        src = twin_source(loans, self.first_month)
        months = src["issue_month"].to_numpy("int64")
        states = delinquency_state(src)
        return np.array(
            [
                self.stratum_key(t, m, s)
                for t, m, s in zip(loan_terms(loans), months, states, strict=True)
            ],
            dtype=object,
        )

    def draw(
        self, counts: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, RuleChanges]]:
        """Twin loans with ``counts`` loans per term and issue month (columns ``term``,
        ``issue_month``, ``n``); also the copula's output before the rules, by stratum.

        Each month's loans are split among the delinquency records by a multinomial draw with
        the fitting loans' shares of that term and month; each stratum then draws its loans
        given their issue months."""
        alloc = []
        for term, month, n in counts[["term", "issue_month", "n"]].itertuples(index=False):
            p = self.state_shares.loc[(int(term), int(month))].to_numpy("float64")
            for state, k in zip(STATES, rng.multinomial(int(n), p / p.sum()), strict=True):
                if k:
                    alloc.append((self.stratum_key(term, month, state), int(month), int(k)))
        table = pd.DataFrame(alloc, columns=["key", "issue_month", "n"])
        frames, raw, changes = [], {}, {}
        for key in sorted(table["key"].unique()):
            part = table[table["key"] == key]
            model = self.strata[key]
            months = np.repeat(part["issue_month"].to_numpy("int64"), part["n"].to_numpy("int64"))
            codes = model.levels["issue_month"].encode(pd.Series(months, dtype="float64"))
            values = model.copula.sample(rng, given=("issue_month", codes))
            raw[key] = values
            draw = model.decode(values)
            changes[key] = apply_rules(draw, self.recent_delinquency_months)
            frames.append(loan_file_columns(draw, model.term, self.first_month, self.card))
        loans = pd.concat(frames, ignore_index=True)
        return loans, raw, changes

    def outcomes(
        self, loans: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[pd.DataFrame, Outcomes]:
        out, truth = add_outcomes(loans, self.hazard_model, self.lgd, self.spec, rng)
        return out[self.columns], truth


# --- privacy ----------------------------------------------------------------------------------


def privacy_frame(loans: pd.DataFrame, first_month: pd.Period) -> pd.DataFrame:
    """The copula's columns and the term as the privacy measures compare them: a continuous
    column in whole units of its rounding (income to the dollar), so that a value equal up to
    the rounding counts as equal; ordered text as its position in its order."""
    src = twin_source(loans, first_month)
    out = pd.DataFrame(index=src.index)
    for col in TWIN_COLUMNS:
        x = src[col.name]
        if col.kind == "text" and col.order == "natural":
            position = {v: float(i) for i, v in enumerate(col.levels)}
            out[col.name] = [np.nan if pd.isna(v) else position[v] for v in x]
        elif col.kind == "text":
            out[col.name] = x
        elif col.unit:
            out[col.name] = np.rint(x.to_numpy("float64") / col.unit)
        else:
            out[col.name] = x
    out["term"] = loan_terms(loans).astype("float64")
    return out


# --- the generator as planted truth -----------------------------------------------------------


@dataclass
class HazardRefit:
    """The generator's hazard model fitted again on twin loans."""

    fit: MultinomialLogitFit
    free: np.ndarray  # coefficients estimated in the refit
    # covariates not estimated: "rare" (with the loans left out) or "determined"
    held: list[dict[str, Any]]
    n_loans: int


def determined_columns(X: np.ndarray, columns: Sequence[int], tol: float = 1e-9) -> list[int]:
    """The columns of ``X``, taken in the order given, that a constant and the columns before
    them give exactly: modified Gram-Schmidt on the centred columns, each projection done
    twice. A column counts as given when what is left of it is at most ``tol`` of its norm."""
    centred = np.asarray(X, dtype="float64") - np.asarray(X, dtype="float64").mean(axis=0)
    basis: list[np.ndarray] = []
    out: list[int] = []
    for j in columns:
        rest = centred[:, j].copy()
        norm = float(np.linalg.norm(rest))
        for _ in range(2):
            for b in basis:
                rest -= (b @ rest) * b
        left = float(np.linalg.norm(rest))
        if left <= tol * norm or left == 0.0:
            out.append(j)
        else:
            basis.append(rest / left)
    return out


def refit_hazards(
    model: HazardMNL, loans: pd.DataFrame, panel: pd.DataFrame, min_loans: int
) -> HazardRefit:
    """The generator's hazard model fitted again on other loans with its own design: the same
    preprocessing, covariates, baselines and free coefficients, started at its values.

    A covariate that is non-zero for fewer than ``min_loans`` of the loans cannot be
    estimated, and with no event among those loans its estimate does not exist. Those loans
    are left out and the covariate's coefficients are not estimated; the covariate is then
    zero for every loan that remains, so the model fitted is still exactly the generator's
    model for them. Leaving loans out by a covariate, not by an outcome, does not bias the
    estimates.

    A covariate that a constant and the covariates before it give exactly among the loans
    kept (as the count of public records gives the indicator of one when no loan has two)
    cannot be estimated either: any change to its coefficient is undone by the others. Its
    coefficients are held at the generator's values, as an offset to the linear predictors,
    which keeps the model exact; the others are then estimable.
    """
    Z = model.covariate_matrix(loans)
    q = len(model.baseline)
    free = (
        np.ones_like(model.fit.coef, dtype=bool) if model.fit.free is None else model.fit.free
    ).copy()
    kept = np.ones(len(loans), dtype=bool)
    held: list[dict[str, Any]] = []
    for j, name in enumerate(model.covariates):
        nonzero = kept & (Z[:, j] != 0.0)
        if nonzero.sum() < min_loans:
            held.append({"covariate": name, "reason": "rare", "loans_left_out": int(nonzero.sum())})
            free[:, q + j] = False
            kept &= ~nonzero
    estimated = [j for j in range(len(model.covariates)) if free[:, q + j].any()]
    determined = determined_columns(Z[kept], estimated)
    for j in determined:
        held.append({"covariate": model.covariates[j], "reason": "determined", "loans_left_out": 0})
        free[:, q + j] = False
    loans = loans[kept]
    panel = panel[panel[LOAN_ID_COLUMN].isin(loans[LOAN_ID_COLUMN])]
    Z = Z[kept]
    term = loan_terms(loans)
    pos = panel_positions(loans, panel)
    month = panel[MONTH_COLUMN].to_numpy().astype("int64")
    keep = month <= term[pos]
    pos, month = pos[keep], month[keep]
    y = panel[EVENT_COLUMN].to_numpy()[keep].astype("int64")
    X = _design(model.baseline, Z, pos, month, term[pos])
    offset = None
    if determined:
        planted = model.fit.coef[:, [q + j for j in determined]]  # (classes, held covariates)
        offset = Z[:, determined][pos] @ planted.T
    fit = fit_multinomial_logit(
        X,
        y,
        n_classes=3,
        available=model.rules.available(month, term[pos]),
        free=free,
        init=model.fit.coef,
        offset=offset,
    )
    return HazardRefit(fit=fit, free=free, held=held, n_loans=int(len(loans)))


__all__ = [
    "COLUMN_BY_NAME",
    "ENFORCED_RULES",
    "NOMINAL",
    "STATES",
    "STATE_TEXT",
    "TWIN_COLUMNS",
    "WITH_MISSING",
    "HazardRefit",
    "Levels",
    "Outcomes",
    "RateCard",
    "RuleChanges",
    "StratumModel",
    "TwinColumn",
    "TwinGenerator",
    "add_outcomes",
    "apply_rules",
    "delinquency_state",
    "determined_columns",
    "first_issue_month",
    "fit_strata",
    "fit_stratum",
    "holdout_mask",
    "issue_years",
    "loan_counts",
    "loan_file_columns",
    "number_levels",
    "order_keys",
    "privacy_frame",
    "refit_hazards",
    "relative_columns",
    "risk_orders",
    "rule_shares",
    "state_shares",
    "stratum_name",
    "text_levels",
    "twin_source",
]

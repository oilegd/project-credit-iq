# CreditIQ — Build Plan

*Final plan before the build, revised 2026-12-09: hour budgets and AI-process framing removed, scope trimmed to what the data can support. Replaces section 5 of `CREDITIQ_PLAN.md`, an earlier audit and plan that is not in this repository; the audit in sections 1 to 4 of that file still stands. Nothing here has been implemented.*

## Summary

1. **Goal:** one credit pipeline from loan data to a risk-based price, built on statistics, mathematics and machine learning, and documented in a Build Record.
2. **Three workstreams:** PD models with model-agnostic methods; survival analysis with loss, pricing and a competition game; synthetic data.
3. **Ten stages, one scope.** Each stage answers one question, passes one test and leaves one report.
4. **The loan data supports the chain:** recovery, payment and pricing fields are present; realised LGD is 0.89 and 56% of loans prepay early.
5. **The last stage creates synthetic volatile years** anchored to published loss and rate series: 2009, 2020 and 2022–2026.
6. **Two standard stress generators disagree** on who is hurt in a crisis; comparing them is a result in itself.
7. **Trimmed as unrealistic:** portfolio capital, RAROC, regulatory scenarios, regime-trained generators, generative and survival networks, and several secondary methods. Section 7 gives the reason for each.
8. **Few new dependencies:** statsmodels and interpret-core, plus torch for one benchmark. Core estimators are written by hand.

Labels: **[F]** fact seen or measured, **[A]** assumption, **[O]** opinion, **[U]** unverified.

---

## 1. Direction

In your words:

> "What I want is a full pipeline. We can go with survival analysis, NNs, game theory, pricing and etc. Rather than bloating it with engineering capacities, I want to focus on statistics, mathematics, and machine learning. Yes, what I want is a Build Record."
>
> "Lets do three things: New ML models + agnostic models, Survival analysis and further credit algorithms, and synthetic data."
>
> "what about creating new data based on key metrics for different more volatile years? ... We can try to create new data if we have open data for eg 2020, to compare it."
>
> "Could you get out of 'hours x AI' stuff? I don't think this is fitting for this project. And trim the unrealistic parts of the project."

What follows from that:

| Topic | In this plan |
| --- | --- |
| Centre of gravity | Modelling depth: PD, survival, loss, pricing, a game, synthetic data |
| Effort | No hour budgets and no sizes. One scope, built stage by stage; you can stop after any stage. |
| Build Record | A modelling record: decisions, inputs, tests, limits. No process bookkeeping. |
| Outputs | Reports, figures and the Build Record. The Streamlit app is frozen. |
| Out of scope | Release tooling, app restructuring, the LLM explainer, extending the topology work |

---

## 2. Facts the plan rests on

### 2.1 The loan data

Measured on the local file. **[F]**

| Fact | Value | Consequence |
| --- | --- | --- |
| Fixed-horizon default is observable for all 423,810 loans | Every unresolved loan made its last payment at least 47 months after issue | 12-, 24- and 36-month targets need no exclusions |
| Default rates on all loans | 12 months 3.1%, 24 months 9.4%, 36 months 13.9% (train), with default dated at 90 days past due | The headline target is 12 months |
| How loans end | Prepaid at least 1 month early 55.9%; paid in the final scheduled month or later 24.5%; charged off 16.7%; unresolved 3.0% | Default must be modelled together with prepayment |
| Loss and pricing fields | `int_rate`, `installment`, `grade`, `funded_amnt`, `total_pymnt`, `total_rec_prncp`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d` | LGD, EAD and pricing come from data |
| Realised LGD | Mean 0.890, median 0.888 on 70,830 charged-off loans, undiscounted | Close to the hypothetical 0.85 in `config/config.yaml:270` |
| Exposure at default | 63.1% of the original amount on average | Not the 1.0 in `config/config.yaml:271`; loss per default is about 0.56 of the loan |
| Actual pricing by grade | Rate 7.6% (A) to 25.6% (G); lifetime default 5.5% to 43.2%; payments per unit lent 1.076 to 1.132 | Pricing adequacy by grade can be checked |
| Monotone constraints | Test AUC 0.6992 against 0.6983 unconstrained | They cost nothing |
| 12-month default rate across 36 monthly vintages | 3.9% to 5.6% | Three calm years; no stress in the sample |

### 2.2 Open data for volatile years

Nine public series downloaded from FRED on 2026-12-09, quarterly from 1985. **[F]**

| Series | 2012–2014 mean | 2009 crisis | 2020–2021 | Latest |
| --- | --- | --- | --- | --- |
| Charge-off rate, other consumer loans (`COROCLACBS`, % a year) | 0.89 | 3.36 in 2009 Q2, 3.8× | 0.93 falling to 0.29, 0.33× | 1.35, the highest since 2011 |
| Charge-off rate, all consumer loans (`CORCACBS`) | 2.21 | 6.60 in 2010 Q1, 3.0× | 2.28 falling to 0.91 | 2.62 |
| Unemployment rate (`UNRATE`) | 7.20 | 9.93 | 13.00 in 2020 Q2 | 4.05 |
| 3-year Treasury yield (`DGS3`) | 0.61 | 2.24 in 2008 | 0.42 | 4.79 |

1. **Three kinds of volatile year are covered:** a loss spike (2009), a shock in which losses fell (2020), and a funding-cost rise (2022–2026).
2. **Unemployment alone does not predict these losses.** A regression fitted to 1985–2019 has an R² of 0.01 and misses both 2009 and 2020. Scenarios are therefore anchored on published loss rates directly.
3. **The generator matters.** Scaled to the 2009 peak, a proportional rule lifts a 1.5% loan to 5.7% and a 12% loan to 45.5%; a one-factor model lifts them to 12.3% and 27.5%.

### 2.3 Libraries

Resolved against the project environment in dry-run mode. **[F]**

| Use | Avoid, and why |
| --- | --- |
| statsmodels 0.15.0, interpret-core 0.7.8, torch 2.15.0: all install cleanly | lifelines, copulas, sdmetrics, hazardous: would downgrade pandas 3 to 2.3 |
| | pygam: would downgrade scipy |
| | SDV, CTGAN, alibi: Business Source License |
| | optbinning: 16 packages and a protobuf downgrade |
| | scikit-survival: GPL-3.0 |

Kaplan-Meier, cumulative incidence, monotone binning and the Gaussian copula are written by hand. **[O]** For a project about statistics, that is the better evidence anyway.

---

## 3. The pipeline

```mermaid
flowchart LR
  DATA["Real loans<br/>423,810"] --> S0["Stage 0<br/>Targets, loan-month panel,<br/>metrics"]
  S0 --> S2["Stage 2<br/>PD models: scorecard,<br/>monotone GBM, EBM, MLP"]
  S2 --> S3["Stage 3<br/>Model-agnostic layer:<br/>ALE, exact Shapley, surrogate"]
  S0 --> S4["Stage 4<br/>Competing-risks survival:<br/>default and prepayment"]
  S4 --> S5["Stage 5<br/>LGD, EAD, expected loss,<br/>break-even rate, cash flows"]
  S5 --> S6["Stage 6<br/>Two-lender pricing game"]
  S2 --> S6
  SIM["Stage 1<br/>Simulator with planted truth"] -. tests .-> S2
  SIM -. tests .-> S4
  SIM -. tests .-> S5
  DATA --> S7["Stage 7<br/>Synthetic twin"]
  OPEN["Published loss and rate series<br/>1985-2026"] --> S8["Stage 8<br/>Volatile years:<br/>2009, 2020, 2022-26"]
  S4 -. hazards with a calendar factor .-> S8
  S8 -. reruns .-> S5
  S8 -. reruns .-> S6
  S9["Stage 9<br/>Close-out and Build Record"]
```

Synthetic data has three jobs: the simulator proves methods are correct, the twin makes the data shareable, and the scenarios show the portfolio in years it never lived through.

---

## 4. Stages

### Stage 0 — Foundations

**Question.** What exactly is being predicted, and how will we know it is right?

| Item | Content |
| --- | --- |
| Build Record | Charter, decision log, input register, test list, warnings (section 5) |
| Targets | Default within 12, 24 and 36 months for all loans; exit type per loan: default, prepayment, maturity, still open |
| Loan-month panel | One row per loan per month on book, about 11.6 million rows **[F]**, built on a fixed sample of loans |
| Metrics | Gini, KS, PSI, Brier score, calibration slope and intercept; AUC and calibration at each horizon; bootstrap by issue month |

- **Rules to record:** default is dated when the oldest unpaid instalment became 90 days past due, counted from the principal repaid; prepayment means fully paid at least 1 month before the final scheduled payment; panel sample rate; seed. (Both rules were revised on 2026-12-10; the evidence is in the Stage 0 report and in decision D6 of the Build Record.)
- **Test:** status counts and fixed-horizon rates reproduce the values in section 2.1; `last_pymnt_d` stays on the feature deny-list (`src/creditiq/features/leakage_checks.py:37`).
- **Files:** `src/creditiq/data/target.py`, new `src/creditiq/data/panel.py`, `src/creditiq/models/evaluate.py`, `config/config.yaml:79-89`.
- **Also fixes:** the statement that a fixed-horizon PD cannot be built (`README.md:73`, `reports/model_card.md:39-40`).

### Stage 1 — Simulator with planted truth

**Question.** Do our estimators recover a truth we chose?

- **Method.** Simulated loans with known parameters: monthly default and prepayment hazards from a multinomial logit with chosen coefficients and baseline shape; a calendar-time factor, switched off here and reused in Stage 8; a snapshot date that cuts observation short.
- **Planted faults.** Two variants: a leaked outcome feature, and prepayment that depends on default risk. Later checks must catch both.
- **Test:** every estimator in stages 2, 4 and 5 recovers the planted values within a tolerance fixed in advance.
- **Files:** `src/creditiq/data/synthetic.py` (replacing the fixed last-payment date at line 144), new `tests/test_planted_truth.py`.

### Stage 2 — PD models

**Question.** How much does model complexity buy on this data?

| Model | What is built |
| --- | --- |
| Scorecard | Monotone WoE bins, information value, logistic regression with standard errors and Wald tests through statsmodels, points scaling |
| Monotone gradient boosting | LightGBM with constraints set on raw inputs |
| Explainable Boosting Machine | Additive model with pairwise interactions, through interpret-core |
| Neural network | A small multilayer perceptron, as a benchmark |

- **Expectation [O].** The network is unlikely to beat boosting on about 25 tabular features. A NeurIPS 2022 benchmark found tree models ahead on tabular datasets of about 10,000 rows **[F]**; this dataset is larger, so the expectation is mine. A clean negative result is still a result.
- **Comparison.** Gini differences with bootstrap intervals by issue month; calibration; rank agreement between models.
- **Rules to record:** the tolerance below which the simpler model wins, fixed before the test set is opened; each constraint's direction with a one-line economic reason.
- **Test:** leakage tests pass; no wrong-way step for constrained inputs; scorecard coefficients carry the expected signs.
- **Files:** new `src/creditiq/models/scorecard.py`, `src/creditiq/models/train.py:273`, `config/config.yaml:228-242`.

### Stage 3 — Model-agnostic layer

**Question.** Do four different models tell the same story about risk?

I read "agnostic models" as methods that need only a model's predictions, so they apply to all four models alike. Tell me if you meant something else.

| Method | What it answers |
| --- | --- |
| Partial dependence and ICE | Average and individual effect of one input |
| Accumulated local effects | The same, without extrapolating into impossible feature combinations |
| Exact Shapley values on feature groups | The cooperative-game definition, computed over all coalitions of about six groups, as a check on SHAP |
| Global surrogate | Whether a shallow tree can mimic the model, and how faithfully |

- **Game theory enters here first.** A Shapley value is the unique division of a payoff that satisfies efficiency, symmetry, the null-player property and additivity. Matching the exact value to SHAP shows what SHAP approximates.
- **Test:** on the simulator, accumulated local effects recover the planted effect shape; exact Shapley matches SHAP within tolerance on the same background sample.
- **Files:** `src/creditiq/explainability/` (new `ale.py`, `shapley_exact.py`, `surrogate.py`).

### Stage 4 — Competing-risks survival

**Question.** When does a loan default or prepay, and what PD term structure follows?

| Item | Content |
| --- | --- |
| Non-parametric | Kaplan-Meier by term and grade; cumulative incidence of default and prepayment (Aalen-Johansen) |
| The classic pitfall | Treating prepayment as censoring overstates default probability; the gap is measured |
| Discrete-time hazard model | Multinomial logit on the loan-month panel: continue, default or prepay, with a months-on-book baseline and origination features |
| Machine-learning version | The same target with multiclass LightGBM |
| PD term structure | Cumulative default probability per loan by month; its 12-month value is checked against Stage 2 |

- **Limits to state.** Features are fixed at origination. Calendar time, vintage and loan age cannot be separated cleanly. Curves beyond about 50 months rest on the 2012–2013 vintages only.
- **Test:** planted hazards recovered on the simulator; predicted default counts match observed counts by vintage; average 36-month cumulative incidence matches the observed 13.9% (train).
- **Files:** new `src/creditiq/survival/` (`nonparametric.py`, `hazard.py`, `term_structure.py`).
- **Why it matters:** it removes the exclusion of unresolved loans, gives a 12-month PD, and produces the prepayment curve that drives cash-flow timing.

### Stage 5 — Loss, pricing and cash flows

**Question.** What does a loan cost in expected loss, what rate breaks even, and when does the cash come back?

| Item | Content |
| --- | --- |
| LGD | Realised LGD per charged-off loan; one test of whether features explain it; segment means if they do not |
| EAD | Outstanding principal from the amortisation schedule, checked against the realised 63% |
| Expected loss | Per loan: survival × default hazard × LGD × EAD, summed over 12 months and over the loan's life; compared with realised losses by vintage |
| Break-even rate | The rate at which expected cash flows, net of losses, funding cost and servicing cost, are worth zero |
| Pricing review | Break-even rate against the rate Lending Club charged, by grade |
| Cash-flow profile | Expected monthly cash flows, weighted-average life and duration, with one prepayment sensitivity |

- **Rules to record:** funding curve (published Treasury yields at issue month), servicing cost, discount rate. Each with a source or a stated rule.
- **Limits to state.** Recovery timing is unknown, so LGD is undiscounted. Realised returns are compared at grade level, because per-loan payment timing is not in the file.
- **Test:** on the simulator the break-even rate matches its closed-form value; with zero default risk it equals funding plus cost; expected cash flows reconcile to realised `total_pymnt` by vintage.
- **Files:** new `src/creditiq/risk/lgd.py`, `expected_loss.py`, `pricing.py`, `cashflows.py`; `src/creditiq/risk/decision_analysis.py` takes the measured LGD and EAD.

### Stage 6 — Pricing game

**Question.** What is a better model worth in money when lenders compete?

- **Method.** Two lenders score the same real loans with different models. Each quotes its own break-even rate plus a margin; the borrower takes the lower quote; realised outcomes decide profit. The lender with the weaker model wins the loans it underpriced: the winner's curse.
- **Outputs.** A payoff table over a grid of margins, the stable pair of margins on that grid, and profit as a function of the Gini gap.
- **Reference [F].** Blöchlinger and Leippold (2006), "Economic benefit of powerful credit scoring", *Journal of Banking & Finance* 30(3).
- **Limit.** Only funded loans are in the data, so the game is played on those.
- **Test:** identical models earn identical profits; a perfect-foresight lender never loses to a noisy one.
- **Files:** new `src/creditiq/risk/competition.py`.

### Stage 7 — Synthetic twin

**Question.** Can we produce data that behaves like the real loans without containing any of them?

| Item | Content |
| --- | --- |
| Gaussian copula | Empirical marginals, mixed data types, missing-value patterns kept, fitted separately by term |
| Outcomes | Generated by the Stage 4 hazard model on the synthetic features |
| Fidelity | Per-column distribution distance; correlation-matrix distance |
| Utility | Train on synthetic, test on real; the Gini gap against train-on-real |
| Privacy | Distance to the closest real record, against the same figure for a real hold-out; exact-match rate |

- **Rules to record:** fidelity, utility and privacy thresholds, fixed before generation.
- **Test:** all three pass their thresholds.
- **Files:** new `src/creditiq/synth/` (`copula.py`, `evaluate.py`).
- **Why it matters:** anyone can run the pipeline without the Lending Club file.
- **Open point [U]:** whether data derived from the Lending Club file may be redistributed. The twin stays local until that is settled.

### Stage 8 — Volatile years

**Question.** What would this portfolio, these models and these prices have looked like in years far less calm than 2012–2014?

**Idea.** Keep the borrowers and change the calendar. Outcomes are regenerated by the Stage 4 hazard model with a calendar-time factor anchored to the published loss series; funding costs come from published yields.

| Scenario | Anchor |
| --- | --- |
| 2009 credit crisis | Losses at 3.8× the 2012–2014 level |
| 2020 shock | Unemployment at 13%, losses falling to 0.33× |
| 2022–2026 rate rise | 3-year yield at 4.8% against 0.6%; losses at 1.5× |

| Generator | How it works | Why it is here |
| --- | --- | --- |
| Proportional scaling | Every loan's default hazard is multiplied so the portfolio rate matches the index | Transparent baseline; ranking never changes |
| One-factor model | A common factor is backed out of the loss series; each loan's PD responds through an asset correlation | Standard credit mathematics; stress differs by risk level |

| Comparison | What it shows |
| --- | --- |
| Each synthetic year against its target loss rate | The generator works |
| Proportional against one-factor | Who carries the loss in a crisis: default rates by grade, expected loss, break-even rate, the pricing-game result |
| 2020 as the unemployment relation implies, against 2020 as observed | The size of the gap that support programmes opened, on this portfolio |
| Synthetic 2009 against real Lending Club loans issued 2007–2010 (optional) | Which generator is closer to what happened |

- **Output:** a scenario book, one table per scenario: PD by grade, Gini and calibration, expected loss, break-even rate against the rate charged, cash-flow profile.
- **Rules to record:** the anchor series (`COROCLACBS`); the bridge from bank loss rates to this portfolio (ratio to the 2012–2014 mean, with a sensitivity range); the asset correlation. The Basel text confirms that retail correlation varies with PD, but the constants are images I could not read, so they must be checked by eye **[U]**.
- **Limits to state.** Bank loans are not marketplace loans. Prepayment, recoveries and the borrower mix are held at their observed values, because no published series anchors them for this product. Every figure in this stage is synthetic and labelled so.
- **The optional comparison** needs the 2007–2018 Lending Club file from Kaggle (about 2.26 million rows **[F]**; licence **[U]**), which only you can download. That file ends before the pandemic, so 2020 is compared at aggregate level only.
- **Test:** each synthetic year reproduces its target; with the factor at zero the generator returns the Stage 4 results exactly; on the simulator a planted factor path is recovered.
- **Files:** new `src/creditiq/synth/scenarios.py`, `factor.py`; a small `data/external/` folder with the public series and their retrieval dates.

### Stage 9 — Close-out

- **Content.** Compile the Build Record into a short memo and a stage report; run the pipeline twice and compare outputs; rewrite the README around the pipeline.
- **Test:** identical rebuild; every non-data input has a source or a rule; every open warning is listed.

---

## 5. Build Record

A modelling record, kept as the work proceeds.

| Component | Holds |
| --- | --- |
| Charter | The question, what counts as done, what is out of scope; in your words |
| Decision log | Each modelling decision with its date and reason; in your words |
| Input register | Every non-data input (thresholds, tolerances, rates, seeds, sample rates) with a source or a rule |
| Tests | The test each stage must pass, with planted-truth tests marked |
| Warnings | Limits and caveats still open |
| External data | Each outside series or file, with source and retrieval date |
| Rebuild check | Evidence that two clean runs give the same outputs |

**Tests every stage shares.**

| Test | Meaning |
| --- | --- |
| No leakage | The feature deny-list and leakage tests pass |
| Reconciles | Counts and rates tie back to the raw data |
| Recovers truth | The estimator passes on the simulator |
| Inputs sourced | Nothing uses an unregistered number |
| Honest out-of-time | Results are reported on periods the model never saw, with intervals |
| Limits stated | Each known weakness is in the warnings list |

---

## 6. Sequence

| Order | Stage | State when it closes |
| --- | --- | --- |
| 1 | 0 Foundations | Fixed-horizon targets on all loans; metrics tested; the README claim corrected |
| 2 | 1 Simulator | A planted-truth test suite that later stages must pass |
| 3 | 2 PD models | One comparison table for four models, and a recorded choice |
| 4 | 4 Survival | Cumulative incidence curves and a PD term structure that agrees with Stage 2 |
| 5 | 5 Loss, pricing, cash flows | A break-even rate per loan, a pricing review by grade, a cash-flow profile |
| 6 | 3 Model-agnostic layer | The same explanations for all four models, side by side |
| 7 | 6 Pricing game | Profit against Gini gap |
| 8 | 7 Synthetic twin | A dataset with fidelity, utility and privacy results |
| 9 | 8 Volatile years | A scenario book for 2009, 2020 and 2022–2026 |
| 10 | 9 Close-out | Memo, stage report, Build Record, identical rebuild |

Stage 3 comes after Stage 5 on purpose: the chain from data to price is the spine, and explanations can be added to finished models without rework. Every stage leaves the project working, so the build can stop after any of them.

**Before Stage 0 starts** I need the charter in your own words, and to know whether I may commit as I go and on which branch.

---

## 7. What was trimmed, and why

| Removed | Reason |
| --- | --- |
| Portfolio capital (one-factor loss distribution) | The data-implied correlation is about 0.002 **[F]**. Three calm years cannot support a capital figure. |
| RAROC | It needs that capital figure. Pricing stops at the break-even rate. |
| Regulatory stress scenario | It is defined as an unemployment path, and unemployment does not predict these losses (R² 0.01 **[F]**). |
| Simulated factor paths | A time-series model fitted to one loss series, stacked on a bridge rule: assumptions on assumptions. |
| Generator trained across regimes; shifted borrower mix | Both need stressed loan-level data or a sourced target mix. Neither exists here. |
| Bondora data for 2020 | A different market, and its fields are unverified. |
| Generative network for the twin | The copula does the job; a second generator adds breadth, not evidence. |
| Survival network and Cox benchmark | They duplicate the hazard model, with no sign of a gain. |
| Conformal intervals, H-statistic, counterfactuals | Secondary methods; the layer keeps the four that carry the argument. |
| Adverse-selection demonstration | It would run on simulated applicants with assumed price sensitivity, so it would illustrate the assumption, not the data. |
| Rejected applicants in the simulator and the game | The data holds funded loans only. |
| Per-loan realised returns | Payment timing is not in the file; the review is done by grade. |
| Membership-inference testing of the twin | The closest-record test answers the practical question. |

One network remains, as the PD benchmark in Stage 2. One optional item remains, the comparison with real crisis-era loans in Stage 8, because it is the only thing that would add evidence instead of assumptions.

---

## 8. Decisions

| # | Decision | Default suggestion |
| --- | --- | --- |
| 1 | Meaning of "agnostic models" | Model-agnostic explanation methods, as in Stage 3 |
| 2 | Headline horizon | 12 months, with 36 as secondary |
| 3 | Scenario anchor | Non-card consumer loans (`COROCLACBS`), the closest match to personal loans |
| 4 | Real crisis-era loans for Stage 8 | Decide when Stage 8 opens |
| 5 | Synthetic twin | Keep it local until redistribution terms are checked |
| 6 | Public series in the repository | Keep the small FRED files with retrieval dates, so rebuilds are identical |
| 7 | Streamlit app, topology work | Frozen as they are |

---

## 9. Risks

| Risk | Mitigation |
| --- | --- |
| Breadth without depth: ten stages, none defensible in an interview | One written decision and one test per stage; stopping early is fine |
| Results disappoint: the network loses, LGD has no explainable variation, the game's effect is small | Each is a finding; it is stated plainly in the record |
| The loan-month panel is too large for memory | A fixed loan sample; quarterly periods as fallback |
| Synthetic stress is read as evidence of real stress performance | Every scenario figure is labelled synthetic; the optional comparison with real crisis-era loans |
| The bridge from bank loss rates to this portfolio is wrong | A recorded rule with a sensitivity range; results reported as ranges |
| Benign sample period | Stated in the warnings; no claim beyond what Stage 8 shows |

If the build has to stop early, the order of the sequence is also the order of priority: stages 0, 1, 2, 4 and 5 form the complete chain from data to price.

---

## 10. References

| Reference | Used for | Status |
| --- | --- | --- |
| Blöchlinger and Leippold (2006), *Journal of Banking & Finance* 30(3), 851–873 | Pricing game | **[F]** citation confirmed; full text not read |
| Stepanova and Thomas (2002), *Operations Research* 50(2), 277–289 | Survival analysis for personal loans | **[F]** citation confirmed |
| Banasik, Crook and Thomas (1999), *Journal of the Operational Research Society* 50(12), 1185–1190 | "Not if but when" | **[F]** citation confirmed |
| Grinsztajn, Oyallon and Varoquaux (2022), NeurIPS Datasets and Benchmarks | Trees against deep learning on tabular data | **[F]** citation confirmed |
| Basel Framework, CRE31 | Retail asset correlation | **[F]** CRE31.16 states that correlation varies with PD; constants not read |
| FRED series `COROCLACBS`, `CORCACBS`, `UNRATE`, `DGS3` | Scenario anchors | **[F]** downloaded 2026-12-09 |
| Federal Reserve FEDS Note, "Why is the default rate so low?" (4 March 2021) | The 2020 pattern | **[F]** exists; not read in full |
| Shapley (1953); Apley and Zhu (2020); Aalen and Johansen (1978) | Shapley value, accumulated local effects, cumulative incidence | **[U]** standard references, not re-checked |

- <https://ideas.repec.org/a/eee/jbfina/v30y2006i3p851-873.html>
- <https://ideas.repec.org/a/inm/oropre/v50y2002i2p277-289.html>
- <https://arxiv.org/abs/2207.08815>
- <https://www.bis.org/committees/bcbs/basel-framework/81395/chapter.pdf>
- <https://fred.stlouisfed.org/data/COROCLACBS>
- <https://fred.stlouisfed.org/data/CORCACBS>
- <https://www.federalreserve.gov/econres/notes/feds-notes/why-is-the-default-rate-so-low-20210304.htm>
- <https://www.kaggle.com/datasets/wordsforthewise/lending-club>

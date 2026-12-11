# CreditIQ: credit risk from default to price

**Lending Club loans issued 2012-2014 · default and prepayment as competing risks · PD, LGD,
exposure, expected loss and break-even rates · four PD models compared · every method checked
first on simulated loans with a known answer**

> **Educational portfolio project.** Nothing in this repository is validated or approved for
> real-world lending decisions. Scores are not regulatory probabilities of default.

CreditIQ follows a consumer loan from the application to the rate a lender would need to charge
for it, on the 423,810 Lending Club loans issued from 2012 to 2014. It asks when loans default
or are repaid early, how much model complexity buys, what a default costs, which rate covers
that cost and the funding, what a better model is worth when lenders compete, and what the same
loans would have done in 2009, 2020 and 2022. Every figure below was produced by the pipeline;
figures that come from simulated loans or scenarios are marked *(synthetic)*.

* How it was built, with every choice, input, test and open warning:
  [docs/BUILD_RECORD.md](docs/BUILD_RECORD.md). The plan it follows:
  [docs/CREDITIQ_BUILD_PLAN.md](docs/CREDITIQ_BUILD_PLAN.md).
* One report per stage, written by the stage's script: [reports/stages/](reports/stages).

**Repository:** <https://github.com/oilegd/project-credit-iq> · **Live demo:** not
deployed yet (see [Deployment](#10-deployment-streamlit-community-cloud)).

---

## 1. What it finds

**When loans end.** Of the 36-month loans issued in 2012-2013, 12.3% defaulted within the term,
54.0% were repaid early and 27.1% ran to maturity. Early repayment is a competing exit, not
censoring: treating it as censoring (one minus Kaplan-Meier) puts the share of these loans
defaulting within the term at 17.6% instead of 12.3%.
([Stage 4](reports/stages/04_survival.md))

**What model complexity buys.** On default within 12 months, the loans issued in the second
half of 2014 are ranked at a Gini of 0.281 by a points scorecard, 0.316 by an explainable
boosting machine, 0.319 by gradient boosting with monotone constraints and 0.318 by a neural
network. The three non-linear models lie within 0.003 of each other; the scorecard is 0.037
behind (0.032 to 0.046). The selection rule chose the monotone boosting after it was amended,
once the test split had been scored, to require that a model respect declared directions of
effect; the rule as first registered had chosen the explainable boosting machine (W16).
Calibrated on 2014 Q2, the chosen model's mean 12-month PD on the test loans is 3.05% against
3.20% observed.
([Stage 2](reports/stages/02_pd_models.md))

**What a default costs.** On average a charged-off loan still owed 63.1% of the amount lent,
and 89.0% of that was lost. Neither the grade nor the applicant's details predict the loss
out of time (R² of -0.002 and +0.004), so one mean is used.
([Stage 5](reports/stages/05_loss_pricing.md))

**Which rate breaks even.** The break-even rate makes a loan's expected cash, after defaults,
the 1% servicing fee and discounting on the Treasury curve of its issue month, equal to the
amount lent. For 2014 loans the default and prepayment hazards put it at 4.55% for grade A to
12.18% for grade G, against 7.48% to 25.87% charged. The 36-month loans of 2014 have all
ended: after the fee and funding they returned +5.9 to +8.0 per 100 lent in every grade. The
hazards separate the grades less than the outcomes did (8.5% to 21.0% expected to default,
5.1% to 35.8% did), so the break-even rates by grade are not a reliable guide.
([Stage 5](reports/stages/05_loss_pricing.md))

**Why the models score as they do.** Exact Shapley values over seven groups of inputs put
recent credit inquiries first in all four models. The scorecard and the monotone boosting
never move against a declared direction; the explainable boosting machine does on five
inputs. A tree of depth 3 reproduces 41% of the variation in the chosen model's log-odds.
([Stage 3](reports/stages/03_explanations.md))

**What a better model is worth.** Two lenders price the 36-month loans of April to December
2014 ($1,599m), each quoting its break-even rate plus a margin. They find no stable pair of
margins: undercutting runs down to about 1%, then one retreats and the cycle starts again.
With margins held at 2%, a challenger whose model ranks 0.041 worse in Gini than lender B's
earns $6.1m less than a copy of B would, about $1.5m for each 0.01 of Gini. The loans each
lender wins fall short of what it expected by more than when it lends alone: the winner's
curse, 0.42 and 0.24 per 100 lent.
([Stage 6](reports/stages/06_pricing_game.md))

**A synthetic twin of the file** *(synthetic)*. 423,810 loans drawn from 18 Gaussian copulas
keep every column within 0.021 of the real loans they were fitted on. Trained on the twin, the
Stage 2 model ranks held-out real loans 0.044 lower in Gini than when trained on real loans.
No twin loan copies a real one. One check fails: refitted on the twin, one of 3,650 copula
correlations lies 4.69 standard errors from its planted value, against a limit of 4.35 (open
question Q2). ([Stage 7](reports/stages/07_synthetic_twin.md))

**Volatile years** *(synthetic)*. The same loans are moved to other years. Their default
hazards follow the US banks' charge-off rate on consumer loans other than credit cards, and
their funding follows the Treasury curve of the new year.
* Moved to 2008-2011, as the charge-off rate peaks at 3.79 times its 2012-2014 level, 28% of
  the loans default instead of 12%. At the rates charged in 2014 the book loses 5.1 per 100
  lent instead of earning 5.8.
* A proportional rule and a one-factor model with the Basel retail correlation agree on the
  book but not on the grades. Grade A loses most under both, because its rate was only 1.3
  points above its break-even rate.
* In the 2022 rate rise, funding at 3.56% instead of 0.93% takes 4.11 per 100 lent from the
  book's value and the higher defaults 1.43.
* Checked against 2014-2017 as it happened, the bridge from the bank series to this
  portfolio fails: the bank series fell while these loans defaulted more than the calm model
  expected.

([Stage 8](reports/stages/08_volatile_years.md))

## 2. The pipeline

Each stage answers one question, is checked on simulated loans with a known answer, and
writes one report.

| Stage | Question | Method | Report |
| --- | --- | --- | --- |
| 0 Foundations | When does each loan default or end? | Default dated at 90 days past due by counting the instalments paid; default within 12, 24 and 36 months for every loan; a loan-month panel | [00](reports/stages/00_foundations.md) |
| 1 Simulator | Do the methods recover a known truth? | Loans in the file's own format with planted default and prepayment hazards, LGD and faults | [01](reports/stages/01_simulator.md) |
| 2 PD models | How much does model complexity buy? | Weight-of-evidence scorecard, explainable boosting machine, LightGBM with monotone constraints, neural network; one selection rule; calibration | [02](reports/stages/02_pd_models.md) |
| 4 Competing risks | When do loans default or prepay, and what PD follows for each horizon? | Aalen-Johansen cumulative incidence; a discrete-time multinomial-logit hazard model; PD term structures | [04](reports/stages/04_survival.md) |
| 5 Loss, price, cash | What does a loan cost, which rate breaks even, when does the cash come back? | Realised LGD and exposure; expected loss from the hazards; break-even rate on the Treasury curve; cash-flow profile and average life | [05](reports/stages/05_loss_pricing.md) |
| 3 Explanations | Do the four models agree on why? | Exact Shapley values by input group, accumulated local effects, individual conditional expectation, surrogate trees | [03](reports/stages/03_explanations.md) |
| 6 Pricing game | What is a better model worth when lenders compete? | Two lenders quoting break-even plus a margin; stable pairs of margins, best replies, winner's curse | [06](reports/stages/06_pricing_game.md) |
| 7 Synthetic twin | Can data behave like the loans without containing any of them? | Gaussian copulas by term, issue year and delinquency record; fidelity, utility and privacy checks | [07](reports/stages/07_synthetic_twin.md) |
| 8 Volatile years | What would 2009, 2020 and 2022 have done to this portfolio? | Calendar factor anchored to bank charge-off rates; proportional and one-factor generators; funding of the year | [08](reports/stages/08_volatile_years.md) |
| 9 Close-out | Does the pipeline rebuild, does every number have a rule or a source, is every open limit listed? | SHA-256 of every output after two runs; the input register against the configuration; open items read from the Build Record | [09](reports/stages/09_close_out.md) |

Stages are numbered by the plan and were built in the order shown: the chain from data to
price first, explanations once the models were final.

## 3. How the work is checked

| Check | What it means here |
| --- | --- |
| Planted truth | Each estimator runs on simulated loans whose answer is known and must recover it within 4 standard errors, or within the Bonferroni bound when many values are tested at once. |
| Out of time | Models are fitted on loans issued in 2012-2013, tuned on 2014 Q1, chosen and calibrated on 2014 Q2, and tested on 2014 Q3 and Q4, with intervals from a bootstrap over issue months. |
| No leakage | Every column of the file is classed by when it is known; outcome fields are refused by a hard-coded list. |
| Inputs registered | Every configuration value a stage uses has a rule or a source in [config/input_register.yaml](config/input_register.yaml); a test fails if a registered value differs from the configuration or a number in a registered section has no entry. |
| Rebuild | The whole pipeline, run from start to end, gave the files of the stages' own runs with the same SHA-256 hash, apart from those that record a fit time or a date (Build Record, section 7). |
| Warnings | Every known limit is numbered in the Build Record (section 5) and stays there, open or closed with its reason. |

Choices made during the build are listed in the Build Record (section 2) and await the
analyst's confirmation.

## 4. Data

* **Loans:** Sharar, M. Labib (2021). *12_13_14 Excel.xlsx*. figshare. Dataset.
  <https://doi.org/10.6084/m9.figshare.15074250.v1>: one sheet (`2012_13_14`), 423,810 loans
  x 51 columns, ~125 MB. Original publisher of the loan records: Lending Club.
* **Stated licence on Figshare:** CC0 1.0. A Figshare licence covers the uploader's
  contribution; it does **not** necessarily extinguish rights or terms attached by the original
  publisher (Lending Club). Treat upstream terms as potentially applicable.
* **Verification:** the local file's MD5 `244d12efa7b8c845263bf26b0d49ae7f` equals Figshare's
  published `computed_md5` (recorded in [`reports/data_dictionary.md`](reports/data_dictionary.md)).
* **Provenance caveat:** the Figshare description says "funded and matured loans", but the file
  contains 12,536 loans that were still `Current`, `Late` or `In Grace Period` at the snapshot
  (about March 2019).
* **Public series** in [`data/external/`](data/external): US Treasury par yield curves and
  FRED series (bank charge-off rates, unemployment), with sources and retrieval dates in
  [`data/external/SOURCES.md`](data/external/SOURCES.md).
* **Never committed:** raw, interim and processed data, the synthetic twin, trained models and
  metric files are git-ignored. The MIT [`LICENSE`](LICENSE) covers only original code.

## 5. Running it

Requires Python **3.11 or 3.12**. In Windows PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,tda,models]"
```

The `models` extra (interpret-core and torch) is needed only for the explainable boosting
machine and the neural network of Stage 2. Exact versions used:
[`requirements.txt`](requirements.txt).

Place the workbook at **`data/raw/12_13_14 Excel.xlsx`** (configurable via `paths.raw_file`).
Then run, one line at a time:

```powershell
python scripts/inspect_data.py          # parses the workbook once and caches it
python scripts/prepare_data.py          # cleaning, leakage audit, SQL summaries
python scripts/train_model.py --feature-set all
python scripts/evaluate_model.py --feature-set all
python scripts/generate_reports.py      # the original model's reports (section 8)
python scripts/build_horizon_data.py    # Stage 0
python scripts/run_planted_truth.py     # Stage 1
python scripts/build_pd_models.py       # Stage 2
python scripts/build_survival.py        # Stage 4
python scripts/build_loss_pricing.py    # Stage 5
python scripts/build_explanations.py    # Stage 3
python scripts/build_pricing_game.py    # Stage 6
python scripts/build_volatile_years.py  # Stage 8
python scripts/build_twin.py            # Stage 7
python -m pytest
```

With GNU make, `make pipeline` runs the same sequence. The twin comes last: its script stops
with an error after writing its outputs while the copula check fails (warning W34, question
Q2). The scripts of Stages 2 to 8 also take `--report-only`, which rewrites the report from
the saved metrics file. The tests run on simulated loans; the reconciliation with the real
file runs only where the file is present.

To check that the pipeline rebuilds identically, run it twice and take a manifest of every
output after each run:

```powershell
make pipeline; python scripts/close_out.py --manifest run1
make pipeline; python scripts/close_out.py --manifest run2 --compare run1 run2
```

`scripts/close_out.py` writes [reports/stages/09_close_out.md](reports/stages/09_close_out.md):
the files that differ, the input register checked against the configuration, and the
warnings, choices and questions still open in the Build Record.

## 6. Limits

The full list, with the status of each, is in the Build Record (section 5). The main ones:

* **Approved loans only.** Rejected applicants are not in the file, so every model describes
  the borrowers Lending Club funded.
* **Calm years.** The loans were issued in 2012-2014, and the hazard models give every issue
  date the default level of 2012-2013. The 2014 loans defaulted more: within 36 months, 1.02
  to 1.13 times what the models expected, by issue quarter (W18).
* **The default date is derived.** The export has no charge-off date or payment history; the
  date is counted from the principal repaid, and only charged-off loans are defaults (W1).
* **Loss is undiscounted.** The timing of recoveries is not in the file (Stage 5).
* **Scenarios are assumptions.** Stage 8 carries a bank series over to a marketplace lender,
  and that bridge failed the one period it can be checked on (W35). Prepayment, recoveries and
  the borrower mix are held at their observed values (W39).
* **The twin stays local.** Whether data derived from the Lending Club file may be passed on
  is not settled (Stage 7, P53).
* **Not validated for use.** No model here is a regulatory PD, an IFRS 9, CECL or Basel
  parameter, or a source of adverse-action reasons.

## 7. Repository layout

```
config/config.yaml          every setting; config/input_register.yaml gives each number's rule or source
src/creditiq/
  data/                     load · validate · clean · target · split · panel (loan-months) · simulator · exit_evidence
  features/                 build_features · leakage_checks · collinearity
  models/                   train · calibrate · evaluate · pd_models · scorecard · mlp · predict · artifacts
  survival/                 nonparametric (Kaplan-Meier, Aalen-Johansen) · mnlogit · hazard · term_structure · recovery
  risk/                     lgd · expected_loss · cashflows · funding · pricing · realised · competition · decision_analysis · segments
  explainability/           shapley_exact · ale · surrogate · shap_analysis · lime_tabular · permutation
  synth/                    copula · twin · evaluate (fidelity, utility, privacy) · factor · scenarios
  tda/                      mapper · persistence · lenses · point_cloud · insights
  reporting/                stage_reports · markdown · figures · interactive
scripts/                    one script per step of section 5
reports/stages/             one report per stage
docs/                       build plan, Build Record and memo
data/external/              public series (Treasury, FRED) with SOURCES.md
app/streamlit_app.py        dashboard of the original model (section 8)
tests/                      simulated data; the reconciliation with the real file runs where it is present
```

## 8. The original scoring model and dashboard

Before the build, CreditIQ was a scoring model for the lifetime outcome of resolved loans. It
remains in the repository, with its dashboard.

* **Model.** LightGBM on 20 applicant and bureau fields, calibrated with a sigmoid, predicting
  whether a loan ends charged off. Out-of-time test (loans issued 2014-07 to 2014-12): ROC-AUC
  0.698 (0.695 to 0.702), a Gini of 0.397. Part of that comes from the loan's term: within
  term the Gini is 0.306 for 36-month loans and 0.260 for 60-month loans (W5). On default
  within 12 months it ranks the loans of the same months at 0.283, the baseline Stage 2 had to
  beat.
* **Resolved loans only.** Loans still open at the snapshot are left out, which favours the
  headline figure; with them added under assumed outcomes the ROC-AUC is 0.674.
  [`reports/model_card.md`](reports/model_card.md) and
  [`reports/evaluation_summary.md`](reports/evaluation_summary.md) give the details.
* **Explanations and topology.** TreeSHAP, permutation importance and a tabular LIME, and a
  Mapper graph of the applicant space with persistence diagrams. These are descriptive; none
  measures a causal effect.
* **Decision simulation.** Expected loss and net value at score cut-offs, with the LGD (0.89)
  and the exposure at default (0.65 of the amount lent) measured in Stage 5 as totals over the
  charged-off loans; the 12% margin on a repaid loan is hypothetical. With these values a loan
  breaks even at a calibrated PD of 0.172.
* **Dashboard.** `streamlit run app/streamlit_app.py`: portfolio analysis, model performance,
  explanations, a risk calculator, the decision simulation, the Mapper graph and the model
  documentation. The app never trains; it reads saved artifacts and shows a setup message when
  they are missing.

## 9. Reproducibility

* **Seeds:** `project.random_seed` (42) for real loans and `simulator.seed` (11) for
  simulated loans, both in the input register.
* **Splits:** by issue date: train 2012-2013, validation 2014 Q1, calibration 2014 Q2, test
  2014 Q3-Q4.
* **Rebuild:** see the Build Record, section 7.
* **Platform:** validated on Windows 11 with Python 3.12 and the versions in
  [`requirements.txt`](requirements.txt).

## 10. Deployment (Streamlit Community Cloud)

Not deployed yet. The app runs from the repository with only `requirements.txt` installed (it
falls back to `src/` when the `creditiq` package is not installed) and reads
[`.streamlit/config.toml`](.streamlit/config.toml), which hides error details from visitors.

1. In Community Cloud choose this repository, branch `main`, entry point
   `app/streamlit_app.py`, and **Python 3.12** under *Advanced settings*. No secrets are
   needed.
2. **Runtime artifacts are git-ignored** (`models/`, `reports/metrics/`, `data/processed/tda/`).
   Without them the deployed app shows setup messages instead of predictions. Publishing them is
   the owner's decision:
   * `models/<feature_set>/*.joblib` and `metadata.json`, and the aggregate tables in
     `reports/metrics/<feature_set>/`, hold fitted parameters and aggregates, not loan records.
     Exclude `reports/metrics/data_profile.json`: it lists the most frequent raw values. Joblib
     files are pickles: load only artifacts you produced yourself.
   * `data/processed/tda/*.parquet` holds **row-level** standardised samples of real loans. Do
     not publish them; the Mapper page then shows its setup message.

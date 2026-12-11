# CreditIQ — memo

Compiled at close-out on 2026-12-11 from the [Build Record](BUILD_RECORD.md), which holds every choice, input, test and warning in full. Every figure comes from a stage report in [reports/stages/](../reports/stages). Labels as in the Build Record: **[F]** measured by the pipeline, **[O]** opinion; *(synthetic)* marks simulated loans or scenarios.

This is an educational project. Nothing in it is validated for lending, and no score is a regulatory probability of default.

## What the project does

CreditIQ follows the 423,810 Lending Club loans issued from 2012 to 2014 from the application to the rate a lender would need to charge. Nine stages each answer one question. Each checks its method first on simulated loans with a known answer and writes one report.

## What it found

1. **Default and early repayment compete.** Of the 36-month loans issued in 2012–2013, 12.3% defaulted within the term and 54.0% were repaid early. Treating early repayment as censoring would put defaults at 17.6% **[F]**. ([Stage 4](../reports/stages/04_survival.md))
2. **Beyond a scorecard, model complexity buys little.** On default within 12 months, the loans issued in the second half of 2014 are ranked at a Gini of 0.281 by a points scorecard. Three non-linear models reach 0.316 to 0.319, within 0.003 of each other **[F]**. The monotone boosting was chosen under a selection rule amended after the test split had been scored (W16). ([Stage 2](../reports/stages/02_pd_models.md))
3. **A default costs most of what is still owed.** On average a charged-off loan still owed 63.1% of the amount lent, and 89.0% of that was lost. Neither the grade nor the applicant's details predict the loss out of time **[F]**. ([Stage 5](../reports/stages/05_loss_pricing.md))
4. **The 2014 rates covered the costs, but not grade by grade as the models expected.** The hazard models put the break-even rate at 4.55% for grade A and 12.18% for grade G, against 7.48% and 25.87% charged. The 36-month loans of 2014 have all ended. After the servicing fee and Treasury funding they returned +5.9 to +8.0 per 100 lent in every grade. The models separate the grades less than the outcomes did: they expected 8.5% to 21.0% of the loans to default, and 5.1% to 35.8% did **[F]**. ([Stage 5](../reports/stages/05_loss_pricing.md))
5. **The four models agree on what matters.** Exact Shapley values put recent credit inquiries first in all four. The scorecard and the monotone boosting never move against a declared direction of effect; the explainable boosting machine does on five inputs **[F]**. ([Stage 3](../reports/stages/03_explanations.md))
6. **Competition has no resting point.** Two lenders that quote break-even plus a margin have no stable pair of margins: they undercut each other, and then one retreats. With margins held at 2%, each 0.01 of Gini is worth about $1.5m on $1,599m lent. Each lender's loans fall short of its expectation by 0.42 and 0.24 per 100 lent more than when it lends alone: the winner's curse **[F]**. ([Stage 6](../reports/stages/06_pricing_game.md))
7. **A synthetic twin of the file comes close** *(synthetic)*. Every column is within 0.021 of the real loans the twin was fitted on, and no twin loan copies a real one. A model trained on the twin ranks real loans 0.044 lower in Gini. One check fails: question Q2 below. ([Stage 7](../reports/stages/07_synthetic_twin.md))
8. **A 2009-like year turns the 2014 book into a loss** *(synthetic)*. If the charge-off rate of US banks on consumer loans other than credit cards is carried over, 28% of the loans default instead of 12%. At the 2014 rates the book then loses 5.1 per 100 lent instead of earning 5.8. In a 2022-like rate rise, funding alone takes 4.11 per 100 lent from the book's value. The bridge from the bank series to these loans fails the one check the data allow (W35). ([Stage 8](../reports/stages/08_volatile_years.md))

## How far to trust it

* **Checks.** Each estimator is run first on simulated loans with a known answer, and each passes except the twin's copulas (Q2). Models are tested on loans issued after those they were fitted on, with intervals. A hard-coded list refuses every outcome field as a model input, and a test checks it. The whole pipeline, run from start to end, gave the same files as the stages' own runs, apart from those that record a fit time or a date; it also rewrote two rows of the data dictionary, which the original project had left older than its configuration. Every number in the build's configuration sections has a rule or a source in the input register (193 entries) **[F]**.
* **Main limits.** Only approved loans are in the file. The models learn calm years: the 2014 loans defaulted 1.02 to 1.13 times what they expected within 36 months (W18). The default date is derived from the principal repaid (W1). Losses are undiscounted. The scenarios rest on a bridge that failed its check (W35). 33 of the 39 warnings are open. All are listed in the Build Record (section 5) and in the [close-out report](../reports/stages/09_close_out.md).

## What is still open

For Onur to decide:

1. **The charter** (Build Record, section 1): the question, what counts as done, what is out of scope. Not yet written.
2. **The modelling choices.** 65 of the 66 (P1–P66) were made during the build, most with the plan's default, and await confirmation. Changing one means changing its value in `config/config.yaml` and its register entry, then rebuilding.
3. **Question Q2.** How should the copulas' planted-truth check change? Proposed **[O]**: two checks that do not rest on the normal's far tail.
4. **Question Q3.** Should the 2009 scenario be set against real Lending Club loans of 2007–2010? This needs a file only Onur can download.
5. **Sharing derived data.** May data derived from the Lending Club file, such as the twin, be passed on (P53)? Until that is settled it stays on this machine.
6. **Review of the build.** D8 named the repository, [oilegd/project-credit-iq](https://github.com/oilegd/project-credit-iq). The build was pushed there at close-out, before Onur's review of it (D7), so the review starts from what is published.

The rebuild check compared one full run of the pipeline with the stages' own runs (Build Record, Stage 9 tests). The commands for comparing two full runs are in the README (section 5).

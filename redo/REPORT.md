# MOLOA Phases 2 and 3, redone

18 December 2026; the review rule was added on 19 December. Data: the 2022 Freddie Mac sample, 50,000 loans, 1,788,639 monthly records from January 2022 to September 2025. Code and raw output: this folder (see [README.md](README.md)).

## Result

| | Redone |
|---|---|
| Phase 2: month-six Cox concordance | **0.826 ± 0.012** (origination data alone: 0.788) |
| Phase 3: loan modification | Entering a modification trial plan: **+12.3 points** current or paid off six months later (+8.1 to +16.5), **+5.0** at twelve months (−1.4 to +11.4), +2.6 at eighteen (−6.1 to +10.7) |
| Phase 3 as a review rule | Flagging the riskiest 5% of loans at month six catches **37%** of the defaults in months 7 to 24 (33% to 40%), against 23% from ranking on origination data alone. The rank does not order loans once they are distressed |

Both published figures were artefacts. The redone ones are smaller and hold up to the checks listed below.

## One fault behind both: the loan-age clock restarts

The monthly file's loan-age field goes back to 0 in the month a loan is modified. It does so for 417 loans, each time exactly in the month of the first modification. The notebook keys every window on that field, so a modified loan's months after its modification were read as its first months again, and its months before distress were read as months after it.

Also: delinquency status `RA` (REO acquisition) was parsed as 0, the code for a current loan (171 loan-months, 27 loans).

`moloa_build.py` counts months from each loan's first record, which never restarts. As a check that the raw file is read the same way, it also rebuilds the notebook's ten derived columns the notebook's way, and they equal the saved master table for all 50,000 loans. On the corrected clock, 907 loans reach 90+ days within 24 months instead of 911, and the month-six delinquency summary changes for 138 loans.

## Phase 2: month-six monitoring

Cohort: 48,889 loans with a month-six record and no 90+ days by month six; 793 default in months 7 to 24 (1.6%). Three repeats of five-fold cross-validation.

Step 1 of the script reproduces the published figure to within 0.001. Each later step changes one thing:

| Step | Concordance |
|---|---|
| 2. Phase 1 score cross-fitted, nothing else changed | 0.865 ± 0.010 |
| 3. Loans already in default by month six removed; clock starts at month six | 0.836 ± 0.012 |
| 4. Months counted without the restart | 0.824 ± 0.012 |
| 5. KalmanHD features fitted on training folds only (the redone model) | **0.826 ± 0.012** |

What each step removes:

1. **Label leakage.** Notebook cell B13 refits Phase 1 on all 50,000 loans and scores those same loans. On them the hand-off score has AUC 0.958 (router) and 0.993 (XGBoost); out of fold the same model has 0.75. The Cox model gave that score a coefficient of about +20, and the cross-validation could not see it because the score was fixed before the folds were drawn. In the redo a loan's score never comes from a model that saw its label, and inside each fold the training rows' scores never saw the test fold either.
2. **Outcome inside the features.** 154 loans were already 90+ days late by month six and stayed in the cohort.
3. **The clock.** For 134 loans in the cohort, "months 1 to 6" included months after a later modification. 110 of them defaulted by month 24; a modification follows serious delinquency, so those months marked the loans that had gone bad.
4. Smaller: the `MI_CANCELLATION` flag is updated after purchase and is dropped from Phase 1; a month-six LTV of 999 is a missing-value code; the KalmanHD decoder had been fitted on all loans.

Comparisons on the same cohort:

| Model | Concordance |
|---|---|
| Origination features and cross-fitted Phase 1 score | 0.788 |
| Origination features only | 0.779 |
| Month-six features only | 0.651 |
| Redone model with plain recency features instead of KalmanHD | 0.827 |
| Redone model with a logistic Phase 1 score | 0.836 |
| Gradient boosting on the redone model's inputs | 0.806 |
| Outcome shuffled (check) | 0.506 |

What the redone model does: the riskiest 1% of loans at month six default at 36% by month 24 and hold 22% of the defaults; the riskiest 5% hold 36%, against 23% from origination data alone.

KalmanHD adds under 0.002 overall. Among the 1,236 loans that were late at least once by month six it lifts concordance from 0.79 to 0.84; three plain features (status in month six, months late, months since last late) reach 0.87. The reimplementation matches the notebook's forecaster (training error 0.0205 against 0.0206).

## Phase 3: loan modification

**The published comparison.** From the raw file the script reproduces it exactly: 201 modified loans, 85.6% cured against 60.7%, +24.9 points before weighting. With the same definitions on the corrected clock it is 252 modified loans, 35.7% against 63.6%: **−27.9 points**. Of the 172 loans counted as modified and cured, 152 were cured only through misplaced months: current months from before their distress (88 loans) or from after the modification (106).

Neither number is an effect. A modification comes a median of 10 months after the first 60+ days late, and only 86 came within six months, so the six-month cure window closed before most treatments began. Loans that cure quickly never need one.

**The redesign** is a sequential target-trial emulation.

- A trial starts in every month in which a loan was 60+ days late the month before, had never been in a trial plan or been modified, was not in a forbearance or repayment plan, and has the full follow-up in the data.
- Treated: the loan enters a modification trial plan that month. A permanent modification follows a three-month plan (60% of plans become permanent within six months), so entering is the decision and completing is already an outcome.
- Outcome: twelve months later the loan is current or was paid off in full. Liquidations count against. Repurchased loans are left out.
- Covariates are all measured before the trial month: months late, payments made in the last three months, time since first 60+, forbearance, deferral and disaster history, current LTV, balance, rate, calendar month, and origination credit score, DTI, LTV, occupancy, purpose and channel.
- Estimate: the effect on the loans that entered a plan. Comparison months are weighted by the odds of entering; a doubly robust estimate with cross-fitted models sits beside it. Intervals resample whole loans (1,000 times for the primary analysis, 250 for the others); the doubly robust intervals come from loan-level influence sums.

Primary analysis: 295 entrants and 3,467 comparison loan-months from 1,194 loans.

| Analysis | Entrants | Effect, points | 95% interval |
|---|---|---|---|
| **12 months (primary)**: 54.9% against 49.9% | 295 | **+5.0** | −1.4 to +11.4 |
| Doubly robust, logistic models | 295 | +4.9 | −1.9 to +11.8 |
| Doubly robust, gradient boosting | 295 | +6.4 | −0.2 to +12.9 |
| 6 months: 55.6% against 43.3% | 477 | +12.3 | +8.1 to +16.5 |
| 18 months | 168 | +2.6 | −6.1 to +10.7 |
| 12 months, only loans 90+ days late | 272 | +4.1 | −3.8 to +10.7 |
| 12 months, forbearance and repayment-plan months kept | 311 | +6.4 | +0.1 to +12.5 |
| 12 months, repurchased loans counted against | 302 | +5.4 | +0.1 to +10.3 |
| 12 months, outcome "not 60+ days late" | 295 | +5.2 | −1.0 to +11.6 |
| 12 months, loans that leave in the trial month dropped | 295 | +6.0 | −1.1 to +12.1 |

Reading: entrants are clearly more often current six months later, when a completed plan has just set the loan to current by itself. The gap is about five points at twelve months and three at eighteen, and those intervals include zero. A lasting effect is not established, and nothing near the first-published effect is compatible with the data.

Checks: the largest standardised covariate difference falls from 0.70 to 0.04 after weighting; the weighted comparison group has an effective size of 989; no comparison month carries more than 0.4% of the weight; shuffling treatment within calendar month 200 times gives a mean of −0.02 points (95% of shuffles between −6.2 and +6.1).

**What it cannot say.** A borrower enters a plan by accepting an offer and making a payment; the data hold no income, hardship or contact history. An unrecorded factor tied to both entry and outcome by a risk ratio of 1.43 would explain the twelve-month estimate away. The comparison is "enter this month" against "not this month": within twelve months 37% of comparison months belong to loans that enter a plan later and 12% to loans that get a payment deferral. One origination year, plans entered in 2023 and 2024.

**Conditional effects.** A T-learner's outcome models reach AUC 0.57 and 0.62 out of fold. Splitting trials at its median predicted effect gives +4.1 points in the "high" half and +5.0 in the "low" half (difference −0.8, interval −13.6 to +10.9). It finds no loans that benefit more, so per-loan recommendations built on conditional effects (the notebook's InterventionAgent) are not supported. Phase 3 is therefore a review rule (next section).

## Phase 3 as a review rule

Added 19 December 2026 (`moloa_triage.py`, `results_triage.json`). The redo above leaves a per-loan treatment recommender nothing to stand on, so Phase 3 no longer recommends a treatment. It decides who a person should look at, and this section measures what that is worth.

**The rule.** At month six, flag the riskiest 5% of the landmark cohort by the redone Phase 2 model for early review. When a loan first reaches 60+ days late, send it to human review.

**What the month-six flag catches.** Each loan's percentile is its rank within its test fold, averaged over the three repeats, so no loan is ranked by a model that saw its outcome. 48,889 loans, 793 defaults in months 7 to 24 (1.6%).

| Review budget | Loans flagged | Defaults caught | Share of the defaults | Flagged loans that default | Share caught ranking on origination data alone |
|---|---|---|---|---|---|
| Riskiest 1% | 489 | 176 | 22% (20% to 25%) | 36% | 7% |
| Riskiest 5% | 2,444 | 290 | **37%** (33% to 40%) | 12% | 23% |
| Riskiest 10% | 4,889 | 394 | 50% (46% to 53%) | 8% | 39% |
| Every loan late by month six, no model | 1,236 | 207 | 26% | 17% | |

Between the riskiest 1% and 5%, 6% of loans default. Outside the riskiest 5%, 1.1% do, and those loans hold 63% of the defaults. Flagged loans that default do so a median of 7 months after month six.

**How much of that is the model.** Flagging every loan that was late by month six, with no model, catches 26% of the defaults at half the budget. At that same budget the model catches 29%. Of the 2,444 loans in the riskiest 5%, 826 were late by month six. The other 1,618 were never late, and 91 of them default (5.6%, against 1.2% of all never-late loans). The model's own contribution is those never-late loans: 91 of the 586 defaults among loans with a clean record at month six.

**It does not order distressed loans.** 2,001 cohort loans first reach 60+ days late after month six, a median of 16 months later; 484 of them had been in the riskiest 5%. Among these loans a higher month-six percentile does not go with a worse path:

| Outcome after the first 60+ days late | Rate | AUC of the month-six percentile | AUC on origination data alone |
|---|---|---|---|
| 90+ days late, REO or liquidated within six months | 66% | 0.510 (0.484 to 0.540) | 0.518 (0.489 to 0.545) |
| Not current or paid off after twelve months | 40% | 0.584 (0.550 to 0.615) | 0.579 (0.547 to 0.608) |

By third of the month-six percentile, 64%, 69% and 66% get worse within six months. That is why the rule sends every distressed loan to review instead of the highest-ranked first.

**What it cannot say.** Nothing here measures what a review does for a loan. The flag says where later defaults are concentrated; whether looking earlier changes anything is the question the trial-plan estimate above leaves open. The 5% budget is an example, not an optimum. The Phase 2 figures above are averages over test folds (36.5% at the 5% budget); here the flags are pooled over the cohort (36.6%).

## Phase 1

Unchanged in substance. Its label moves for 4 loans on the corrected clock. With that and without `MI_CANCELLATION`, XGBoost's out-of-fold AUC goes from 0.754 to 0.749; logistic regression reaches 0.795.

## Not redone

The other Phase 2 figures (XGBoost 0.9755, router 0.9515, 96.91% agreement with Phase 1) and the Phase 3 policy comparison rest on the same leaked score and restarting clock. They are not re-estimated here and should not be quoted. The demos no longer show them: the original pipeline's Phase 2 and Phase 3 prediction files are gone from `demo/`.

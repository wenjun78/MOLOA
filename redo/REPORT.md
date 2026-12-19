# MOLOA Phases 2 and 3, redone

18 December 2026; the review rule and the pooled Phase 3 were added on 19 December, and the Phase 1 score that Phase 2 takes was changed the same day. Data: the 2022 Freddie Mac sample, 50,000 loans, 1,788,639 monthly records from January 2022 to September 2025; the pooled Phase 3 adds the 2018 to 2021 and 2023 to 2025 samples (399,996 loans in all). Code and raw output: this folder (see [README.md](README.md)).

## Result

| | Redone |
|---|---|
| Phase 2: month-six Cox concordance | **0.836 ± 0.014** (origination data alone: 0.803) |
| Phase 3: loan modification | Entering a modification trial plan, eight origination years pooled (2018 to 2025): **+10.7 points** current or paid off six months later (+8.7 to +12.5), **+6.1** at twelve months (+3.9 to +8.3), +3.1 at eighteen (+0.6 to +5.6). On the 2022 sample alone the twelve-month interval included zero: +5.0 (−1.4 to +11.4) |
| Phase 3 as a review rule | Flagging the riskiest 5% of loans at month six catches **37%** of the defaults in months 7 to 24 (33% to 40%), against 25% from ranking on origination data alone. The rank does not order loans once they are distressed |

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
| 5. KalmanHD features fitted on training folds only | 0.826 ± 0.012 |
| 6. Phase 1 score from a logistic regression instead of gradient boosting (the adopted model) | **0.836 ± 0.014** |

What each step removes:

1. **Label leakage.** Notebook cell B13 refits Phase 1 on all 50,000 loans and scores those same loans. On them the hand-off score has AUC 0.958 (router) and 0.993 (XGBoost); out of fold the same model has 0.75. The Cox model gave that score a coefficient of about +20, and the cross-validation could not see it because the score was fixed before the folds were drawn. In the redo a loan's score never comes from a model that saw its label, and inside each fold the training rows' scores never saw the test fold either.
2. **Outcome inside the features.** 154 loans were already 90+ days late by month six and stayed in the cohort.
3. **The clock.** For 134 loans in the cohort, "months 1 to 6" included months after a later modification. 110 of them defaulted by month 24; a modification follows serious delinquency, so those months marked the loans that had gone bad.
4. Smaller: the `MI_CANCELLATION` flag is updated after purchase and is dropped from Phase 1; a month-six LTV of 999 is a missing-value code; the KalmanHD decoder had been fitted on all loans.

**Step 6 is a choice, not a correction.** Up to step 5 the Phase 1 score is a cross-fitted gradient-boosted model's. A logistic regression on the same origination features ranks better, both on Phase 1's own outcome (out-of-fold AUC 0.795 against 0.749) and inside the month-six model, where concordance is higher in all 15 test folds (by 0.010 on average, 0.002 to 0.020). MOLOA uses it from 19 December 2026. It was chosen after both had been run on these folds, so 0.836 is not an untouched estimate; with two candidates and a gain in every fold the flattery is small, and running both on other origination years is the way to remove it. The router still makes the Phase 1 approve-or-review decision, where it leads on F1.

Comparisons on the same cohort, with the adopted model's Phase 1 score unless a row says otherwise:

| Model | Concordance |
|---|---|
| Origination features and the Phase 1 score | 0.803 |
| Origination features only, no score | 0.779 |
| Month-six features only | 0.651 |
| Adopted model without the KalmanHD features | 0.835 |
| Adopted model with plain recency features instead of KalmanHD | 0.837 |
| Adopted model, ridge penalty 0.1 | 0.832 |
| Gradient boosting on the adopted model's inputs | 0.804 |
| Step 5, with the gradient-boosted Phase 1 score | 0.826 |
| Origination features and the gradient-boosted Phase 1 score | 0.788 |
| Outcome shuffled (check) | 0.506 |

What the adopted model does: the riskiest 1% of loans at month six default at 36% by month 24 and hold 22% of the defaults; the riskiest 5% hold 37%, against 26% from origination data alone.

KalmanHD adds under 0.002 overall (0.835 to 0.836). Among the 1,236 loans that were late at least once by month six it lifts concordance from 0.80 to 0.85; three plain features (status in month six, months late, months since last late) reach 0.87. The reimplementation matches the notebook's forecaster (training error 0.0205 against 0.0206).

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

Reading: entrants are clearly more often current six months later, when a completed plan has just set the loan to current by itself. The gap is about five points at twelve months and three at eighteen, and those intervals include zero. On this sample alone a lasting effect is not established, and nothing near the first-published effect is compatible with the data. The pooled analysis below settles the twelve-month question.

Checks: the largest standardised covariate difference falls from 0.70 to 0.04 after weighting; the weighted comparison group has an effective size of 989; no comparison month carries more than 0.4% of the weight; shuffling treatment within calendar month 200 times gives a mean of −0.02 points (95% of shuffles between −6.2 and +6.1).

**What it cannot say.** A borrower enters a plan by accepting an offer and making a payment; the data hold no income, hardship or contact history. An unrecorded factor tied to both entry and outcome by a risk ratio of 1.43 would explain the twelve-month estimate away. The comparison is "enter this month" against "not this month": within twelve months 37% of comparison months belong to loans that enter a plan later and 12% to loans that get a payment deferral. One origination year, plans entered from December 2022 to September 2024.

**Conditional effects.** A T-learner's outcome models reach AUC 0.57 and 0.62 out of fold. Splitting trials at its median predicted effect gives +4.1 points in the "high" half and +5.0 in the "low" half (difference −0.8, interval −13.6 to +10.9). It finds no loans that benefit more, so per-loan recommendations built on conditional effects (the notebook's InterventionAgent) are not supported. Phase 3 is therefore a review rule (below).

## Phase 3 on eight origination years

Added 19 December 2026 (`moloa_phase3_years.py`; `results_phase3_years.json` for 2022 to 2025 and `results_phase3_2018_2025.json` for all eight years). On the 2022 sample alone the twelve-month interval includes zero. More loans can settle that; a different model cannot. Seven more sample years were added in two steps, first 2023 to 2025 and then 2018 to 2021, and each time the same analysis was run on all the loans together. The plan, [PLAN_more_years.md](PLAN_more_years.md), and its addendum were each committed before any estimate on the years they add was computed: every year supplied is used, no definition changes, and the primary result is the pooled twelve-month effect.

**Three looks at the twelve-month effect.** Each look after the first is also read at the level that shares 0.05 among the looks so far.

| Look | Origination years | Entrants | Effect, points | 95% interval | Stricter level |
|---|---|---|---|---|---|
| 1 | 2022 | 295 | +5.0 | −1.4 to +11.4 | |
| 2 | 2022 to 2025 | 591 | +5.4 | +1.1 to +9.8 | 97.5%: +0.4 to +10.4 |
| 3 | 2018 to 2025 | 2,074 | **+6.1** | +3.9 to +8.3 | 98.3%: +3.4 to +8.7 |

The stricter levels come from 4,000 resamples of whole loans; at 99% the third look gives +3.1 to +8.9, and none of its resamples is at or below zero. Reading the stricter level was not in the first plan: it was added after the second look, because it can only make a reading more cautious, and the addendum then fixed it for the third.

**Data.**

| Origination year | Loans | Monthly records | Ever 60+ days late | Entered a trial plan | Entrants with 6 months of follow-up | With 12 | With 18 |
|---|---|---|---|---|---|---|---|
| 2018 | 50,000 | Jan 2018 to Jun 2026 | 3,463 | 730 | 589 | 565 | 536 |
| 2019 | 50,000 | Jan 2019 to Jun 2026 | 3,510 | 606 | 466 | 446 | 408 |
| 2020 | 50,000 | Jan 2020 to Jun 2026 | 1,607 | 292 | 216 | 199 | 179 |
| 2021 | 50,000 | Jan 2021 to Jun 2026 | 1,613 | 444 | 333 | 273 | 216 |
| 2022 | 50,000 | Jan 2022 to Sep 2025 | 2,256 | 711 | 477 | 295 | 168 |
| 2023 | 50,000 | Jan 2023 to Jun 2026 | 1,915 | 615 | 389 | 266 | 117 |
| 2024 | 50,000 | Jan 2024 to Jun 2026 | 1,117 | 278 | 97 | 30 | 2 |
| 2025 | 49,996 | Jan 2025 to Jun 2026 | 276 | 14 | 0 | 0 | 0 |

All the files but the 2022 one are in the layout Freddie Mac introduced with Release 47 (July 2026): 31 and 35 fields, where the 2022 file in hand has 32 and 32. `moloa_build.py` reads both. Three things are read differently and none is an outcome: the payment-deferral flag for the current period is `C` where it was `Y`; a delinquency status of `XX` (not available) occurs only on a loan's first record (10 loans of 2024 and 13,520 of 2025) and is kept as missing; and 4 loans of 2025 have no monthly record and are left out. Pooling forces two changes to the analysis: a loan's follow-up is judged against the last month of its own year's file, and the models get an indicator for each origination year after the first.

**Checks before reading.** With the 2022 sample alone the changed scripts reproduce `results_phase3.json` value for value, and inside each pooled run the 2022 loans alone give those estimates and intervals again. Inside the eight-year run the 2022 to 2025 loans alone give the second look's estimates and intervals again. `recount_trials.py`, which shares no code with the other scripts and takes its fields by position from the raw monthly file, gives the same entrants, comparison months and unweighted outcome rates for each of the eight years.

Primary analysis: 2,074 entrants and 27,114 comparison loan-months from 7,965 loans. Plans were entered between February 2019 and June 2025.

| Analysis | Entrants | Effect, points | 95% interval |
|---|---|---|---|
| **12 months (primary)**: 62.6% against 56.5% | 2,074 | **+6.1** | +3.9 to +8.3 |
| Doubly robust, logistic models | 2,074 | +6.0 | +3.6 to +8.5 |
| Doubly robust, gradient boosting | 2,074 | +7.2 | +5.0 to +9.4 |
| Overlap weights | 2,074 | +6.3 | +4.1 to +8.5 |
| 6 months: 57.5% against 46.8% | 2,567 | +10.7 | +8.7 to +12.5 |
| 18 months: 66.6% against 63.5% | 1,626 | +3.1 | +0.6 to +5.6 |
| 18 months, doubly robust, logistic models | 1,626 | +2.6 | −0.2 to +5.5 |
| 18 months, doubly robust, gradient boosting | 1,626 | +3.8 | +1.4 to +6.2 |
| 12 months, only loans 90+ days late | 1,994 | +6.0 | +4.1 to +8.2 |
| 12 months, forbearance and repayment-plan months kept | 2,316 | +7.0 | +5.1 to +9.1 |
| 12 months, repurchased loans counted against | 2,105 | +6.2 | +3.8 to +8.3 |
| 12 months, outcome "not 60+ days late" | 2,074 | +7.1 | +4.8 to +9.1 |
| 12 months, loans that leave in the trial month dropped | 2,074 | +6.9 | +4.7 to +9.2 |

The twelve-month interval comes from 1,000 resamples of whole loans and the pooled eighteen-month one from 4,000; the other rows use 250, so the ends of their intervals carry more resampling noise.

**Reading, by the rules fixed beforehand.** The twelve-month interval excludes zero, at 95% and at the 98.3% that allows for three looks: the effect holds across the eight origination years. Loans that enter a trial plan are current or paid off about six points more often a year later than comparable loans that did not enter that month. Both doubly robust estimates and all five sensitivity runs agree. The gain is a little over half the six-month one.

Eighteen months is no longer open, but it is less secure: +3.1 points (+0.6 to +5.6). At the 98.3% that allows for three looks its interval is +0.1 to +6.2: it holds there only just, and at 99% it does not (−0.1 to +6.4). One of the two doubly robust checks reaches zero (+2.6, −0.2 to +5.5), and 2018 is the only year whose own interval excludes zero (+6.4; 2019 alone gives +0.6).

**Before and after 2022.** The addendum asked whether the added years, which met distress around the 2020 to 2021 forbearance programme, differ from 2022 to 2025. They do not: at twelve months the difference is +0.6 points (−4.6 to +5.5), so the pooled figure is a fair summary and leads.

| | 2018 to 2021 | 2022 to 2025 | Difference |
|---|---|---|---|
| 6 months | +10.0 (+7.5 to +12.0), 1,604 | +11.7 (+8.3 to +14.6), 963 | −1.7 (−5.2 to +2.6) |
| 12 months | +6.1 (+3.2 to +8.4), 1,483 | +5.4 (+1.1 to +9.8), 591 | +0.6 (−4.6 to +5.5) |
| 18 months | +3.1 (+0.6 to +5.5), 1,339 | +1.5 (−3.8 to +7.8), 287 | +1.6 (−5.5 to +7.7) |
| 12 months, forbearance and repayment-plan months kept | +6.7 (+4.3 to +8.8), 1,704 | +6.7 (+2.0 to +11.5), 612 | −0.1 (−5.4 to +4.2) |

Each cell gives the effect, its 95% interval and the entrants. By calendar period of the trial month, at twelve months:

| Trial month | Entrants | Effect, points | 95% interval | Comparison months followed by a payment deferral within 12 months |
|---|---|---|---|---|
| To February 2020 | 59 | +6.2 | −6.7 to +16.4 | 2% |
| March 2020 to December 2021 | 389 | +7.7 | +4.1 to +11.4 | 16% |
| From January 2022 | 1,626 | +6.4 | +3.7 to +9.0 | 10% |

One expectation written in the addendum did not hold. It said that comparison loans in the added years would mostly go on to a payment deferral. In the primary design 11% of their comparison months were followed by a deferral within twelve months, against 10% for 2022 to 2025 (and 16% for trial months from March 2020 to December 2021). The likely reason is that a deferral then usually came straight after forbearance, and months that follow a forbearance month are outside the primary design. The run that keeps those months gives the same answer in both groups (+6.7 and +6.7). In both groups the commoner path for a comparison loan is a trial plan later (27% and 38%).

**Each year alone,** where a year has at least 50 entrants (effect, 95% interval, entrants):

| Origination year | 6 months | 12 months | 18 months |
|---|---|---|---|
| 2018 | +14.9 (+10.2 to +19.1), 589 | +5.7 (+1.6 to +9.7), 565 | +6.4 (+2.3 to +10.4), 536 |
| 2019 | +7.6 (+2.7 to +12.3), 466 | +4.1 (−0.7 to +8.5), 446 | +0.6 (−3.7 to +4.8), 408 |
| 2020 | +5.9 (−0.3 to +11.9), 216 | +6.9 (−0.3 to +13.6), 199 | +3.8 (−3.7 to +10.5), 179 |
| 2021 | +9.6 (+3.3 to +15.0), 333 | +11.3 (+5.1 to +17.5), 273 | +3.3 (−4.2 to +9.9), 216 |
| 2022 | +12.3 (+8.1 to +16.5), 477 | +5.0 (−1.4 to +11.4), 295 | +2.6 (−6.1 to +10.7), 168 |
| 2023 | +11.9 (+5.6 to +17.0), 389 | +5.0 (−2.5 to +12.1), 266 | +0.4 (−9.6 to +10.4), 117 |
| 2024 | +2.0 (−9.2 to +11.9), 97 | 30 entrants, not estimated | 2 entrants, not estimated |

At twelve months all six years that can be estimated alone are positive, from +4.1 to +11.3; 2 of the six intervals exclude zero (2018 and 2021).

**Checks.** The largest standardised covariate difference falls from 0.56 to 0.02 after weighting and none stays above 0.1, the year indicators included; the weighted comparison group has an effective size of 9,965; no comparison month carries more than 0.07% of the weight; shuffling treatment within calendar month 200 times gives a mean of +0.2 points (95% of shuffles between −1.7 and +1.9). In 2023 alone one covariate, an earlier payment deferral, stays at 0.12 after weighting.

**What it still cannot say.** The estimate adjusts for what is recorded and nothing else. A borrower who can enter a plan is plausibly one whose finances are recovering, and an unrecorded factor tied to both entry and outcome by a risk ratio of 1.45 would explain the twelve-month estimate away (1.28 for the eighteen-month one). More loans narrow the interval; they do nothing about that. The comparison is still "enter this month" against "not this month": within twelve months 30% of comparison months belong to loans that enter a plan later and 11% to loans that get a payment deferral. The 2022 file ends in September 2025 and the others in June 2026; the current release's 2022 sample would add nine months of follow-up and replaces the earlier one when it is supplied.

**Conditional effects.** On the eight years the T-learner's outcome models reach AUC 0.65 and 0.68 out of fold, and the half of the trials it predicts to benefit more does not differ from the other: +7.2 points against +5.1 (difference +2.0, interval −2.2 to +6.5). On the four years of the second look its halves came out the wrong way round (−1.8 against +11.3); with three and a half times the entrants that does not recur. It cannot pick out the loans that benefit more, so a per-loan recommendation is still unsupported and Phase 3 stays a review rule.

## Phase 3 as a review rule

Added 19 December 2026 (`moloa_triage.py`, `results_triage.json`). The redo above leaves a per-loan treatment recommender nothing to stand on, so Phase 3 no longer recommends a treatment. It decides who a person should look at, and this section measures what that is worth.

**The rule.** At month six, flag the riskiest 5% of the landmark cohort by the adopted Phase 2 model for early review. When a loan first reaches 60+ days late, send it to human review.

**What the month-six flag catches.** Each loan's percentile is its rank within its test fold, averaged over the three repeats, so no loan is ranked by a model that saw its outcome. 48,889 loans, 793 defaults in months 7 to 24 (1.6%).

| Review budget | Loans flagged | Defaults caught | Share of the defaults | Flagged loans that default | Share caught ranking on origination data alone |
|---|---|---|---|---|---|
| Riskiest 1% | 489 | 177 | 22% (20% to 25%) | 36% | 7% |
| Riskiest 5% | 2,444 | 290 | **37%** (33% to 40%) | 12% | 25% |
| Riskiest 10% | 4,889 | 407 | 51% (48% to 55%) | 8% | 42% |
| Every loan late by month six, no model | 1,236 | 207 | 26% | 17% | |

Between the riskiest 1% and 5%, 6% of loans default. Outside the riskiest 5%, 1.1% do, and those loans hold 63% of the defaults. Flagged loans that default do so a median of 7 months after month six.

**How much of that is the model.** Flagging every loan that was late by month six, with no model, catches 26% of the defaults at half the budget. At that same budget the model catches 29%. Of the 2,444 loans in the riskiest 5%, 828 were late by month six. The other 1,616 were never late, and 90 of them default (5.6%, against 1.2% of all never-late loans). The model's own contribution is those never-late loans: 90 of the 586 defaults among loans with a clean record at month six.

**It does not order distressed loans.** 2,001 cohort loans first reach 60+ days late after month six, a median of 16 months later; 482 of them had been in the riskiest 5%. Among these loans a higher month-six percentile does not go with a worse path:

| Outcome after the first 60+ days late | Rate | AUC of the month-six percentile | AUC on origination data alone |
|---|---|---|---|
| 90+ days late, REO or liquidated within six months | 66% | 0.520 (0.494 to 0.548) | 0.529 (0.499 to 0.555) |
| Not current or paid off after twelve months | 40% | 0.579 (0.545 to 0.610) | 0.575 (0.543 to 0.605) |

By third of the month-six percentile, 64%, 68% and 68% get worse within six months. That is why the rule sends every distressed loan to review instead of the highest-ranked first.

**What changing the Phase 1 score did here.** Little at the 5% budget: the flag catches 290 defaults, the same number as with the gradient-boosted score. It catches more at 10% (407 against 394), and ranking on origination data alone catches more at 5% (201 against 183), so the month-six record adds a little less over origination data than it did.

**What it cannot say.** Nothing here measures what a review does for a loan. The flag says where later defaults are concentrated; whether looking earlier changes anything is not something the trial-plan estimate answers. The 5% budget is an example, not an optimum. The Phase 2 figures above are averages over test folds (36.6% at the 5% budget, 25.6% on origination data alone); here the flags are pooled over the cohort (36.6% and 25.3%).

## Phase 1

Unchanged in substance. Its label moves for 4 loans on the corrected clock. With that and without `MI_CANCELLATION`, XGBoost's out-of-fold AUC goes from 0.754 to 0.749; logistic regression reaches 0.795. Phase 2 now takes the logistic score (step 6 above). The router and its five agents still make the origination decision.

## Not redone

The other Phase 2 figures (XGBoost 0.9755, router 0.9515, 96.91% agreement with Phase 1) and the Phase 3 policy comparison rest on the same leaked score and restarting clock. They are not re-estimated here and should not be quoted. The demos no longer show them: the original pipeline's Phase 2 and Phase 3 prediction files are gone from `demo/`.

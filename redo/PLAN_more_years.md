# Phase 3 on more origination years: the plan, fixed before the pooled estimate

Written on 19 December 2026, before any estimate on the added years was computed. Only the files' structure had
been looked at (field counts, the values each coded field takes, the months each file covers).

## Why

On the 2022 sample alone the twelve-month effect of entering a modification trial plan is +5.0 points with a 95%
interval of −1.4 to +11.4, from 295 entrants. That neither establishes a lasting effect nor rules one out. More
loans can settle it; a different model cannot.

## Data

| Origination year | File | Monthly records |
|---|---|---|
| 2022 | the sample already used (earlier release) | January 2022 to September 2025 |
| 2023, 2024, 2025 | samples of the current release | to June 2026 |

Every year supplied is used. None is dropped after seeing a result. If the current release's 2022 sample is
supplied later it replaces the earlier one and the analysis is rerun.

The current release has a different layout (31 and 35 fields against 32 and 32). Fields are mapped by Freddie
Mac's Release 47 disclosure changes. Three things are read differently, none of them an outcome:

- the payment-deferral flag for the current period is `C`, read as the earlier `Y`;
- a delinquency status of `XX` (not available) occurs only on a loan's first record and is read as missing;
- loans in the origination file with no monthly record are left out and counted.

Months are counted on the same corrected clock: the loan's age at its first record plus the calendar months
since. The loan-age field still restarts at a modification in the current release.

## Analysis

The same sequential target-trial emulation as `moloa_phase3.py`, with the same eligibility, treatment, outcome,
covariates, weighting, seeds and number of bootstrap draws. Two changes, both forced by pooling:

1. "Has twelve months of data after the trial month" is judged against the last month of the loan's own file.
2. The propensity and outcome models get an indicator for each origination year after the first.

**Primary result:** the effect, on the loans that entered a plan, of entering it on being current or paid off
twelve months later, pooled over all four years, with its 95% interval from resampling whole loans.

**How it will be read.** If the interval excludes zero, the twelve-month effect is established in that
direction. If it includes zero, it is still not established, and the report will say so and give the interval.
A narrow interval around zero would be evidence of no lasting effect.

**Also reported, as before:** six and eighteen months; the doubly robust and overlap-weighted estimates;
covariate balance, including the year indicators; the five sensitivity runs; the shuffle check; the T-learner
check; and the estimate within each origination year where it has at least 50 entrants. None of these replaces
the primary result.

**Not done:** choosing among these after the fact, changing a definition to move the interval, or adding
simulated loans.

## Check before the pooled run

With the 2022 sample alone, the changed scripts must reproduce `results_phase3.json` exactly.

---

# Addendum: the 2018 to 2021 samples, a third look

Written on 19 December 2026, before any estimate that includes these years was computed. Only the files'
structure had been looked at: the field counts, the months each file covers and how often each coded value
occurs. The four-year result above (+5.4 points at twelve months, 95% interval +1.1 to +9.8) was known.

## What is added

| Origination year | Monthly records | Forbearance months | Payment deferrals | Trial-plan months |
|---|---|---|---|---|
| 2018 | January 2018 to June 2026 | 27,494 | 1,831 | 2,828 |
| 2019 | January 2019 to June 2026 | 28,291 | 2,072 | 2,255 |
| 2020 | January 2020 to June 2026 | 9,474 | 770 | 997 |
| 2021 | January 2021 to June 2026 | 4,665 | 538 | 1,576 |
| 2022, for comparison | January 2022 to September 2025 | 5,143 | 597 | 2,212 |

All four are in the current release's layout. Every year supplied is used, as before: the primary result is the
twelve-month effect pooled over all eight origination years.

## What these years are

Loans originated in 2018 and 2019 met distress mostly during the forbearance programme of 2020 and 2021. A loan
leaving forbearance then was usually given a payment deferral, which sets it to current at once. Two
consequences are known before looking at any outcome:

1. Most plans in those cohorts are entered straight out of forbearance. The primary analysis leaves out months
   in which the loan was in a forbearance or repayment plan the month before, so it will see a minority of
   those entries. The existing sensitivity run that keeps those months sees them.
2. "Not entering a plan this month" then often meant "a deferral soon". The estimate is still entering against
   not entering this month, but what the comparison loans got instead is not what it was in 2022 to 2025.

So an estimate near zero for those cohorts would not contradict the 2022 to 2025 one: it would say a trial plan
did no better than what comparison loans got then. Whether the two differ is tested, not assumed.

## Analysis

Unchanged: eligibility, treatment, outcome, covariates, weighting, seeds, the numbers of resamples, follow-up
judged against the last month of the loan's own file, and an indicator for each origination year after the
first. The calendar terms stay as they are; the gradient-boosted doubly robust estimate, which fits calendar
time freely, is the check on them.

Added, and declared here:

- **Cohort groups.** The added years alone (2018 to 2021) beside 2022 to 2025, at six, twelve and eighteen
  months, and at twelve months also for the run that keeps forbearance and repayment-plan months. For each, the
  difference between the two groups with its interval, from resampling each group's loans separately (the
  groups share no loans).
- **Calendar periods.** Trial months up to February 2020, from March 2020 to December 2021, and from January
  2022, each estimated alone at twelve months where it has at least 50 entrants.
- **What comparison loans got instead.** For each cohort group, the share of comparison months followed within
  twelve months by a trial plan, a permanent modification or a payment deferral.
- Each origination year alone where it has at least 50 entrants, as before.

## How it will be read

- The primary result is the pooled twelve-month effect over the eight years, by its 95% interval. As the third
  look at this question it is also read at 98.3% (0.05 shared among three looks).
- If the interval excludes zero, the effect holds across the eight years.
- If it includes zero, the effect is not established across the eight years, and the 2022 to 2025 estimate
  stands only as an estimate for those cohorts.
- If the interval of the difference between the cohort groups at twelve months excludes zero, the groups differ
  and a pooled figure averages two different things. The report then leads with the two group estimates and
  gives the pooled one beside them.
- Eighteen months is read the same way.
- If any covariate's standardised difference stays above 0.1 after weighting in the pooled primary analysis,
  the report says so and leans on the doubly robust estimates.

## Checks before reading anything

- The 2022 to 2025 cohorts alone must reproduce `results_phase3_years.json` exactly at six, twelve and eighteen
  months.
- `recount_trials.py` must give each added year's entrants, comparison months and unweighted rates.

Not done: dropping a year or a period after seeing its result, changing a definition, or choosing among the
analyses above.

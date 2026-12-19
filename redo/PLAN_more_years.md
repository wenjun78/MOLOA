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

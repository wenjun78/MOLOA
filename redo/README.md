# Independent reanalysis of Phases 2 and 3, 18–19 December 2026

MOLOA was first built in **2025**. The original notebook’s month-six Cox concordance and six-month
modification results were invalidated by label leakage and a loan-age field that reset at modification.

- **18 December 2026** — The analysis was rebuilt from the 2022 Freddie Mac sample of **50,000 loans**. Of these, 48,889 remained at risk at month six.
- **19 December 2026** — The monitoring model adopted a cross-fitted logistic regression score. The new human-review rule used the same 2022 cohort. The separate trial-plan analysis pooled **399,996 loans from 2018–2025**, including the 2022 sample.

| | Redone |
|---|---|
| Phase 2: month-six Cox concordance | **0.836 ± 0.014** (origination data alone: 0.803) |
| Phase 3 trial plans | After weighting, the share of entrants current or paid off exceeded that of controls by **10.7 percentage points** at six months (2,567 entrants, 95% CI 8.7–12.5) and **6.1 points** at twelve months (2,074 entrants, 95% CI 3.9–8.3). The 2022 sample alone gave +5.0 points at twelve months (95% CI −1.4 to +11.4). |
| Phase 3 as a review rule | Flagging the riskiest 5% of loans at month six catches **37%** of the defaults in months 7 to 24 (ranking on origination data alone: 25%). The rank does not order loans once they are distressed |

The trial-plan estimates are observational. Unrecorded reasons for entering a plan could explain the difference.
The [report](REPORT.md) documents the corrections, checks and limitations of each estimate.

## Run it

The scripts need the two Freddie Mac sample files for 2022 (see the main README for how to get them), the master
table the notebook saves in A8 (`moloa_master.parquet`) and the notebook's Phase 1 hand-off file
(`demo/phase1_predictions.parquet`). The last two are read only to reproduce the first-published figures.

```bash
pip install numpy pandas pyarrow scikit-learn xgboost lifelines

python redo/moloa_build.py  MOLOA_data/sample_orig_2022.txt MOLOA_data/sample_svcg_2022.txt MOLOA_data/redo MOLOA_data/moloa_master.parquet
python redo/moloa_phase2.py MOLOA_data/redo/master_v2.parquet MOLOA_data/moloa_master.parquet demo/phase1_predictions.parquet redo/results_phase2.json
python redo/moloa_phase3.py MOLOA_data/redo/panel.parquet MOLOA_data/redo/master_v2.parquet redo/results_phase3.json
python redo/moloa_triage.py MOLOA_data/redo/master_v2.parquet MOLOA_data/redo/panel.parquet redo/results_triage.json --scores demo/review_facts.parquet
python redo/demo_data.py    demo/moloa_demo.html demo/review_facts.parquet
```

About one minute, four minutes, a minute and a half and one minute on two CPU cores; the last script takes seconds. No GPU and no torch.

Phase 3 on more origination years needs each added year's two sample files. Freddie Mac's current release names
the monthly file `sample_perf_YYYY.txt` and has a different layout; `moloa_build.py` reads both.

```bash
for y in 2018 2019 2020 2021 2023 2024 2025; do
  python redo/moloa_build.py MOLOA_data/sample_orig_$y.txt MOLOA_data/sample_perf_$y.txt MOLOA_data/redo_$y
done
# the second look: 2022 to 2025
python redo/moloa_phase3_years.py redo/results_phase3_years.json MOLOA_data/redo MOLOA_data/redo_2023 MOLOA_data/redo_2024 MOLOA_data/redo_2025 --single-year redo/results_phase3.json
# the third look: all eight years
python redo/moloa_phase3_years.py redo/results_phase3_2018_2025.json MOLOA_data/redo_2018 MOLOA_data/redo_2019 MOLOA_data/redo_2020 MOLOA_data/redo_2021 MOLOA_data/redo MOLOA_data/redo_2023 MOLOA_data/redo_2024 MOLOA_data/redo_2025 --looks 3 --single-year redo/results_phase3.json --earlier-pooled redo/results_phase3_years.json
```

About five minutes for the four years and about half an hour for the eight, on two CPU cores. `--single-year` stops a run unless
the 2022 loans alone give the estimates in `results_phase3.json`, and `--earlier-pooled` unless the 2022 to 2025 loans
alone give those of the second look. To recount a year's trial table without any of this code:

```bash
python redo/recount_trials.py MOLOA_data/sample_perf_2023.txt 12
```

| File | What it does |
|---|---|
| `moloa_build.py` | Reads the raw files in either layout (before and from Release 47), puts every loan-month on a clock that does not restart at a modification, keeps REO apart from "current", and writes the loan-month panel and a corrected master table. With the fourth argument it also rebuilds the notebook's derived columns the notebook's way and compares them with the saved master table. |
| `moloa_phase2.py` | Month-six Cox model. Reproduces the first-published figure, removes one fault at a time, then compares the two Phase 1 scores it could take. |
| `moloa_phase3.py` | Loan modification. Reproduces the first-published comparison, reruns it on the corrected clock, then estimates the effect with a sequential target-trial emulation. |
| `moloa_phase3_years.py` | The same Phase 3 estimate on several origination years pooled, through `moloa_phase3.py`'s own functions. |
| `recount_trials.py` | An independent recount of one year's entrants, comparison months and unweighted outcome rates, straight from the raw monthly file. Checks how the files are read and how the trials are built. |
| `PLAN_more_years.md` | What the pooled analyses would be and how they would be read. The plan and its addendum were each committed before any estimate on the years they add was computed. |
| `moloa_triage.py` | The review rule. Scores every loan at month six with the adopted Phase 2 model, out of fold, and reports what flagging the riskiest loans catches and whether the rank orders distressed loans. With `--scores` it writes one row of facts per loan for the demos. |
| `demo_data.py` | Writes each demo loan's month-six rank, review flag and later path into `demo/moloa_demo.html`. |
| `results_phase2.json`, `results_phase3.json`, `results_phase3_years.json`, `results_phase3_2018_2025.json`, `results_triage.json` | The output of the runs reported in `REPORT.md`. Aggregates only; no loan-level data. |

## What is not redone

The notebook has not been re-run. Its Phase 2 agent and router figures and its Phase 3 policy comparison come from the
original pipeline. The demos no longer show them: `demo/review_facts.parquet` and the loans in the browser demo hold
the redone month-six rank and what the monthly records show on the corrected clock, and the original pipeline's two
Phase 2 and Phase 3 prediction files are gone from `demo/`. Phase 1 values in the demos are the notebook's.

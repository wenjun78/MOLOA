# Phases 2 and 3, redone (December 2026)

The Phase 2 and Phase 3 figures first published for MOLOA were artefacts: a month-six Cox concordance of 0.9707 and a
+25.3-point effect of loan modification on six-month cure. This folder holds the corrected analysis.

| | First published | Redone |
|---|---|---|
| Phase 2: month-six Cox concordance | 0.9707 ± 0.0026 | **0.826 ± 0.012** (origination data alone: 0.788) |
| Phase 3 | +25.3 points on six-month cure | Entering a modification trial plan: **+12.3 points** current or paid off at six months (95% interval +8.1 to +16.5), **+5.0** at twelve (−1.4 to +11.4) |

**[REPORT.md](REPORT.md)** has what was wrong, what each correction changes, every check and what the redone figures
cannot say.

## Run it

The scripts need the two Freddie Mac sample files for 2022 (see the main README for how to get them), the master
table the notebook saves in A8 (`moloa_master.parquet`) and the notebook's Phase 1 hand-off file
(`demo/phase1_predictions.parquet`). The last two are read only to reproduce the first-published figures.

```bash
pip install numpy pandas pyarrow scikit-learn xgboost lifelines

python redo/moloa_build.py  MOLOA_data/sample_orig_2022.txt MOLOA_data/sample_svcg_2022.txt MOLOA_data/redo MOLOA_data/moloa_master.parquet
python redo/moloa_phase2.py MOLOA_data/redo/master_v2.parquet MOLOA_data/moloa_master.parquet demo/phase1_predictions.parquet redo/results_phase2.json
python redo/moloa_phase3.py MOLOA_data/redo/panel.parquet MOLOA_data/redo/master_v2.parquet redo/results_phase3.json
```

About one minute, four minutes and a minute and a half on two CPU cores. No GPU and no torch.

| File | What it does |
|---|---|
| `moloa_build.py` | Reads the raw files, puts every loan-month on a clock that does not restart at a modification, keeps REO apart from "current", and writes the loan-month panel and a corrected master table. With the fourth argument it also rebuilds the notebook's derived columns the notebook's way and compares them with the saved master table. |
| `moloa_phase2.py` | Month-six Cox model. Reproduces the first-published 0.9707, then removes one fault at a time. |
| `moloa_phase3.py` | Loan modification. Reproduces the first-published comparison, reruns it on the corrected clock, then estimates the effect with a sequential target-trial emulation. |
| `results_phase2.json`, `results_phase3.json` | The output of the runs reported in `REPORT.md`. Aggregates only; no loan-level data. |

## What is not redone

The notebook has not been re-run. Its Phase 2 agent and router figures, its Phase 3 policy comparison, and the Phase 2
and Phase 3 values in `demo/` (the two prediction files and the per-loan examples in the browser demo) come from the
original pipeline.

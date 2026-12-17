<div align="center">

# MOLOA

### Multi-Agent Orchestration for Loan Origination and Aftercare

*A three-phase multi-agent AI system for residential mortgage credit-risk decisioning*

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/status-research--prototype-lightgrey.svg)

**Independent applied AI/ML research · Mortgage credit-risk decisioning**

Author: Lau Wen Jun

</div>

---

MOLOA follows a residential mortgage through its full lifecycle: **origination** at month 0, **early monitoring** at month 6, and **distress intervention** at the first 60+ days-past-due event. It is evaluated on the Freddie Mac Single-Family Loan-Level Dataset (SFLLD) 2022.

> **Correction, December 2026.** The Phase 2 and Phase 3 figures first published here (a month-six Cox
> concordance of 0.9707 and a +25.3-point effect of loan modification) were artefacts of label leakage and of a
> loan-age field that restarts when a loan is modified. Both phases were redone from the raw files. The
> corrected results are below, and **[redo/REPORT.md](redo/REPORT.md)** has the full account. The notebook has
> not been re-run, and the Phase 2 and Phase 3 values in the demos come from the original pipeline.

## Detailed research and engineering case study

For the research background, objectives, three-phase architecture, specialist agents, technical terms (LAR, CAN, AEL, Cox survival, KalmanHD, IPTW and CATE), evidence, limitations and technical interview explanations, read **[PROJECT_CASE_STUDY.md](PROJECT_CASE_STUDY.md)**. The case study distinguishes recorded research predictions from the approximate What-if demo, and observational treatment-effect estimates from proven interventions.

## Quick start

```bash
# 1. Clone the repository
git clone https://github.com/wenjun78/MOLOA.git
cd MOLOA

# 2. Install dependencies
pip install -r requirements.txt

# 3. Score two example applicants across all three phases (no data files needed)
python predict.py --demo

# 4. Trace one real loan through all three phases (reads the committed prediction files)
python demo_full.py

# 5. Open the interactive demo — locally or at the live link:
#    https://wenjun78.github.io/MOLOA/demo/moloa_demo.html
```

All three demos run out of the box after cloning — no downloads or GPU required.

---

## What problem this solves

Three structural gaps in conventional mortgage credit modelling:

1. **Black-box classifiers** predict default but cannot say *which named risk dimension* drove the prediction.
2. **Siloed lifecycle modelling** treats origination, monitoring, and intervention as disconnected problems, discarding the origination signal.
3. **Confounded modification analysis** defends loss-mitigation decisions through selection-biased observational comparisons rather than causal estimates.

MOLOA addresses each with one phase.

## Architecture

| Phase | Trigger | What it does | Key components |
|-------|---------|--------------|----------------|
| **Phase 1 — Origination** | Month 0 | Decomposed credit decisioning across 5 domain agents | Learned Agent Router (LAR), Conflict Arbitration Network (CAN), Adaptive Escalation Logic (AEL) |
| **Phase 2 — Early Monitoring** | Month 6 | Survival modelling with lifecycle carry-forward | Cox proportional-hazards model, KalmanHD trajectory features |
| **Phase 3 — Distress Intervention** | First 60+DPD | Effect of entering a modification trial plan | Sequential target-trial emulation, propensity weighting with a doubly robust check |

The Phase 1 routed probability is carried forward as an explicit feature into
Phase 2 — the lifecycle hand-off, not just a boundary. In the redo the carried-forward
score is cross-fitted, so no loan's own outcome reaches its score.

## Headline results

Evaluated on 50,000 loans, 1.82% default prevalence (1:54 class imbalance),
80/20 stratified split with 5-fold cross-validation.

**Phase 1 — ten-model benchmark.** MOLOA leads on the imbalance-sensitive metrics:

| Metric | MOLOA | Notes |
|--------|-------|-------|
| F1-macro | **0.5535** | MOLOA leads |
| AUPRC | **0.0793** | MOLOA leads |
| Default-class F1 | **0.1279** | MOLOA leads |
| ROC-AUC (CV) | 0.7408 | Logistic Regression leads at 0.7928 — reported, not smoothed over |

- CAN disagreement detection: AUC **0.9819**
- AEL cost-optimal escalation: **21.8%** of applications

**Phase 2 — survival (redone).** Month-six Cox concordance **0.826 ± 0.012** (three repeats
of 5-fold CV; 48,889 loans still at risk at month six, 793 defaults in months 7–24),
against 0.788 from origination data alone. The riskiest 5% of loans at month six hold 36%
of the later defaults, against 23% from origination data alone. KalmanHD features add
under 0.002 overall and lift concordance from 0.79 to 0.84 among loans already late by
month six. The first-published 0.9707 was label leakage.

**Phase 3 — causal (redone).** A sequential target-trial emulation of entering a
modification trial plan. Loans that enter are current or paid off **+12.3 pp** more often
six months later (95% CI [+8.1, +16.5]), when a completed plan has just set the loan to
current, and **+5.0 pp** more often at twelve months ([−1.4, +11.4]; 295 entrants, 3,467
comparison loan-months). A lasting effect is not established, and a T-learner finds no
loans that benefit more. The first-published +25.3 pp came from the restarting loan-age
field: the same definitions on a corrected clock give −27.9 pp.

What was wrong, each correction and every check: [redo/REPORT.md](redo/REPORT.md).

Inference: 3.60 ms per loan, ~91,000 loans/sec on a Colab T4.

## Contributions

1. **Three-phase coordinated multi-agent architecture** novel to residential mortgage modelling.
2. **Learned Agent Router** with entropy-regularised attention that keeps the gate distribution diverse instead of collapsing onto the dominant agent.
3. **Ten-model SFLLD 2022 benchmark** reporting both wins and honest non-wins.
4. **First reviewed application of KalmanHD** (hyperdimensional computing with Kalman-style state updates) to mortgage trajectory features.

---

## Demos

Three ways to see MOLOA in action. All run without a GPU and are robust to
library-version differences.

> **Note.** The Phase 2 and Phase 3 values these demos show (updated probabilities, Cox
> hazards, treatment effects and recommended actions) come from the original pipeline,
> before the December 2026 redo. They illustrate the lifecycle trace; they are not current
> results, and the redo does not support per-loan treatment recommendations.

### 1. `predict.py` — score an applicant across all three phases

Scores a hypothetical applicant through Phase 1 → 2 → 3 using a lightweight,
self-contained approximation of the trained models. Needs no data files.

```bash
# Built-in strong vs weak applicants
python predict.py --demo

# From a JSON file
python predict.py --input applicant_strong.json

# Directly from the command line
python predict.py --fico 650 --dti 40 --ltv 90 --rate 7.5 --upb 300000 --months-late 2
```

> **Note.** `predict.py` uses a calibrated *approximation* of the trained models
> (the same approach as the "What-if" tab in the HTML demo below), so it can score
> hypothetical applicants interactively. The actual trained-model outputs are the
> prediction files in `demo/` that `demo_full.py` reads, and the results reported
> in the benchmark.

### 2. `demo_full.py` — trace one real loan through its lifecycle

Reads the committed prediction files in `demo/` and follows a single real loan
across all three phases: approved at origination, risk updated at month 6, and an
intervention recommendation at distress.

```bash
# Auto-pick an interesting loan present in all three phases
python demo_full.py

# List the top demo candidates (shows the total count too)
python demo_full.py --list

# List every loan present in all three phases
python demo_full.py --all

# Trace a specific loan
python demo_full.py --loan F22Q20008051
```

### 3. `demo/moloa_demo.html` — interactive browser demo

A self-contained interactive walkthrough (five agents, architecture, real loans,
and a live "What-if" scorer). Just open the file — no server, no install.

**Live version:** https://wenjun78.github.io/MOLOA/demo/moloa_demo.html

In the **What-if** tab, drag the **FICO** slider to flip the decision between
APPROVE and DENY, and set **M6 Max Delinquency** to 2 or higher to trigger the
Phase 3 distress path.

---

## Reproducing the full pipeline

The demos above run on their own. To rebuild everything from the raw data, run the
notebook end-to-end on Google Colab (T4 GPU recommended). To reproduce the redone Phase 2
and Phase 3 results, run the three scripts in [`redo/`](redo/README.md) on the same two
files; they need no GPU.

The Freddie Mac SFLLD is **not redistributable**, so the raw files are not in this
repository. Obtain them yourself (free):

1. Go to the [Freddie Mac Single-Family Loan-Level Dataset page](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset).
2. Register for a free account and accept the licence agreement.
3. Download the **2022 sample** release.
4. Place the two text files in a data folder (`MOLOA_data/` by default):

   ```
   MOLOA_data/sample_orig_2022.txt    # 50,000 origination records
   MOLOA_data/sample_svcg_2022.txt    # 1,788,639 monthly performance records
   ```

5. Open `notebook/MOLOA_full_pipeline.ipynb` in Colab, point it at that folder
   (env var `MOLOA_DATA_DIR`, defaults to `./MOLOA_data`), and run all cells. The
   notebook builds the master dataset, trains all three phases, and writes the
   model and prediction files.

> The raw SFLLD files and the trained model pickles (`phase*_models.pkl`) are not
> included — the dataset is not redistributable under Freddie Mac's terms, and the
> models are regenerated by running the notebook. The three small
> `phase*_predictions.parquet` files **are** included in `demo/` so the demos run
> without any download.

---

## Repository structure

```
.
├── README.md
├── requirements.txt                  # Python dependencies
├── .gitignore
├── LICENSE
├── predict.py                        # Demo 1: score an applicant across all 3 phases
├── demo_full.py                      # Demo 2: trace one real loan across all 3 phases
├── applicant_strong.json             # Example low-risk applicant for predict.py
├── applicant_weak.json               # Example high-risk applicant for predict.py
├── notebook/
│   └── MOLOA_full_pipeline.ipynb     # End-to-end: Phases 0+1+2+3
├── redo/                             # Phases 2 and 3 redone (December 2026)
│   ├── REPORT.md                     # What was wrong, the corrected results, every check
│   ├── moloa_build.py                # Raw files -> loan-month panel on a corrected clock
│   ├── moloa_phase2.py               # Month-six Cox model, one correction at a time
│   ├── moloa_phase3.py               # Modification: sequential target-trial emulation
│   └── results_phase*.json           # Output of the reported runs
├── results/
│   ├── phase1_benchmark_results.csv  # 10-model benchmark (single split)
│   ├── phase1_benchmark_cv_folds.csv # 5-fold cross-validation AUC
│   ├── phase1_inference_speed.csv    # Per-loan & batch latency
│   ├── hdc_benchmark_results.json    # KalmanHD trajectory benchmark
│   └── phase1_benchmark_plots.png    # Benchmark figure
└── demo/
    ├── moloa_demo.html               # Demo 3: interactive browser walkthrough
    ├── phase1_predictions.parquet    # Phase 1 predictions (read by demo_full.py)
    ├── phase2_predictions.parquet    # Phase 2 predictions
    └── phase3_predictions.parquet    # Phase 3 predictions
```

---

## Dataset

[Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset),
2022 vintage — the canonical public academic benchmark for residential mortgage
credit risk. 50,000-loan sample, 28 origination features, 24-month observation window.

## License

Released under the MIT License — see [LICENSE](LICENSE). The Freddie Mac SFLLD is
subject to Freddie Mac's own terms of use and is not redistributed here.

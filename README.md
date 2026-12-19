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

Built in **2025**, MOLOA assesses mortgage risk at origination and again after six months of payments.
The current review rule flags high-risk loans at month six and refers every loan that reaches 60 days past due for human review.

The origination benchmark used **50,000 Freddie Mac mortgages originated in 2022**. The monitoring model and review rule used the 48,889 still at risk at month six.
The separate trial-plan analysis pooled **399,996 mortgages originated in 2018–2025**, including the 2022 sample.

> **Independent reanalysis, 18–19 December 2026.** On 18 December, the Phase 2 and 3 analyses were rebuilt
> from raw files to correct label leakage and a loan-age field that reset at modification. On 19 December,
> the monitoring model adopted a cross-fitted logistic regression score, the review rule replaced individual
> treatment recommendations, and the trial-plan analysis expanded to eight origination years.
> The results below and the demos use the [corrected analysis](redo/REPORT.md). The original notebook
> has not been rerun and retains superseded Phase 2 and 3 results.

## Detailed research and engineering case study

For the research background, objectives, three-phase architecture, specialist agents, technical terms (LAR, CAN, AEL, Cox survival, KalmanHD, IPTW and CATE), evidence, limitations and technical interview explanations, read **[PROJECT_CASE_STUDY.md](PROJECT_CASE_STUDY.md)**. The case study distinguishes recorded research predictions from the approximate What-if demo, and observational treatment-effect estimates from proven interventions.

## Quick start

```bash
# 1. Clone the repository
git clone https://github.com/wenjun78/MOLOA.git
cd MOLOA

# 2. Install dependencies
pip install -r requirements.txt

# 3. Follow two example applicants through all three phases (no data files needed)
python predict.py --demo

# 4. Trace one real loan through all three phases (reads the committed per-loan files)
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
| **Phase 3 — Distress Review** | Month 6 and first 60+DPD | Sends loans to human review; recommends no treatment for a single loan | Review rule on the Phase 2 rank; sequential target-trial emulation of trial plans as the evidence a reviewer has |

A Phase 1 risk score is carried forward as an explicit feature into Phase 2 — the
lifecycle hand-off, not just a boundary. In the first version it was the routed
probability. In the redo it is a cross-fitted logistic-regression score of the same
origination features, so no loan's own outcome reaches its score; the router still makes
the approve-or-review decision.

## Headline results

The Phase 1 benchmark used the 50,000 loans originated in 2022. Defaults accounted for 1.82%
of the sample (1:54 class imbalance). Evaluation used a stratified 80/20 split and five-fold cross-validation.

**Phase 1 — ten-model benchmark.** MOLOA leads on the imbalance-sensitive metrics:

| Metric | MOLOA | Notes |
|--------|-------|-------|
| F1-macro | **0.5535** | MOLOA leads |
| AUPRC | **0.0793** | MOLOA leads |
| Default-class F1 | **0.1279** | MOLOA leads |
| ROC-AUC (CV) | 0.7408 | Logistic Regression leads at 0.7928 — reported, not smoothed over |

- CAN disagreement detection: AUC **0.9819**
- AEL cost-optimal escalation: **21.8%** of applications

**Phase 2 — survival (redone).** Month-six Cox concordance **0.836 ± 0.014** (three repeats
of 5-fold CV; 48,889 loans still at risk at month six, 793 defaults in months 7–24),
against 0.803 from origination data alone. The Phase 1 score it takes is a logistic
regression's, which beat the gradient-boosted score in all 15 test folds (0.826 with that
one); the choice was made on these folds. KalmanHD features add under 0.002 overall and
lift concordance from 0.80 to 0.85 among loans already late by month six. The
first-published figure was label leakage.

**Phase 3 — review rule.** At month six the riskiest 5% of loans by the Phase 2 rank are
flagged for early review. The flag catches 290 of the 793 defaults in months 7–24
(**37%**, 95% interval 33–40%; ranking on origination data alone: 25%), and 12% of flagged
loans default against 1.6% of all loans. Two limits: flagging only the loans already late
by month six catches 26% at half the budget, and the rank does not order loans once they
are distressed (AUC 0.52 for getting worse within six months). So every loan that reaches
60+ days late goes to human review, not the highest-ranked first.

**Phase 3 — evidence on trial plans (redone).** A sequential target-trial emulation examined
entry into a modification trial plan using the pooled sample of 399,996 mortgages from 2018–2025.
Loans that enter are current or paid off **+10.7 pp** more often six months later (95% CI
[+8.7, +12.5]; 2,567 entrants), when a completed plan has just set the loan to current,
**+6.1 pp** more often at twelve months ([+3.9, +8.3]; 2,074 entrants, 27,114 comparison
loan-months) and +3.1 pp at eighteen ([+0.6, +5.6]), where one of two doubly robust checks
reaches zero. The twelve-month effect is positive in each of the six years that can be
estimated alone (+4.1 to +11.3) and does not differ between loans originated before
and after 2022. On the 2022 sample alone its interval included zero (+5.0 [−1.4, +11.4]);
the plan for adding years was committed before each pooled estimate was computed. It is
an observational estimate, and a T-learner cannot pick out the loans that benefit more,
so MOLOA recommends no treatment for a single loan. The first-published effect came from
the restarting loan-age field: the same definitions on a corrected clock give −27.9 pp.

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

> **Note.** The Phase 2 and Phase 3 values these demos show come from the December 2026
> redo: each loan's month-six rank is scored by a model that never saw that loan's outcome,
> and months are counted on a clock that does not restart when a loan is modified. Phase 1
> values are the notebook's.

### 1. `predict.py` — follow an applicant through all three phases

Follows a hypothetical applicant through Phase 1 → 2 → 3. Phase 1 uses a lightweight
approximation of the trained models; Phases 2 and 3 apply the review rule to the month-six
payment record you give. Needs no data files.

```bash
# Built-in strong vs weak applicants
python predict.py --demo

# From a JSON file
python predict.py --input applicant_strong.json

# Directly from the command line
python predict.py --fico 650 --dti 40 --ltv 90 --rate 7.5 --upb 300000 --months-late 2
```

> **Note.** `predict.py` *approximates* Phase 1 (the same approach as the "What-if" tab in
> the HTML demo below) and does not rank a made-up loan at month six: that rank needs the
> model in `redo/moloa_triage.py`. Real loans' Phase 1 outputs and month-six ranks are in
> the files in `demo/` that `demo_full.py` reads.

### 2. `demo_full.py` — trace one real loan through its lifecycle

Reads the committed per-loan files in `demo/` and follows a single real loan across all
three phases: the origination decision, the month-six rank and review flag, and, if the
loan became distressed, the human-review decision and what the monthly records show next.

```bash
# Auto-pick a loan that was flagged at month six and later became distressed
python demo_full.py

# List a few demo candidates of each kind
python demo_full.py --list

# Trace a specific loan
python demo_full.py --loan F22Q20028192
```

### 3. `demo/moloa_demo.html` — interactive browser demo

A self-contained interactive walkthrough (five agents, architecture, real loans,
and a live "What-if" scorer). Just open the file — no server, no install.

**Live version:** https://wenjun78.github.io/MOLOA/demo/moloa_demo.html

In the **What-if** tab, drag the **FICO** slider to flip the decision between
APPROVE and DENY, and set **M6 Max Delinquency** to 2 or higher to trigger the
Phase 3 review.

---

## Reproducing the full pipeline

The demos run without the raw data. The original notebook recreates the Phase 1 benchmark
and the superseded Phase 2 and 3 experiments. To reproduce the corrected results, follow the
[instructions in `redo/`](redo/README.md). The monitoring model and review rule use the 2022
files. The pooled trial-plan study also requires the samples from 2018–2021 and 2023–2025.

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
> models are regenerated by running the notebook. Two small per-loan files
> (`phase1_predictions.parquet` and `review_facts.parquet`) **are** included in `demo/` so
> the demos run without any download.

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
│   ├── moloa_triage.py               # Review rule: what the month-six rank catches
│   ├── demo_data.py                  # Writes each demo loan's redone facts into the page
│   └── results_*.json                # Output of the reported runs
├── results/
│   ├── phase1_benchmark_results.csv  # 10-model benchmark (single split)
│   ├── phase1_benchmark_cv_folds.csv # 5-fold cross-validation AUC
│   ├── phase1_inference_speed.csv    # Per-loan & batch latency
│   ├── hdc_benchmark_results.json    # KalmanHD trajectory benchmark
│   └── phase1_benchmark_plots.png    # Benchmark figure
└── demo/
    ├── moloa_demo.html               # Demo 3: interactive browser walkthrough
    ├── phase1_predictions.parquet    # Phase 1 predictions (read by demo_full.py)
    └── review_facts.parquet          # Month-six rank, review flag and later path per loan
```

---

## Dataset

The project uses the [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset).

| Analysis | Origination years | Sample and outcome |
|---|---|---|
| Origination benchmark | 2022 | 50,000 loans, 28 origination features and a 24-month default window |
| Month-six monitoring and early review | 2022 | 48,889 of those loans were still at risk at month six. Of these, 793 defaulted in months 7–24. |
| Modification trial plans | 2018–2025 | 399,996 loans in the source pool, including the 2022 sample. The six-month analysis included 2,567 entrants and the twelve-month analysis included 2,074. |

## License

Released under the MIT License — see [LICENSE](LICENSE). The Freddie Mac SFLLD is
subject to Freddie Mac's own terms of use and is not redistributed here.

"""
predict.py — Follow a mortgage through the three MOLOA phases from simple inputs.

This mirrors the interactive "What-if" tab in moloa_demo.html, so it needs no
model files, no PyTorch, and no version-sensitive pickles — it just runs.

    Phase 1 (origination) -> Phase 2 (month 6) -> Phase 3 (distress review)

Phase 1 is an approximation of the trained models' behaviour. Phases 2 and 3
apply the review rule to the month-six payment record you give and quote cohort
rates from the redone analysis (redo/results_triage.json). They do not rank a
made-up loan: the month-six rank needs the model in redo/moloa_triage.py.

Usage:
    # Score the built-in strong and weak example applicants
    python predict.py --demo

    # Score from a JSON file of applicant values
    python predict.py --input applicant_strong.json

    # Score directly from the command line
    python predict.py --fico 780 --dti 25 --ltv 70 --rate 6.2 --upb 250000 --months-late 0

JSON / CLI fields (all optional, sensible defaults applied):
    fico, dti, ltv, rate, upb,
    months_late (worst delinquency in months 1-6: 0 none, 1 = 30 days, 2 = 60 days, 3+ = 90+ days),
    property_type (SF/PU/CO/MH), occupancy (P/S/I),
    purpose (P/C/N), first_time_homebuyer (Y/N)

Dependencies: none (standard library only).
"""

import argparse
import json


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# Phase 1 approximation — ported directly from moloa_demo.html (approxPhase1).
# Geographic uses a fixed prior instead of the HTML's small random term, so
# CLI output is reproducible.
# ---------------------------------------------------------------------------

def approx_phase1(fico, dti, ltv, rate, upb, prop_type, fthb, occupancy, purpose):
    credit = clamp(0.4 + (700 - fico) * 0.005 + (dti - 35) * 0.012, 0.05, 0.95)
    collateral_base = 0.3 + max(0, ltv - 80) * 0.012
    prop_risk = {"SF": 0, "PU": 0.02, "CO": 0.04, "MH": 0.10}.get(prop_type, 0)
    occ_risk = {"P": 0, "S": 0.03, "I": 0.06}.get(occupancy, 0)
    collateral = clamp(collateral_base + prop_risk + occ_risk, 0.05, 0.95)
    geographic = 0.32  # fixed prior (HTML uses 0.30 + small noise)
    product_base = 0.35 + (rate - 5) * 0.04 + (0.05 if upb > 500000 else 0)
    purpose_risk = {"P": 0, "C": 0.03, "N": 0.01}.get(purpose, 0)
    product = clamp(product_base + purpose_risk, 0.05, 0.95)
    borrower = clamp(0.3 + (0.05 if fthb == "Y" else 0), 0.1, 0.9)

    gates = {"credit": 0.42, "collateral": 0.15, "geographic": 0.14,
             "product": 0.18, "borrower": 0.11}
    lar = (gates["credit"] * credit + gates["collateral"] * collateral
           + gates["geographic"] * geographic + gates["product"] * product
           + gates["borrower"] * borrower)
    specialist = {"credit": credit, "collateral": collateral,
                  "geographic": geographic, "product": product, "borrower": borrower}
    return {"lar": lar, "gates": gates, "specialist": specialist}


# ---------------------------------------------------------------------------
# Phases 2 and 3 — the review rule (reviewRule in moloa_demo.html).
# Rates are cohort facts from redo/results_triage.json: 48,889 loans at risk at
# month six, of which 1.6% defaulted (90+ days late) in months 7 to 24.
# ---------------------------------------------------------------------------

TRIAL_PLAN_EVIDENCE = ("Across loans, entering a trial plan was followed by +12 points current or paid off\n"
                       "  at six months [+8, +17] and +5 at twelve [-1, +11].")


def review_rule(m6):
    if m6 >= 3:
        return {"record": "90+ days late", "flag": "IN DEFAULT", "rate": None, "group": None,
                "note": "Already 90+ days late by month six: in default and outside the ranking."}
    if m6 >= 1:
        return {"record": "30 days late" if m6 == 1 else "60 days late", "flag": "LIKELY EARLY REVIEW",
                "rate": 16.7, "group": "late by month six",
                "note": "Two in three such loans rank in the riskiest 5% and are flagged for early review."}
    return {"record": "never late", "flag": "LIKELY ROUTINE", "rate": 1.2, "group": "never late by month six",
            "note": "About 3 in 100 such loans still rank in the riskiest 5% and are flagged."}


# ---------------------------------------------------------------------------
# Scoring + presentation
# ---------------------------------------------------------------------------

DEFAULTS = {
    "fico": 740, "dti": 30, "ltv": 80, "rate": 6.5, "upb": 250000,
    "months_late": 0, "property_type": "SF", "occupancy": "P",
    "purpose": "P", "first_time_homebuyer": "N",
}


def normalise(app: dict) -> dict:
    a = dict(DEFAULTS)
    for k, v in app.items():
        key = k.lower().replace("-", "_")
        if key in a:
            a[key] = v
    return a


def score(app: dict) -> dict:
    a = normalise(app)
    fico, dti, ltv = int(a["fico"]), int(a["dti"]), int(a["ltv"])
    rate, upb = float(a["rate"]), int(a["upb"])
    m6 = int(a["months_late"])
    fthb = str(a["first_time_homebuyer"]).upper()[:1]

    p1 = approx_phase1(fico, dti, ltv, rate, upb, a["property_type"], fthb,
                       a["occupancy"], a["purpose"])
    p1_decision = "DENY / ESCALATE" if p1["lar"] > 0.50 else "APPROVE"
    dom1 = max(p1["gates"], key=p1["gates"].get)

    return {"inputs": a, "p1": p1, "p1_decision": p1_decision, "dom1": dom1,
            "p2": review_rule(m6), "distressed": m6 >= 2}


BAR = "=" * 66


def render(app_label, r):
    a = r["inputs"]
    print(BAR)
    print(f"  MOLOA lifecycle score — {app_label}")
    print(f"  FICO {a['fico']} · DTI {a['dti']}% · LTV {a['ltv']}% · "
          f"rate {a['rate']} · UPB ${a['upb']:,} · month-six delinquency {a['months_late']}")
    print(BAR)

    print("\n[ PHASE 1 — ORIGINATION (month 0) ]")
    print(f"  Default probability : {r['p1']['lar']*100:.1f}%")
    print(f"  Decision            : {r['p1_decision']}")
    print(f"  Router leaned on    : {r['dom1'].capitalize()}Agent "
          f"({r['p1']['gates'][r['dom1']]*100:.0f}% of the weight)")

    p2 = r["p2"]
    print("\n[ PHASE 2 — EARLY MONITORING (month 6) ]")
    print(f"  Payment record, months 1-6 : {p2['record']}")
    if p2["rate"] is not None:
        print(f"  Defaulted by month 24      : {p2['rate']}% of loans {p2['group']} (all loans: 1.6%)")
    print(f"  Review flag                : {p2['flag']}")
    print(f"  {p2['note']}")

    print("\n[ PHASE 3 — DISTRESS REVIEW (first 60+DPD) ]")
    if r["distressed"]:
        print("  Decision                   : HUMAN REVIEW")
        print("  Every loan that reaches 60+ days late goes to a person. MOLOA recommends no")
        print("  treatment for a single loan.")
        print(f"  {TRIAL_PLAN_EVIDENCE}")
    else:
        print("  Not triggered: never 60+ days late in months 1-6.")
    print("\n  Note: Phase 1 is a heuristic approximation. Phases 2 and 3 apply the review rule and")
    print("  quote cohort rates from the redone analysis (redo/REPORT.md); they do not rank this loan.")
    print(BAR + "\n")


DEMO_STRONG = {"fico": 790, "dti": 22, "ltv": 65, "rate": 6.1, "upb": 210000, "months_late": 0}
DEMO_WEAK = {"fico": 585, "dti": 52, "ltv": 97, "rate": 8.9, "upb": 420000, "months_late": 3}


def main():
    ap = argparse.ArgumentParser(description="Follow a mortgage through the 3 MOLOA phases.")
    ap.add_argument("--demo", action="store_true", help="Score built-in strong & weak applicants.")
    ap.add_argument("--input", type=str, help="Path to a JSON file of applicant values.")
    for f in ["fico", "dti", "ltv", "upb", "months-late"]:
        ap.add_argument(f"--{f}", type=int)
    ap.add_argument("--rate", type=float)
    ap.add_argument("--property-type", type=str)
    ap.add_argument("--occupancy", type=str)
    ap.add_argument("--purpose", type=str)
    ap.add_argument("--first-time-homebuyer", type=str)
    args = ap.parse_args()

    if args.demo:
        render("STRONG applicant", score(DEMO_STRONG))
        render("WEAK applicant", score(DEMO_WEAK))
        return

    if args.input:
        with open(args.input) as f:
            render(args.input, score(json.load(f)))
        return

    # CLI-flag mode: gather any provided flags
    cli = {k: v for k, v in vars(args).items()
           if v is not None and k not in ("demo", "input")}
    if cli:
        render("command-line applicant", score(cli))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

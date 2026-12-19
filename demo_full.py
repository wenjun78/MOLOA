"""
demo_full.py — Trace one loan through all three phases of MOLOA.

This is the presentation demo. It reads finished per-loan files and follows a
single loan across its whole lifecycle:

    Phase 1 (origination)  -> Phase 2 (month 6)  -> Phase 3 (distress review)

Because it reads finished files rather than re-running the models, it is fast
and has no heavy dependencies — ideal for a live demo.

Usage:
    # Auto-pick a loan that was flagged at month six and later became distressed
    python demo_full.py

    # Trace a specific loan
    python demo_full.py --loan F22Q1000123

    # List a few good demo candidates and exit
    python demo_full.py --list

Reads, from ./demo (or the folder in MOLOA_DATA_DIR):
    phase1_predictions.parquet   Phase 1 outputs of the trained models (from the notebook)
    review_facts.parquet         month-six rank, review flag and what the monthly records show,
                                 on a clock that does not restart when a loan is modified
                                 (written by redo/moloa_triage.py --scores)

Dependencies: pandas, pyarrow  (see requirements.txt)
"""

import argparse
import os
import sys

import pandas as pd

DATA_DIR = os.environ.get("MOLOA_DATA_DIR", "./demo")

P1 = os.path.join(DATA_DIR, "phase1_predictions.parquet")
FACTS = os.path.join(DATA_DIR, "review_facts.parquet")

KEY = "LOAN_SEQ_NO"

# Share of loans in each month-six tier that defaulted (90+ days late) in months 7 to 24, from
# redo/results_triage.json; 1.6% of all loans at risk at month six did.
TIER = {
    "priority review": ("PRIORITY REVIEW", "in the riskiest 1%; 36% of loans ranked there defaulted by month 24"),
    "early review": ("EARLY REVIEW", "between the riskiest 1% and 5%; 6% of loans ranked there defaulted by month 24"),
    "routine": ("ROUTINE MONITORING", "outside the riskiest 5%; 1.1% of loans ranked there defaulted by month 24"),
}
DELINQUENCY = {0: "none", 1: "30 days", 2: "60 days"}

# ---- pretty-printing helpers ------------------------------------------------

BAR = "=" * 66


def _need(path, label):
    if not os.path.exists(path):
        sys.exit(f"ERROR: {label} not found at '{path}'. Run from the repository root, or set MOLOA_DATA_DIR.")


def load():
    _need(P1, "Phase 1 predictions")
    _need(FACTS, "Review facts")
    return pd.read_parquet(P1), pd.read_parquet(FACTS)


def flagged_then_distressed(facts):
    """Loans the month-six flag picked out before they first reached 60+ days late."""
    f = facts[facts["FLAG"].isin(["priority review", "early review"]) & (facts["FIRST_60"] > 6)]
    return f.sort_values(["PCT", KEY], ascending=[False, True])


def pick_demo_loan(facts):
    """A loan that tells the lifecycle story: flagged at month six, distressed later, then a trial plan."""
    story = flagged_then_distressed(facts)
    with_plan = story[story["FIRST_TRIAL"].notna()]
    return (with_plan if len(with_plan) else story if len(story) else facts)[KEY].iloc[0]


def row_for(df, loan):
    hit = df[df[KEY] == loan]
    return hit.iloc[0] if len(hit) else None


def fmt_pct(x):
    return f"{x*100:.1f}%" if x is not None and pd.notna(x) else "—"


def month(x):
    return f"month {int(x)}" if pd.notna(x) else "none"


def show(loan, p1, facts):
    r1 = row_for(p1, loan)
    f = row_for(facts, loan)

    print(BAR)
    print(f"  MOLOA — lifecycle trace for loan  {loan}")
    print(BAR)

    # ---------- PHASE 1 ----------
    print("\n[ PHASE 1 — ORIGINATION (month 0) ]")
    if r1 is not None:
        dec = "APPROVE" if int(r1["phase1_lar_decision"]) == 0 else "DENY / ESCALATE"
        print(f"  Routed default probability : {fmt_pct(r1['phase1_lar_proba'])}")
        print(f"  Decision                   : {dec}")
        # Which agents the router leaned on
        gates = {c.replace("phase1_lar_gate_", ""): r1[c]
                 for c in r1.index if c.startswith("phase1_lar_gate_")}
        if gates:
            top = max(gates, key=gates.get)
            print(f"  Router leaned most on      : {top.capitalize()}Agent "
                  f"({fmt_pct(gates[top])} of the weight)")
    else:
        print("  (loan not found in Phase 1)")

    # ---------- PHASE 2 ----------
    print("\n[ PHASE 2 — EARLY MONITORING (month 6) ]")
    if f["M6_STATUS"] == "scored":
        flag, why = TIER[f["FLAG"]]
        worst = DELINQUENCY.get(int(f["M6_MAX_DPD"]), "90+ days") if pd.notna(f["M6_MAX_DPD"]) else "—"
        print(f"  Riskier than               : {int(f['PCT'] * 100)}% of loans")
        print(f"  On origination data alone  : {int(f['PCT_ORIG'] * 100)}% of loans")
        print(f"  Worst delinquency, M1-6    : {worst}")
        print(f"  Review flag                : {flag}")
        print(f"                               ({why})")
    elif f["M6_STATUS"] == "in default by month six":
        print(f"  Not ranked: already 90+ days late by month six ({month(f['FIRST_90'])}).")
    else:
        print(f"  Not ranked: the loan left the pool by month {int(f['LAST_AGE'])} ({f['LAST_STATE']}).")

    # ---------- PHASE 3 ----------
    print("\n[ PHASE 3 — DISTRESS REVIEW (first 60+DPD) ]")
    if pd.notna(f["FIRST_60"]):
        first = int(f["FIRST_60"])
        if f["M6_STATUS"] != "scored":
            flagged = "not ranked"
        elif first <= 6:
            flagged = "distress came first"
        elif f["FLAG"] == "routine":
            flagged = "no"
        else:
            flagged = f"yes, {first - 6} months earlier"
        print(f"  First 60+ days late        : month {first}")
        print(f"  Flagged at month six       : {flagged}")
        print(f"  Trial plan                 : {month(f['FIRST_TRIAL'])}")
        print(f"  Modified                   : {month(f['FIRST_MOD'])}")
        print(f"  Six months later           : {f['STATE_6']}")
        print(f"  Twelve months later        : {f['STATE_12']}")
        print("  Decision                   : HUMAN REVIEW")
        print("\n  Every loan that reaches 60+ days late goes to a person; the month-six rank does not")
        print("  order these loans. MOLOA recommends no treatment for a single loan. Across loans,")
        print("  entering a trial plan was followed by +12 points current or paid off at six months")
        print("  [+8, +17] and +5 at twelve [-1, +11].")
    else:
        print(f"  Not triggered: never 60+ days late through month {int(f['LAST_AGE'])} ({f['LAST_STATE']}).")

    print("\n  Note: Phase 1 values are the notebook's. Phase 2 and Phase 3 values come from the")
    print("  analysis redone in December 2026 (redo/REPORT.md), scored out of fold.")
    print("\n" + BAR)
    print("  End of lifecycle trace.")
    print(BAR)


def list_candidates(facts, n=4):
    groups = (
        ("Flagged at month six, distressed later", flagged_then_distressed(facts)),
        ("Distressed later, not flagged at month six",
         facts[(facts["FLAG"] == "routine") & (facts["FIRST_60"] > 6)].sort_values(KEY)),
        ("Flagged at month six, never distressed",
         facts[facts["FLAG"].isin(["priority review", "early review"]) & facts["FIRST_60"].isna()].sort_values(KEY)),
    )
    for title, pool in groups:
        print(f"{title} ({len(pool):,} loans; showing {min(n, len(pool))}):")
        for loan in pool[KEY].head(n):
            print(f"  python demo_full.py --loan {loan}")
        print()


def main():
    ap = argparse.ArgumentParser(description="Trace one loan through all 3 MOLOA phases.")
    ap.add_argument("--loan", type=str, help="Specific LOAN_SEQ_NO to trace.")
    ap.add_argument("--list", action="store_true", help="List good demo loans and exit.")
    args = ap.parse_args()

    p1, facts = load()

    if args.list:
        list_candidates(facts)
        return

    loan = args.loan or pick_demo_loan(facts)
    if args.loan and loan not in set(facts[KEY]):
        sys.exit(f"Loan '{loan}' not found.")
    show(loan, p1, facts)


if __name__ == "__main__":
    main()

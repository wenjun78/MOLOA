"""Put each demo loan's redone Phase 2 and Phase 3 facts into demo/moloa_demo.html.

    python demo_data.py DEMO_HTML FACTS.parquet

FACTS is the per-loan table that `moloa_triage.py --scores` writes. The page keeps each loan's origination fields
and Phase 1 outputs as they are. Everything after origination is replaced by what the corrected tables say: the
month-six rank and review flag, when the loan first reached 60+ days late, whether it entered a trial plan or was
modified, and where it stood six and twelve months later. The file's line endings are kept.
"""

from __future__ import annotations

import json
import re
import sys

import pandas as pd

# origination fields and Phase 1 outputs: kept exactly as they are in the page
KEEP = ["loan_id", "fico", "dti", "ltv", "ocltv", "rate", "upb", "term", "state", "state_full", "property_type",
        "property_type_full", "occupancy", "occupancy_full", "purpose", "purpose_full", "fthb", "num_borrowers",
        "p1_lar_proba", "p1_decision", "p1_xgb_proba", "p1_specialist_proba", "p1_gates"]  # fmt: skip
STATUS = {"scored": "scored", "in default by month six": "default", "left before month seven": "left"}
FLAG = {"priority review": "priority", "early review": "early", "routine": "routine"}
GOOD = {"current", "paid off"}


def whole(x) -> int | None:
    return None if pd.isna(x) else int(x)


def record(old: dict, f: pd.Series) -> dict:
    m6 = {"status": STATUS[f["M6_STATUS"]], "max_dpd": whole(f["M6_MAX_DPD"]), "late_months": whole(f["M6_LATE_MONTHS"]),
          "ltv_m6": whole(f["LTV_AT_M6"])}  # fmt: skip
    if m6["status"] == "scored":  # percentile: the share of cohort loans ranked less risky, rounded down
        m6 |= {"pct": int(f["PCT"] * 100), "pct_orig": int(f["PCT_ORIG"] * 100), "flag": FLAG[f["FLAG"]]}
    distress = None
    if pd.notna(f["FIRST_60"]):
        distress = {"month": int(f["FIRST_60"]), "trial_month": whole(f["FIRST_TRIAL"]), "mod_month": whole(f["FIRST_MOD"]),
                    "state6": f["STATE_6"], "state12": f["STATE_12"]}  # fmt: skip
    if f["EVER_90DPD_24MO"] == 1:
        outcome = "defaulted"  # 90+ days late within 24 months, the project's outcome definition
    elif distress is None:
        outcome = "normal"
    elif distress["state6"] == "not yet known":
        outcome = "pending"
    else:
        outcome = "cured" if distress["state6"] in GOOD else "did_not_cure"
    return {k: old[k] for k in KEEP} | {
        "m6": m6, "d": distress, "default_month": whole(f["FIRST_90"]), "last_month": int(f["LAST_AGE"]),
        "last_state": f["LAST_STATE"], "ever_distressed": int(distress is not None),
        "ever_trial": int(pd.notna(f["FIRST_TRIAL"])), "outcome": outcome,
    }  # fmt: skip


def main() -> None:
    page, facts_path = sys.argv[1], sys.argv[2]
    raw = open(page, encoding="utf-8", newline="").read()
    found = re.search(r"const LOANS = (\[.*?\]);(\r?\n)", raw, re.S)
    loans = json.loads(found.group(1))
    facts = pd.read_parquet(facts_path).set_index("LOAN_SEQ_NO")
    new = [record(old, facts.loc[old["loan_id"]]) for old in loans]
    raw = raw[: found.start(1)] + json.dumps(new, ensure_ascii=False) + raw[found.end(1) :]
    open(page, "w", encoding="utf-8", newline="").write(raw)
    count = lambda key: {v: sum(1 for r in new if key(r) == v) for v in sorted({key(r) for r in new})}  # noqa: E731
    print(f"{len(new)} loans written to {page}")
    print("month-six status:", count(lambda r: r["m6"]["status"]), "| flag:", count(lambda r: r["m6"].get("flag", "not ranked")))
    print("outcome:", count(lambda r: r["outcome"]), "| reached 60+:", sum(r["ever_distressed"] for r in new))


if __name__ == "__main__":
    main()

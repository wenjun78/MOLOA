"""MOLOA: what the month-six risk ranking supports as a review rule.

    python moloa_triage.py MASTER_V2.parquet PANEL.parquet OUT.json [--scores SCORES.parquet] [--repeats 3] [--boot 1000]

MASTER_V2 and PANEL are written by moloa_build.py. The model is the adopted Phase 2 model of moloa_phase2.py (its
model 7a: the Phase 1 score comes from a logistic regression), fitted and scored the same way, so every loan's
month-six risk comes from a model that never saw that loan's outcome. "Origination data alone" is the same
model without the month-six features (its model 8a).

Part 1  A review rule at month six. Each loan in the landmark cohort gets a percentile: its rank within its test
        fold, averaged over the repeats. The script reports what flagging the riskiest loans at month six would
        have caught of the defaults in months 7 to 24, against two plain rules: flag every loan that was late by
        month six, and rank on origination data alone.
Part 2  Whether the same ranking orders loans once they are distressed. For cohort loans that first reach 60+
        days late after month six: does a higher month-six percentile go with a worse path afterwards?

Nothing here estimates what a review or a modification does to a loan. Part 1 says who to look at early; Part 2
says whether the month-six ranking can also order the queue of distressed loans.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moloa_phase2 import (  # noqa: E402
    ADOPTED, K, ORIG_COX, PHASE1_CLEAN, SUMMARIES, cross_fit, fit_cox, kalman_features, metrics, month_six_features, prepare,
)  # fmt: skip
from moloa_phase3 import BAD_EXIT, GOOD_EXIT, REO, UNKNOWN_EXIT, state_after  # noqa: E402

BUDGETS = (0.01, 0.05, 0.10)


# --------------------------------------------------------------------------------------- out-of-fold month-six risk
def out_of_fold(land: pd.DataFrame, fold: np.ndarray, features: list[str], extra: dict[str, np.ndarray]) -> tuple[np.ndarray, list[dict]]:
    """Each loan's partial hazard from the Cox model of the split in which the loan is in the test fold, and its
    percentile within that test fold (hazards of different fits are not on one scale; ranks within a fold are)."""
    pct, rows = np.full(len(land), np.nan), []
    for k in range(K):
        tr, te = fold != k, fold == k
        med = land.loc[tr, features].median()
        Xtr, Xte = land.loc[tr, features].fillna(med), land.loc[te, features].fillna(med)
        for name, arr in extra.items():
            Xtr, Xte = Xtr.assign(**{name: arr[k, tr]}), Xte.assign(**{name: arr[k, te]})
        cph, _ = fit_cox(Xtr.assign(_t=land.loc[tr, "T6"].to_numpy(), _e=land.loc[tr, "EVENT_24MO"].to_numpy()), 0.01)
        risk = cph.predict_partial_hazard(Xte).to_numpy()
        rows.append(metrics(risk, land[te], "T6", "EVENT_24MO", "M6_MAX_DPD"))
        pct[te] = (pd.Series(risk).rank(method="average").to_numpy() - 0.5) / te.sum()
    return pct, rows


# ------------------------------------------------------------------------------------------------ review rules
def rule(flag: np.ndarray, event: np.ndarray) -> dict:
    return {"flagged": int(flag.sum()), "share_of_cohort": float(flag.mean()), "defaults_caught": int(event[flag].sum()),
            "recall": float(event[flag].sum() / event.sum()), "precision": float(event[flag].mean())}  # fmt: skip


def top(pct: np.ndarray, n: int) -> np.ndarray:
    flag = np.zeros(len(pct), dtype=bool)
    flag[np.argsort(-pct, kind="stable")[:n]] = True
    return flag


def interval(values: list[float]) -> list[float]:
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def auc_with_interval(score: np.ndarray, y: np.ndarray, boot: int, rng: np.random.Generator) -> dict:
    draws = []
    for _ in range(boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            draws.append(roc_auc_score(y[i], score[i]))
    return {"loans": int(len(y)), "with_outcome": int(y.sum()), "auc": float(roc_auc_score(y, score)), "interval_95": interval(draws)}


def state_label(exit_code: str, dpd: float) -> str:
    if exit_code == "?":
        return "not yet known"
    if exit_code in GOOD_EXIT:
        return "paid off"
    if exit_code in BAD_EXIT:
        return "liquidated"
    if exit_code in UNKNOWN_EXIT:
        return "repurchased"
    if exit_code:
        return "left the pool"
    return "current" if dpd == 0 else "30 days late" if dpd == 1 else "REO" if dpd == REO else "60+ days late"


def loan_facts(m: pd.DataFrame, p: pd.DataFrame, land: pd.DataFrame, n_flag: dict[str, int]) -> pd.DataFrame:
    """One row per loan, on the corrected clock: where it stood at month six, its month-six rank and review flag,
    and what happened if it became distressed (first 60+ days late)."""
    f = m[["LOAN_SEQ_NO", "OBSERVED_AT_M6", "M6_MAX_DPD", "M6_LATE_MONTHS", "LTV_AT_M6", "FIRST_60", "FIRST_90",
           "FIRST_MOD", "LAST_AGE", "EVER_90DPD_24MO"]].copy()  # fmt: skip
    f["LTV_AT_M6"] = pd.to_numeric(f["LTV_AT_M6"], errors="coerce").where(lambda v: v != 999)
    f = f.merge(land[["LOAN_SEQ_NO", "PCT", "PCT_ORIG"]], on="LOAN_SEQ_NO", how="left", validate="one_to_one")
    f["M6_STATUS"] = np.where(f["PCT"].notna(), "scored", np.where(f["FIRST_90"] <= 6, "in default by month six", "left before month seven"))
    f["RANK"] = f["PCT"].rank(ascending=False, method="first")  # 1 = riskiest; same order as the review rules above
    f["FLAG"] = np.where(f["RANK"] <= n_flag["1"], "priority review", np.where(f["RANK"] <= n_flag["5"], "early review", "routine"))
    f.loc[f["PCT"].isna(), "FLAG"] = ""
    f["FIRST_TRIAL"] = f["LOAN_SEQ_NO"].map(p[p["ASSIST"] == "T"].groupby("LOAN_SEQ_NO")["AGE"].min())
    last = p.sort_values(["LOAN_SEQ_NO", "AGE"]).groupby("LOAN_SEQ_NO").tail(1).set_index("LOAN_SEQ_NO")
    f["LAST_STATE"] = [state_label(z, d) for z, d in zip(f["LOAN_SEQ_NO"].map(last["ZB"]), f["LOAN_SEQ_NO"].map(last["DPD"]))]
    onset = f[f["FIRST_60"].notna()][["LOAN_SEQ_NO", "FIRST_60"]].rename(columns={"FIRST_60": "AGE"})
    for h in (6, 12):
        s = state_after(p, onset, h)
        label = pd.Series([state_label(z, d) for z, d in zip(s["EXIT"], s["DPD_AFTER"])], index=onset["LOAN_SEQ_NO"].to_numpy())
        f[f"STATE_{h}"] = f["LOAN_SEQ_NO"].map(label)
    return f


# ------------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("master_v2")
    ap.add_argument("panel")
    ap.add_argument("out")
    ap.add_argument("--scores", help="write one row per loan: month-six percentile and the facts the demo shows")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)

    # the cohort and the folds exactly as moloa_phase2.py builds them
    m = prepare(pd.read_parquet(a.master_v2)).sort_values("LOAN_SEQ_NO").reset_index(drop=True)
    y_true = m["EVER_90DPD_24MO"].to_numpy().astype(int)
    m["FOLLOWED_TO_24"] = (m["LAST_AGE"] >= 24).astype(int)
    land = month_six_features(m[(m["OBSERVED_AT_M6"] == 1) & (m["SURVIVAL_TIME_24"] > 6)], "UPB_AT_M6", "LTV_AT_M6", True)
    land["T6"] = land["SURVIVAL_TIME_24"] - 6
    land_i, land = land.index.to_numpy(), land.reset_index(drop=True)
    event = land["EVENT_24MO"].to_numpy().astype(int)
    late = land["M6_MAX_DPD"].fillna(0).to_numpy() > 0

    pct = {"redone": [], "origination": []}
    checks = {"redone": [], "origination": []}
    for rep in range(a.repeats):
        fold = np.empty(len(m), dtype=int)
        for k, (_, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=42 + rep).split(m, y_true)):
            fold[te] = k
        score = {"phase1_score": cross_fit(m, fold, y_true, PHASE1_CLEAN, "lr")[:, land_i]}  # the adopted Phase 1 score
        kh_f, kh_r = kalman_features(m, fold)
        kal = {"M6_KALMANHD_FORECAST": kh_f[:, land_i], "M6_KALMANHD_RESIDUAL": kh_r[:, land_i]}
        for name, features, extra in (("redone", ORIG_COX + SUMMARIES, {**score, **kal}), ("origination", ORIG_COX, score)):
            p, rows = out_of_fold(land, fold[land_i], features, extra)
            pct[name].append(p)
            checks[name].extend(rows)
        print(f"[{time.time() - t0:5.0f}s] repeat {rep}: C {np.mean([r['c'] for r in checks['redone'][-K:]]):.4f}", flush=True)
    mean_pct = {name: np.mean(v, axis=0) for name, v in pct.items()}
    n = len(land)

    res: dict = {"repeats": a.repeats, "cohort": {"loans": n, "defaults_months_7_to_24": int(event.sum()), "rate": float(event.mean())}}
    # the same fits as moloa_phase2.py: these must equal its models 7a (the adopted one) and 8a
    res["phase2_model"] = ADOPTED
    res["same_fits_as_phase2"] = {
        name: {key: float(np.mean([r[key] for r in rows])) for key in ("c", "recall_top1", "precision_top1", "recall_top5", "precision_top5", "recall_top10", "precision_top10")}
        for name, rows in checks.items()
    }  # fmt: skip

    # ---- Part 1: review rules at month six
    part1: dict = {"flag_every_loan_late_by_month_six": rule(late, event)}
    for q in BUDGETS:
        k_loans = int(round(q * n))
        row = {name: rule(top(p, k_loans), event) for name, p in mean_pct.items()}
        draws = []
        for _ in range(a.boot):
            i = rng.integers(0, n, n)
            flag = top(mean_pct["redone"][i], k_loans)
            draws.append(event[i][flag].sum() / max(event[i].sum(), 1))
        row["redone"]["recall_interval_95"] = interval(draws)
        f = top(mean_pct["redone"], k_loans)
        row["redone"]["flagged_and_late_by_month_six"] = int((f & late).sum())
        row["redone"]["flagged_never_late"] = rule(f & ~late, event) | {"defaults_among_never_late": int(event[~late].sum())}
        lead = (land.loc[f & (event == 1), "T6"]).to_numpy()
        row["redone"]["months_from_month_six_to_default"] = {"median": float(np.median(lead)), "quartiles": [float(np.percentile(lead, 25)), float(np.percentile(lead, 75))]}
        part1[f"riskiest_{int(q * 100)}_percent"] = row
    part1["same_budget_as_the_late_rule"] = {name: rule(top(p, int(late.sum())), event) for name, p in mean_pct.items()}
    f1, f5 = top(mean_pct["redone"], int(round(0.01 * n))), top(mean_pct["redone"], int(round(0.05 * n)))
    part1["tiers"] = {"priority_riskiest_1_percent": rule(f1, event), "early_between_1_and_5_percent": rule(f5 & ~f1, event),
                      "not_flagged": rule(~f5, event)}  # fmt: skip
    part1["by_payment_record"] = {
        name: {"loans": int(g.sum()), "defaults": int(event[g].sum()), "rate": float(event[g].mean()),
               "in_the_riskiest_5_percent": int((f5 & g).sum()), "share_in_the_riskiest_5_percent": float((f5 & g).sum() / g.sum())}
        for name, g in (("never_late_by_month_six", ~late), ("late_by_month_six", late))
    }  # fmt: skip
    res["part1_review_rule_at_month_six"] = part1

    # ---- Part 2: does the ranking order loans once they are distressed?
    p = pd.read_parquet(a.panel)
    end = p["MIDX"].max()
    first60 = p[p["DPD"] >= 2].groupby("LOAN_SEQ_NO")["AGE"].min()
    land["FIRST_60"] = land["LOAN_SEQ_NO"].map(first60)
    land["PCT"], land["PCT_ORIG"] = mean_pct["redone"], mean_pct["origination"]
    d = land[land["FIRST_60"] > 6][["LOAN_SEQ_NO", "FIRST_60", "PCT", "PCT_ORIG"]].rename(columns={"FIRST_60": "AGE"})
    d = d.merge(p[["LOAN_SEQ_NO", "AGE", "MIDX"]], on=["LOAN_SEQ_NO", "AGE"], how="left", validate="one_to_one")
    after = p.merge(d[["LOAN_SEQ_NO", "AGE"]].rename(columns={"AGE": "ONSET"}), on="LOAN_SEQ_NO")
    after = after[(after["AGE"] > after["ONSET"]) & (after["AGE"] <= after["ONSET"] + 6)]
    worse = after[(after["DPD"] >= 3) | after["ZB"].isin(BAD_EXIT)].groupby("LOAN_SEQ_NO").size()
    d["WORSE_6"] = d["LOAN_SEQ_NO"].isin(worse.index).astype(int)  # 90+ days late, REO or liquidated within six months
    known6 = (d["MIDX"] + 6 <= end) | (d["WORSE_6"] == 1)
    part2: dict = {"cohort_loans_first_60_plus_after_month_six": int(len(d)),
                   "of_them_in_the_riskiest_5_percent_at_month_six": int((d["PCT"] >= np.sort(mean_pct["redone"])[-int(round(0.05 * n))]).sum()),
                   "months_from_month_six_to_first_60_plus": {"median": float((d["AGE"] - 6).median())}}  # fmt: skip
    six = d[known6]
    part2["worse_within_six_months"] = {
        "definition": "90+ days late, REO or liquidated within six months of the first 60+",
        "rate": float(six["WORSE_6"].mean()),
        "month_six_percentile": auc_with_interval(six["PCT"].to_numpy(), six["WORSE_6"].to_numpy(), a.boot, rng),
        "origination_only_percentile": auc_with_interval(six["PCT_ORIG"].to_numpy(), six["WORSE_6"].to_numpy(), a.boot, rng),
    }
    twelve = d[d["MIDX"] + 12 <= end].copy()
    s = state_after(p, twelve, 12)
    twelve = twelve[~s["EXIT"].isin(UNKNOWN_EXIT).to_numpy()]
    s = s[~s["EXIT"].isin(UNKNOWN_EXIT)]
    good = ((s["EXIT"] == "") & (s["DPD_AFTER"] == 0)) | s["EXIT"].isin(GOOD_EXIT)
    twelve["NOT_OK_12"] = (~good.to_numpy()).astype(int)
    part2["not_current_or_paid_off_after_twelve_months"] = {
        "rate": float(twelve["NOT_OK_12"].mean()),
        "month_six_percentile": auc_with_interval(twelve["PCT"].to_numpy(), twelve["NOT_OK_12"].to_numpy(), a.boot, rng),
        "origination_only_percentile": auc_with_interval(twelve["PCT_ORIG"].to_numpy(), twelve["NOT_OK_12"].to_numpy(), a.boot, rng),
    }
    cut = np.quantile(six["PCT"], [1 / 3, 2 / 3])
    part2["worse_within_six_months_by_third_of_month_six_percentile"] = [
        {"loans": int(len(g)), "rate": float(g["WORSE_6"].mean())}
        for g in (six[six["PCT"] <= cut[0]], six[(six["PCT"] > cut[0]) & (six["PCT"] <= cut[1])], six[six["PCT"] > cut[1]])
    ]
    res["part2_ordering_distressed_loans"] = part2

    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))

    if a.scores:
        facts = loan_facts(m, p, land, {"1": int(round(0.01 * n)), "5": int(round(0.05 * n))})
        facts.to_parquet(a.scores, index=False)
        print(f"written {a.scores}: {len(facts):,} loans; flags: {facts['FLAG'].value_counts().to_dict()}")
    print(f"written {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

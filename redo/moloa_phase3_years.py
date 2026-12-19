"""MOLOA Phase 3 on several origination years pooled.

    python moloa_phase3_years.py OUT.json YEAR_DIR [YEAR_DIR ...] [--boot 1000] [--looks 2]
                                 [--single-year RESULTS_PHASE3.json] [--earlier-pooled RESULTS_PHASE3_YEARS.json]

Each YEAR_DIR holds the panel.parquet and master_v2.parquet that moloa_build.py wrote for one origination year.

The plan this follows, PLAN_more_years.md, was written and pushed before any estimate on the added years was
computed. The design is moloa_phase3.py's and its functions are used as they are: the same eligibility, treatment,
outcome, covariates, weighting, seeds and numbers of bootstrap draws. Pooling forces two changes, and neither
alters a single-year run: a loan's follow-up is judged against the last month of its own year's file, and the
propensity and outcome models get an indicator for each origination year after the first.

The primary result is the first run: the effect, on the loans that entered a modification trial plan, of entering
it on being current or paid off twelve months later. Everything else is reported beside it and replaces nothing.

With --single-year the estimates for the 2022 loans alone are compared with the file moloa_phase3.py wrote, and
the run stops if they differ.

One thing here is not in the plan and was added after the four-year run had been seen: `stricter_intervals`.
The 2022 sample alone was a first look at the twelve-month effect and the four years a second, so the primary
estimate is also read at 97.5% (0.05 shared between two looks) and at 99%. It can only make the reading more
cautious. `--looks` says how many looks there have been, this one included.

The plan's addendum, written before any estimate that includes the 2018 to 2021 samples, adds three things,
which run only when the years supplied fall on both sides of 2022: the two cohort groups estimated alone with
the interval of their difference, three calendar periods estimated alone, and what the comparison loans of each
group went on to get. With --earlier-pooled the 2022 to 2025 cohorts alone are compared with the four-year file,
and the run stops if they differ.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moloa_phase3 import (  # noqa: E402
    RUNS, analyse, att_weighted, build_trials, design, heterogeneity, later_path, propensity, shuffle_check, with_history,
)  # fmt: skip

FEWEST_ENTRANTS = 50  # a year is estimated alone only with at least this many entrants (fixed in the plan)
# fixed in the plan's addendum, before any estimate that includes the added years
COHORT_GROUPS = {"2018 to 2021": (2018, 2021), "2022 to 2025": (2022, 2025)}
PERIODS = {"to February 2020": (0, 202002), "March 2020 to December 2021": (202003, 202112), "from January 2022": (202201, 999912)}
KEPT = "12 months, forbearance and repayment-plan months kept"
LOOK_NAMES = {2: "second_look", 3: "third_look", 4: "fourth_look"}


def load(dirs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The pooled monthly and loan tables, and what each year's file holds.

    Only loans that were ever 60+ days late are kept. A trial needs a loan to have been 60+ days late the month
    before, and every quantity is computed within a loan, so no estimate changes; the four full files together
    would not fit in memory.
    """
    panels, masters, years = [], [], {}
    for d in dirs:
        p, m = pd.read_parquet(Path(d) / "panel.parquet"), pd.read_parquet(Path(d) / "master_v2.parquet")
        prefix = p["LOAN_SEQ_NO"].str[1:3].unique()
        if len(prefix) != 1:
            raise ValueError(f"{d} holds loans of more than one origination year: {sorted(prefix)}")
        if p["LOAN_SEQ_NO"].nunique() != len(m) or not m["LOAN_SEQ_NO"].isin(p["LOAN_SEQ_NO"]).all():
            raise ValueError(f"{d}: the monthly and the loan tables do not hold the same loans")
        year = 2000 + int(prefix[0])
        if str(year) in years:
            raise ValueError(f"two of the folders hold the origination year {year}")
        late = p.loc[p["DPD"] >= 2, "LOAN_SEQ_NO"].unique()
        years[str(year)] = {
            "loans": int(len(m)), "loan_months": int(len(p)),
            "first_month": int(p["PERIOD"].min()), "last_month": int(p["PERIOD"].max()),
            "ever_60_plus_days_late": int(len(late)),
            "entered_a_trial_plan": int(p.loc[p["ASSIST"] == "T", "LOAN_SEQ_NO"].nunique()),
            "permanently_modified": int(p.loc[p["MOD"] == "Y", "LOAN_SEQ_NO"].nunique()),
            "first_records_with_status_not_available": int(p["DPD"].isna().sum()),
        }  # fmt: skip
        end = p["MIDX"].max()  # the last month of this year's file
        p = p[p["LOAN_SEQ_NO"].isin(late)].copy()
        p["VINTAGE"], p["END_MIDX"] = year, end
        panels.append(p)
        masters.append(m[m["LOAN_SEQ_NO"].isin(late)])
    return pd.concat(panels, ignore_index=True), pd.concat(masters, ignore_index=True, join="inner"), years


def split_by_year(t: pd.DataFrame) -> dict:
    out = {}
    for year, g in t.groupby("VINTAGE"):
        a = g["A"] == 1
        out[str(year)] = {
            "entrants": int(a.sum()), "comparison_months": int((~a).sum()), "loans": int(g["LOAN_SEQ_NO"].nunique()),
            "rate_entrants": float(g.loc[a, "Y"].mean()) if a.any() else None,
            "rate_comparison_unweighted": float(g.loc[~a, "Y"].mean()) if (~a).any() else None,
            "entry_months": [int(g.loc[a, "PERIOD"].min()), int(g.loc[a, "PERIOD"].max())] if a.any() else None,
            "trial_months": [int(g["PERIOD"].min()), int(g["PERIOD"].max())],
        }  # fmt: skip
    return out


def att_draws(t: pd.DataFrame, boot: int, seed: int) -> np.ndarray:
    """The effect estimated on `boot` resamples of whole loans, the propensity model refitted each time."""
    X = design(t).to_numpy()
    a, y, groups = t["A"].to_numpy(), t["Y"].to_numpy(), t["LOAN_SEQ_NO"].to_numpy()
    rng = np.random.default_rng(seed)
    loans, inverse = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == i) for i in range(len(loans))]
    draws = []
    for _ in range(boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(loans), len(loans))])
        if a[idx].sum() >= 10:
            draws.append(att_weighted(a[idx], y[idx], propensity(X[idx], a[idx]))["att"])
    return np.array(draws)


def group_difference(first: pd.DataFrame, second: pd.DataFrame, estimates: tuple[float, float], boot: int) -> dict:
    """The first group's effect minus the second's. The groups share no loans, so each is resampled separately
    (with its own seed) and the draws are differenced."""
    da, db = att_draws(first, boot, seed=1), att_draws(second, boot, seed=2)
    n = min(len(da), len(db))
    d = da[:n] - db[:n]
    return {"difference": float(estimates[0] - estimates[1]), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "draws": int(n), "share_of_draws_at_or_below_zero": float((d <= 0).mean())}  # fmt: skip


def stricter_intervals(t: pd.DataFrame, reported: list[float], boot: int, looks: int = 2, seed: int = 0, times: int = 4) -> dict:
    """The primary estimate's interval at stricter levels, from `times` as many loan-resampling draws.

    The levels are 95%, 99% and, for each number of looks up to `looks`, the level that shares 0.05 among them.
    The draws continue analyse()'s own sequence, so the first `boot` of them are the ones behind the reported
    95% interval; that is checked.
    """
    X = design(t).to_numpy()
    a, y, groups = t["A"].to_numpy(), t["Y"].to_numpy(), t["LOAN_SEQ_NO"].to_numpy()
    rng = np.random.default_rng(seed)
    loans, inverse = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == i) for i in range(len(loans))]
    draws = []
    for _ in range(times * boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(loans), len(loans))])
        if a[idx].sum() < 10:
            raise ValueError("a draw with fewer than ten entrants")  # analyse() skips one: its draws would not be these
        draws.append(att_weighted(a[idx], y[idx], propensity(X[idx], a[idx]))["att"])
    d = np.array(draws)
    first = [float(np.percentile(d[:boot], 2.5)), float(np.percentile(d[:boot], 97.5))]
    if not np.allclose(first, reported, rtol=0, atol=1e-12):
        raise ValueError(f"the first {boot} draws give {first}, not the reported interval {reported}")
    out = {"draws": int(len(d)), "share_of_draws_at_or_below_zero": float((d <= 0).mean())}
    for level in sorted({95.0, 99.0} | {100 * (1 - 0.05 / k) for k in range(2, looks + 1)}):
        tail = (100 - level) / 2
        out[f"{round(level, 1):g}%"] = [float(np.percentile(d, tail)), float(np.percentile(d, 100 - tail))]
    return out


def line(name: str, r: dict, t0: float) -> str:
    return (f"[{time.time() - t0:4.0f}s] {name}: {r['treated']} treated / {r['control_trials']} control trials ({r['loans']} loans) | "
            f"raw {100 * r['raw_rate_treated']:.1f}% vs {100 * r['raw_rate_control']:.1f}% ({100 * r['raw_difference']:+.1f}) | "
            f"ATT {100 * r['iptw']['att']:+.1f} [{100 * r['iptw']['ci'][0]:+.1f}, {100 * r['iptw']['ci'][1]:+.1f}] | "
            f"DR {100 * r['doubly_robust_logistic']['att']:+.1f} ± {196 * r['doubly_robust_logistic']['se']:.1f} | "
            f"DR-boost {100 * r['doubly_robust_boosting']['att']:+.1f} | overlap-w {100 * r['overlap_weighted_difference']:+.1f} | "
            f"ESS {r['iptw']['ess_controls']:.0f} | max SMD {r['balance']['largest_smd_before']:.2f} -> {r['balance']['largest_smd_after']:.2f}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("year_dirs", nargs="+")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--looks", type=int, default=2, help="how many looks at the twelve-month effect there have been, this one included")
    ap.add_argument("--single-year", help="results_phase3.json, to check the 2022 loans alone against")
    ap.add_argument("--earlier-pooled", help="the four-year results_phase3_years.json, to check the 2022 to 2025 cohorts alone against")
    args = ap.parse_args()
    t0 = time.time()
    p, m, years = load(args.year_dirs)
    p = with_history(p)
    res: dict = {"plan": "PLAN_more_years.md", "years": years}
    print(json.dumps(res["years"], indent=1))

    def save() -> None:  # after every stage, so a long run that is cut short keeps what it had
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)

    secondary = max(200, args.boot // 4)
    res["trials"], tables = {}, {}
    for name, kw in RUNS.items():
        t = build_trials(p, m, **kw)
        primary = name.startswith("primary")
        r = analyse(t, boot=args.boot if primary else secondary, detail=primary)
        if primary:
            r["shuffle_check"] = shuffle_check(t)
            r["within_12_months_after_the_trial_month"] = later_path(p, t, 12)
            r[LOOK_NAMES[args.looks]] = stricter_intervals(t, r["iptw"]["ci"], args.boot, args.looks)
            print(f"        {LOOK_NAMES[args.looks]}:", json.dumps(r[LOOK_NAMES[args.looks]]), flush=True)
        elif name == "18 months later" and args.looks >= 3:  # the addendum: eighteen months is read the same way
            r[LOOK_NAMES[args.looks]] = stricter_intervals(t, r["iptw"]["ci"], secondary, args.looks, times=4 * args.boot // secondary)
            print(f"        {LOOK_NAMES[args.looks]}:", json.dumps(r[LOOK_NAMES[args.looks]]), flush=True)
        r["by_year"] = split_by_year(t)
        res["trials"][name], tables[name] = r, t
        print(line(name, r, t0), flush=True)
        print("        by year:", {y: (v["entrants"], v["comparison_months"]) for y, v in r["by_year"].items()}, flush=True)
        save()
    res["heterogeneity_12_months"] = heterogeneity(build_trials(p, m, horizon=12), boot=max(200, args.boot // 2))
    print("heterogeneity:", json.dumps(res["heterogeneity_12_months"]), flush=True)
    save()

    # each origination year alone, where it has enough entrants; the same draws as a single-year run of moloa_phase3.py
    res["each_year_alone"] = {}
    for name in list(RUNS)[:3]:
        t, primary = tables[name], name.startswith("primary")
        res["each_year_alone"][name] = {}
        for year, g in t.groupby("VINTAGE"):
            if g["A"].sum() < FEWEST_ENTRANTS:
                res["each_year_alone"][name][str(year)] = {"treated": int(g["A"].sum()), "estimated": False}
                continue
            r = analyse(g.reset_index(drop=True), boot=args.boot if primary else secondary)
            res["each_year_alone"][name][str(year)] = r
            print(line(f"{year} alone, {name}", r, t0), flush=True)
            save()

    # the plan's addendum: the two cohort groups alone, with the interval of their difference
    present = {g: [y for y in range(lo, hi + 1) if str(y) in years] for g, (lo, hi) in COHORT_GROUPS.items()}
    if all(present.values()):
        res["cohort_groups"] = {}
        for name in list(RUNS)[:3] + [KEPT]:
            t, primary = tables[name], name.startswith("primary")
            boot = args.boot if primary else secondary
            block, parts = {}, {}
            for g, ys in present.items():
                parts[g] = t[t["VINTAGE"].isin(ys)].reset_index(drop=True)
                if parts[g]["A"].sum() < FEWEST_ENTRANTS:
                    block[g] = {"treated": int(parts[g]["A"].sum()), "estimated": False}
                    continue
                block[g] = analyse(parts[g], boot=boot, detail=primary)
                if primary:
                    block[g]["within_12_months_after_the_trial_month"] = later_path(p, parts[g], 12)
                print(line(f"cohorts {g}, {name}", block[g], t0), flush=True)
            first, second = list(present)
            if all("iptw" in block[g] for g in present):
                block["difference"] = group_difference(parts[first], parts[second], (block[first]["iptw"]["att"], block[second]["iptw"]["att"]), boot)
                block["difference"]["of"] = f"{first} minus {second}"
                print(f"        difference ({first} minus {second}):", json.dumps(block["difference"]), flush=True)
            res["cohort_groups"][name] = block
            save()

    # the plan's addendum: three calendar periods of the trial month, each alone, at twelve months
    t = tables[list(RUNS)[0]]
    in_period = {k: t[(t["PERIOD"] >= lo) & (t["PERIOD"] <= hi)].reset_index(drop=True) for k, (lo, hi) in PERIODS.items()}
    if sum(len(v) > 0 for v in in_period.values()) > 1:
        res["calendar_periods_12_months"] = {}
        for k, sub in in_period.items():
            if sub["A"].sum() < FEWEST_ENTRANTS:
                res["calendar_periods_12_months"][k] = {"trials": int(len(sub)), "treated": int(sub["A"].sum()), "estimated": False}
                continue
            r = analyse(sub, boot=secondary)
            r["within_12_months_after_the_trial_month"] = later_path(p, sub, 12)
            r["by_year"] = split_by_year(sub)
            res["calendar_periods_12_months"][k] = r
            print(line(f"trial months {k}", r, t0), flush=True)
            save()

    def same_as(mine: dict, theirs: dict) -> bool:
        return all(mine[k] == theirs[k] for k in ("trials", "treated", "control_trials", "raw_difference")) and mine["iptw"] == theirs["iptw"]

    if args.earlier_pooled:
        stored = json.load(open(args.earlier_pooled))["trials"]
        check = {name: bool(same_as(res["cohort_groups"][name]["2022 to 2025"], stored[name])) for name in res["cohort_groups"]}
        res["check_2022_to_2025_alone_against_the_four_year_run"] = check
        save()
        if not all(check.values()):
            raise SystemExit(f"the 2022 to 2025 cohorts alone do not reproduce {args.earlier_pooled}: {check}")
        print("2022 to 2025 alone reproduces the four-year results:", check)

    if args.single_year:
        stored = json.load(open(args.single_year))["trials"]
        res["check_2022_alone_against_the_single_year_run"] = {}
        for name in list(RUNS)[:3]:
            mine, theirs = res["each_year_alone"][name]["2022"], stored[name]
            same = same_as(mine, theirs)
            res["check_2022_alone_against_the_single_year_run"][name] = bool(same)
            if not same:
                raise SystemExit(f"the 2022 loans alone do not reproduce {args.single_year} for: {name}")
        print("2022 alone reproduces the single-year results:", res["check_2022_alone_against_the_single_year_run"])

    save()
    print(f"written {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

"""MOLOA Phase 3 (loan modification), redone.

    python moloa_phase3.py PANEL.parquet MASTER_V2.parquet OUT.json [--boot 1000]

PANEL and MASTER_V2 are written by moloa_build.py.

Part 1 reproduces the published comparison before weighting (+24.9 points) and reruns the very same definitions
on a clock that does not restart. Part 2 replaces the design.

What was wrong with the published design:
  * The file's loan-age field restarts at 0 in the month of a modification. Windows keyed on it therefore mixed a
    modified loan's months before its distress, and its months after the modification, into the "six months
    after distress" in which a cure was looked for.
  * Treatment was "modified within 12 months of distress" and the outcome "any current month within 6 months of
    distress": the treatment could come after the outcome. Modifications came a median of 10 months after the
    first 60+ days late.
  * A modification sets a loan to current by itself, so "any current month" after one is not evidence of a cure.
  * Loans with less than the full window of follow-up were counted as not cured.

The redone design is a sequential target-trial emulation:
  * A trial starts in every month k in which a loan was 60+ days late the month before, had never been in a
    modification trial plan or been modified, was not in a forbearance or repayment plan the month before, and
    has `horizon` months of data after k.
  * Treated: the loan's first trial-plan month is k (a permanent modification follows a three-month trial plan;
    entering the plan is the decision, completing it is already an outcome). Control: not this month.
  * Outcome: `horizon` months after k the loan is current or was paid off in full. Liquidations count against;
    repurchased loans are left out (and counted against in a sensitivity run).
  * Covariates are all measured before month k.
  * Estimand: the effect on the loans that entered a plan (ATT). Controls are weighted by e/(1-e); a doubly
    robust estimate with cross-fitted models is reported beside it. Intervals resample whole loans.

What it still cannot do: a borrower enters a plan by accepting an offer and making a payment, and the data hold
no income, hardship or contact history. The estimate adjusts for what is recorded and nothing else.

moloa_phase3_years.py pools several origination years through the same functions. Two things then differ, and
neither changes a single-year run: a loan's follow-up is judged against the last month of its own file
(END_MIDX), and the models get an indicator for each origination year after the first (VINTAGE).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
GOOD_EXIT, BAD_EXIT, UNKNOWN_EXIT = {"01", "16"}, {"02", "03", "09", "15"}, {"96"}
REO = 99
RUNS = {
    "primary: current or paid off 12 months later": dict(horizon=12),
    "6 months later": dict(horizon=6),
    "18 months later": dict(horizon=18),
    "12 months, 90+ days late the month before": dict(horizon=12, min_dpd=3),
    "12 months, forbearance and repayment-plan months kept": dict(horizon=12, exclude_plans=False),
    "12 months, repurchased loans counted against": dict(horizon=12, repurchase="bad"),
    "12 months, outcome: not 60+ days late (or paid off)": dict(horizon=12, outcome="not_60_plus"),
    "12 months, loans that leave in the trial month dropped": dict(horizon=12, active_in_trial_month=True),
    "6 months, loans that leave in the trial month dropped": dict(horizon=6, active_in_trial_month=True),
}


# --------------------------------------------------------------------------- part 1: the published comparison
def published_comparison(p: pd.DataFrame, age: str, reo_is_current: bool) -> dict:
    """The notebook's A6 definitions. `age` chooses the clock: FILE_AGE restarts at a modification, AGE does not."""
    dpd = p["DPD"].where(p["DPD"] != REO, 0) if reo_is_current else p["DPD"]
    t0 = p[dpd >= 2].groupby("LOAN_SEQ_NO")[age].min().rename("t0")
    x = p.join(t0, on="LOAN_SEQ_NO", how="inner")
    a, d = x[age], dpd.loc[x.index]
    in_treatment_window = (a >= x["t0"]) & (a <= x["t0"] + 12)
    modified = x[in_treatment_window & x["MOD"].isin(["Y", "P"])].groupby("LOAN_SEQ_NO").size()
    in_cure_window = (a > x["t0"]) & (a <= x["t0"] + 6)
    cured = x[in_cure_window & (d == 0)].groupby("LOAN_SEQ_NO").size()
    out = pd.DataFrame({"t0": t0})
    out["modified"] = out.index.isin(modified.index).astype(int)
    out["cured"] = out.index.isin(cured.index).astype(int)
    c1, c0 = out.loc[out["modified"] == 1, "cured"].mean(), out.loc[out["modified"] == 0, "cured"].mean()
    return {"distressed": int(len(out)), "modified": int(out["modified"].sum()), "cure_rate_modified": float(c1),
            "cure_rate_not_modified": float(c0), "difference_points": float(100 * (c1 - c0)), "_frame": out}  # fmt: skip


def where_published_cures_came_from(p: pd.DataFrame, published: pd.DataFrame) -> dict:
    """For the loans the notebook called modified and cured: when, on the real clock, were the 'current' months
    that sat inside its six-month window?"""
    dpd = p["DPD"].where(p["DPD"] != REO, 0)
    t0_file = p[dpd >= 2].groupby("LOAN_SEQ_NO")["FILE_AGE"].min().rename("t0_file")
    t0_true = p[p["DPD"] >= 2].groupby("LOAN_SEQ_NO")["AGE"].min().rename("t0_true")
    mod_age = p[p["MOD"] == "Y"].groupby("LOAN_SEQ_NO")["AGE"].min().rename("mod_age")
    loans = published[(published["modified"] == 1) & (published["cured"] == 1)].join(t0_file).join(t0_true).join(mod_age)
    x = p.join(loans[["t0_file", "t0_true", "mod_age"]], on="LOAN_SEQ_NO", how="inner")
    w = x[(x["FILE_AGE"] > x["t0_file"]) & (x["FILE_AGE"] <= x["t0_file"] + 6) & (dpd.loc[x.index] == 0)]
    by = w.groupby("LOAN_SEQ_NO")
    before = by.apply(lambda g: (g["AGE"] < g["t0_true"]).any())
    after = by.apply(lambda g: (g["AGE"] >= g["mod_age"]).any())
    between = by.apply(lambda g: ((g["AGE"] > g["t0_true"]) & (g["AGE"] < g["mod_age"])).any())
    lag = (loans["mod_age"] - loans["t0_true"]).dropna()
    return {"modified_and_cured": int(len(loans)), "with_current_months_before_distress": int(before.sum()),
            "with_current_months_after_modification": int(after.sum()),
            "with_a_current_month_between_distress_and_modification": int(between.sum()),
            "cured_only_through_misplaced_months": int((~between).sum()),
            "months_from_distress_to_modification_median": float(lag.median())}  # fmt: skip


# ------------------------------------------------------------------------------- part 2: sequential trials
def with_history(p: pd.DataFrame) -> pd.DataFrame:
    """Per loan-month, what was known at the end of the month before."""
    p = p.sort_values(["LOAN_SEQ_NO", "AGE"]).reset_index(drop=True)
    if "END_MIDX" not in p:  # one file: every loan's data end in the same month
        p["END_MIDX"] = p["MIDX"].max()
    g = p.groupby("LOAN_SEQ_NO", sort=False)
    p["DPD_L1"], p["DPD_L4"] = g["DPD"].shift(1), g["DPD"].shift(4)
    p["ASSIST_L1"] = g["ASSIST"].shift(1)
    p["ELTV_L1"] = g["ELTV"].shift(1).where(lambda s: s != 999)
    p["UPB_L1"], p["RATE_L1"] = g["UPB"].shift(1), g["RATE"].shift(1)
    flags = {"TRIAL": p["ASSIST"] == "T", "MODIFIED": p["MOD"] == "Y", "DEFERRED": p["DEFERRAL"] == "Y",
             "FORBEARANCE": p["ASSIST"] == "F", "REPAYMENT": p["ASSIST"] == "R", "DISASTER_M": p["DISASTER"] == "Y",
             "LATE60": p["DPD"] >= 2}  # fmt: skip
    for name, flag in flags.items():
        p[name] = flag.astype(int)
        p["PRIOR_" + name] = p.groupby("LOAN_SEQ_NO", sort=False)[name].cumsum() - p[name]  # months before this one
    p["F_AGE"] = p["AGE"].where(p["FORBEARANCE"] == 1)
    last_f = p.groupby("LOAN_SEQ_NO", sort=False)["F_AGE"].ffill()
    p["MONTHS_SINCE_FORBEARANCE"] = (p["AGE"] - 1) - last_f.groupby(p["LOAN_SEQ_NO"], sort=False).shift(1)
    first60 = p[p["DPD"] >= 2].groupby("LOAN_SEQ_NO")["AGE"].min().rename("FIRST_60")
    p = p.join(first60, on="LOAN_SEQ_NO")
    p["MONTHS_SINCE_FIRST_60"] = (p["AGE"] - 1) - p["FIRST_60"]
    return p


def state_after(p: pd.DataFrame, rows: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Where each row's loan stands `horizon` months later: its delinquency bucket, or how it left the pool."""
    look = rows[["LOAN_SEQ_NO", "AGE"]].assign(AGE=lambda d: d["AGE"] + horizon)
    later = look.merge(p[["LOAN_SEQ_NO", "AGE", "DPD", "ZB"]], on=["LOAN_SEQ_NO", "AGE"], how="left")
    exit_code = p[p["ZB"] != ""].set_index("LOAN_SEQ_NO")["ZB"]
    out = pd.DataFrame(index=rows.index)
    left = later["ZB"].fillna("").to_numpy() != ""  # the row at k+h is the loan's exit row
    gone = later["ZB"].isna().to_numpy()  # no row at k+h: it left before
    out["EXIT"] = np.where(left, later["ZB"].fillna("").to_numpy(), np.where(gone, rows["LOAN_SEQ_NO"].map(exit_code).fillna("?").to_numpy(), ""))
    out["DPD_AFTER"] = np.where(left | gone, np.nan, later["DPD"].to_numpy())
    return out


def build_trials(p: pd.DataFrame, m: pd.DataFrame, horizon: int, min_dpd: int = 2, exclude_plans: bool = True,
                 repurchase: str = "drop", outcome: str = "current_or_paid_off",
                 active_in_trial_month: bool = False) -> pd.DataFrame:  # fmt: skip
    ok = (p["DPD_L1"] >= min_dpd) & (p["DPD_L1"] < REO) & (p["PRIOR_TRIAL"] == 0) & (p["PRIOR_MODIFIED"] == 0)
    ok &= p["MIDX"] + horizon <= p["END_MIDX"]
    if exclude_plans:
        ok &= p["ASSIST_L1"] == ""
    if active_in_trial_month:  # a loan that leaves in month k cannot enter a plan in month k
        ok &= p["ZB"] == ""
    t = p[ok].copy()
    s = state_after(p, t, horizon)
    if (s["EXIT"] == "?").any():
        raise ValueError("a loan has no record at the horizon and no exit code")
    t["EXIT"], t["DPD_AFTER"] = s["EXIT"], s["DPD_AFTER"]
    active = t["EXIT"] == ""
    if (active & t["DPD_AFTER"].isna()).any():
        raise ValueError("a loan's delinquency status is not available at the horizon")
    if outcome == "current_or_paid_off":
        good = (active & (t["DPD_AFTER"] == 0)) | t["EXIT"].isin(GOOD_EXIT)
    elif outcome == "not_60_plus":  # current, 30 days late, or paid off
        good = (active & (t["DPD_AFTER"] <= 1)) | t["EXIT"].isin(GOOD_EXIT)
    else:
        raise ValueError(outcome)
    t["Y"] = good.astype(float)
    unknown = t["EXIT"].isin(UNKNOWN_EXIT)
    if repurchase == "drop":
        t = t[~unknown].copy()
    elif repurchase == "bad":
        t.loc[unknown, "Y"] = 0.0
    t["A"] = t["TRIAL"].astype(int)
    keep = ["LOAN_SEQ_NO", "CREDIT_SCORE", "DTI", "LTV", "ORIG_UPB", "INTEREST_RATE", "NUM_BORROWERS", "OCCUPANCY",
            "LOAN_PURPOSE", "FIRST_TIME_HOMEBUYER", "CHANNEL", "PROPERTY_TYPE"]  # fmt: skip
    return t.merge(m[keep], on="LOAN_SEQ_NO", how="left", validate="many_to_one").reset_index(drop=True)


def design(t: pd.DataFrame) -> pd.DataFrame:
    """Covariates, all known before the trial month. Missing numbers get the median and a flag."""
    X = pd.DataFrame(index=t.index)
    band = pd.cut(t["DPD_L1"], [1, 2, 3, 4, 5, 6, 8, 11, 98], labels=["2", "3", "4", "5", "6", "7-8", "9-11", "12+"])
    for b in band.cat.categories[1:]:
        if (band == b).sum() >= 20:
            X[f"late_{b}"] = (band == b).astype(float)
    num = {
        "paid_last_3m": (3 - (t["DPD_L1"] - t["DPD_L4"])).clip(0, 6),  # payments made in the last three months
        "months_since_first_60": t["MONTHS_SINCE_FIRST_60"].clip(0, 36),
        "months_60_plus_so_far": t["PRIOR_LATE60"].clip(0, 36),
        "forbearance_months_so_far": t["PRIOR_FORBEARANCE"].clip(0, 24),
        "eltv": t["ELTV_L1"], "log_upb": np.log(t["UPB_L1"].clip(lower=1000)), "rate": t["RATE_L1"],
        "loan_age": t["AGE"], "calendar": t["MIDX"] - t["MIDX"].min(),
        "credit_score": pd.to_numeric(t["CREDIT_SCORE"], errors="coerce").where(lambda s: s != 9999),
        "dti": pd.to_numeric(t["DTI"], errors="coerce").where(lambda s: s != 999),
        "orig_ltv": pd.to_numeric(t["LTV"], errors="coerce").where(lambda s: s != 999),
    }  # fmt: skip
    for name, col in num.items():
        col = col.astype(float)
        if col.isna().any():
            X[name + "_missing"] = col.isna().astype(float)
            col = col.fillna(col.median())
        X[name] = col
    X["calendar_sq"] = X["calendar"] ** 2
    if "VINTAGE" in t:  # pooled years: an indicator for each origination year after the first
        for year in sorted(t["VINTAGE"].unique())[1:]:
            X[f"originated_{year}"] = (t["VINTAGE"] == year).astype(float)
    X["forbearance_before"] = (t["PRIOR_FORBEARANCE"] > 0).astype(float)
    X["forbearance_ended_recently"] = (t["MONTHS_SINCE_FORBEARANCE"] <= 3).fillna(False).astype(float)
    X["deferral_before"] = (t["PRIOR_DEFERRED"] > 0).astype(float)
    X["repayment_plan_before"] = (t["PRIOR_REPAYMENT"] > 0).astype(float)
    X["disaster_before"] = (t["PRIOR_DISASTER_M"] > 0).astype(float)
    X["one_borrower"] = (pd.to_numeric(t["NUM_BORROWERS"], errors="coerce") == 1).astype(float)
    X["not_owner_occupied"] = (t["OCCUPANCY"] != "P").astype(float)
    X["first_time_buyer"] = (t["FIRST_TIME_HOMEBUYER"] == "Y").astype(float)
    X["purchase_loan"] = (t["LOAN_PURPOSE"] == "P").astype(float)
    X["cash_out_refinance"] = (t["LOAN_PURPOSE"] == "C").astype(float)
    X["retail_channel"] = (t["CHANNEL"] == "R").astype(float)
    X["condo_or_manufactured"] = t["PROPERTY_TYPE"].isin(["CO", "MH", "CP"]).astype(float)
    return X.loc[:, X.std() > 0]


def propensity(X: np.ndarray, a: np.ndarray, X_new: np.ndarray | None = None) -> np.ndarray:
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(X), a)
    e = model.predict_proba(scaler.transform(X if X_new is None else X_new))[:, 1]
    return np.clip(e, 1e-4, 0.99)


def att_weighted(a: np.ndarray, y: np.ndarray, e: np.ndarray) -> dict:
    w = np.where(a == 1, 1.0, e / (1 - e))
    c = a == 0
    y1, y0 = y[a == 1].mean(), np.average(y[c], weights=w[c])
    return {"att": y1 - y0, "treated_rate": y1, "weighted_control_rate": y0, "ess_controls": w[c].sum() ** 2 / (w[c] ** 2).sum(),
            "largest_control_weight_share": w[c].max() / w[c].sum()}  # fmt: skip


def overlap_weighted(a: np.ndarray, y: np.ndarray, e: np.ndarray) -> float:
    w = np.where(a == 1, 1 - e, e)
    return float(np.average(y[a == 1], weights=w[a == 1]) - np.average(y[a == 0], weights=w[a == 0]))


def balance(X: pd.DataFrame, a: np.ndarray, e: np.ndarray) -> pd.DataFrame:
    w = np.where(a == 1, 1.0, e / (1 - e))
    rows = []
    for c in X.columns:
        x = X[c].to_numpy()
        sd = np.sqrt((x[a == 1].var() + x[a == 0].var()) / 2) or 1.0
        raw = (x[a == 1].mean() - x[a == 0].mean()) / sd
        adj = (x[a == 1].mean() - np.average(x[a == 0], weights=w[a == 0])) / sd
        rows.append((c, raw, adj))
    return pd.DataFrame(rows, columns=["covariate", "smd_before", "smd_after"]).set_index("covariate")


def doubly_robust(X: np.ndarray, a: np.ndarray, y: np.ndarray, groups: np.ndarray, learner: str) -> dict:
    """AIPW estimate of the ATT with cross-fitted models; standard error from loan-level influence sums."""
    e, m0 = np.zeros(len(a)), np.zeros(len(a))
    for tr, te in GroupKFold(5).split(X, a, groups):
        if learner == "logistic":
            e[te] = propensity(X[tr], a[tr], X[te])
            scaler = StandardScaler().fit(X[tr][a[tr] == 0])
            om = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(X[tr][a[tr] == 0]), y[tr][a[tr] == 0])
            m0[te] = om.predict_proba(scaler.transform(X[te]))[:, 1]
        else:
            ps = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0).fit(X[tr], a[tr])
            e[te] = np.clip(ps.predict_proba(X[te])[:, 1], 1e-4, 0.99)
            om = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)
            m0[te] = om.fit(X[tr][a[tr] == 0], y[tr][a[tr] == 0]).predict_proba(X[te])[:, 1]
    r, w, c = y - m0, e / (1 - e), a == 0
    mu1, mu0 = r[a == 1].mean(), np.average(r[c], weights=w[c])
    tau = float(mu1 - mu0)
    phi = np.where(a == 1, (r - mu1) / a.sum(), -w * (r - mu0) / w[c].sum())
    by_loan = pd.Series(phi).groupby(groups).sum().to_numpy()
    se = float(np.sqrt((by_loan**2).sum()))
    return {"att": tau, "se": se, "ci": [tau - 1.96 * se, tau + 1.96 * se], "cross_fitted_propensity_auc": float(roc_auc_score(a, e))}


def e_value(p1: float, p0: float) -> float:
    rr = p1 / p0 if p0 > 0 else np.inf
    rr = 1 / rr if rr < 1 else rr
    return float(rr + np.sqrt(rr * (rr - 1)))


def analyse(t: pd.DataFrame, boot: int, seed: int = 0, detail: bool = False) -> dict:
    X = design(t)
    a, y, groups = t["A"].to_numpy(), t["Y"].to_numpy(), t["LOAN_SEQ_NO"].to_numpy()
    Xn = X.to_numpy()
    e = propensity(Xn, a)
    main = att_weighted(a, y, e)
    raw = float(y[a == 1].mean() - y[a == 0].mean())
    res = {
        "trials": int(len(t)), "loans": int(t["LOAN_SEQ_NO"].nunique()), "treated": int(a.sum()),
        "control_trials": int((a == 0).sum()), "control_loans": int(t.loc[t["A"] == 0, "LOAN_SEQ_NO"].nunique()),
        "raw_rate_treated": float(y[a == 1].mean()), "raw_rate_control": float(y[a == 0].mean()), "raw_difference": raw,
        "iptw": {k: float(v) for k, v in main.items()},
        "overlap_weighted_difference": overlap_weighted(a, y, e),
        "propensity_auc_in_sample": float(roc_auc_score(a, e)),
        "treated_above_every_control_score": int((e[a == 1] > e[a == 0].max()).sum()),
        "controls_below_every_treated_score": float((e[a == 0] < e[a == 1].min()).mean()),
    }  # fmt: skip
    bal = balance(X, a, e)
    res["balance"] = {"largest_smd_before": float(bal["smd_before"].abs().max()), "largest_smd_after": float(bal["smd_after"].abs().max()),
                      "covariates_over_0.1_after": [c for c in bal.index[bal["smd_after"].abs() > 0.1]]}  # fmt: skip
    if detail:
        res["balance"]["table"] = {c: [round(float(r["smd_before"]), 3), round(float(r["smd_after"]), 3)] for c, r in bal.iterrows()}
    # intervals: resample whole loans, refit the propensity model each time
    rng = np.random.default_rng(seed)
    loans, inverse = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == i) for i in range(len(loans))]
    draws_att, draws_raw, draws_ow = [], [], []
    for _ in range(boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(loans), len(loans))])
        ab, yb = a[idx], y[idx]
        if ab.sum() < 10:
            continue
        eb = propensity(Xn[idx], ab)
        draws_att.append(att_weighted(ab, yb, eb)["att"])
        draws_ow.append(overlap_weighted(ab, yb, eb))
        draws_raw.append(yb[ab == 1].mean() - yb[ab == 0].mean())
    if draws_att:
        res["iptw"]["ci"] = [float(np.percentile(draws_att, 2.5)), float(np.percentile(draws_att, 97.5))]
        res["raw_ci"] = [float(np.percentile(draws_raw, 2.5)), float(np.percentile(draws_raw, 97.5))]
        res["overlap_weighted_ci"] = [float(np.percentile(draws_ow, 2.5)), float(np.percentile(draws_ow, 97.5))]
    res["doubly_robust_logistic"] = doubly_robust(Xn, a, y, groups, "logistic")
    res["doubly_robust_boosting"] = doubly_robust(Xn, a, y, groups, "boosting")
    res["e_value_point"] = e_value(main["treated_rate"], main["weighted_control_rate"])
    return res


def heterogeneity(t: pd.DataFrame, boot: int, seed: int = 0) -> dict:
    """Does a T-learner find loans that benefit more? Conditional effects are predicted out of fold, the trials
    are split at the treated loans' median prediction, and the effect is estimated in each half."""
    X = design(t).to_numpy()
    a, y, groups = t["A"].to_numpy(), t["Y"].to_numpy(), t["LOAN_SEQ_NO"].to_numpy()
    p1, p0 = np.zeros(len(a)), np.zeros(len(a))
    def outcome_model(rows: np.ndarray) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.05, random_state=0).fit(X[rows], y[rows])

    for tr, te in GroupKFold(5).split(X, a, groups):
        m1, m0 = outcome_model(tr[a[tr] == 1]), outcome_model(tr[a[tr] == 0])
        p1[te], p0[te] = m1.predict_proba(X[te])[:, 1], m0.predict_proba(X[te])[:, 1]
    cate = p1 - p0
    high = cate >= np.median(cate[a == 1])

    def halves(idx: np.ndarray) -> tuple[float, float]:
        out = []
        for part in (high[idx], ~high[idx]):
            rows = idx[part]
            out.append(att_weighted(a[rows], y[rows], propensity(X[rows], a[rows]))["att"])
        return out[0], out[1]

    hi, lo = halves(np.arange(len(a)))
    rng = np.random.default_rng(seed)
    loans, inverse = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == i) for i in range(len(loans))]
    diffs = []
    for _ in range(boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(loans), len(loans))])
        if min(a[idx][high[idx]].sum(), a[idx][~high[idx]].sum()) < 10:
            continue
        h, l = halves(idx)
        diffs.append(h - l)
    return {
        "outcome_model_auc_out_of_fold": {"treated": float(roc_auc_score(y[a == 1], p1[a == 1])), "control": float(roc_auc_score(y[a == 0], p0[a == 0]))},
        "predicted_effect_sd": float(cate.std()),
        "effect_in_predicted_high_half": float(hi), "effect_in_predicted_low_half": float(lo),
        "difference": float(hi - lo), "difference_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "treated_in_each_half": [int(a[high].sum()), int(a[~high].sum())],
    }  # fmt: skip


def shuffle_check(t: pd.DataFrame, times: int = 200, seed: int = 1) -> dict:
    """Treatment shuffled within calendar month: the estimator should then find nothing."""
    rng = np.random.default_rng(seed)
    X, y = design(t).to_numpy(), t["Y"].to_numpy()
    est = []
    for _ in range(times):
        fake = t.groupby("MIDX")["A"].transform(lambda s: rng.permutation(s.to_numpy())).to_numpy()
        est.append(att_weighted(fake, y, propensity(X, fake))["att"])
    return {"times": times, "mean": float(np.mean(est)), "central_95_percent": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]}


def later_path(p: pd.DataFrame, t: pd.DataFrame, horizon: int) -> dict:
    """What each arm goes on to receive in the months after the trial month."""
    out = {}
    rows = t[["LOAN_SEQ_NO", "AGE"]].reset_index()
    for flag, label in (("TRIAL", "trial_plan"), ("MODIFIED", "permanent_modification"), ("DEFERRED", "payment_deferral")):
        ev = p.loc[p[flag] == 1, ["LOAN_SEQ_NO", "AGE"]].rename(columns={"AGE": "EVENT_AGE"})
        j = rows.merge(ev, on="LOAN_SEQ_NO")
        hit = t.index.isin(j.loc[(j["EVENT_AGE"] > j["AGE"]) & (j["EVENT_AGE"] <= j["AGE"] + horizon), "index"])
        out[label] = {"comparison_months": float(hit[t["A"] == 0].mean()), "entrants": float(hit[t["A"] == 1].mean())}
    return out


def after_modification(p: pd.DataFrame) -> dict:
    """Descriptive only: where permanently modified loans stand afterwards."""
    first = p[(p["MODIFIED"] == 1) & (p["PRIOR_MODIFIED"] == 0)]
    out = {"modified_loans": int(len(first))}
    for h in (6, 12, 18):
        rows = first[first["MIDX"] + h <= first["END_MIDX"]]
        s = state_after(p, rows, h)
        active = s["EXIT"] == ""
        out[f"after_{h}_months"] = {
            "loans": int(len(rows)), "current": float((active & (s["DPD_AFTER"] == 0)).mean()),
            "30_days_late": float((active & (s["DPD_AFTER"] == 1)).mean()),
            "60_plus_days_late": float((active & (s["DPD_AFTER"] >= 2)).mean()),
            "paid_off": float(s["EXIT"].isin(GOOD_EXIT).mean()), "liquidated": float(s["EXIT"].isin(BAD_EXIT).mean()),
            "repurchased": float(s["EXIT"].isin(UNKNOWN_EXIT).mean()),
        }  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("panel")
    ap.add_argument("master_v2")
    ap.add_argument("out")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    p = pd.read_parquet(args.panel)
    m = pd.read_parquet(args.master_v2)
    res: dict = {}

    pub = published_comparison(p, "FILE_AGE", True)
    fixed = published_comparison(p, "AGE", True)
    fixed_reo = published_comparison(p, "AGE", False)
    res["published_definitions"] = {
        "as_published_file_clock": {k: v for k, v in pub.items() if k != "_frame"},
        "same_definitions_corrected_clock": {k: v for k, v in fixed.items() if k != "_frame"},
        "corrected_clock_and_reo_not_current": {k: v for k, v in fixed_reo.items() if k != "_frame"},
        "where_the_published_cures_came_from": where_published_cures_came_from(p, pub["_frame"]),
    }
    print(json.dumps(res["published_definitions"], indent=1))

    p = with_history(p)
    distressed = set(p.loc[p["FIRST_60"].notna(), "LOAN_SEQ_NO"])
    trial_start = p[(p["TRIAL"] == 1) & (p["PRIOR_TRIAL"] == 0)]
    mod_start = p[(p["MODIFIED"] == 1) & (p["PRIOR_MODIFIED"] == 0)].set_index("LOAN_SEQ_NO")["AGE"]
    first60 = p.drop_duplicates("LOAN_SEQ_NO").set_index("LOAN_SEQ_NO")["FIRST_60"]
    mod_lag = (mod_start - first60.reindex(mod_start.index)).dropna()
    lag = trial_start["LOAN_SEQ_NO"].map(mod_start) - trial_start["AGE"]
    complete = trial_start["MIDX"] + 6 <= trial_start["END_MIDX"]

    def among_distressed(flag: str) -> int:
        return int(len(set(p.loc[p[flag] == 1, "LOAN_SEQ_NO"]) & distressed))

    res["what_happens_to_distressed_loans"] = {
        "ever_60_plus_days_late": int(len(distressed)),
        "of_them_ever_90_plus": int(p[p["DPD"] >= 3]["LOAN_SEQ_NO"].nunique()),
        "of_them_modified": among_distressed("MODIFIED"),
        "of_them_payment_deferral": among_distressed("DEFERRED"),
        "of_them_forbearance": among_distressed("FORBEARANCE"),
        "of_them_trial_plan": among_distressed("TRIAL"),
        "months_from_first_60_to_modification": {"median": float(mod_lag.median()), "within_6_months": int((mod_lag <= 6).sum()),
                                                 "within_12_months": int((mod_lag <= 12).sum())},
        "trial_plans_in_the_sample": int(len(trial_start)),
        "trial_plans_with_6_months_of_data": int(complete.sum()),
        "of_them_permanently_modified_within_6_months": int(lag[complete].between(0, 6).sum()),
        "modified_loans_in_the_sample": int(len(mod_start)),
        "after_permanent_modification": after_modification(p),
    }
    print(json.dumps(res["what_happens_to_distressed_loans"], indent=1))

    res["trials"] = {}
    for name, kw in RUNS.items():
        t = build_trials(p, m, **kw)
        primary = name.startswith("primary")
        r = analyse(t, boot=args.boot if primary else max(200, args.boot // 4), detail=primary)
        if primary:
            r["shuffle_check"] = shuffle_check(t)
            r["within_12_months_after_the_trial_month"] = later_path(p, t, 12)
        res["trials"][name] = r
        print(f"[{time.time() - t0:4.0f}s] {name}: {r['treated']} treated / {r['control_trials']} control trials ({r['loans']} loans) | "
              f"raw {100 * r['raw_rate_treated']:.1f}% vs {100 * r['raw_rate_control']:.1f}% ({100 * r['raw_difference']:+.1f}) | "
              f"ATT {100 * r['iptw']['att']:+.1f} [{100 * r['iptw']['ci'][0]:+.1f}, {100 * r['iptw']['ci'][1]:+.1f}] | "
              f"DR {100 * r['doubly_robust_logistic']['att']:+.1f} ± {196 * r['doubly_robust_logistic']['se']:.1f} | "
              f"DR-boost {100 * r['doubly_robust_boosting']['att']:+.1f} | overlap-w {100 * r['overlap_weighted_difference']:+.1f} | "
              f"ESS {r['iptw']['ess_controls']:.0f} | max SMD {r['balance']['largest_smd_before']:.2f} -> {r['balance']['largest_smd_after']:.2f}", flush=True)  # fmt: skip
    res["heterogeneity_12_months"] = heterogeneity(build_trials(p, m, horizon=12), boot=max(200, args.boot // 2))
    print("heterogeneity:", json.dumps(res["heterogeneity_12_months"]))
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"written {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

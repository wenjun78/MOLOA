"""MOLOA Phase 2 (month-six monitoring), redone.

    python moloa_phase2.py MASTER_V2.parquet SAVED_MASTER.parquet PUBLISHED_PHASE1.parquet OUT.json [--repeats 3]

MASTER_V2 is written by moloa_build.py (corrected clock). SAVED_MASTER is the table the notebook saved in A8 and
PUBLISHED_PHASE1 the hand-off file it wrote in B13 (demo/phase1_predictions.parquet); both are read only to
reproduce the published figure and to show what each correction changes.

Four things were wrong in the published figure, and they are removed one at a time:
  1. Label leakage. B13 re-fits the Phase 1 models on all 50,000 loans and scores those same loans, so the score
     handed to Phase 2 carries each loan's own label; the Phase 2 cross-validation cannot see it because the
     score is fixed before the folds are drawn. Here the score is cross-fitted: a loan's score always comes from
     a model that never saw its label, and inside a Phase 2 fold the training rows' scores never saw the test
     fold either (nested cross-fitting).
  2. Outcome inside the features. Loans already 90+ days past due by month six stayed in the cohort. Here the
     cohort is a landmark cohort (a month-six record, no 90+ days by month six) and time runs from month six.
  3. A restarting clock. The file's loan-age field restarts at 0 when a loan is modified, so "months 1 to 6"
     also picked up months after a later modification, which only loans that had defaulted have. Fixed in
     moloa_build.py.
  4. Smaller: the origination-file flag MI_CANCELLATION is updated after purchase and is dropped; a month-six
     estimated LTV of 999 is a missing-value code; the KalmanHD decoder was fitted on all loans and is fitted
     here on training folds only.

The adopted model (ADOPTED below) is step 5 with the Phase 1 score taken from a logistic regression instead of
gradient boosting. That choice was made after both had been run on these same folds, so its concordance is not
an untouched estimate; the script reports the fold-by-fold difference between the two.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

K = 5
NUMERIC = ["CREDIT_SCORE", "MIP", "NUM_UNITS", "OCLTV", "DTI", "ORIG_UPB", "LTV", "INTEREST_RATE", "POSTAL_CODE",
           "ORIG_LOAN_TERM", "NUM_BORROWERS", "PROPERTY_VALUATION_METHOD"]  # fmt: skip
CATEGORICAL = ["FIRST_TIME_HOMEBUYER", "OCCUPANCY", "CHANNEL", "PPM", "AMORTIZATION_TYPE", "PROPERTY_TYPE",
               "LOAN_PURPOSE", "SUPER_CONFORMING", "PROGRAM", "HARP_INDICATOR", "INTEREST_ONLY_INDICATOR",
               "MI_CANCELLATION", "MSA", "STATE"]  # fmt: skip
# The notebook's 28 Phase 1 features (the five agents' partitions, B4).
PHASE1_AS_PUBLISHED = [
    "CREDIT_SCORE", "DTI", "INTEREST_RATE", "rate_spread", "MIP", "LTV", "OCLTV", "PROPERTY_TYPE", "OCCUPANCY",
    "NUM_UNITS", "payment_burden_estimate", "STATE", "MSA", "POSTAL_CODE", "ORIG_UPB", "ORIG_LOAN_TERM",
    "LOAN_PURPOSE", "CHANNEL", "AMORTIZATION_TYPE", "PPM", "INTEREST_ONLY_INDICATOR", "SUPER_CONFORMING", "PROGRAM",
    "HARP_INDICATOR", "NUM_BORROWERS", "FIRST_TIME_HOMEBUYER", "MI_CANCELLATION", "PROPERTY_VALUATION_METHOD",
]  # fmt: skip
PHASE1_CLEAN = [c for c in PHASE1_AS_PUBLISHED if c != "MI_CANCELLATION"]
# The notebook's origination features for the Cox model (`ORIG_FEATURES_FOR_COX`).
ORIG_COX = ["CREDIT_SCORE", "DTI", "LTV", "OCLTV", "INTEREST_RATE", "rate_spread", "ORIG_UPB", "ORIG_LOAN_TERM", "MIP",
            "NUM_UNITS", "payment_burden_estimate"]  # fmt: skip
SUMMARIES = ["M6_MAX_DPD", "M6_MEAN_DPD", "M6_DPD_VOLATILITY", "M6_PRINCIPAL_PAYDOWN", "M6_LTV_NUM", "M6_LTV_DRIFT"]
RECENCY = ["D6_FILLED", "M6_LATE_MONTHS", "M6_MONTHS_SINCE_LATE"]
FIRST6 = [f"D{i}" for i in range(1, 7)]
STEP_5 = "5 redone model: step 4 with KalmanHD features fitted on training folds"
ADOPTED = "7a redone model with a logistic Phase 1 score"  # the model MOLOA uses since 19 December 2026


# ------------------------------------------------------------------------------------------------ preparation
def prepare(m: pd.DataFrame) -> pd.DataFrame:
    """The notebook's B3 feature preparation, without its all-rows median fill (done per fold here)."""
    m = m.copy()
    for c in NUMERIC:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m.loc[m["CREDIT_SCORE"] == 9999, "CREDIT_SCORE"] = np.nan
    for c in ("DTI", "LTV", "OCLTV"):
        m.loc[m[c] == 999, c] = np.nan
    m["rate_spread"] = m["INTEREST_RATE"] - 5.34
    r = (m["INTEREST_RATE"] / 100 / 12).fillna(0)
    n = m["ORIG_LOAN_TERM"].fillna(360)
    with np.errstate(divide="ignore", invalid="ignore"):
        burden = np.where(r > 0, (r / (1 - (1 + r) ** -n)) * 12, 0.0)
    m["payment_burden_estimate"] = np.clip(burden, 0, 1)
    for c in CATEGORICAL:
        m[c] = LabelEncoder().fit_transform(m[c].fillna("MISSING").astype(str))
    return m


def month_six_features(d: pd.DataFrame, upb: str, ltv: str, ltv_999_is_missing: bool) -> pd.DataFrame:
    d = d.copy()
    d["M6_PRINCIPAL_PAYDOWN"] = ((d["ORIG_UPB"] - d[upb]) / d["ORIG_UPB"]).clip(lower=0).fillna(0)
    raw = pd.to_numeric(d[ltv], errors="coerce")
    if ltv_999_is_missing:
        d["M6_LTV_NUM"] = raw.where(raw != 999)
        d["M6_LTV_DRIFT"] = d["M6_LTV_NUM"] - d["LTV"]
    else:  # as published
        d["M6_LTV_NUM"] = raw
        d["M6_LTV_DRIFT"] = (raw - d["LTV"]).fillna(0)
    return d


# -------------------------------------------------------------------------------- Phase 1 score, cross-fitted
def xgb_model(y: np.ndarray, trees: int = 300) -> xgb.XGBClassifier:
    spw = (y == 0).sum() / max((y == 1).sum(), 1)
    return xgb.XGBClassifier(n_estimators=trees, max_depth=6, learning_rate=0.06, subsample=0.85, colsample_bytree=0.85,
                             scale_pos_weight=spw, eval_metric="aucpr", random_state=42, n_jobs=2, verbosity=0,
                             tree_method="hist")  # fmt: skip


def cross_fit(m: pd.DataFrame, fold: np.ndarray, y: np.ndarray, cols: list[str], kind: str) -> np.ndarray:
    """scores[k, i] is loan i's Phase 1 score for the outer split whose test fold is k.

    A loan in fold k is scored by a model trained on the other four folds. A loan in fold j != k is scored by a
    model trained on the three folds that are neither k nor j. So no label reaches its own score, and no label
    of the test fold reaches a score used to train the Phase 2 model."""
    scores = np.full((K, len(m)), np.nan)
    cache: dict[frozenset, tuple] = {}

    def model_without(left_out: frozenset) -> tuple:
        if left_out not in cache:
            tr = ~np.isin(fold, list(left_out))
            med = m.loc[tr, cols].median()
            X = m.loc[tr, cols].fillna(med)
            if kind == "xgb":
                fitted = xgb_model(y[tr]).fit(X, y[tr])
                predict = lambda Z, f=fitted: f.predict_proba(Z)[:, 1]  # noqa: E731
            else:
                scaler = StandardScaler().fit(X)
                fitted = LogisticRegression(max_iter=3000, class_weight="balanced").fit(scaler.transform(X), y[tr])
                predict = lambda Z, f=fitted, s=scaler: f.predict_proba(s.transform(Z))[:, 1]  # noqa: E731
            cache[left_out] = (predict, med)
        return cache[left_out]

    for k in range(K):
        for j in range(K):
            predict, med = model_without(frozenset([k, j]))  # frozenset([k]) when j == k
            rows = fold == j
            scores[k, rows] = predict(m.loc[rows, cols].fillna(med))
    return scores


# ------------------------------------------------------------------------------------------------- KalmanHD
class KalmanHD:
    """The notebook's simplified KalmanHD forecaster (A10), in NumPy.

    Each monthly delinquency value is encoded as one of `levels` level hypervectors, a state hypervector is
    blended across months with a Kalman-style gain, and a ridge decoder maps the final state to next month's
    delinquency. Same algorithm and settings as the notebook (dim 1000, 10 levels, max 10, ridge 1.0); the level
    hypervectors are drawn here instead of by torchhd, and states are computed once per distinct trajectory."""

    def __init__(self, dim: int = 1000, levels: int = 10, max_dpd: float = 10.0, seed: int = 42):
        rng = np.random.default_rng(seed)
        start, end = rng.choice([-1.0, 1.0], size=dim), rng.choice([-1.0, 1.0], size=dim)
        threshold = rng.random(dim)
        self.level = np.stack([np.where(threshold < 1 - i / (levels - 1), start, end) for i in range(levels)])
        self.levels, self.max_dpd, self.dim = levels, max_dpd, dim
        self.decoder: np.ndarray | None = None

    def _state(self, trajectory: tuple) -> np.ndarray:
        state, variance = None, 1.0
        for v in trajectory:
            if v < 0:  # month not observed
                continue
            h = self.level[min(self.levels - 1, int(min(v, self.max_dpd) / self.max_dpd * (self.levels - 1)))]
            if state is None:
                state = h.copy()
                continue
            gain = variance / (variance + 1.0)
            state = (1 - gain) * state + gain * h
            sign = np.where(state > 0, 1.0, -1.0)
            similarity = float(sign @ h) / (np.linalg.norm(sign) * np.linalg.norm(h) + 1e-9)
            variance = 0.9 * variance + 0.1 * (1.0 - similarity)
        return np.zeros(self.dim) if state is None else state

    def states(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        coded = np.where(np.isnan(X), -1, X).astype(int)
        unique, inverse = np.unique(coded, axis=0, return_inverse=True)
        return np.stack([self._state(tuple(u)) for u in unique]), inverse.ravel()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KalmanHD":
        S, inv = self.states(X)
        counts = np.bincount(inv, minlength=len(S)).astype(float)
        sums = np.bincount(inv, weights=np.clip(y, 0, self.max_dpd), minlength=len(S))
        self.decoder = np.linalg.solve((S * counts[:, None]).T @ S + np.eye(self.dim), S.T @ sums)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        S, inv = self.states(X)
        return np.clip(S @ self.decoder, 0, None)[inv]


def kalman_features(m: pd.DataFrame, fold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[K, n] forecast and residual, nested like the Phase 1 score: the decoder that makes a row's features for
    outer fold k was fitted without fold k and without the row's own fold."""
    X = m[FIRST6].to_numpy(dtype=float)
    y7 = m["D7"].to_numpy(dtype=float)
    trainable = ~np.isnan(X).any(axis=1) & ~np.isnan(y7)  # the notebook's "all 7 months observed"
    d6 = np.nan_to_num(X[:, 5])
    forecast = np.full((K, len(m)), np.nan)
    cache: dict[frozenset, KalmanHD] = {}
    for k in range(K):
        for j in range(K):
            left_out = frozenset([k, j])
            if left_out not in cache:
                tr = trainable & ~np.isin(fold, list(left_out))
                cache[left_out] = KalmanHD().fit(X[tr], y7[tr])
            rows = fold == j
            forecast[k, rows] = cache[left_out].predict(X[rows])
    return forecast, np.abs(forecast - d6[None, :])


# ------------------------------------------------------------------------------------------------- Cox models
def fit_cox(frame: pd.DataFrame, penalizer: float) -> tuple[CoxPHFitter, float | None]:
    """lifelines' Newton-Raphson can stop short on near-collinear columns (the delinquency summaries are 0.9 to
    0.99 correlated once defaulted loans are removed). Retry with a smaller step until it converges."""
    for step in (None, 0.25, 0.1, 0.05):
        options = {} if step is None else {"step_size": step, "max_steps": 5000}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cph = CoxPHFitter(penalizer=penalizer).fit(frame, duration_col="_t", event_col="_e", fit_options=options)
        if not any("failed to converge" in str(w.message) for w in caught):
            return cph, step
    raise RuntimeError("Cox model did not converge")


def metrics(risk: np.ndarray, d: pd.DataFrame, duration: str, event: str, late: str) -> dict:
    t, e = d[duration].to_numpy(), d[event].to_numpy()
    out = {"c": concordance_index(t, -risk, e)}
    known = (e == 1) | (d["FOLLOWED_TO_24"].to_numpy() == 1)  # outcome at month 24 known
    out["auc24"] = roc_auc_score(e[known], risk[known])
    out["auprc24"] = average_precision_score(e[known], risk[known])
    order = np.argsort(-risk, kind="stable")
    for q in (0.01, 0.05, 0.10):
        top = order[: max(1, int(round(q * len(risk))))]
        out[f"recall_top{int(q * 100)}"] = e[top].sum() / max(e.sum(), 1)
        out[f"precision_top{int(q * 100)}"] = e[top].mean()
    was_late = d[late].fillna(0).to_numpy() > 0
    for name, mask in (("c_never_late", ~was_late), ("c_late_by_m6", was_late)):
        out[name] = concordance_index(t[mask], -risk[mask], e[mask]) if e[mask].sum() >= 5 else np.nan
    return out


def cox_cv(d: pd.DataFrame, fold: np.ndarray, features: list[str], duration: str, event: str, late: str,
           extra: dict[str, np.ndarray] | None = None, fixed: dict[str, str] | None = None,
           penalizer: float = 0.01) -> list[dict]:  # fmt: skip
    """One row of metrics per test fold. `extra` maps a column name to a cross-fitted [K, n] array aligned with
    d; `fixed` maps a column name to a ready-made column of d (used only to reproduce the published model)."""
    rows = []
    for k in range(K):
        tr, te = fold != k, fold == k
        med = d.loc[tr, features].median()
        Xtr, Xte = d.loc[tr, features].fillna(med), d.loc[te, features].fillna(med)
        for name, arr in (extra or {}).items():
            Xtr, Xte = Xtr.assign(**{name: arr[k, tr]}), Xte.assign(**{name: arr[k, te]})
        for name, col in (fixed or {}).items():
            Xtr, Xte = Xtr.assign(**{name: d.loc[tr, col].to_numpy()}), Xte.assign(**{name: d.loc[te, col].to_numpy()})
        frame = Xtr.assign(_t=d.loc[tr, duration].to_numpy(), _e=d.loc[tr, event].to_numpy())
        cph, step = fit_cox(frame, penalizer)
        row = metrics(cph.predict_partial_hazard(Xte).to_numpy(), d[te], duration, event, late)
        row["step"] = step
        row["coef"] = {name: float(v) for name, v in cph.params_.items()}
        rows.append(row)
    return rows


def xgb_cv(d: pd.DataFrame, fold: np.ndarray, features: list[str], duration: str, event: str, late: str,
           extra: dict[str, np.ndarray]) -> list[dict]:  # fmt: skip
    """A non-linear check on the same information: gradient boosting on the month-six label."""
    rows = []
    y = d[event].to_numpy()
    for k in range(K):
        tr, te = fold != k, fold == k
        Xtr = d.loc[tr, features].assign(**{n: a[k, tr] for n, a in extra.items()})
        Xte = d.loc[te, features].assign(**{n: a[k, te] for n, a in extra.items()})
        model = xgb_model(y[tr], trees=200).fit(Xtr, y[tr])
        rows.append(metrics(model.predict_proba(Xte)[:, 1], d[te], duration, event, late))
    return rows


def summarise(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k not in ("coef", "step")]
    out = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    out["c_sd"] = float(np.std([r["c"] for r in rows]))
    out["c_min"], out["c_max"] = float(min(r["c"] for r in rows)), float(max(r["c"] for r in rows))
    out["c_by_repeat"] = [round(float(np.mean([r["c"] for r in rows[i : i + K]])), 4) for i in range(0, len(rows), K)]
    out["folds"] = len(rows)
    if "coef" in rows[0]:
        out["coef"] = {n: round(float(np.mean([r["coef"][n] for r in rows])), 4) for n in rows[0]["coef"]}
        out["fits_needing_smaller_step"] = int(sum(r["step"] is not None for r in rows))
    return out


# ------------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("master_v2")
    ap.add_argument("saved_master")
    ap.add_argument("published_phase1")
    ap.add_argument("out")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()

    m = prepare(pd.read_parquet(a.master_v2)).sort_values("LOAN_SEQ_NO").reset_index(drop=True)
    saved = pd.read_parquet(a.saved_master)[["LOAN_SEQ_NO", "EVER_90DPD_24MO", "SURVIVAL_TIME_24", "EVENT_24MO",
                                             "MAX_OBS_AGE", "M6_MAX_DPD", "M6_MEAN_DPD", "M6_DPD_VOLATILITY",
                                             "UPB_AT_M6", "LTV_AT_M6", "OBSERVED_AT_M6"]]  # fmt: skip
    m = m.merge(saved.add_suffix("_SAVED").rename(columns={"LOAN_SEQ_NO_SAVED": "LOAN_SEQ_NO"}), on="LOAN_SEQ_NO", validate="one_to_one")
    handed = pd.read_parquet(a.published_phase1)[["LOAN_SEQ_NO", "phase1_lar_proba", "phase1_xgb_proba"]]
    m = m.merge(handed, on="LOAN_SEQ_NO", how="left", validate="one_to_one")
    y_true = m["EVER_90DPD_24MO"].to_numpy().astype(int)
    y_saved = m["EVER_90DPD_24MO_SAVED"].to_numpy().astype(int)
    m["D6_FILLED"] = m["D6"].fillna(0)
    res: dict = {"loans": int(len(m)), "repeats": a.repeats,
                 "defaults_within_24_months": {"corrected_clock": int(y_true.sum()), "saved_table": int(y_saved.sum())}}  # fmt: skip

    # --- the notebook's cohort and the landmark cohort on the saved table (steps 1 to 3)
    old = m.rename(columns={c + "_SAVED": c + "_S" for c in ["SURVIVAL_TIME_24", "EVENT_24MO", "M6_MAX_DPD", "M6_MEAN_DPD", "M6_DPD_VOLATILITY"]})
    old = old.drop(columns=["M6_MAX_DPD", "M6_MEAN_DPD", "M6_DPD_VOLATILITY"]).rename(
        columns={"M6_MAX_DPD_S": "M6_MAX_DPD", "M6_MEAN_DPD_S": "M6_MEAN_DPD", "M6_DPD_VOLATILITY_S": "M6_DPD_VOLATILITY"})
    old["FOLLOWED_TO_24"] = (old["MAX_OBS_AGE_SAVED"] >= 24).astype(int)
    old_obs = old["OBSERVED_AT_M6_SAVED"] == 1
    pub = month_six_features(old[old_obs & (old["SURVIVAL_TIME_24_S"] > 0)], "UPB_AT_M6_SAVED", "LTV_AT_M6_SAVED", False)
    land_old = month_six_features(old[old_obs & (old["SURVIVAL_TIME_24_S"] > 6)], "UPB_AT_M6_SAVED", "LTV_AT_M6_SAVED", False)
    land_old["T6"] = land_old["SURVIVAL_TIME_24_S"] - 6

    # --- the landmark cohort on the corrected clock (steps 4 on)
    m["FOLLOWED_TO_24"] = (m["LAST_AGE"] >= 24).astype(int)
    land = month_six_features(m[(m["OBSERVED_AT_M6"] == 1) & (m["SURVIVAL_TIME_24"] > 6)], "UPB_AT_M6", "LTV_AT_M6", True)
    land["T6"] = land["SURVIVAL_TIME_24"] - 6
    assert not ((land["EVENT_24MO"] == 1) & (land["SURVIVAL_TIME_24"] <= 6)).any()
    assert land["M6_MAX_DPD"].max() <= 2, "a loan in the landmark cohort was 90+ days late by month six"
    late = land["M6_MAX_DPD"].fillna(0) > 0
    wrong = land["M6_MAX_DPD"].fillna(0) != land["M6_MAX_DPD_SAVED"].fillna(0)
    res["published_cohort"] = {
        "loans": int(len(pub)), "events": int(pub["EVENT_24MO_S"].sum()),
        "events_at_or_before_month_6": int(((pub["EVENT_24MO_S"] == 1) & (pub["SURVIVAL_TIME_24_S"] <= 6)).sum()),
    }  # fmt: skip
    res["landmark_cohort_saved_table"] = {"loans": int(len(land_old)), "events": int(land_old["EVENT_24MO_S"].sum())}
    res["landmark_cohort"] = {
        "loans": int(len(land)), "events_months_7_to_24": int(land["EVENT_24MO"].sum()),
        "event_rate": float(land["EVENT_24MO"].mean()),
        "never_late_by_month_6": {"loans": int((~late).sum()), "events": int(land.loc[~late, "EVENT_24MO"].sum())},
        "late_by_month_6": {"loans": int(late.sum()), "events": int(land.loc[late, "EVENT_24MO"].sum())},
        "left_before_month_24_without_event": int(((land["EVENT_24MO"] == 0) & (land["FOLLOWED_TO_24"] == 0)).sum()),
        "month_six_max_dpd_wrong_in_saved_table": {"loans": int(wrong.sum()), "of_them_defaulted": int(land.loc[wrong, "EVENT_24MO"].sum())},
    }  # fmt: skip
    res["handed_over_score_auc_on_the_loans_it_was_fitted_on"] = {
        "router": float(roc_auc_score(y_saved, m["phase1_lar_proba"])), "xgboost": float(roc_auc_score(y_saved, m["phase1_xgb_proba"])),
    }  # fmt: skip
    print(json.dumps({k: res[k] for k in ("published_cohort", "landmark_cohort_saved_table", "landmark_cohort")}, indent=1))

    Xk, y7 = m[FIRST6].to_numpy(dtype=float), m["D7"].to_numpy(dtype=float)
    seven = ~np.isnan(Xk).any(axis=1) & ~np.isnan(y7)
    fitted_on_all = KalmanHD().fit(Xk[seven], y7[seven])  # as the notebook fits it, for comparison only
    res["kalmanhd_check"] = {"loans_with_seven_months": int(seven.sum()), "notebook_training_mae": 0.0206,
                             "training_mae": float(np.abs(fitted_on_all.predict(Xk[seven]) - np.clip(y7[seven], 0, 10)).mean())}  # fmt: skip
    print("KalmanHD check:", json.dumps(res["kalmanhd_check"]))

    pub_i, lo_i, land_i = pub.index.to_numpy(), land_old.index.to_numpy(), land.index.to_numpy()
    pub, land_old, land = pub.reset_index(drop=True), land_old.reset_index(drop=True), land.reset_index(drop=True)
    runs: dict[str, list[dict]] = {}
    phase1: dict[str, list[float]] = {"xgb_as_published_features_saved_label": [], "xgb_clean": [], "logistic_clean": []}
    S, R, O = SUMMARIES, RECENCY, ORIG_COX
    for rep in range(a.repeats):
        fold = np.empty(len(m), dtype=int)
        for k, (_, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=42 + rep).split(m, y_true)):
            fold[te] = k
        s_pub = cross_fit(m, fold, y_saved, PHASE1_AS_PUBLISHED, "xgb")
        s_clean = cross_fit(m, fold, y_true, PHASE1_CLEAN, "xgb")
        s_lr = cross_fit(m, fold, y_true, PHASE1_CLEAN, "lr")
        kh_f, kh_r = kalman_features(m, fold)
        for name, s, y in (("xgb_as_published_features_saved_label", s_pub, y_saved), ("xgb_clean", s_clean, y_true), ("logistic_clean", s_lr, y_true)):
            phase1[name].append(float(roc_auc_score(y, s[fold, np.arange(len(m))])))
        fp, fo, fl = fold[pub_i], fold[lo_i], fold[land_i]
        score = {"phase1_score": s_clean[:, land_i]}
        score_lr = {"phase1_score": s_lr[:, land_i]}
        kal = {"M6_KALMANHD_FORECAST": kh_f[:, land_i], "M6_KALMANHD_RESIDUAL": kh_r[:, land_i]}
        new = dict(duration="T6", event="EVENT_24MO", late="M6_MAX_DPD")
        plan = [  # each entry is run inside this iteration, before the loop variables change
            ("1 as published (hand-off score, notebook cohort, file clock)",
             lambda: cox_cv(pub, fp, O + S, "SURVIVAL_TIME_24_S", "EVENT_24MO_S", "M6_MAX_DPD", fixed={"phase1_score": "phase1_lar_proba"})),
            ("2 leak removed: Phase 1 score cross-fitted",
             lambda: cox_cv(pub, fp, O + S, "SURVIVAL_TIME_24_S", "EVENT_24MO_S", "M6_MAX_DPD", extra={"phase1_score": s_pub[:, pub_i]})),
            ("3 cohort fixed: at risk at month six, time from month six",
             lambda: cox_cv(land_old, fo, O + S, "T6", "EVENT_24MO_S", "M6_MAX_DPD", extra={"phase1_score": s_pub[:, lo_i]})),
            ("4 clock fixed: months counted without the restart", lambda: cox_cv(land, fl, O + S, extra=score, **new)),
            (STEP_5, lambda: cox_cv(land, fl, O + S, extra={**score, **kal}, **new)),
            ("5a step 4 with plain recency features instead of KalmanHD", lambda: cox_cv(land, fl, O + S + R, extra=score, **new)),
            ("5b step 4 with both", lambda: cox_cv(land, fl, O + S + R, extra={**score, **kal}, **new)),
            ("6a origination only, with the Phase 1 score", lambda: cox_cv(land, fl, O, extra=score, **new)),
            ("6b origination only, no score", lambda: cox_cv(land, fl, O, **new)),
            ("6c month-six features only (summaries, KalmanHD)", lambda: cox_cv(land, fl, S, extra=kal, **new)),
            (ADOPTED, lambda: cox_cv(land, fl, O + S, extra={**score_lr, **kal}, **new)),
            ("7b redone model, ridge penalty 0.1", lambda: cox_cv(land, fl, O + S, extra={**score, **kal}, penalizer=0.1, **new)),
            ("7c gradient boosting on the redone model's inputs", lambda: xgb_cv(land, fl, PHASE1_CLEAN + S, extra={**score, **kal}, **new)),
            # the same comparisons for the adopted model, whose Phase 1 score is the logistic one
            ("8a origination only, with the logistic Phase 1 score", lambda: cox_cv(land, fl, O, extra=score_lr, **new)),
            ("8b adopted model with plain recency features instead of KalmanHD", lambda: cox_cv(land, fl, O + S + R, extra=score_lr, **new)),
            ("8c adopted model without KalmanHD or recency features", lambda: cox_cv(land, fl, O + S, extra=score_lr, **new)),
            ("8d adopted model, ridge penalty 0.1", lambda: cox_cv(land, fl, O + S, extra={**score_lr, **kal}, penalizer=0.1, **new)),
            ("8e gradient boosting on the adopted model's inputs", lambda: xgb_cv(land, fl, PHASE1_CLEAN + S, extra={**score_lr, **kal}, **new)),
        ]  # fmt: skip
        if rep == 0:
            shuffled = land.copy()
            shuffled["EVENT_24MO"] = np.random.default_rng(0).permutation(shuffled["EVENT_24MO"].to_numpy())
            plan.append(("check: outcome shuffled (should be 0.50)", lambda: cox_cv(shuffled, fl, O + S, extra={**score, **kal}, **new)))
            plan.append(("check: outcome shuffled, adopted model (should be 0.50)", lambda: cox_cv(shuffled, fl, O + S, extra={**score_lr, **kal}, **new)))
        for name, run in plan:
            rows = run()
            runs.setdefault(name, []).extend(rows)
            print(f"[{time.time() - t0:5.0f}s] rep {rep} {name}: C {np.mean([r['c'] for r in rows]):.4f}", flush=True)

    res["phase1_out_of_fold_auc"] = {k: {"mean": float(np.mean(v)), "per_repeat": [round(x, 4) for x in v]} for k, v in phase1.items()}
    res["models"] = {name: summarise(rows) for name, rows in runs.items()}
    gain = np.array([a_row["c"] - b_row["c"] for a_row, b_row in zip(runs[ADOPTED], runs[STEP_5])])  # the same test folds, in order
    res["adopted_model"] = {
        "name": ADOPTED, "instead_of": STEP_5,
        "concordance_gain_by_fold": {"folds": int(len(gain)), "mean": float(gain.mean()), "sd": float(gain.std()),
                                     "min": float(gain.min()), "max": float(gain.max()), "folds_higher": int((gain > 0).sum())},
        "chosen_after_seeing_both_on_these_folds": True,
    }  # fmt: skip
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)

    print("\nPhase 1 out-of-fold AUC:", json.dumps(res["phase1_out_of_fold_auc"]))
    print("adopted model:", json.dumps(res["adopted_model"]))
    print(f"\n{'model':74s} {'C-index':>16s} {'range':>13s} {'AUC@24':>7s} {'top5% recall':>12s} {'never late':>10s} {'late':>6s}")
    for name, s in res["models"].items():
        print(f"{name:74s} {s['c']:.4f} ± {s['c_sd']:.4f} {s['c_min']:.3f}-{s['c_max']:.3f} {s['auc24']:7.4f} {s['recall_top5']:12.3f} "
              f"{s['c_never_late']:10.3f} {s['c_late_by_m6']:6.3f}")  # fmt: skip
    print(f"\nwritten {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

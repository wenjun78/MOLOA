"""Build the MOLOA analysis tables from the two Freddie Mac sample files, on a corrected clock.

    python moloa_build.py sample_orig_2022.txt sample_svcg_2022.txt OUT_DIR [SAVED_MASTER.parquet]

With the fourth argument it also rebuilds the notebook's derived columns the notebook's way and compares them with
the master table the notebook saved, to show that the raw file is read the same way here.

Writes OUT_DIR/panel.parquet (one row per loan-month) and OUT_DIR/master_v2.parquet (one row per loan).

Why a corrected clock: in the monthly file the loan-age field restarts at 0 in the month a loan is modified
(417 loans in the 2022 sample). The notebook keys every window on that field, so for a modified loan the months
after the modification are read as its first months again. Here time is `AGE` = the loan's age at its first
record plus the calendar months since that record, which never restarts.

The second correction: delinquency status "RA" (REO acquisition) is a terminal default state. The notebook's
parser turns it into 0, the code for a current loan.

Both file layouts are read: the one before Release 47 (32 and 32 fields) and the one from Release 47, July 2026
(31 and 35 fields), mapped by Freddie Mac's disclosure changes. In the newer layout the servicer name and the
mortgage-insurance cancellation indicator moved to the monthly file, the current-period payment-deferral flag
is "C" (read here as the earlier "Y"), and a delinquency status of "XX" means not available. "XX" is kept as
missing and must sit on a loan's first record. The loan-age field restarts at a modification in both layouts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ORIG_COLS = [
    "CREDIT_SCORE", "FIRST_PAYMENT_DATE", "FIRST_TIME_HOMEBUYER", "MATURITY_DATE", "MSA", "MIP", "NUM_UNITS",
    "OCCUPANCY", "OCLTV", "DTI", "ORIG_UPB", "LTV", "INTEREST_RATE", "CHANNEL", "PPM", "AMORTIZATION_TYPE", "STATE",
    "PROPERTY_TYPE", "POSTAL_CODE", "LOAN_SEQ_NO", "LOAN_PURPOSE", "ORIG_LOAN_TERM", "NUM_BORROWERS", "SELLER_NAME",
    "SERVICER_NAME", "SUPER_CONFORMING", "PRE_HARP_LOAN_SEQ_NO", "PROGRAM", "HARP_INDICATOR",
    "PROPERTY_VALUATION_METHOD", "INTEREST_ONLY_INDICATOR", "MI_CANCELLATION",
]  # fmt: skip
SVCG_COLS = [
    "LOAN_SEQ_NO", "MONTHLY_REPORTING_PERIOD", "CURRENT_UPB", "DELINQUENCY_STATUS", "LOAN_AGE", "MONTHS_TO_MATURITY",
    "DEFECT_SETTLEMENT_DATE", "MODIFICATION_FLAG", "ZERO_BALANCE_CODE", "ZERO_BALANCE_DATE", "CURRENT_INT_RATE",
    "CURRENT_DEFERRED_UPB", "DDLPI", "MI_RECOVERIES", "NET_SALE_PROCEEDS", "NON_MI_RECOVERIES", "EXPENSES",
    "LEGAL_COSTS", "MAINTENANCE_PRESERVATION_COSTS", "TAXES_INSURANCE", "MISC_EXPENSES", "ACTUAL_LOSS",
    "MODIFICATION_COST", "STEP_MOD_FLAG", "DEFERRED_PAYMENT_PLAN", "ESTIMATED_LOAN_TO_VALUE",
    "ZERO_BALANCE_REMOVAL_UPB", "DELINQUENT_ACCRUED_INTEREST", "DELINQUENCY_DUE_TO_DISASTER",
    "BORROWER_ASSISTANCE_STATUS_CODE", "MONTHLY_MODIFICATION_COST", "INTEREST_BEARING_UPB",
]  # fmt: skip
# Release 47 on: two fields left the origination file and one was added; three were appended to the monthly file.
ORIG_COLS_R47 = [c for c in ORIG_COLS if c not in ("SERVICER_NAME", "MI_CANCELLATION")] + ["VANTAGE_SCORE"]
SVCG_COLS_R47 = SVCG_COLS + ["MI_CANCELLATION", "SERVICER_NAME", "BANKRUPTCY_CRAMDOWN_COSTS"]
REO = 99  # days-past-due bucket used for REO acquisition


def layout(path: str, before: list[str], release_47: list[str]) -> tuple[list[str], bool]:
    """The column names for a file, chosen by its number of fields, and whether it is the Release 47 layout."""
    with open(path) as fh:
        fields = fh.readline().count("|") + 1
    if fields == len(before):
        return before, False
    if fields == len(release_47):
        return release_47, True
    raise ValueError(f"{path} has {fields} fields; expected {len(before)} (before Release 47) or {len(release_47)}")


def read_panel(path: str) -> pd.DataFrame:
    names, release_47 = layout(path, SVCG_COLS, SVCG_COLS_R47)
    used = ["LOAN_SEQ_NO", "MONTHLY_REPORTING_PERIOD", "CURRENT_UPB", "DELINQUENCY_STATUS", "LOAN_AGE", "MODIFICATION_FLAG",
            "ZERO_BALANCE_CODE", "CURRENT_INT_RATE", "DEFERRED_PAYMENT_PLAN", "ESTIMATED_LOAN_TO_VALUE",
            "DELINQUENCY_DUE_TO_DISASTER", "BORROWER_ASSISTANCE_STATUS_CODE"]  # fmt: skip
    s = pd.read_csv(path, sep="|", header=None, names=names, usecols=used, dtype=str, na_values=[""], keep_default_na=False)  # the larger files do not fit in memory whole
    p = pd.DataFrame({"LOAN_SEQ_NO": s["LOAN_SEQ_NO"], "PERIOD": s["MONTHLY_REPORTING_PERIOD"].astype(int)})
    p["FILE_AGE"] = pd.to_numeric(s["LOAN_AGE"], errors="raise").astype(int)
    status = s["DELINQUENCY_STATUS"].fillna("").str.strip()
    number = pd.to_numeric(status, errors="coerce")
    not_available = (status == "XX") & release_47
    unknown = number.isna() & ~status.isin(["RA"]) & ~not_available
    if unknown.any():
        raise ValueError(f"unexpected delinquency status values: {status[unknown].unique()[:5]}")
    if not_available.any():  # kept as missing, so the column holds decimals
        p["DPD"] = np.where(status == "RA", REO, number.where(not_available, number.fillna(0)))
    else:
        p["DPD"] = np.where(status == "RA", REO, number.fillna(0)).astype(int)  # 0 current, 1 = 30-59 days, ...
    p["UPB"] = pd.to_numeric(s["CURRENT_UPB"], errors="coerce")
    p["ELTV"] = pd.to_numeric(s["ESTIMATED_LOAN_TO_VALUE"], errors="coerce")
    p["RATE"] = pd.to_numeric(s["CURRENT_INT_RATE"], errors="coerce")
    for src, dst in (("MODIFICATION_FLAG", "MOD"), ("DEFERRED_PAYMENT_PLAN", "DEFERRAL"), ("ZERO_BALANCE_CODE", "ZB"),
                     ("BORROWER_ASSISTANCE_STATUS_CODE", "ASSIST"), ("DELINQUENCY_DUE_TO_DISASTER", "DISASTER")):  # fmt: skip
        p[dst] = s[src].fillna("").str.strip()
    if release_47:
        p["DEFERRAL"] = p["DEFERRAL"].replace({"C": "Y"})
    p = p.sort_values(["LOAN_SEQ_NO", "PERIOD"]).reset_index(drop=True)
    if (p["DPD"].isna() & (p.groupby("LOAN_SEQ_NO").cumcount() > 0)).any():
        raise ValueError("a delinquency status that is not available on a record other than a loan's first")
    p["MIDX"] = (p["PERIOD"] // 100) * 12 + p["PERIOD"] % 100
    g = p.groupby("LOAN_SEQ_NO")
    if not (g["MIDX"].diff().dropna() == 1).all():
        raise ValueError("a loan has a gap between consecutive monthly records")
    p["AGE"] = g["FILE_AGE"].transform("first") + (p["MIDX"] - g["MIDX"].transform("min"))
    return p


def build_master(orig_path: str, p: pd.DataFrame) -> pd.DataFrame:
    names, release_47 = layout(orig_path, ORIG_COLS, ORIG_COLS_R47)
    orig = pd.read_csv(orig_path, sep="|", header=None, names=names, dtype=str, na_values=[""])
    if orig["LOAN_SEQ_NO"].duplicated().any():
        raise ValueError("duplicate loans in the origination file")
    g = p.groupby("LOAN_SEQ_NO")
    t = pd.DataFrame({"LAST_AGE": g["AGE"].max(), "FIRST_AGE": g["AGE"].min(), "LAST_MIDX": g["MIDX"].max()})
    t["FIRST_90"] = p[p["DPD"] >= 3].groupby("LOAN_SEQ_NO")["AGE"].min()  # 90+ days or REO
    t["FIRST_60"] = p[p["DPD"] >= 2].groupby("LOAN_SEQ_NO")["AGE"].min()
    t["FIRST_MOD"] = p[p["MOD"] == "Y"].groupby("LOAN_SEQ_NO")["AGE"].min()
    t["EVER_90DPD_24MO"] = (t["FIRST_90"] <= 24).astype(int)
    t["EVENT_24MO"] = t["EVER_90DPD_24MO"]
    t["SURVIVAL_TIME_24"] = t["FIRST_90"].fillna(t["LAST_AGE"]).clip(upper=24)
    # months 1 to 7 as columns (7 only as the KalmanHD forecaster's training target)
    early = p[p["AGE"].between(1, 7)].pivot(index="LOAN_SEQ_NO", columns="AGE", values="DPD")
    early.columns = [f"D{int(a)}" for a in early.columns]
    t = t.join(early)
    first6 = [f"D{i}" for i in range(1, 7)]
    t["M6_MAX_DPD"] = t[first6].max(axis=1)
    t["M6_MEAN_DPD"] = t[first6].mean(axis=1)
    t["M6_DPD_VOLATILITY"] = t[first6].std(axis=1).fillna(0)
    at6 = p[p["AGE"] == 6].set_index("LOAN_SEQ_NO")
    t["UPB_AT_M6"], t["LTV_AT_M6"] = at6["UPB"], at6["ELTV"]
    t["OBSERVED_AT_M6"] = t["UPB_AT_M6"].notna().astype(int)
    w = p[p["AGE"].between(1, 6)]
    t["M6_LATE_MONTHS"] = w[w["DPD"] >= 1].groupby("LOAN_SEQ_NO").size()
    t["M6_LATE_MONTHS"] = t["M6_LATE_MONTHS"].fillna(0)
    last_late = w[w["DPD"] >= 1].groupby("LOAN_SEQ_NO")["AGE"].max()
    t["M6_MONTHS_SINCE_LATE"] = (6 - last_late).reindex(t.index).fillna(6)  # 0 = late in month six itself
    t["M6_ASSISTED"] = w[(w["ASSIST"] != "") | (w["DEFERRAL"] != "")].groupby("LOAN_SEQ_NO").size().reindex(t.index).notna().astype(int)
    t["M6_DISASTER"] = w[w["DISASTER"] == "Y"].groupby("LOAN_SEQ_NO").size().reindex(t.index).notna().astype(int)
    no_record = ~orig["LOAN_SEQ_NO"].isin(t.index)
    if no_record.any():
        if not release_47:
            raise ValueError("a loan in the origination file has no monthly record")
        print(f"{int(no_record.sum())} loans in the origination file have no monthly record and are left out")
        orig = orig[~no_record]
    m = orig.merge(t.reset_index(), on="LOAN_SEQ_NO", how="left", validate="one_to_one")
    return m


def check_against_saved(p: pd.DataFrame, saved_path: str) -> None:
    """Rebuild the notebook's derived columns its own way (file age, REO read as current) and compare them with
    the master table the notebook saved. Equality shows the raw file is read the same way here."""
    saved = pd.read_parquet(saved_path).set_index("LOAN_SEQ_NO")
    dpd, age = p["DPD"].where(p["DPD"] != REO, 0), p["FILE_AGE"]
    t = pd.DataFrame({"MAX_OBS_AGE": age.groupby(p["LOAN_SEQ_NO"]).max()})
    first90 = age[dpd >= 3].groupby(p["LOAN_SEQ_NO"]).min()
    t["EVER_90DPD_24MO"] = (dpd[age <= 24] >= 3).groupby(p["LOAN_SEQ_NO"]).max().astype(int)
    t["EVENT_24MO"] = (first90.reindex(t.index) <= 24).astype(int)
    t["SURVIVAL_TIME_24"] = first90.reindex(t.index).fillna(t["MAX_OBS_AGE"]).clip(upper=24)
    w = dpd[age.between(1, 6)].groupby(p["LOAN_SEQ_NO"])
    t["M6_MAX_DPD"], t["M6_MEAN_DPD"], t["M6_DPD_VOLATILITY"] = w.max(), w.mean(), w.std().fillna(0)
    at6 = p[age == 6].drop_duplicates("LOAN_SEQ_NO").set_index("LOAN_SEQ_NO")
    t["UPB_AT_M6"], t["LTV_AT_M6"] = at6["UPB"], at6["ELTV"]
    t["MONTH_OF_FIRST_60DPD"] = age[dpd >= 2].groupby(p["LOAN_SEQ_NO"]).min()
    t = t.reindex(saved.index)
    print(f"check against {saved_path}:")
    for c in t.columns:
        a, b = pd.to_numeric(saved[c], errors="coerce"), t[c].astype(float)
        if c == "M6_DPD_VOLATILITY":  # the saved table keeps 0 where the notebook filled a missing value
            b = b.where(t["M6_MAX_DPD"].notna())
        same = ((a - b).abs() < 1e-6) | (a.isna() & b.isna())
        print(f"  {c:22s} equal for {int(same.sum()):,} of {len(saved):,} loans")


if __name__ == "__main__":
    orig_path, svcg_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    panel = read_panel(svcg_path)
    master = build_master(orig_path, panel)
    panel.to_parquet(out / "panel.parquet", index=False)
    master.to_parquet(out / "master_v2.parquet", index=False)
    step = panel.groupby("LOAN_SEQ_NO")["FILE_AGE"].diff()
    restarted = panel.loc[step < 0, "LOAN_SEQ_NO"].nunique()
    stalled = panel.loc[step == 0, "LOAN_SEQ_NO"].nunique()
    print(f"panel: {len(panel):,} loan-months, {panel['LOAN_SEQ_NO'].nunique():,} loans, {panel['PERIOD'].min()} to {panel['PERIOD'].max()}")
    print(f"loans whose file age restarts: {restarted}; whose file age stands still for a month: {stalled}; "
          f"REO acquisition months: {(panel['DPD'] == REO).sum()}; status not available: {int(panel['DPD'].isna().sum())}")
    print(f"master: {master.shape}; 90+ days within 24 months: {master['EVER_90DPD_24MO'].sum()}; observed at month six: {master['OBSERVED_AT_M6'].sum()}")
    print(f"first 60+ days ever: {master['FIRST_60'].notna().sum()}; modified ever: {master['FIRST_MOD'].notna().sum()}")
    if len(sys.argv) > 4:
        check_against_saved(panel, sys.argv[4])

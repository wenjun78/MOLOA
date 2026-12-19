"""An independent recount of one year's trial table, straight from the raw monthly file.

    python recount_trials.py sample_perf_2023.txt [HORIZON]

It shares no code with the other scripts in this folder: the fields are taken by position (the same in both
file layouts), and the eligibility and the outcome of moloa_phase3.py's design are written out again. It prints
the entrants, the comparison months, the loans and the two unweighted outcome rates, which must equal that
year's `by_year` entry in results_phase3_years.json. It checks how the file is read and how the trials are
built. It does not weight anything.
"""

import sys

import numpy as np
import pandas as pd

path = sys.argv[1]
horizon = int(sys.argv[2]) if len(sys.argv) > 2 else 12
pos = {0: "id", 1: "period", 3: "status", 7: "mod", 8: "zb", 29: "assist"}
d = pd.read_csv(path, sep="|", header=None, usecols=list(pos), dtype=str, keep_default_na=False).rename(columns=pos)
d["m"] = d["period"].str[:4].astype(int) * 12 + d["period"].str[4:].astype(int)
d = d.sort_values(["id", "m"], kind="stable").reset_index(drop=True)
end = d["m"].max()

status = d["status"].str.strip()  # months late; RA is REO acquisition; XX is not available
d["dpd"] = np.where(status == "RA", 99.0, pd.to_numeric(status.where(~status.isin(["RA", "XX"])), errors="coerce"))
same_loan = d["id"].eq(d["id"].shift(1))
d["dpd_before"] = d["dpd"].shift(1).where(same_loan)
d["assist_before"] = d["assist"].shift(1).where(same_loan)
d["trial"] = (d["assist"] == "T").astype(int)
d["modified"] = (d["mod"] == "Y").astype(int)
by_loan = d.groupby("id", sort=False)
d["trials_so_far"] = by_loan["trial"].cumsum() - d["trial"]
d["modifications_so_far"] = by_loan["modified"].cumsum() - d["modified"]

# a trial month: 60+ days late (not REO) the month before, never in a trial plan or modified, in no plan the
# month before, and with the whole horizon inside the file
eligible = (d["dpd_before"] >= 2) & (d["dpd_before"] < 99) & (d["trials_so_far"] == 0) & (d["modifications_so_far"] == 0)
eligible &= (d["assist_before"] == "") & (d["m"] + horizon <= end)
t = d[eligible].copy()

# where the loan stands `horizon` months later: its row then, or the code it left with
then = d.set_index(["id", "m"])[["dpd", "zb"]].reindex(pd.MultiIndex.from_arrays([t["id"], t["m"] + horizon]))
left_with = d[d["zb"] != ""].drop_duplicates("id").set_index("id")["zb"]
zb_then = then["zb"].to_numpy()
has_row = pd.notna(zb_then)
code = np.where(has_row & (zb_then != ""), zb_then, np.where(~has_row, t["id"].map(left_with).to_numpy(), ""))
if pd.isna(code).any():
    raise SystemExit("a loan has no record at the horizon and no exit code")
good = ((code == "") & (then["dpd"].to_numpy() == 0)) | np.isin(code, ["01", "16"])  # current, or paid off in full
kept = code != "96"  # repurchased loans are left out
t, good = t[kept], good[kept]
entered = t["trial"].to_numpy() == 1

rate = lambda rows: f"{100 * good[rows].mean():.1f}%" if rows.any() else "none"  # noqa: E731
print(f"{path.split('/')[-1]}, {horizon} months: entrants {entered.sum()}, comparison months {(~entered).sum()}, loans {t['id'].nunique()}, "
      f"current or paid off: entrants {rate(entered)}, comparison months {rate(~entered)}")

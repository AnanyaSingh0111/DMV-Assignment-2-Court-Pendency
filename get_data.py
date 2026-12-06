"""
Builds the three input files for Assignment 2 from real public data.

Sources (all real, nothing simulated):
  * NCRB "Crime in India" 2017-2024, Volume 1, Tables 3A.6 (police disposal) and
    3A.8 (court disposal) of crimes against women, state/UT-wise, as compiled
    with page references and PDF checksums by the Women on Record project
    (github.com/Varnasr/WomenOnRecord, CC BY 4.0).
  * Department of Justice answers in Parliament on Fast Track Special Courts
    (FTSCs) and exclusive POCSO courts, state-wise (same project, context/ftsc).
  * National Judicial Data Grid live snapshot of pending cases, state-wise
    (same project, context/njdg).

The script first tries to download the files from a fixed commit, so the data
cannot change under us. If there is no internet it uses the copies in data/raw.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

ROLL_NO = 12413007
np.random.seed(ROLL_NO)          # not needed for real data, kept for the course rule

COMMIT = "416ffa24e7d70f8b414827c48822098c2caaaace"
BASE = f"https://raw.githubusercontent.com/Varnasr/WomenOnRecord/{COMMIT}"
RAW = "data/raw"
os.makedirs(RAW, exist_ok=True)


def fetch(remote, local):
    """Download remote -> local; fall back to the saved copy if offline."""
    try:
        urllib.request.urlretrieve(f"{BASE}/{remote}", local + ".tmp")
        os.replace(local + ".tmp", local)
        print("downloaded", remote)
    except Exception as e:                       # offline or blocked
        print("using saved copy of", local, f"({type(e).__name__})")


# ---------------------------------------------------------------- NCRB panel
full = f"{RAW}/womenonrecord_full.csv"
fetch("data/womenonrecord.csv", full)
if os.path.exists(full):
    d = pd.read_csv(full)
    keep_codes = ["COURTS", "POLICE", "TOTAL", "POCSO_TOTAL", "FEMALE_POP"]
    d = d[(d.year >= 2017) & d.crime_code.isin(keep_codes)]
    d.to_csv(f"{RAW}/ncrb_women_extract.csv", index=False)
    os.remove(full)                              # 26 MB, we only need the extract
d = pd.read_csv(f"{RAW}/ncrb_women_extract.csv")

wanted = {
    ("FEMALE_POP", "population_lakh"): "female_pop_lakh",
    ("TOTAL", "cases"): "cases_reported",
    ("TOTAL", "rate"): "crime_rate",
    ("POCSO_TOTAL", "cases"): "pocso_girl_cases",
    ("POLICE", "total_for_investigation"): "police_cases_for_investigation",
    ("POLICE", "chargesheeted"): "chargesheeted",
    ("POLICE", "chargesheeting_rate"): "chargesheeting_rate",
    ("POLICE", "police_pendency"): "police_pendency",
    ("COURTS", "total_for_trial"): "total_for_trial",
    ("COURTS", "convicted"): "convicted",
    ("COURTS", "acquitted"): "acquitted",
    ("COURTS", "discharged"): "discharged",
    ("COURTS", "trials_completed"): "trials_completed",
    ("COURTS", "pending_trial_end_of_year"): "pending_trial_end",
    ("COURTS", "conviction_rate"): "conviction_rate",
    ("COURTS", "court_pendency"): "court_pendency",
}
d["col"] = [wanted.get((c, m)) for c, m in zip(d.crime_code, d.measure)]
d = d.dropna(subset=["col"])
panel = (d.groupby(["state", "kind", "year", "col"])["value"].first()
          .unstack("col").reset_index())
panel.columns.name = None

# Zonal Councils (Ministry of Home Affairs grouping); island UTs sit with the South
ZONES = {
    "Northern": ["Haryana", "Himachal Pradesh", "Punjab", "Rajasthan", "Delhi",
                 "Chandigarh", "Jammu & Kashmir", "Ladakh"],
    "Central": ["Chhattisgarh", "Madhya Pradesh", "Uttar Pradesh", "Uttarakhand"],
    "Eastern": ["Bihar", "Jharkhand", "Odisha", "West Bengal"],
    "Western": ["Goa", "Gujarat", "Maharashtra", "D&N Haveli and Daman & Diu"],
    "Southern": ["Andhra Pradesh", "Karnataka", "Kerala", "Tamil Nadu", "Telangana",
                 "Puducherry", "A&N Islands", "Lakshadweep"],
    "North-Eastern": ["Assam", "Arunachal Pradesh", "Manipur", "Meghalaya",
                      "Mizoram", "Nagaland", "Sikkim", "Tripura"],
}
zone_of = {s: z for z, ss in ZONES.items() for s in ss}
panel["zone"] = panel["state"].map(zone_of).fillna("Total")
cols = ["state", "kind", "zone", "year"] + list(wanted.values())
panel = panel[cols].sort_values(["kind", "state", "year"])
panel.to_csv("data/court_disposal_panel.csv", index=False)
print("Saved data/court_disposal_panel.csv", panel.shape)

# ------------------------------------------------- FTSC records -> nested JSON
fetch("context/ftsc/data.csv", f"{RAW}/ftsc_context.csv")
f = pd.read_csv(f"{RAW}/ftsc_context.csv")
f = f[f.state != "All India"]
v = f.pivot_table(index="state", columns="indicator_code", values="value", aggfunc="first")


def num(state, code):
    x = v.at[state, code] if code in v.columns else np.nan
    return None if pd.isna(x) else float(x)


records = []
for s in v.index:
    records.append({
        "state": s,
        "as_on": "30.04.2026",
        "courts": {"functional_ftsc": num(s, "FTSC_FUNC"),
                   "exclusive_pocso": num(s, "FTSC_FUNC_EPOCSO")},
        "pending": {"rape_combined": num(s, "FTSC_PEND_RAPE_COMBINED"),
                    "pocso_combined": num(s, "FTSC_PEND_POCSO_COMBINED"),
                    "pocso_exclusive": num(s, "FTSC_PEND_EPOCSO"),
                    "total": num(s, "FTSC_PEND_CUM")},
        "disposed": {str(y): num(s, f"FTSC_DISP_{y}") for y in (2023, 2024, 2025)},
        "conviction_rate": {str(y): num(s, f"FTSC_CONV_RATE_{y}") for y in (2023, 2024, 2025)},
        "since_inception": {"instituted": num(s, "FTSC_INST_CUM"),
                            "disposed": num(s, "FTSC_DISP_CUM")},
        "central_share_released_cr": num(s, "FTSC_CS_REL_CUM_COMPUTED"),
    })
with open("data/ftsc_status.json", "w") as fh:
    json.dump(records, fh, indent=2)
print("Saved data/ftsc_status.json", len(records), "state records")

# --------------------------------------------------------- NJDG snapshot CSV
fetch("context/njdg/data.csv", f"{RAW}/njdg_context.csv")
n = pd.read_csv(f"{RAW}/njdg_context.csv")
n = (n[n.state != "All India"]
     .pivot_table(index="state", columns="indicator_code", values="value", aggfunc="first")
     .reset_index())
n.columns.name = None
n.to_csv("data/njdg_snapshot.csv", index=False)
print("Saved data/njdg_snapshot.csv", n.shape)

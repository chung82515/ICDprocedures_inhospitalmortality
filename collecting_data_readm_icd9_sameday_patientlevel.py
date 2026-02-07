import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

# ---------------------------------------------------------------------
# 0.  LOAD TABLES
# ---------------------------------------------------------------------
root = Path("../physionet.org/files/mimiciv/3.1/hosp/")  # change to your folder

adm = pd.read_csv(
    root / "admissions.csv",
    usecols=["hadm_id", "subject_id", "admittime", "dischtime", "hospital_expire_flag"],
    parse_dates=["admittime", "dischtime"],
)

pat = pd.read_csv(
    root / "patients.csv",
    usecols=["subject_id", "gender", "anchor_age"],
)

# NOTE:
# - Need icd_version to keep ICD-9 only
# - Need chartdate to keep same-day procedures only
proc = pd.read_csv(
    root / "procedures_icd.csv",
    usecols=["hadm_id", "seq_num", "icd_code", "icd_version", "chartdate"],  # chartdate required for same-day filtering
    parse_dates=["chartdate"],
)

# ---------------------------------------------------------------------
# 1. Merge admissions + patients and keep a single age column
# ---------------------------------------------------------------------
df = adm.merge(pat, on="subject_id", how="left")

df = df.rename(columns={"hospital_expire_flag": "died_in_hosp"})
df["age"] = df["anchor_age"]
df = df.drop(columns=["anchor_age"])

df = df.loc[df["age"].between(18, 120)].copy()

# ---------------------------------------------------------------------
# 1-bis.  Flag 30-day readmissions (kept same logic as your original)
# ---------------------------------------------------------------------
df = df.sort_values(["subject_id", "admittime"]).copy()

df["prev_dischtime"] = df.groupby("subject_id")["dischtime"].shift(1)
df["days_since_prev_discharge"] = (df["admittime"] - df["prev_dischtime"]).dt.days

df["readmit_30d"] = (
    df["days_since_prev_discharge"].le(30).fillna(False).astype("int8")
)

df = df.drop(columns=["prev_dischtime", "days_since_prev_discharge"])

# ---------------------------------------------------------------------
# 2. ICD-9 only + same-day procedure only
#   - Drop any admission (hadm_id) that has ANY ICD-10 procedure code
#   - Keep only ICD-9 codes
#   - Keep only procedures occurring on the same calendar day as admittime
# ---------------------------------------------------------------------
if "chartdate" not in proc.columns:
    raise ValueError(
        "procedures_icd.csv does not contain 'chartdate'. "
        "Cannot enforce 'same-day procedure only' using this file."
    )
if "icd_version" not in proc.columns:
    raise ValueError(
        "procedures_icd.csv does not contain 'icd_version'. "
        "Cannot enforce 'ICD-9 procedures only'."
    )

# Identify admissions that have ANY ICD-10 procedure code
hadm_with_icd10 = set(proc.loc[proc["icd_version"] == 10, "hadm_id"].unique())

# Keep only ICD-9 rows
proc9 = proc.loc[proc["icd_version"] == 9].copy()

# Remove mixed-version admissions (i.e., any hadm that ever had ICD-10)
proc9 = proc9.loc[~proc9["hadm_id"].isin(hadm_with_icd10)].copy()

# Same-day filter: procedure chartdate == admission date
# (Admission time is timestamp; compare dates)
df["admit_date"] = df["admittime"].dt.normalize()       # midnight of admission day
proc9["proc_date"] = proc9["chartdate"].dt.normalize()  # midnight of procedure day

proc9 = proc9.merge(df[["hadm_id", "admit_date"]], on="hadm_id", how="inner")
proc9 = proc9.loc[proc9["proc_date"] == proc9["admit_date"]].copy()

# ---------------------------------------------------------------------
# 3. Collect and order SAME-DAY ICD-9 procedure codes per admission
# ---------------------------------------------------------------------
proc_sorted = (
    proc9.dropna(subset=["icd_code"])
        .sort_values(["hadm_id", "seq_num"], na_position="last")
        .groupby("hadm_id")["icd_code"]
        .apply(list)
        .rename("proc_seq")
)

df = df.merge(proc_sorted, on="hadm_id", how="left")

# Keep admissions with >= 1 SAME-DAY ICD-9 procedure code
df = df.loc[df["proc_seq"].notna()].copy()

# Cleanup helper column
df = df.drop(columns=["admit_date"])

# ---------------------------------------------------------------------
# 4. Patient-level (subject_id) split with approximate stratification
# ---------------------------------------------------------------------
def stratified_group_split(df_in: pd.DataFrame, y_col: str, group_col: str,
                           test_size: float, random_state: int):
    """
    Returns row-index (train_idx, test_idx) with group (patient) disjointness.
    Uses StratifiedGroupKFold for approximate stratification on y_col.
    """
    # choose folds so 1/folds approx test_size
    n_splits = int(round(1 / test_size))
    n_splits = max(2, min(10, n_splits))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    X_dummy = np.zeros((len(df_in), 1))
    y = df_in[y_col].values
    groups = df_in[group_col].values

    train_idx, test_idx = next(sgkf.split(X_dummy, y, groups))
    return df_in.index[train_idx], df_in.index[test_idx]


RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # fraction of full dataset

# train+val vs test
trainval_idx, test_idx = stratified_group_split(
    df, y_col="died_in_hosp", group_col="subject_id",
    test_size=TEST_SIZE, random_state=RANDOM_STATE
)

# train vs val inside trainval
val_size_within_trainval = VAL_SIZE / (1.0 - TEST_SIZE)

train_idx, val_idx = stratified_group_split(
    df.loc[trainval_idx], y_col="died_in_hosp", group_col="subject_id",
    test_size=val_size_within_trainval, random_state=RANDOM_STATE
)

df["split"] = "train"
df.loc[val_idx, "split"] = "val"
df.loc[test_idx, "split"] = "test"

# sanity check: no subject overlap
train_subjects = set(df.loc[df["split"] == "train", "subject_id"])
val_subjects = set(df.loc[df["split"] == "val", "subject_id"])
test_subjects = set(df.loc[df["split"] == "test", "subject_id"])
assert train_subjects.isdisjoint(val_subjects)
assert train_subjects.isdisjoint(test_subjects)
assert val_subjects.isdisjoint(test_subjects)

# ---------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------
out_path = "proc_survival_dataset_icd9_sameday_patientsplit.csv"
df.to_csv(out_path, index=False)

print(
    f"✅ Done! Saved {len(df):,} admissions to '{out_path}'.\n"
    f"Split counts:\n{df['split'].value_counts().to_string()}\n"
    f"died_in_hosp rate by split:\n{df.groupby('split')['died_in_hosp'].mean().to_string()}\n"
    f"readmit_30d rate by split:\n{df.groupby('split')['readmit_30d'].mean().to_string()}"
)


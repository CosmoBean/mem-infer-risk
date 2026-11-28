"""Dataset loading.

Each loader returns a `Dataset` with one row per patient:
  X       raw features (numeric columns as float with NaN allowed, categorical columns as str)
  y       binary task label
  groups  demographic attributes used only for per-group evaluation
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
UNKNOWN = "unknown"  # group value excluded from per-group reporting


@dataclass
class Dataset:
    name: str
    task: str
    X: pd.DataFrame
    y: np.ndarray
    num_cols: list[str]
    cat_cols: list[str]
    groups: pd.DataFrame


def _icd3(s: pd.Series) -> pd.Series:
    """Collapse ICD-9 codes to their 3-character category ('250.83' -> '250')."""
    s = s.astype(str)
    return s.where(s != "?", "missing").str.split(".").str[0]


def _age_band(age: pd.Series) -> pd.Series:
    band = pd.cut(age, [-np.inf, 50, 70, np.inf], right=False, labels=["<50", "50-69", "70+"]).astype(object)
    return band.where(band.notna(), UNKNOWN).astype(str)


def load_diabetes130() -> Dataset:
    d = pd.read_csv(RAW / "diabetes130" / "diabetic_data.csv", keep_default_na=False)
    # Drop encounters that ended in death or hospice: readmission is not possible for them.
    d = d[~d.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])]
    d = d[d.gender != "Unknown/Invalid"]
    # One encounter per patient, so a person can never be both a member and a non-member.
    d = d.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first").reset_index(drop=True)

    y = (d.readmitted == "<30").astype(int).to_numpy()
    num = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
    drop = {"encounter_id", "patient_nbr", "readmitted", "weight"}  # weight is ~97% missing
    cat = [c for c in d.columns if c not in drop and c not in num]

    X = pd.concat([d[num].astype(float), d[cat].astype(str)], axis=1)
    for c in ["diag_1", "diag_2", "diag_3"]:
        X[c] = _icd3(X[c])

    age_lo = d.age.str.extract(r"\[(\d+)")[0].astype(float)
    groups = pd.DataFrame({
        "race": d.race.map({"Caucasian": "White", "AfricanAmerican": "Black", "?": UNKNOWN}).fillna("Other").to_numpy(),
        "sex": d.gender.to_numpy(),
        "age": _age_band(age_lo).to_numpy(),
    })
    return Dataset("diabetes130", "30-day readmission", X, y, num, cat, groups)


def load_wids2020() -> Dataset:
    d = pd.read_csv(RAW / "wids2020" / "training_v2.csv")
    y = d.hospital_death.astype(int).to_numpy()
    # IDs, the label, a constant column, and APACHE's own death-probability predictions (label proxies).
    drop = ["encounter_id", "patient_id", "hospital_id", "icu_id", "hospital_death", "readmission_status",
            "apache_4a_hospital_death_prob", "apache_4a_icu_death_prob"]
    f = d.drop(columns=drop)
    f = f.loc[:, f.isna().mean() <= 0.5]  # drop mostly-missing columns (mainly first-hour labs)

    code_cols = [c for c in ["apache_2_diagnosis", "apache_3j_diagnosis"] if c in f]
    cat = [c for c in f.columns if f[c].dtype == object] + code_cols
    num = [c for c in f.columns if c not in cat]

    Xc = f[cat].copy()
    for c in code_cols:
        Xc[c] = Xc[c].map(lambda v: "missing" if pd.isna(v) else str(int(v)))
    X = pd.concat([f[num].astype(float), Xc.fillna("missing").astype(str)], axis=1)

    groups = pd.DataFrame({
        "race": d.ethnicity.map({"Caucasian": "White", "African American": "Black", "Other/Unknown": UNKNOWN})
                 .where(d.ethnicity.notna(), UNKNOWN).fillna("Other").to_numpy(),
        "sex": d.gender.fillna(UNKNOWN).to_numpy(),
        "age": _age_band(d.age).to_numpy(),
    })
    return Dataset("wids2020", "in-hospital mortality", X, y, num, cat, groups)


LOADERS = {"diabetes130": load_diabetes130, "wids2020": load_wids2020}


def load(name: str) -> Dataset:
    return LOADERS[name]()

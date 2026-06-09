import pandas as pd
import numpy as np
from config import TOP_30_FEATURES


def generate_demo_patient(status):
    hours = np.arange(1, 25)
    df = pd.DataFrame({
        "ICULOS": hours,
        "Age": 65,
        "Unit1": 1,
        "Unit2": 0,
        "HospAdmTime": -2.0
    })

    if status == "Stable Recovery":
        df["HR"] = np.linspace(85, 75, 24) + np.random.normal(0, 2, 24)
        df["MAP"] = np.linspace(80, 85, 24) + np.random.normal(0, 2, 24)
        df["SBP"] = df["MAP"] * 1.3
        df["DBP"] = df["MAP"] * 0.8
        df["Lactate"] = np.linspace(1.8, 1.1, 24)
        df["Temp"] = 37.0 + np.random.normal(0, 0.2, 24)
        df["Resp"] = 16 + np.random.normal(0, 1, 24)
    else:
        df["HR"] = np.linspace(85, 115, 24) + np.random.normal(0, 3, 24)
        df["MAP"] = np.linspace(85, 55, 24) + np.random.normal(0, 3, 24)
        df["SBP"] = df["MAP"] * 1.3
        df["DBP"] = df["MAP"] * 0.8
        df["Lactate"] = np.concatenate(
            [np.linspace(1.5, 2.0, 12), np.linspace(2.0, 4.8, 12)]
        )
        df["Temp"] = np.concatenate(
            [np.linspace(37.2, 37.5, 12), np.linspace(37.5, 39.1, 12)]
        )
        df["Resp"] = np.linspace(18, 28, 24)

    df["WBC"] = 14.5 if status == "Clinical Deterioration" else 8.5
    (
        df["Glucose"],
        df["FiO2"],
        df["PaCO2"],
        df["HCO3"],
        df["Hct"],
        df["PTT"],
        df["Platelets"],
    ) = (140, 0.5, 40.0, 24.0, 35.0, 30.0, 200.0)
    return df


def engineer_features(raw_df):
    df = raw_df.copy()
    df["Shock_Index"] = df["HR"] / df["SBP"].replace(0, np.nan)
    cols_to_impute = [
        "Lactate",
        "Temp",
        "FiO2",
        "PTT",
        "SBP",
        "Resp",
        "PaCO2",
        "Hct",
        "MAP",
        "Shock_Index",
        "HCO3",
        "WBC",
        "Glucose",
        "HR",
        "DBP",
        "Platelets",
    ]
    imp = df[cols_to_impute].ffill().fillna(0).astype(np.float32)

    f = {c: df[c] for c in ["ICULOS", "HospAdmTime", "Unit2", "Unit1", "Age"]}
    f.update({c: imp[c] for c in ["Lactate", "Temp", "FiO2", "PTT"]})
    f["Temp_max_5h"] = imp["Temp"].rolling(5, min_periods=1).max()
    f["HCO3_mean_5h"] = imp["HCO3"].rolling(5, min_periods=1).mean()
    f["FiO2_max_7h"] = imp["FiO2"].rolling(7, min_periods=1).max()
    f["SBP_min_7h"] = imp["SBP"].rolling(7, min_periods=1).min()
    f["Lactate_std_12h"] = imp["Lactate"].rolling(12, min_periods=1).std().fillna(0)
    f["SBP_min_12h"] = imp["SBP"].rolling(12, min_periods=1).min()
    f["SBP_mean_12h"] = imp["SBP"].rolling(12, min_periods=1).mean()
    f["Resp_max_12h"] = imp["Resp"].rolling(12, min_periods=1).max()
    f["PaCO2_std_12h"] = imp["PaCO2"].rolling(12, min_periods=1).std().fillna(0)
    f["Temp_max_12h"] = imp["Temp"].rolling(12, min_periods=1).max()
    f["Resp_mean_12h"] = imp["Resp"].rolling(12, min_periods=1).mean()
    f["Hct_max_12h"] = imp["Hct"].rolling(12, min_periods=1).max()
    f["MAP_min_12h"] = imp["MAP"].rolling(12, min_periods=1).min()
    f["Shock_Index_mean_12h"] = imp["Shock_Index"].rolling(12, min_periods=1).mean()
    f["PTT_max_12h"] = imp["PTT"].rolling(12, min_periods=1).max()
    f["WBC_max_12h"] = imp["WBC"].rolling(12, min_periods=1).max()
    f["Glucose_max_12h"] = imp["Glucose"].rolling(12, min_periods=1).max()
    f["HR_min_12h"] = imp["HR"].rolling(12, min_periods=1).min()
    f["DBP_min_12h"] = imp["DBP"].rolling(12, min_periods=1).min()
    f["Platelets_max_12h"] = imp["Platelets"].rolling(12, min_periods=1).max()
    f["SBP_max_12h"] = imp["SBP"].rolling(12, min_periods=1).max()

    return pd.DataFrame(f)[TOP_30_FEATURES]

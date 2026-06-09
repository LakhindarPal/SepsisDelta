THRESHOLDS = {"Model_A": 0.51, "Model_B": 0.47}

ENSEMBLE_THRESHOLD = (THRESHOLDS["Model_A"] + THRESHOLDS["Model_B"]) / 2.0
MIN_SHAP_IMPACT = 0.01

TOP_30_FEATURES = [
    "ICULOS",
    "Temp_max_5h",
    "Lactate_std_12h",
    "SBP_min_12h",
    "HospAdmTime",
    "Unit2",
    "Unit1",
    "SBP_mean_12h",
    "Resp_max_12h",
    "FiO2_max_7h",
    "Age",
    "PaCO2_std_12h",
    "Temp_max_12h",
    "Resp_mean_12h",
    "Lactate",
    "Hct_max_12h",
    "MAP_min_12h",
    "Shock_Index_mean_12h",
    "HCO3_mean_5h",
    "SBP_min_7h",
    "PTT_max_12h",
    "WBC_max_12h",
    "Glucose_max_12h",
    "Temp",
    "HR_min_12h",
    "DBP_min_12h",
    "Platelets_max_12h",
    "FiO2",
    "PTT",
    "SBP_max_12h",
]

CLINICAL_LEXICON = {
    "Lactate_std_12h": "Lactate levels have become increasingly unstable over the last 12 hours.",
    "MAP_min_12h": "Mean Arterial Pressure has shown a critical downward trend.",
    "SBP_min_12h": "Systolic Blood Pressure has dropped dangerously low.",
    "Temp_max_12h": "Persistent fever state has contributed to elevated risk.",
    "Resp_max_12h": "Sustained high respiration rate (Tachypnea) detected.",
    "WBC_max_12h": "Leukocytosis (spiking White Blood Cell count) indicating potential infection.",
    "HR_min_12h": "Baseline heart rate remains abnormally elevated (Tachycardia).",
    "Shock_Index_mean_12h": "Hemodynamic Shock Index is worsening over time.",
    "FiO2_max_7h": "Increasing supplemental oxygen requirements detected.",
    "ICULOS": "Extended ICU Length of Stay increases baseline susceptibility.",
}

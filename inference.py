import numpy as np
import shap
import joblib
import io
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ENSEMBLE_THRESHOLD, MIN_SHAP_IMPACT, TOP_30_FEATURES

model_A = joblib.load("Model_A.pkl")
model_B = joblib.load("Model_B.pkl")
explainer_A = shap.TreeExplainer(model_A)
explainer_B = shap.TreeExplainer(model_B)


def get_plot_as_image(dpi=100):
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    return img


def get_trajectory_probs(engineered_df):
    probs = []
    for i in range(len(engineered_df)):
        hr_feats = engineered_df.iloc[[i]]
        pA = model_A.predict_proba(hr_feats)[0][1]
        pB = model_B.predict_proba(hr_feats)[0][1]
        probs.append((pA + pB) / 2.0)
    return probs


def generate_trajectory_plot(raw_df, trajectory_probs):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(raw_df["ICULOS"], raw_df["HR"], label="Heart Rate", color="#e74c3c", lw=2)
    ax1.plot(raw_df["ICULOS"], raw_df["MAP"], label="MAP", color="#3498db", lw=2)
    ax1.plot(
        raw_df["ICULOS"],
        raw_df["Lactate"] * 10,
        label="Lactate (x10)",
        color="#f39c12",
        lw=2,
        linestyle="--",
    )
    ax1.set_ylabel("Clinical Values")
    ax1.set_title("Longitudinal Vitals Trajectory", fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(
        raw_df["ICULOS"], trajectory_probs, label="Ensemble Risk", color="#8e44ad", lw=3
    )
    ax2.axhline(
        y=ENSEMBLE_THRESHOLD,
        color="#c0392b",
        linestyle=":",
        lw=2,
        label="Alert Threshold",
    )
    ax2.fill_between(
        raw_df["ICULOS"],
        trajectory_probs,
        ENSEMBLE_THRESHOLD,
        where=(np.array(trajectory_probs) >= ENSEMBLE_THRESHOLD),
        color="#e74c3c",
        alpha=0.2,
    )
    ax2.set_xlabel("ICU Timeline (Hours)")
    ax2.set_ylabel("Sepsis Probability")
    ax2.set_title("Real-Time Disease Progression", fontweight="bold")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    return get_plot_as_image(dpi=120)


def generate_shap_analysis(current_hour_features):
    shap_vals_A = explainer_A(current_hour_features)
    shap_vals_B = explainer_B(current_hour_features)

    sv_A_arr = (
        shap_vals_A[0, :, 1].values
        if len(shap_vals_A.shape) == 3
        else shap_vals_A[0].values
    )
    sv_B_arr = (
        shap_vals_B[0, :, 1].values
        if len(shap_vals_B.shape) == 3
        else shap_vals_B[0].values
    )
    avg_shap_values = (sv_A_arr + sv_B_arr) / 2.0

    feature_impacts = list(zip(TOP_30_FEATURES, avg_shap_values))
    top_drivers = sorted(
        [x for x in feature_impacts if x[1] >= MIN_SHAP_IMPACT],
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    base_val_A = (
        explainer_A.expected_value[1]
        if isinstance(explainer_A.expected_value, list)
        else explainer_A.expected_value
    )
    base_val_B = (
        explainer_B.expected_value[1]
        if isinstance(explainer_B.expected_value, list)
        else explainer_B.expected_value
    )

    shap_values_obj = shap.Explanation(
        values=avg_shap_values,
        base_values=(base_val_A + base_val_B) / 2,
        data=current_hour_features.iloc[0].values,
        feature_names=TOP_30_FEATURES,
    )

    plt.figure(figsize=(8, 5))
    shap.plots.bar(shap_values_obj, max_display=10, show=False)
    plt.title("Top 10 Mathematical Feature Contributions", fontweight="bold", pad=15)
    plt.tight_layout()
    img = get_plot_as_image(dpi=100)

    return top_drivers, img


def evaluate_risk(current_hour_features):
    prob_A = model_A.predict_proba(current_hour_features)[0][1]
    prob_B = model_B.predict_proba(current_hour_features)[0][1]
    avg_risk = (prob_A + prob_B) / 2.0

    agreement = 1.0 - abs(prob_A - prob_B)

    if agreement >= 0.90:
        conf = "High"
    elif agreement >= 0.75:
        conf = "Medium"
    else:
        conf = "Low"

    status = (
        "🚨 CRITICAL RISK" if avg_risk >= ENSEMBLE_THRESHOLD else "✅ PATIENT STABLE"
    )

    return status, conf, agreement, prob_A, prob_B

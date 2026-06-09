import gradio as gr
import pandas as pd
from data_pipeline import generate_demo_patient, engineer_features
from inference import (
    get_trajectory_probs,
    generate_trajectory_plot,
    generate_shap_analysis,
    evaluate_risk,
)
from config import CLINICAL_LEXICON, ENSEMBLE_THRESHOLD


def process_patient(patient_source, uploaded_file):
    # Ingestion & Validation
    if patient_source == "Demo: Stable Recovery":
        raw_df = generate_demo_patient("Stable Recovery")
    elif patient_source == "Demo: Clinical Deterioration":
        raw_df = generate_demo_patient("Clinical Deterioration")
    else:
        if uploaded_file is None:
            return "Please upload a CSV file to begin.", None, "No data.", None

        try:
            raw_df = pd.read_csv(uploaded_file.name)
            if "HR" not in raw_df.columns or "ICULOS" not in raw_df.columns:
                return (
                    "❌ Error: CSV missing critical PhysioNet columns.",
                    None,
                    None,
                    None,
                )
        except Exception as e:
            return (
                f"❌ Error parsing file: {str(e)}",
                None,
                "Invalid input format.",
                None,
            )

    engineered_df = engineer_features(raw_df)

    # Timeline Analytics
    trajectory_probs = get_trajectory_probs(engineered_df)
    traj_img = generate_trajectory_plot(raw_df, trajectory_probs)

    delta = (
        trajectory_probs[-1] - trajectory_probs[-6]
        if len(trajectory_probs) >= 6
        else 0.0
    )
    if delta > 0.15:
        trend_str = "↑ Increasing Rapidly"
    elif delta > 0.05:
        trend_str = "↑ Increasing"
    elif delta < -0.05:
        trend_str = "↓ Decreasing"
    else:
        trend_str = "→ Stable"

    # Overview Assessment
    current_hour_features = engineered_df.iloc[[-1]]
    status, conf, agreement, prob_A, prob_B = evaluate_risk(current_hour_features)
    avg_risk = trajectory_probs[-1]

    markdown_overview = f"""
    # {status}
    
    ### System Assessment
    * **Current Ensemble Risk:** {avg_risk:.1%}
    * **Risk Trend (6h):** {trend_str}
    
    ---
    ### Supporting Models
    * **Hospital A Model:** {prob_A:.1%}
    * **Hospital B Model:** {prob_B:.1%}
    * **Agreement Score:** {agreement:.1%} ({conf} Confidence)
    """

    # Explainability
    top_drivers, shap_img = generate_shap_analysis(current_hour_features)

    if avg_risk >= ENSEMBLE_THRESHOLD and top_drivers:
        narrative_md = "### Primary Physiological Risk Drivers\n\n"
        for feat, impact in top_drivers:
            desc = CLINICAL_LEXICON.get(feat, f"Elevated {feat} detected.")
            narrative_md += f"* **{desc}**\n"
    else:
        narrative_md = (
            "_**No acute risk drivers detected. Patient physiology remains stable.**_"
        )

    return markdown_overview, traj_img, narrative_md, shap_img


# GRADIO USER INTERFACE

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="blue"), title="Sepsis Sentinel"
) as demo:
    gr.Markdown(
        "# 🏥 Sepsis Sentinel\nCross-Domain Predictive Surveillance & Temporal Diagnostics"
    )

    with gr.Row():
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### 📥 Data Ingestion")
            patient_source = gr.Radio(
                [
                    "Demo: Stable Recovery",
                    "Demo: Clinical Deterioration",
                    "Upload Custom CSV",
                ],
                label="Active Data Source",
                value="Demo: Clinical Deterioration",
            )
            file_upload = gr.File(label="Upload Patient Vitals (CSV)", visible=True)
            predict_btn = gr.Button("Execute Analysis", variant="primary", size="lg")

        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.Tab("Clinical Summary"):
                    risk_output = gr.Markdown("Awaiting patient EHR ingestion...")
                with gr.Tab("Risk Evolution"):
                    traj_plot = gr.Image(show_label=False)
                with gr.Tab("Risk Drivers"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            narrative_output = gr.Markdown(
                                "Risk etiology will populate here."
                            )
                        with gr.Column(scale=2):
                            shap_plot = gr.Image(show_label=False)

    predict_btn.click(
        fn=process_patient,
        inputs=[patient_source, file_upload],
        outputs=[risk_output, traj_plot, narrative_output, shap_plot],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

# SepsisSentinel: Cross-Domain Sepsis Prediction & Intervention Dashboard

**SepsisSentinel** (featuring the _Sepsis Sentinel_ UI) is a Clinical Decision Support System (CDSS) designed for the early prediction and management of sepsis in ICU settings. Built on the PhysioNet/Computing in Cardiology Challenge 2019 dataset, the system utilizes a **Dual-Domain LightGBM Ensemble** to address one of the most critical challenges in medical AI: clinical domain shift.

Unlike standard black-box predictive models, SepsisSentinel focuses on **temporal trajectory tracking, epistemic uncertainty estimation, and actionable algorithmic interventions**.

---

### 🌟 Key Research Features

- **Dual-Domain Ensemble (Epistemic Confidence):** Trains separate models on distinct hospital systems (Set A vs. Set B). By evaluating patient data through both domains simultaneously, the system uses model agreement to calculate Epistemic Confidence, explicitly flagging predictions degraded by hospital-specific workflow bias.
- **Algorithmic Interventions (DiCE):** Utilizes Diverse Counterfactual Explanations (DiCE) grounded in actual ICU population distributions. It computes mathematically optimal, physiologically realistic targets (e.g., target MAP, temperature, lactate variance) to stabilize deteriorating patients.
- **Temporal Explainability (TreeSHAP):** Calculates averaged TreeSHAP values across the ensemble and parses them through a custom clinical lexicon to provide natural-language risk narratives (e.g., _"Rising Lactate variability over the last 12 hours"_).
- **Dynamic Trajectory Engineering:** Replaces static imputation with 12-hour rolling clinical trajectories (standard deviations, min/max bounds, moving averages) to capture physiological deterioration rather than just point-in-time snapshots.
- **Robust Optimization:** Feature dimensionality drastically reduced to a mathematically proven **Top 30 Feature Lock-in** using an elbow-curve variance threshold, heavily regularized via Bayesian hyperparameter tuning (Optuna) to maximize clinical utility.

---

### 🏗️ System Architecture

The repository is modularly structured to separate data processing, model inference, and UI rendering:

- `app.py`: The Gradio-based frontend interface, featuring tabbed clinical overviews, trajectory plots, and EHR ingestion.
- `inference.py`: Manages the Scikit-Learn compatible LightGBM models, executes SHAP/DiCE analytics, and generates headless Matplotlib visualizations directly to memory buffers.
- `data_pipeline.py`: Handles raw `.psv`/`.csv` ingestion, missingness forward-filling, and rolling 12-hour feature extraction.
- `config.py`: Centralized configuration storing global constants, optimal decision thresholds (`0.51` & `0.47`), feature schemas, and the clinical translation lexicon.

---

### 🚀 Installation & Deployment

This project utilizes `uv` for lightning-fast, reproducible Python environment management.

#### 1. Clone the Repository

```bash
git clone https://github.com/LakhindarPal/SepsisSentinel.git
cd SepsisSentinel

```

#### 2. Initialize the Environment

Ensure `uv` is installed on your system (e.g., Fedora/Linux).

```bash
uv venv
source .venv/bin/activate
uv sync

```

#### 3. Run the Dashboard Locally

```bash
uv run app.py

```

_The dashboard will initialize the local models and launch on `http://0.0.0.0:7860`._

---

### 📊 Data Format & Ingestion

The system is designed to ingest standard `.csv` or Pipe-Separated Values (`.psv`) files following the PhysioNet 2019 format. Each file represents a single patient's ICU stay, with rows corresponding to hourly clinical observations.

The dashboard includes built-in demo generators (**Stable Recovery** vs. **Clinical Deterioration**) to instantly visualize the trajectory tracking and intervention engine without needing external data.

---

### 🔬 Methodology & Clinical Utility

The core predictive engine optimizes for the highly penalizing **PhysioNet Utility Metric**, maximizing early detection (up to 6 hours prior to onset) while suppressing false alarms.

The system natively integrates with DiCE via an `sklearn` backend, allowing for seamless counterfactual generation. The SHAP explainability engine averages the output from both domain models to ensure the mathematical feature weights perfectly match the ensemble's final predicted probability.

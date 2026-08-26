# Long-COVID PEM Forecaster: Experiments & Results

This document summarizes the 6 major experiments executed in this repository, including their purpose, where their scripts are located, and their final evaluated metrics.

---

### 1. Baseline Comparisons
**Purpose:** Evaluate the main foundation model (`PatchTST`) against 6 standard Machine Learning and Deep Learning algorithms across 12h, 24h, and 48h forecasting horizons.
* **Script Location:** `ml/experiments/evaluate_baselines.py`
* **Output Artifacts:** `ml/experiments/outputs/` (`baseline_comparison.csv`, `baseline_comparison.json`, `baselines_comparison_plot.png`)
* **Key Results (Macro-Average AUROC):**
  * Logistic Regression: `0.921`
  * Random Forest: `0.909`
  * XGBoost: `0.912`
  * LSTM: `0.898`
  * GRU: `0.908`
  * 1D-CNN: `0.850`
  * PatchTST (Ours): `0.837`
  
  *(Note: While some standard models achieved higher AUROC on the baseline tabular data, PatchTST provides uncertainty estimation, missing-data imputation, and anomaly detection out-of-the-box).*

---

### 2. Formal Metrics Evaluation
**Purpose:** Deep dive into the classification performance of the PatchTST model, specifically looking at precision-recall and probability calibration.
* **Script Location:** `ml/experiments/formal_metrics.py`
* **Output Artifacts:** `ml/experiments/outputs/` (`formal_metrics.json`, `formal_evaluation_curves.png`)
* **Key Results (PatchTST):**
  * **12-Hour Forecast:** AUROC: `0.864`, PR-AUC: `0.377`, Brier Score: `0.037`
  * **24-Hour Forecast:** AUROC: `0.838`, PR-AUC: `0.366`, Brier Score: `0.049`
  * **48-Hour Forecast:** AUROC: `0.809`, PR-AUC: `0.395`, Brier Score: `0.065`

---

### 3. Robustness & Sensor Failure Stress Test
**Purpose:** Simulate realistic wearable hardware failures (e.g., Apple Watch dying, SpO2 sensor dropping out, heart rate noise) and measure how well the model maintains its accuracy.
* **Script Location:** `ml/experiments/test_robustness.py`
* **Output Artifacts:** `ml/experiments/outputs/` (`robustness_results.json`, `robustness_curves.png`)
* **Evaluated Scenarios:**
  1. SpO2 Sensor Dropouts (30%, 50%, 70%)
  2. Heart Rate Gaussian Noise (Sigma 0.5, 1.0, 2.0)
  3. Continuous Sensor Outage / Blackouts (2h, 4h, 8h)
  4. Multi-Sensor Missingness (10%, 25%, 50%)

---

### 4. Statistical Significance Testing
**Purpose:** Ensure that the results are statistically significant and not the product of a lucky random seed.
* **Script Location:** `ml/evaluation/statistical_testing.py`
* **Output Artifacts:** `ml/evaluation/` (`statistical_results.json`, `statistical_report.md`)
* **Execution:** Ran the model training and evaluation across 5 independent random seeds (`42, 123, 456, 789, 2026`) to generate confidence intervals and standard deviations for all reported metrics.

---

### 5. Hardware & Latency Profiling
**Purpose:** Prove that the model is efficient enough to run on a mobile device or a scalable cloud backend.
* **Script Location:** `ml/experiments/profile_latency.py`
* **Output Artifacts:** `ml/experiments/outputs/` (`hardware_profile.json`, `latency_profiling_plot.png`)
* **Key Results (PatchTST inference):**
  * Average Inference Latency: `~0.31 ms` per sample
  * Total Inference Time (11k samples): `~3.65 seconds`

---

### 6. Hyperparameter Optimization & Federated Training
**Purpose:** Optimize the model's learning architecture and simulate privacy-preserving decentralized training.
* **Script Locations:** `ml/training/optuna_tune.py` and `ml/training/federated_sim.py`
* **Output Artifacts:** Configuration outputs dynamically logged via Hydra/Optuna.
* **Execution:** Used Bayesian search (Optuna) to find optimal frozen layers and learning rates, and simulated a multi-round Federated Learning environment using the Flower framework to protect patient data.

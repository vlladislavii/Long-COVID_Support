# Tasks Covered — Implementation Status

This document maps every requirement from `TASK_REQUIREMENTS.txt` to its implementation status and file location.

---

## Section 1 — Coding Task

### Mobile & Wearable Monitoring Platform

| Data Channel | Status | Location |
|---|---|---|
| Heart rate & HRV | ✅ Done | `ml/data/preprocess.py` — channels `heart_rate`, `rmssd` |
| Oxygen saturation | ✅ Done | `ml/data/preprocess.py` — channel `average_spo2_value` |
| Sleep | ✅ Done | `ml/data/preprocess.py` — channel `how_sleep` |
| Activity & step counts | ✅ Done | `ml/data/preprocess.py` — channel `steps_count` |
| Skin temperature | ✅ Done | `ml/data/preprocess.py` — channel `body_temperature_avg` |
| Respiratory measurements | ✅ Done | `ml/data/preprocess.py` — channel `S_COVID_BREATH` |
| Patient-reported fatigue, pain, cognitive | ✅ Done | `ml/data/preprocess.py` — channels `S_COVID_FATIGUE`, `S_COVID_PAIN`, `S_COVID_CONFUSION` |

### Self-Supervised Foundation Model & Features

| Feature | Status | Location |
|---|---|---|
| Self-supervised time-series model | ✅ Done | `ml/models/patch_tst.py` — PatchTST Masked Autoencoder (MAE) |
| Anomaly detection | ✅ Done | `ml/models/anomaly.py` — reconstruction-error based, patient-specific thresholds (μ + 3σ) |
| Personalized forecasting | ✅ Done | `ml/models/personalizer.py` — per-patient fine-tuning with Elastic Weight Consolidation (EWC) |
| Uncertainty estimation | ✅ Done | `ml/models/forecaster.py` — MC Dropout (p=0.3, 50 forward passes), used in `backend/app/services/inference.py` |
| Missing-data imputation | ✅ Done | `ml/data/imputation.py` — linear interpolation + forward fill + binary missingness channel |
| Interpretable risk factors | ✅ Done | `ml/explainability/shap_explainer.py` — SHAP GradientExplainer with global feature importance |
| Privacy-preserving federated training | ✅ Done | `ml/training/federated_sim.py` — DP-FedAvg with differential privacy noise injection |

**Section 1 is 100% complete.**

---

## Section 2 — Required Experiments & Report Readiness

### Metrics & Evaluation

| Requirement | Status | Location |
|---|---|---|
| AUROC | ✅ Done | `ml/evaluation/metrics.py`, results in `ml/experiments/outputs/formal_metrics.json` |
| PR-AUC | ✅ Done | `ml/evaluation/metrics.py`, results in `ml/experiments/outputs/formal_metrics.json` |
| Calibration (ECE, Brier, reliability diagrams) | ✅ Done | `ml/evaluation/calibration.py` — ECE, MCE, temperature scaling |
| Forecast horizon analysis (12h / 24h / 48h) | ✅ Done | `ml/evaluation/horizon_analysis.py` |
| False alarm rate | ✅ Done | `ml/evaluation/metrics.py` → `compute_far()`, reported in `ml/evaluation/statistical_results.json` |
| Subgroup performance | ✅ Done | `ml/evaluation/subgroup.py` — per-subgroup AUROC, PR-AUC, equity gap detection |

### Experiments

| Requirement | Status | Location |
|---|---|---|
| 5+ strong baselines | ✅ Done | `ml/experiments/evaluate_baselines.py` — LR, RF, XGBoost, 1D-CNN, LSTM, GRU vs PatchTST |
| Hyperparameter optimization | ✅ Done | `ml/training/optuna_tune.py` — Bayesian search via Optuna |
| Statistical testing, CIs, multiple seeds | ✅ Done | `ml/evaluation/statistical_testing.py` — 5 seeds (42, 123, 456, 789, 2026), confidence intervals |
| Noise experiments | ✅ Done | `ml/experiments/test_robustness.py` — HR Gaussian noise (σ = 0.5, 1.0, 2.0) |
| Missing data experiments | ✅ Done | `ml/experiments/test_robustness.py` — SpO2 dropouts (30%, 50%, 70%), multi-sensor missingness (10%, 25%, 50%) |
| Sensor failure experiments | ✅ Done | `ml/experiments/test_robustness.py` — continuous blackouts (2h, 4h, 8h) |
| Latency profiling | ✅ Done | `ml/experiments/profile_latency.py` — CPU + GPU (RTX 3070) latency, throughput by batch size |
| Memory profiling | ✅ Done | `ml/experiments/outputs/hardware_profile.json` — peak VRAM, model size (23 MB), parameter counts |
| Explainability | ✅ Done | `ml/explainability/shap_explainer.py` — SHAP values per channel |
| Privacy | ✅ Done | `ml/training/federated_sim.py` — differential privacy with configurable noise multiplier and gradient clipping |
| Reproducible source code & configs | ✅ Done | `ml/configs/default.yaml`, Hydra configs, `ml/experiments/run_all_experiments.py` orchestrator |

### NOT Implemented

| Requirement | Status | Notes |
|---|---|---|
| Full ablation studies | ❌ Missing | No script exists. Need to test: no pre-training, Post-LN vs Pre-LN, different mask ratios, no missingness channel, no frozen layers, shallow encoder. |
| Population-level vs personalized model comparison | ❌ Missing | `personalizer.py` exists but no experiment script runs it and compares against the population model. |
| Temporal external validation | ❌ Missing | No chronological train/test split experiment. Need to train on data before date X, test on data after date X. |
| Domain shift experiments | ❌ Missing | No experiment simulating data from a different clinical site or patient population. |
| Adversarial attacks | ❌ Missing | No FGSM or similar perturbation experiments. |
| Energy cost evaluation | ❌ Missing | Latency and memory are profiled, but no energy (Watt-hours) estimation exists. Can be addressed in the report text. |
| Communication cost evaluation | ❌ Missing | No measurement of bytes exchanged per federated learning round. Can be addressed in the report text. |
| Ethical analysis | ❌ Missing | No code or document addressing informed consent, bias, false-negative harm, GDPR/HIPAA. This is typically a report-only section. |

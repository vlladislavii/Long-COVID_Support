# Project Structure Explanation

This document provides a comprehensive overview of the repository's directory structure, explaining the purpose and contents of each folder. This system is designed for forecasting Post-Exertional Symptom Exacerbation in Long COVID patients.

## 📂 Root Directory

* **`backend/`**
  The Python FastAPI server that acts as the bridge between the mobile app and the machine learning models. 
  * `app/`: Contains the core API endpoints (`routers/`), database schemas (`models/`, `schemas/`), and ML inference logic (`services/inference.py`).
  * `data_simulation/`: Scripts used to artificially simulate real-time physiological data (gradual and sharp anomalies) for testing the system live.

* **`ml/`**
  The core Machine Learning and Data Science research environment. This is where the self-supervised time-series models are built and tested.
  * `checkpoints/`: Saved PyTorch model weights (e.g., `forecaster_best.pt`).
  * `configs/`: YAML configuration files used by the Hydra library to manage hyperparameters for different experiments.
  * `data/`: Scripts for building, imputing, ingesting, and preprocessing the wearable and patient-reported data.
  * `evaluation/`: Mathematical logic for calculating metrics (AUROC, PR-AUC, calibration), statistical significance, and subgroup performance.
  * `experiments/`: The orchestrator scripts for the required experimental suites (baselines, robustness, latency profiling, etc.). Contains the crucial `run_all_experiments.py`.
    * `outputs/`: Where the final evaluation results, JSON metrics, and PNG plots are saved after experiments finish.
  * `explainability/`: Scripts for SHAP feature importance analysis and model interpretability.
  * `models/`: The PyTorch neural network architectures (e.g., `patch_tst.py`, `forecaster.py`).
  * `training/`: The logic for pre-training, fine-tuning, Optuna hyperparameter tuning, and privacy-preserving federated learning (`federated_sim.py`).

* **`mobile/`**
  The patient-facing React Native (Expo) mobile application. 
  * `app/`: The UI screens and navigation layout (tabs for anomalies, insights, symptoms, etc.).
  * `components/`: Reusable UI widgets like charts and risk badges.
  * `hooks/` & `services/`: Logic for communicating with the `backend/` API and managing state.

* **`outputs/`** *(Ignored by Git)*
  A system-generated folder used by the Hydra library. It automatically stores timestamped backups of `config.yaml` files every time a script is run in the root directory. 

* **`util/`**
  Contains miscellaneous utility datasets, such as compressed CSV files (`user_health_data_per_minute.csv.gz`).

## 📄 Important Root Files
* **`START_COMMANDS.txt`**: Contains the terminal commands required to spin up the backend server, the mobile frontend, and the ML experiment suite.
* **`TASK_REQUIREMENTS.txt`**: The original project instructions and academic requirements checklist outlining the required experiments and system features.

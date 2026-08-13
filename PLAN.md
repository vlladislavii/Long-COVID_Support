# Personalized Self-Supervised Digital Phenotyping for Long COVID
`   








## Full Development Plan

---

> [!IMPORTANT]
> **Research framing**: The system is a **research and decision-support tool**, not an autonomous diagnostic system. All UI language and model outputs must reflect this.

---

## Technology Stack Summary

| Layer | Choice |
|---|---|
| Mobile App | React Native (Expo) |
| Backend API | FastAPI (Python) |
| ML Framework | PyTorch |
| Foundation Model Architecture | PatchTST-style Masked Autoencoder |
| Uncertainty Estimation | Monte Carlo (MC) Dropout |
| Interpretability | SHAP values + Attention heatmaps |
| Database | PostgreSQL + TimescaleDB |
| Deployment | Docker Compose (local) |
| Federated Learning | Flower (flwr) — FedAvg + Differential Privacy noise |

---

## Monorepo Structure

```
long-covid-platform/
│
├── mobile/                         # Expo React Native app
│   ├── app/                        # Expo Router screens
│   │   ├── (tabs)/
│   │   │   ├── index.tsx           # Dashboard / risk timeline
│   │   │   ├── symptoms.tsx        # Patient-reported symptom log
│   │   │   └── insights.tsx        # Interpretable risk factors
│   │   └── _layout.tsx
│   ├── components/
│   ├── hooks/
│   └── package.json
│
├── backend/                        # FastAPI service
│   ├── app/
│   │   ├── main.py
│   │   ├── routers/
│   │   │   ├── patients.py
│   │   │   ├── measurements.py
│   │   │   ├── predictions.py
│   │   │   └── symptoms.py
│   │   ├── models/                 # SQLAlchemy ORM models
│   │   ├── schemas/                # Pydantic schemas
│   │   ├── services/
│   │   │   ├── inference.py        # Loads PyTorch model, runs MC Dropout
│   │   │   └── shap_service.py     # SHAP computation
│   │   └── db.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── ml/                             # All training code
│   ├── data/
│   │   ├── preprocess.py           # Normalization, resampling, alignment
│   │   ├── imputation.py           # Missing-data imputation (mask + interpolate)
│   │   └── dataset.py              # PyTorch Dataset class
│   ├── models/
│   │   ├── patch_tst.py            # PatchTST Masked Autoencoder backbone
│   │   ├── forecaster.py           # Fine-tuned forecasting head (PEM risk)
│   │   ├── anomaly.py              # Reconstruction-error anomaly detector
│   │   └── personalizer.py         # Patient-specific fine-tuning wrapper
│   ├── training/
│   │   ├── pretrain.py             # Self-supervised pre-training loop
│   │   ├── finetune.py             # Supervised fine-tuning (PEM label)
│   │   └── federated_sim.py        # (Placeholder) Flower federated simulation
│   ├── evaluation/
│   │   ├── metrics.py              # AUROC, PR-AUC, ECE, FAR
│   │   ├── calibration.py          # Reliability diagrams
│   │   ├── horizon_analysis.py     # 12h / 24h / 48h forecast comparison
│   │   └── subgroup.py             # Subgroup performance breakdown
│   ├── explainability/
│   │   ├── shap_explainer.py
│   │   └── attention_viz.py
│   ├── configs/
│   │   └── default.yaml            # Hydra config (hyperparams, paths)
│   └── requirements.txt
│
├── db/
│   ├── migrations/                 # Alembic migrations
│   └── init.sql                    # TimescaleDB hypertable setup
│
└── docker-compose.yml
```

---

## Database Schema (TimescaleDB)

### `patients` table
```sql
id UUID PRIMARY KEY
age INT, sex TEXT, onset_date DATE, severity_cluster TEXT
created_at TIMESTAMPTZ
```

### `measurements` hypertable (partitioned by time)
```sql
time             TIMESTAMPTZ NOT NULL   -- TimescaleDB partition key
patient_id       UUID REFERENCES patients
heart_rate       FLOAT          -- bpm
hrv_rmssd        FLOAT          -- ms (RMSSD)
spo2             FLOAT          -- %
skin_temp        FLOAT          -- °C delta from baseline
resp_rate        FLOAT          -- breaths/min
steps            INT            -- step count per 5-min window
activity_level   FLOAT          -- MET-equivalent intensity (0–8 scale)
sleep_stage      TEXT           -- 'wake','light','deep','rem'
sleep_duration   FLOAT          -- hours
```

> **Gap fix**: `activity_level` is distinct from `steps`. Step count measures quantity; activity level (MET) measures exercise intensity — both required by the task.
> Index: `CREATE INDEX ON measurements (patient_id, time DESC);`

### `symptoms` table
```sql
id UUID PRIMARY KEY
patient_id  UUID
reported_at TIMESTAMPTZ
fatigue     INT    -- 0–10 Likert
pain        INT    -- 0–10
brain_fog   INT    -- 0–10
pem_event   BOOLEAN        -- ground truth label
notes       TEXT
```

### `predictions` table
```sql
id UUID PRIMARY KEY
patient_id  UUID
predicted_at  TIMESTAMPTZ
horizon_hours INT          -- 12, 24, or 48
risk_score    FLOAT        -- calibrated probability [0, 1]
uncertainty   FLOAT        -- MC Dropout std dev
model_version TEXT
shap_values   JSONB        -- per-feature attribution blob
```

---

## Phase 1 — Data Pipeline & Storage

**Goal**: Ingest and store multivariate physiological time-series ready for model consumption.

### 1.1 Preprocessing (`ml/data/preprocess.py`)
- **Resampling**: Align all signals to a common 1-minute grid (interpolation for higher-frequency signals like HR, downsampling for lower-frequency like sleep stages).
- **Normalization**: Per-patient Z-score normalization using a rolling 7-day baseline window (captures individual physiology, not population norms).
- **Feature engineering**: Compute HRV frequency-domain features (LF/HF ratio) from RMSSD, circadian disruption index from skin temperature slope.

### 1.2 Missing Data Imputation (`ml/data/imputation.py`)
Three-tier strategy:
1. **Short gaps (< 5 min)**: Linear interpolation.
2. **Medium gaps (5–60 min)**: Learned imputation — the Masked Autoencoder backbone is explicitly trained to reconstruct masked patches, so missing inputs are treated identically to training-time masks (no separate model needed).
3. **Long gaps (> 60 min)**: Mark as missing with a binary missingness indicator channel concatenated to the input.

### 1.3 Dataset class (`ml/data/dataset.py`)
- Sliding window of **24 hours** of multivariate input, downsampled to 288 steps of 5-min resolution.
- **13 input channels**:

| # | Channel | Source |
|---|---|---|
| 1 | `heart_rate` | Wearable |
| 2 | `hrv_rmssd` | Wearable |
| 3 | `spo2` | Wearable |
| 4 | `skin_temp` | Wearable |
| 5 | `resp_rate` | Wearable |
| 6 | `steps` | Wearable |
| 7 | `activity_level` | Wearable (MET) |
| 8 | `sleep_stage` (encoded) | Wearable |
| 9 | `sleep_duration` | Wearable |
| 10 | `fatigue_lag1d` | Patient-reported (previous day) |
| 11 | `pain_lag1d` | Patient-reported (previous day) |
| 12 | `brain_fog_lag1d` | Patient-reported (previous day) |
| 13 | `missingness_mask` | Derived (binary indicator) |

> **Gap fix**: Channels 10–12 include patient-reported fatigue, pain, and cognitive (brain fog) scores as **lagged inputs** (previous day's values, forward-filled into the 5-min grid). The task requires using these as platform inputs, not only as prediction labels.

- **Label**: binary PEM event within the next 12 / 24 / 48 hours (three prediction targets).
- Stratified split: **70% pre-train, 15% fine-tune, 15% held-out temporal validation** (chronologically ordered, no data leakage).

---

## Phase 2 — Self-Supervised Foundation Model

**Goal**: Pre-train a model that learns each patient's normal physiological baseline without PEM labels.

### 2.1 Architecture: PatchTST Masked Autoencoder (`ml/models/patch_tst.py`)

```
Input: [B, T=288, C=13]   (batch × time steps × channels)
  ↓
Patch Embedding
  - Divide T into non-overlapping patches of size P=12 (≈ 1 hour)
  - Linear projection to embedding dim D=128
  - Positional encoding (learnable)
  ↓
Random Masking
  - Mask ratio 75% of patches (standard MAE setting)
  ↓
Transformer Encoder (L=6 layers, H=8 heads, D=128)
  - Channel-independent (each channel processed separately, then cross-channel attention)
  ↓
Decoder (L=2 layers) → Reconstructed masked patches
  ↓
Loss: MSE on masked patches only
```

**Key design choices**:
- **Channel-independent patching** (as in PatchTST) prevents spurious cross-channel shortcuts, improving generalization.
- **Personalization**: After population pre-training, fine-tune the last 2 Transformer layers per patient using their individual data (few-shot personal adaptation).

### 2.2 Self-Supervised Pre-training (`ml/training/pretrain.py`)
- **Optimizer**: AdamW, lr=1e-3, cosine decay with warmup (5 epochs).
- **Batch size**: 64 windows.
- **Epochs**: 100 pre-training epochs on pooled patient data (population-level baseline).
- **Checkpointing**: Save best model by validation reconstruction loss.

### 2.3 Anomaly Detection (`ml/models/anomaly.py`)
- **Method**: Reconstruction error per time step from the pre-trained MAE.
- **Anomaly score**: Patient-specific threshold = μ + 3σ of reconstruction error on their personal baseline window (first 14 days).
- **Output**: Binary anomaly flag + continuous anomaly score per hour.

---

## Phase 2b — Privacy-Preserving Federated Training (`ml/training/federated_sim.py`)

**Goal**: Satisfy the task requirement for privacy-preserving federated training using simulated patient nodes.

> **Gap fix**: The original plan marked federated learning as "not in scope". It is now fully specified below.

### Federated Setup
- **Framework**: [Flower (flwr)](https://flower.dev/) — the leading PyTorch-compatible federated learning library.
- **Strategy**: `FedAvg` (Federated Averaging) — each simulated patient node trains locally, only model weight updates (gradients) are shared with the central aggregator, never raw data.
- **Simulated nodes**: Each patient's data partition acts as an independent client node.
- **Rounds**: 50 federated rounds; 10 local epochs per round per client.

### Privacy Mechanism
- **Differential Privacy (DP)**: Apply Gaussian noise to each client's weight updates before transmission via `flwr`'s built-in `DifferentialPrivacyClientSideAdaptiveClipping` wrapper.
  - Noise multiplier σ = 1.0 (tunable).
  - Clipping norm L2 = 1.0 (limits gradient sensitivity).
- **Privacy budget**: Track (ε, δ)-DP budget using the Rényi accountant from `opacus` or `autodp`.
- **No raw data leaves the client**: only DP-noised model deltas are transmitted — satisfies the task's privacy-preserving requirement.

### Training Flow
```
Central server: initialise PatchTST backbone weights
  ↓
Broadcast weights to all N patient nodes
  ↓  (each round)
Each node:
  - Load local patient data partition
  - Train for 10 local epochs (MAE reconstruction loss)
  - Clip gradients (L2 norm)
  - Add Gaussian DP noise
  - Send ΔW to server
  ↓
Server: FedAvg aggregate → new global weights
  ↓
Repeat for 50 rounds → converged federated backbone
  ↓
Personalised fine-tuning proceeds on top of federated backbone (Phase 3)
```

### Files
- `ml/training/federated_sim.py` — Flower server + client definitions, FedAvg strategy, DP wrappers.
- `ml/training/federated_eval.py` — evaluate global model after each round on held-out validation set.

---

## Phase 3 — Forecasting Head & Personalization

**Goal**: Add a supervised classification head on top of the frozen (or partially unfrozen) backbone to predict PEM risk.

### 3.1 Forecasting Head (`ml/models/forecaster.py`)

```
Backbone encoder output: [B, N_visible_patches, D]   (from federated-trained backbone)
  ↓
Mean pooling across patch dimension → [B, D]
  ↓
FC(D → 64) → ReLU → Dropout(p=0.3)   ← MC Dropout applied HERE
  ↓
FC(64 → 3)                            ← 3 outputs: 12h / 24h / 48h risk
  ↓
Sigmoid → [B, 3] risk scores ∈ [0, 1]
```

### 3.2 Uncertainty Estimation — Monte Carlo Dropout
- During inference, keep Dropout **active** and run **N=50 forward passes**.
- **Risk score**: mean of 50 pass outputs.
- **Uncertainty**: std dev of 50 pass outputs.
- **Calibration**: Post-hoc Platt scaling (temperature scaling) to ensure probabilities match empirical event rates.

### 3.3 Personalized Fine-Tuning (`ml/models/personalizer.py`)
- Freeze the first 4 Transformer layers (population knowledge).
- Fine-tune layers 5–6 + the forecasting head on patient-specific labelled windows.
- **Continual learning**: Update personal weights weekly as new data arrives, using Elastic Weight Consolidation (EWC) to prevent catastrophic forgetting of population priors.

### 3.4 Fine-tuning Training Loop (`ml/training/finetune.py`)
- **Loss**: Binary cross-entropy with class weighting (PEM events are rare, ~5–15% of windows).
- **Optimizer**: AdamW, lr=1e-4, lower than pre-training.
- **Early stopping**: Patience=10 on validation PR-AUC.

---

## Phase 4 — Backend API (FastAPI)

**Goal**: Serve model predictions, store data, expose a clean REST API for the mobile app.

### Endpoints

| Method | Route | Description |
|---|---|---|
| `POST` | `/patients/` | Register a new patient |
| `POST` | `/measurements/` | Ingest a batch of time-series readings |
| `GET` | `/measurements/{patient_id}` | Retrieve time-series (with date filters) |
| `POST` | `/symptoms/` | Log a patient-reported symptom event |
| `GET` | `/predictions/{patient_id}` | Get latest risk scores (12/24/48h) |
| `POST` | `/predictions/run/{patient_id}` | Trigger on-demand inference |
| `GET` | `/predictions/{patient_id}/shap` | Get SHAP feature attributions |
| `GET` | `/patients/{patient_id}/anomalies` | List detected anomaly events |
| `GET` | `/health` | Health check |

### Inference Service (`backend/app/services/inference.py`)
1. Load pre-trained + fine-tuned patient model from disk (or model registry).
2. Retrieve last 24h of measurements from TimescaleDB.
3. Run preprocessing pipeline (same transforms as training — no train/test leakage).
4. Run MC Dropout (N=50) → mean risk + uncertainty.
5. Run temperature scaling calibration.
6. Return `PredictionSchema` with `risk_12h`, `risk_24h`, `risk_48h`, `uncertainty`, `shap_values`.

### SHAP Service (`backend/app/services/shap_service.py`)
- Use `shap.DeepExplainer` on the forecasting head.
- Compute per-channel, per-time-step attributions.
- Aggregate to per-signal importance (HR, HRV, SpO2, etc.) for display.
- Cache SHAP values in the `predictions.shap_values` JSONB column.

---

## Phase 5 — Mobile App (Expo React Native)

**Goal**: Patient-facing app that displays risk forecasts, symptom logging, and interpretable insights.

### Screens

#### 1. Dashboard (`app/(tabs)/index.tsx`)
- **Risk Timeline**: A line chart (Victory Native / Recharts-RN) showing 48h risk forecast with uncertainty band (shaded area = ±1 std).
- **Current Status Card**: Color-coded risk badge (green / amber / red) with the 12h risk score.
- **Anomaly Alerts**: Inline notification when an anomaly is detected ("Your HRV dropped significantly today").
- **Disclaimer banner**: "This tool is for research purposes only. Consult your healthcare provider."

#### 2. Symptom Log (`app/(tabs)/symptoms.tsx`)
- Daily questionnaire: fatigue / pain / brain fog (0–10 sliders).
- PEM event toggle ("I am experiencing a crash today").
- Submits to `POST /symptoms/`.

#### 3. Insights (`app/(tabs)/insights.tsx`)
- **SHAP Bar Chart**: Horizontal bars showing which signals contributed most to today's risk (e.g. "HRV ↑ 34%, Sleep ↑ 28%, SpO2 ↑ 15%").
- **Attention Heatmap**: Visual heatmap of Transformer attention weights over the last 24h timeline (which hours mattered most).
- **Personal Baseline**: Show patient's rolling 7-day normal ranges vs. current values.

### API Communication
- Axios for HTTP requests.
- Tanstack Query (React Query) for caching and background refetching.
- AsyncStorage for offline patient ID persistence.

---

## Phase 6 — Evaluation Experiments

**Goal**: Address the research question and satisfy all required experiments from the task.
All 7 experiments below are **fully in scope**.

---

### Experiment 1 — Population vs. Personalised Model Comparison (`ml/evaluation/metrics.py`)

| | Population Model | Personalised Model |
|---|---|---|
| Training | All patients pooled, shared head | Per-patient fine-tuned head, shared backbone |
| Inference | Same weights for everyone | Patient-specific checkpoint loaded |
| Expected result | Lower AUROC, worse calibration | Higher AUROC, better calibration, lower FAR |

- Run both model variants on the **same held-out test set** for a fair comparison.
- Report Δ AUROC, Δ PR-AUC, and Δ ECE between the two.

---

### Experiment 2 — Temporal External Validation
- Train on first **80%** of each patient's timeline (chronologically ordered).
- Validate on final **20%** — strict temporal holdout, **no shuffling**.
- This simulates real prospective deployment: the model has never seen "the future".
- Report all metrics below on this temporally-held-out split only.

---

### Experiment 3 — Forecast Horizon Analysis (`ml/evaluation/horizon_analysis.py`)
- Evaluate performance **separately** for each prediction target: **12 h, 24 h, 48 h**.
- Metrics reported per horizon: AUROC, PR-AUC, FAR, Sensitivity @ 80% specificity.
- Produce an **AUROC vs. horizon** plot — expected degradation with longer horizons answers the core research question:
  > *"Can the system forecast PEM 12–48 hours before the patient reports it?"*

---

### Experiment 4 — Primary Classification Metrics (`ml/evaluation/metrics.py`)
- **AUROC** — overall discrimination; threshold-independent.
- **PR-AUC** — precision–recall area; more informative than AUROC for rare PEM events (~5–15% prevalence).
- **False Alarm Rate (FAR)** — 1 − Specificity at the chosen operating threshold; directly measures alert fatigue.
- **Precision @ fixed Recall (80%)** — answers: "of all alarms fired, how many are real?"
- **Sensitivity @ fixed Specificity (80%)** — clinically interpretable operating point.
- All metrics computed with **95% confidence intervals** via bootstrap (n=1000).

---

### Experiment 5 — Calibration Analysis (`ml/evaluation/calibration.py`)
- **Expected Calibration Error (ECE)**: bins predicted probabilities into 10 buckets; measures gap between mean confidence and observed event rate.
- **Reliability diagram** (calibration curve): visual check — a perfectly calibrated model lies on the diagonal.
- Report ECE **before** and **after** temperature scaling to demonstrate calibration improvement.
- Also report **Maximum Calibration Error (MCE)** — worst-case bucket gap.

---

### Experiment 6 — Subgroup Analysis (`ml/evaluation/subgroup.py`)
- Stratify the test set by:
  - **Severity cluster**: mild / moderate / severe (derived from symptom burden at enrollment).
  - **Sex**: male / female.
  - **Time since Long-COVID onset**: < 6 months / 6–18 months / > 18 months.
- Report AUROC, PR-AUC, and FAR per subgroup in a summary table.
- Highlight any **equity gaps** — subgroups where performance meaningfully lags the overall model.

---

### Experiment 7 — Per-Patient SHAP Feature Importance (`ml/explainability/shap_explainer.py`)
- Compute SHAP values for every test-set prediction using `shap.DeepExplainer` on the forecasting head.
- **Global ranking**: aggregate mean |SHAP| across all patients → ranked bar chart of the 10 input signals.
- **Per-patient ranking**: store individual SHAP vectors; surface the top-3 contributing features in the mobile Insights screen.
- **Temporal attribution**: SHAP over time — which hours in the 24 h window contributed most to the alert?
- **Comparison across risk levels**: do high-risk predictions rely on different features than low-risk ones? (stratify SHAP distributions by predicted risk quartile).

---

## Phase 7 — Docker Compose Deployment

```yaml
# docker-compose.yml (sketch)
services:
  db:
    image: timescale/timescaledb:latest-pg16
    environment:
      POSTGRES_DB: longcovid
      POSTGRES_USER: ...
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./db/init.sql:/docker-entrypoint-initdb.d/init.sql

  backend:
    build: ./backend
    ports: ["8000:8000"]
    depends_on: [db]
    volumes:
      - ./ml/checkpoints:/checkpoints   # Trained model weights

  alembic:
    build: ./backend
    command: alembic upgrade head
    depends_on: [db]
```

> The **mobile app** runs locally via `npx expo start` (Expo Go / dev build). No containerisation needed during development.

---

## Development Phases & Timeline

```mermaid
gantt
    title Long-COVID Platform — Development Timeline
    dateFormat  YYYY-MM-DD
    section Phase 1 — Data
    DB schema & TimescaleDB setup     :p1a, 2026-08-14, 3d
    Preprocessing & imputation pipeline :p1b, after p1a, 4d
    PyTorch Dataset class             :p1c, after p1b, 2d

    section Phase 2 — Foundation Model
    PatchTST MAE backbone             :p2a, after p1c, 5d
    Self-supervised pre-training       :p2b, after p2a, 3d
    Anomaly detector                  :p2c, after p2b, 2d

    section Phase 3 — Forecasting
    Forecasting head + MC Dropout     :p3a, after p2c, 3d
    Personalised fine-tuning          :p3b, after p3a, 3d
    SHAP + attention explainability   :p3c, after p3b, 3d

    section Phase 4 — Backend
    FastAPI routes + DB integration   :p4a, after p1c, 5d
    Inference service                 :p4b, after p3c, 3d
    Docker Compose setup              :p4c, after p4b, 2d

    section Phase 5 — Mobile
    Expo project scaffold + nav       :p5a, after p4a, 2d
    Dashboard + risk chart            :p5b, after p5a, 4d
    Symptom log + Insights screen     :p5c, after p5b, 3d

    section Phase 6 — Evaluation
    Metrics & calibration scripts     :p6a, after p3c, 3d
    Population vs personalised exp    :p6b, after p6a, 2d
    Horizon & subgroup analysis       :p6c, after p6b, 2d
```

---

## Key Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Class imbalance (PEM events rare) | Weighted BCE loss + PR-AUC as primary metric |
| Overfitting on small per-patient datasets | Frozen backbone + EWC regularisation |
| Data leakage across time | Strict chronological train/test split |
| Overconfident model probabilities | Post-hoc temperature scaling calibration |
| Interpretability mismatch (SHAP on Transformer) | Use `shap.DeepExplainer` on the linear head; attention maps for the backbone |
| Missing data in real/simulated signals | Three-tier imputation + missingness indicator channel |

---

## Deliverables

- [ ] `ml/` — Fully trained PatchTST MAE + personalised forecasting model with checkpoints
- [ ] `backend/` — FastAPI service with all endpoints, inference + SHAP
- [ ] `mobile/` — Expo RN app with Dashboard, Symptom Log, Insights
- [ ] `db/` — TimescaleDB schema + Alembic migrations
- [ ] `docker-compose.yml` — One-command local stack launch
- [ ] `ml/evaluation/` — All experiment scripts (AUROC, PR-AUC, ECE, horizon, subgroup)
- [ ] Research report appendix — calibration curves, SHAP plots, horizon analysis charts

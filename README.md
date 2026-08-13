# Long-COVID Digital Phenotyping Platform

> **Research & Decision-Support Tool** — Not an autonomous diagnostic system.

A personalized self-supervised digital phenotyping platform for forecasting Post-Exertional Malaise (PEM) in Long COVID patients, 12–48 hours before onset.

---

## Architecture

```
long-covid-platform/
├── mobile/      # Expo React Native patient app
├── backend/     # FastAPI REST API + inference service
├── ml/          # PyTorch training: PatchTST MAE + federated learning
├── db/          # TimescaleDB schema + Alembic migrations
└── docker-compose.yml
```

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.11+
- Node.js 20+ & npm

### 1. Start the database + backend
```bash
docker compose up -d
```

### 2. Run DB migrations
```bash
docker compose run --rm alembic
```

### 3. Train the model (requires dataset)
```bash
cd ml
pip install -r requirements.txt
python training/pretrain.py          # Self-supervised pre-training
python training/finetune.py          # Supervised PEM forecasting
python training/federated_sim.py     # Federated training simulation
```

### 4. Start the mobile app
```bash
cd mobile
npm install
npx expo start
```

---

## Research Question
> Can the system forecast symptom deterioration or post-exertional malaise **12–48 hours** before the patient reports it?

## Tech Stack
| Layer | Technology |
|---|---|
| Mobile | Expo React Native |
| Backend | FastAPI + Python 3.11 |
| ML | PyTorch · PatchTST MAE |
| Database | PostgreSQL 16 + TimescaleDB |
| Federated Learning | Flower (flwr) + Differential Privacy |
| Uncertainty | Monte Carlo Dropout |
| Interpretability | SHAP + Attention heatmaps |
| Deployment | Docker Compose |

## Evaluation Metrics
AUROC · PR-AUC · Calibration (ECE) · Forecast Horizon · False Alarm Rate · Subgroup Analysis · SHAP Feature Importance

---

*University project — UPB*

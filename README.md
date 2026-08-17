 s# Long-COVID Digital Phenotyping Platform

> **Research & Decision-Support Tool** — Not an autonomous diagnostic system.

A personalized self-supervised digital phenotyping platform for forecasting Post-Exertional Malaise (PEM) in Long COVID patients, 12–48 hours before onset.

---

## Architecture

```
long-covid-platform/
├── mobile/      # Expo React Native patient app
├── backend/     # FastAPI REST API + inference service
├── ml/          # PyTorch training: PatchTST MAE + federated learning
└── db/          # PostgreSQL schema
```

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+ & npm
- Free Supabase Account (for PostgreSQL database)

### 1. Database Setup
Run the SQL from `db/init.sql` directly in your Supabase SQL Editor.
Add your Supabase connection string to `backend/.env` (e.g. `DATABASE_URL=postgresql+asyncpg://...`).

### 2. Start the Backend & Seed Data
```bash
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python scripts/seed_db.py            # Populate DB with dummy data
uvicorn app.main:app --reload        # Start FastAPI on port 8000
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
| Database | Supabase PostgreSQL |
| Federated Learning | Flower (flwr) + Differential Privacy |
| Uncertainty | Monte Carlo Dropout |
| Interpretability | SHAP + Attention heatmaps |

## Evaluation Metrics
AUROC · PR-AUC · Calibration (ECE) · Forecast Horizon · False Alarm Rate · Subgroup Analysis · SHAP Feature Importance

---

*University project — UPB*

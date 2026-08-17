# Long-COVID Platform — Frontend Specification

This document details the architecture, UX/UI features, and API interactions for the Mobile Application (Phase 5 of `PLAN.md`).

---

## 1. Tech Stack
- **Framework**: React Native (via Expo)
- **Routing**: Expo Router (file-based routing)
- **API Communication**: Axios + Tanstack Query (React Query)
- **Charts & Visualisation**: Victory Native / Recharts-RN
- **Styling**: Tailwind CSS (NativeWind) or standard StyleSheet
- **State Management**: React Context (for global patient ID/auth), React Query (for server state)

---

## 2. Core Architecture & Folder Structure

```
mobile/
├── app/                        # Expo Router screens
│   ├── (tabs)/                 # Bottom Tab Navigator
│   │   ├── index.tsx           # Dashboard / Risk Timeline
│   │   ├── symptoms.tsx        # Daily Symptom Log
│   │   └── insights.tsx        # Explainable AI (SHAP / Baselines)
│   └── _layout.tsx             # Root layout and context providers
├── components/                 # Reusable UI components
│   ├── RiskBadge.tsx
│   ├── ForecastChart.tsx
│   ├── SymptomSlider.tsx
│   └── AnomalyAlert.tsx
├── hooks/                      # Custom hooks for API communication
│   ├── usePredictions.ts       
│   ├── useSymptoms.ts          
│   └── useAnomalies.ts         
└── services/                   
    └── api.ts                  # Axios instance and base URL config
```

---

## 3. Screen Specifications & API Connections

### 📱 3.1 Dashboard (Home Screen)
**Path**: `app/(tabs)/index.tsx`
**Purpose**: Provide an immediate, at-a-glance view of the patient's PEM crash risk over the next 48 hours.

**Key UI Elements**:
1.  **Current Status Badge**: A highly visible, color-coded badge.
    - 🟢 Low Risk (< 30%)
    - 🟡 Elevated Risk (30% - 70%)
    - 🔴 High Risk (> 70%)
2.  **Forecast Timeline Chart**: A line chart mapping the risk across 12h, 24h, and 48h horizons. 
    - *Crucial*: Must include a shaded "uncertainty band" derived from the MC Dropout `uncertainty` score. If the band is wide, it visually signals to the patient that the AI is unsure.
3.  **Anomaly Alerts List**: A conditionally rendered list of recent physiological anomalies.

**Required API Calls**:
- `GET /predictions/{patient_id}`
  - *Returns*: Array of recent predictions (risk_12h, risk_24h, risk_48h, uncertainty).
- `GET /patients/{patient_id}/anomalies`
  - *Returns*: List of sudden physiological drops/spikes (e.g. "HRV dropped significantly").
- `POST /predictions/run/{patient_id}` (Triggered via "Pull-to-Refresh")
  - *Action*: Forces the backend to fetch the latest watch data, run a fresh inference, and return the new prediction immediately.

---

### 📝 3.2 Daily Symptom Log
**Path**: `app/(tabs)/symptoms.tsx`
**Purpose**: Allow the patient to actively log their subjective feelings, providing the "ground truth" labels needed to train the AI model.

**Key UI Elements**:
1.  **Symptom Sliders**: Three visual sliders (0 to 10 scale).
    - *Fatigue* (0: Energized, 10: Exhausted)
    - *Pain* (0: No pain, 10: Severe pain)
    - *Brain Fog* (0: Clear headed, 10: Cannot concentrate)
2.  **The "Crash" Toggle**: A prominent, distinct switch labeled: *"I am currently experiencing a Post-Exertional Malaise (PEM) crash."*
3.  **Notes Textbox**: Optional text input for qualitative context.
4.  **Submit Button**: A clear call-to-action that saves the log and returns the user to the Dashboard.

**Required API Calls**:
- `POST /symptoms/`
  - *Payload*: `{ patient_id, fatigue, pain, brain_fog, pem_event, notes }`
  - *Action*: Saves the patient-reported outcome into the database.

---

### 🧠 3.3 Insights & Explainability
**Path**: `app/(tabs)/insights.tsx`
**Purpose**: Demystify the AI's predictions so the user trusts the platform as a decision-support tool.

**Key UI Elements**:
1.  **SHAP Feature Importance Chart**: A horizontal bar chart explaining *why* the risk is elevated today.
    - Example rendering: "HRV (↑ 34% contribution)", "Sleep (↑ 28% contribution)".
    - Visualizes the `shap_values` dictionary returned by the backend.
2.  **Personal Baseline Comparison**: 
    - Shows the patient's current smartwatch readings (e.g., today's resting Heart Rate = 85 bpm) vs their rolling 7-day normal range (e.g., 60-70 bpm).
    - Highlights *why* the AI might be flagging an anomaly.

**Required API Calls**:
- `GET /predictions/{patient_id}/shap`
  - *Returns*: A dictionary of the latest feature contributions.
- `GET /measurements/{patient_id}` (Optional/Future scope)
  - *Returns*: Raw historical measurements to plot the patient's baseline ranges.

---

## 4. UX Guidelines & Guardrails
- **No Diagnostic Language**: The UI must never use words like "Diagnosis" or "Treatment". It is a *forecast* and *risk assessment*.
- **Calming Design**: Use soft color palettes (pastels, muted tones). High-risk alerts should be clear but not overly alarming (avoid aggressive flashing reds).
- **Offline Resilience**: Use React Query to cache the last known prediction so the dashboard loads instantly even if the user opens the app without internet access.

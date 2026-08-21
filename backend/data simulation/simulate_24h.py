"""
Simulate 24 hours of wearable data for a patient and POST it to the API.

Generates 288 rows (one per 5 minutes) with realistic Welltory-style values:
  - Heart Rate, HRV (RMSSD), SpO2, Sleep, Steps, Body Temperature
  - COVID symptom surveys (Breath, Fatigue, Pain, Confusion)

Usage:
    python "backend/data simulation/simulate_24h.py"
"""

import requests
import random
import math
from datetime import datetime, timedelta, timezone

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"
PATIENT_ID = "50c9fd52-92ce-4f9e-a38a-03e1189be74e"

# ── Realistic value generators ────────────────────────────────────────────────

def generate_heart_rate(hour: int) -> int:
    """Circadian rhythm: lower at night (55-65), higher during day (65-90)."""
    if 0 <= hour < 6:
        return random.randint(52, 65)
    elif 6 <= hour < 9:
        return random.randint(65, 80)
    elif 9 <= hour < 18:
        return random.randint(68, 95)
    elif 18 <= hour < 22:
        return random.randint(62, 82)
    else:
        return random.randint(55, 68)


def generate_rmssd(hr: int) -> float:
    """HRV inversely correlates with HR. Higher HR = lower HRV."""
    base = max(10, 120 - hr) + random.uniform(-8, 8)
    return round(base, 3)


def generate_spo2() -> float:
    """SpO2 stays around 0.95-0.99 for most people."""
    return round(random.uniform(0.95, 0.99), 2)


def generate_steps(hour: int) -> int:
    """Steps only happen during waking hours, peak mid-day."""
    if 0 <= hour < 7 or hour >= 23:
        return 0
    elif 7 <= hour < 9:
        return random.randint(0, 15)
    elif 9 <= hour < 18:
        return random.randint(0, 40)
    else:
        return random.randint(0, 20)


def generate_body_temp(hour: int) -> float:
    """Body temp follows a circadian cycle: lowest ~4AM, highest ~6PM."""
    base = 36.5 + 0.3 * math.sin((hour - 4) * math.pi / 12)
    return round(base + random.uniform(-0.15, 0.15), 1)


def generate_sleep(hour: int) -> int:
    """Sleep quality: only reported once per day (morning). 0 = average."""
    return random.choice([-1, 0, 0, 1])


def generate_survey() -> dict:
    """COVID symptom surveys: mostly mild (1-2), occasionally moderate (3-4)."""
    return {
        "s_covid_breath":    random.choices([1, 2, 3, 4], weights=[50, 30, 15, 5])[0],
        "s_covid_fatigue":   random.choices([1, 2, 3, 4, 5], weights=[40, 25, 20, 10, 5])[0],
        "s_covid_pain":      random.choices([1, 2, 3, 4], weights=[50, 30, 15, 5])[0],
        "s_covid_confusion": random.choices([1, 2, 3], weights=[60, 30, 10])[0],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Generating 24h of simulated data for patient {PATIENT_ID}...")

    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=24)

    # Delete old measurements for this patient first
    print("Clearing old measurements...")
    try:
        resp = requests.delete(f"{API_BASE}/measurements/{PATIENT_ID}")
        print(f"  DELETE /measurements/{PATIENT_ID} -> {resp.status_code}")
    except Exception:
        print("  (No delete endpoint or server not running, skipping)")

    # Generate 288 rows (24h * 12 per hour)
    measurements = []
    survey = generate_survey()  # Surveys only change once per day

    for i in range(288):
        t = start + timedelta(minutes=i * 5)
        hour = t.hour

        hr = generate_heart_rate(hour)
        row = {
            "time": t.isoformat(),
            "heart_rate": hr,
            "rmssd": generate_rmssd(hr),
            "average_spo2_value": generate_spo2(),
            "how_sleep": generate_sleep(hour),
            "steps_count": generate_steps(hour),
            "body_temperature_avg": generate_body_temp(hour),
            **survey,
        }
        measurements.append(row)

    # POST batch to API
    payload = {
        "patient_id": PATIENT_ID,
        "measurements": measurements,
    }

    print(f"POSTing {len(measurements)} measurements to {API_BASE}/measurements/ ...")
    resp = requests.post(f"{API_BASE}/measurements/", json=payload)
    print(f"  Status: {resp.status_code}")

    if resp.status_code == 201:
        print(f"  Successfully inserted {len(measurements)} rows!")

        # Now trigger a prediction
        print(f"\nTriggering prediction for patient {PATIENT_ID}...")
        pred_resp = requests.post(f"{API_BASE}/predictions/run/{PATIENT_ID}")
        print(f"  Status: {pred_resp.status_code}")
        if pred_resp.status_code == 201:
            result = pred_resp.json()
            print(f"\n{'='*50}")
            print(f"  PEM CRASH FORECAST")
            print(f"{'='*50}")
            print(f"  12-Hour Risk : {result['risk_12h'] * 100:.1f}%")
            print(f"  24-Hour Risk : {result['risk_24h'] * 100:.1f}%")
            print(f"  48-Hour Risk : {result['risk_48h'] * 100:.1f}%")
            print(f"  Uncertainty  : {result['uncertainty']:.4f}")
            print(f"  Model        : {result['model_version']}")
            if result.get("shap_values"):
                print(f"\n  Top Risk Factors:")
                sorted_shap = sorted(result["shap_values"].items(), key=lambda x: x[1], reverse=True)[:5]
                for name, val in sorted_shap:
                    print(f"    {name}: {val:.4f}")
        else:
            print(f"  Error: {pred_resp.text}")
    else:
        print(f"  Error: {resp.text}")


if __name__ == "__main__":
    main()

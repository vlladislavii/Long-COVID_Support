"""
Advanced Scenario Simulator (Full 24-Hour Windows).

A Neural Network analyzing a 24-hour window (288 steps) won't drastically 
change its prediction based on just 5 minutes of new data. 

To properly demonstrate the AI's capabilities, this script generates entirely 
distinct 24-hour timelines for each clinical scenario, allowing the AI to 
evaluate massive physiological shifts.

Usage:
    python "backend/data simulation/simulate_realtime.py"
"""

import requests
import random
import time
from datetime import datetime, timedelta, timezone

API_BASE = "http://localhost:8000"
PATIENT_ID = "9c6a2fa2-3b05-4e29-9b83-55545b583346"

def get_or_create_patient():
    print(f"[*] Using specific patient ID: {PATIENT_ID}")
    return

def clear_db():
    try:
        requests.delete(f"{API_BASE}/measurements/{PATIENT_ID}")
    except:
        pass

def generate_chunk(start_time: datetime, num_rows: int, severity_ratio: float) -> list:
    """Generates a chunk of rows with a specific severity ratio (0.0 = healthy, 1.0 = crash)"""
    rows = []
    for i in range(num_rows):
        t = start_time + timedelta(minutes=i * 5)
        
        # Interpolate between healthy population mean and crash baseline
        hr_base = 71.5 + (40 * severity_ratio)
        rmssd_base = 36.3 - (26.0 * severity_ratio)
        spo2_base = 0.97 - (0.06 * severity_ratio)
        steps_base = 5.3 * (1.0 - severity_ratio)
        
        rows.append({
            "time": t.isoformat(),
            "heart_rate": int(hr_base + random.uniform(-3, 3)),
            "rmssd": max(5.0, rmssd_base + random.uniform(-3, 3)),
            "average_spo2_value": round(max(0.90, spo2_base + random.uniform(-0.01, 0.01)), 2),
            "how_sleep": int(-3 * severity_ratio),
            "steps_count": int(max(0, steps_base + random.uniform(-2, 2))),
            "body_temperature_avg": round(36.6 + (1.5 * severity_ratio) + random.uniform(-0.1, 0.1), 1),
            "s_covid_breath": int(1 + (4 * severity_ratio)),
            "s_covid_fatigue": int(1 + (5 * severity_ratio)),
            "s_covid_pain": int(1 + (4 * severity_ratio)),
            "s_covid_confusion": int(1 + (3 * severity_ratio)),
        })
    return rows

def main():
    try:
        get_or_create_patient()
        
        while True:
            print("\n" + "="*75)
            print(" SCENARIO: GRADUAL PEM CRASH PROGRESSION")
            print("="*75)
            clear_db()
            
            now = datetime.now(timezone.utc)
            current_time = now - timedelta(hours=24)
            
            # Step 1: Baseline 24 hours of healthy data
            print("  [*] Injecting initial 24 hours of HEALTHY baseline data...")
            baseline = generate_chunk(current_time, 288, 0.0)
            requests.post(f"{API_BASE}/measurements/", json={"patient_id": PATIENT_ID, "measurements": baseline})
            current_time += timedelta(minutes=288 * 5)
            
            # Initial prediction
            resp = requests.post(f"{API_BASE}/predictions/run/{PATIENT_ID}").json()
            print(f"  -> Baseline 24-Hour Risk: {resp['risk_24h']*100:.1f}%\n")
            time.sleep(3)
            
            # Step 2: Gradually worsen over 24 iterations (1 hour of data each iteration)
            for step in range(1, 25):
                severity = step / 24.0 # Goes from 0.04 to 1.0
                print(f"  [Step {step}/24] Simulating 1 hour of telemetry (Severity: {severity*100:.0f}%)")
                
                chunk = generate_chunk(current_time, 12, severity)
                requests.post(f"{API_BASE}/measurements/", json={"patient_id": PATIENT_ID, "measurements": chunk})
                current_time += timedelta(minutes=12 * 5)
                
                resp = requests.post(f"{API_BASE}/predictions/run/{PATIENT_ID}")
                if resp.status_code == 201:
                    r = resp.json()
                    print(f"    => Updated 24-Hour Risk : {r['risk_24h']*100:.1f}%")
                    if r.get('shap_values') and severity > 0.5:
                        top = sorted(r['shap_values'].items(), key=lambda x: x[1], reverse=True)[0]
                        print(f"    => Top Warning Sign: {top[0]}")
                time.sleep(10)
                
            print("\n  [!] Patient has reached full PEM crash state.")
            print("  Restarting simulation in 15 seconds...\n")
            time.sleep(15)

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

import asyncio
import json
import urllib.request
import urllib.error
import uuid
from datetime import datetime, timedelta, timezone
import random

API_URL = "http://localhost:8000"
PATIENT_ID = "50c9fd52-92ce-4f9e-a38a-03e1189be74e"

def generate_simulated_data():
    now = datetime.now(timezone.utc)
    measurements = []
    
    for i in range(288):
        time_point = now - timedelta(hours=24) + timedelta(minutes=5 * i)
        
        base_hr = 70 + random.uniform(-10, 20)
        base_hrv = 45 + random.uniform(-15, 15)
        base_spo2 = 97 + random.uniform(-2, 2)
        base_resp = 16 + random.uniform(-2, 4)
        base_battery = max(10, 90 - (i * (90/288)) + random.uniform(-5, 5))
        
        steps = 0
        distance = 0.0
        if random.random() > 0.7:
            steps = int(random.uniform(50, 500))
            distance = steps * 0.75
            base_hr += 20
            base_resp += 5
            
        measurements.append({
            "time": time_point.isoformat(),
            "heart_rate": round(base_hr, 1),
            "heart_rate_variability": round(base_hrv, 1),
            "spo2": min(100.0, round(base_spo2, 1)),
            "respirations_per_minute": round(base_resp, 1),
            "steps": steps,
            "distance": round(distance, 2),
            "body_battery": min(100.0, max(0.0, round(base_battery, 1)))
        })
        
    return measurements

def run_simulation():
    print(f"Generating 24h of simulated data for patient {PATIENT_ID}...")
    measurements = generate_simulated_data()
    
    payload = {
        "patient_id": PATIENT_ID,
        "measurements": measurements
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(f"{API_URL}/measurements/", data=data, headers={'Content-Type': 'application/json'}, method='POST')
    
    print(f"Sending {len(measurements)} measurements to backend...")
    try:
        with urllib.request.urlopen(req) as response:
            if response.status == 201:
                print("Successfully inserted 24 hours of simulated data!")
            else:
                print(f"Failed to insert data. Status code: {response.status}")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print(f"Error: Patient {PATIENT_ID} not found in the database. Please register them first or use a valid ID.")
        else:
            print(f"HTTP Error {e.code}: {e.reason}")
    except urllib.error.URLError as e:
        print(f"Network error: {e.reason}. Is the backend running?")

if __name__ == "__main__":
    run_simulation()

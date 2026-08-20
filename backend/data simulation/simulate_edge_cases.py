import json
import urllib.request
import urllib.error
from datetime import datetime, timedelta, timezone
import random

API_URL = "http://localhost:8000"
# Using the same test patient ID from your original script
PATIENT_ID = "50c9fd52-92ce-4f9e-a38a-03e1189be74e" 

def generate_edge_case_data():
    now = datetime.now(timezone.utc)
    measurements = []
    
    for i in range(288):
        # ========================================================
        # 1. SIMULATE MISSING DATA (Test the Imputation Pipeline)
        # We simulate the user taking off the watch to charge for 2 hours
        # by dropping 24 data points (indices 100 to 124).
        # ========================================================
        if 100 <= i < 124:
            continue # Skip generating data!
            
        time_point = now - timedelta(hours=24) + timedelta(minutes=5 * i)
        
        # Base metrics (Healthy morning)
        base_hr = 65 + random.uniform(-5, 10)
        base_hrv = 55 + random.uniform(-10, 10)
        base_spo2 = 98 + random.uniform(-1, 2)
        base_resp = 15 + random.uniform(-1, 2)
        base_battery = max(0, 100 - (i * (80/288)) + random.uniform(-2, 2))
        steps = 0
        distance = 0.0

        # ========================================================
        # 2. SIMULATE HIGH EXERTION TRIGGER
        # Hours 16 to 18: Patient does a heavy workout or strenuous task
        # ========================================================
        if 192 <= i < 216:
            steps = int(random.uniform(200, 800))
            distance = steps * 0.75
            base_hr = 130 + random.uniform(0, 20)
            base_hrv = 30 + random.uniform(-5, 5)
            base_resp = 24 + random.uniform(-2, 4)
            base_battery -= 10 # Rapid energy drain
            
        # ========================================================
        # 3. SIMULATE POST-EXERTIONAL ANOMALY (Crash)
        # Hours 18 to 24: Exertion stopped, but physiology fails to recover.
        # This will trigger Anomaly Detection and a HIGH Risk forecast.
        # ========================================================
        elif i >= 216:
            steps = 0
            distance = 0.0
            base_hr = 95 + random.uniform(-5, 5)   # Abnormally high resting HR
            base_hrv = 15 + random.uniform(-5, 5)  # Severely crushed HRV
            base_spo2 = 94 + random.uniform(-1, 2) # Mild hypoxia
            base_resp = 19 + random.uniform(-1, 2) 
            base_battery = random.uniform(0, 5)    # "Dead" battery / No recovery
            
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
    print(f"Generating 24h EDGE CASE data for patient {PATIENT_ID}...")
    measurements = generate_edge_case_data()
    
    payload = {
        "patient_id": PATIENT_ID,
        "measurements": measurements
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(f"{API_URL}/measurements/", data=data, headers={'Content-Type': 'application/json'}, method='POST')
    
    expected_points = 288
    actual_points = len(measurements)
    print(f"Sending {actual_points} measurements to backend...")
    print(f"(Successfully simulated a gap of {expected_points - actual_points} missing points for imputation test)")
    
    try:
        with urllib.request.urlopen(req) as response:
            if response.status == 201:
                print("\n✅ Successfully inserted edge-case simulated data!")
                print("===============================================================")
                print("NEXT STEPS TO VERIFY:")
                print("1. Open the Mobile App.")
                print("2. Pull down to refresh the Dashboard (triggers inference).")
                print("3. Check for the Anomaly Alert card.")
                print("4. Check that 24h/48h Risk has spiked into the RED zone.")
                print("5. Go to 'Insights' to see SHAP explaining WHY it spiked (Low HRV, High HR).")
                print("===============================================================")
            else:
                print(f"Failed to insert data. Status code: {response.status}")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print(f"Error: Patient {PATIENT_ID} not found. Please register them first in the app.")
        else:
            print(f"HTTP Error {e.code}: {e.reason}")
    except urllib.error.URLError as e:
        print(f"Network error: {e.reason}. Is the FastAPI backend running?")

if __name__ == "__main__":
    run_simulation()

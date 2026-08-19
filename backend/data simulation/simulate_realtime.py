import time
import json
import urllib.request
import urllib.error
import random
from datetime import datetime, timezone

API_URL = "http://localhost:8000"
# Replace this with your actual patient ID!
PATIENT_ID = "50c9fd52-92ce-4f9e-a38a-03e1189be74e"

def generate_single_measurement():
    """Generates a single 5-minute interval measurement"""
    return {
        "time": datetime.now(timezone.utc).isoformat(),
        "heart_rate": round(70 + random.uniform(-10, 20), 1),
        "heart_rate_variability": round(45 + random.uniform(-15, 15), 1),
        "spo2": min(100.0, round(97 + random.uniform(-2, 2), 1)),
        "respirations_per_minute": round(16 + random.uniform(-2, 4), 1),
        "steps": int(random.uniform(0, 100)) if random.random() > 0.7 else 0,
        "distance": 0.0,
        "body_battery": round(random.uniform(40, 60), 1)
    }

def post_measurement():
    measurement = generate_single_measurement()
    payload = {
        "patient_id": PATIENT_ID,
        "measurements": [measurement]
    }
    
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 📡 Sending new measurement...")
    req = urllib.request.Request(
        f"{API_URL}/measurements/", 
        data=json.dumps(payload).encode('utf-8'), 
        headers={'Content-Type': 'application/json'}, 
        method='POST'
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            if response.status == 201:
                print("   ✅ Measurement saved!")
                return True
    except urllib.error.HTTPError as e:
        print(f"   ❌ HTTP Error {e.code}: {e.reason}")
    except urllib.error.URLError as e:
        print(f"   ❌ Network error: {e.reason}")
    return False

def trigger_prediction():
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🧠 Triggering ML forecast...")
    req = urllib.request.Request(
        f"{API_URL}/predictions/run/{PATIENT_ID}", 
        method='POST'
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            if response.status == 201:
                print("   ✅ ML Prediction finished! Dashboard is now updated.")
    except urllib.error.HTTPError as e:
        print(f"   ❌ Prediction failed {e.code}: {e.reason}")
    except urllib.error.URLError as e:
        print(f"   ❌ Network error: {e.reason}")

def run_realtime_loop(interval_seconds=300):
    print("==================================================")
    print(f"Starting Real-time Simulation for {PATIENT_ID}")
    print(f"Looping every {interval_seconds} seconds. Press Ctrl+C to stop.")
    print("==================================================")
    
    while True:
        success = post_measurement()
        if success:
            trigger_prediction()
            
        print(f"Waiting {interval_seconds} seconds for the next tick...")
        time.sleep(interval_seconds)

if __name__ == "__main__":
    if PATIENT_ID == "YOUR_PATIENT_ID_HERE":
        print("ERROR: Please edit this script and set your real PATIENT_ID first!")
    else:
        # Note: Set interval_seconds=5 if you want to test it rapidly!
        run_realtime_loop(interval_seconds=300)

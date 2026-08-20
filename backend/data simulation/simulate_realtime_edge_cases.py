import time
import json
import urllib.request
import urllib.error
import random
from datetime import datetime, timedelta, timezone

API_URL = "http://localhost:8000"
PATIENT_ID = "50c9fd52-92ce-4f9e-a38a-03e1189be74e"

def generate_measurement_for_phase(tick):
    """Generates a 5-minute interval measurement based on the current simulation phase"""
    # We use the current time, but advance it manually if we are simulating missing data
    # Actually, to keep it clean, we just use the real current UTC time for the timestamp
    timestamp = datetime.now(timezone.utc).isoformat()
    
    # PHASE 1: Normal Baseline (Ticks 1 to 5)
    if tick <= 5:
        phase_name = "🟢 NORMAL BASELINE"
        hr = 70 + random.uniform(-5, 10)
        hrv = 55 + random.uniform(-10, 10)
        spo2 = 98 + random.uniform(-1, 2)
        resp = 15 + random.uniform(-1, 2)
        steps = 0
        battery = 80 + random.uniform(-2, 2)

    # PHASE 2: Missing Data (Ticks 6 to 8) - Handled in the main loop
    elif 6 <= tick <= 8:
        return "MISSING", None

    # PHASE 3: High Exertion (Ticks 9 to 12)
    elif 9 <= tick <= 12:
        phase_name = "🏃 HIGH EXERTION (Workout)"
        hr = 135 + random.uniform(0, 15)
        hrv = 30 + random.uniform(-5, 5)
        spo2 = 97 + random.uniform(-1, 2)
        resp = 24 + random.uniform(-2, 4)
        steps = int(random.uniform(200, 500))
        battery = 60 - (tick * 2) # Draining battery
        
    # PHASE 4: PEM Crash & Anomaly (Ticks 13 onwards)
    else:
        phase_name = "🔴 PEM CRASH / ANOMALY (Failed Recovery)"
        hr = 95 + random.uniform(-5, 5)    # Tachycardia / Elevated HR
        hrv = 15 + random.uniform(-5, 5)   # Crushed HRV
        spo2 = 94 + random.uniform(-1, 2)  # Mild Hypoxia
        resp = 19 + random.uniform(-1, 2)
        steps = 0
        battery = random.uniform(0, 5)     # Dead battery

    measurement = {
        "time": timestamp,
        "heart_rate": round(hr, 1),
        "heart_rate_variability": round(hrv, 1),
        "spo2": min(100.0, round(spo2, 1)),
        "respirations_per_minute": round(resp, 1),
        "steps": steps,
        "distance": round(steps * 0.75, 2),
        "body_battery": min(100.0, max(0.0, round(battery, 1)))
    }
    
    return phase_name, measurement

def post_measurement(measurement):
    payload = {
        "patient_id": PATIENT_ID,
        "measurements": [measurement]
    }
    
    req = urllib.request.Request(
        f"{API_URL}/measurements/", 
        data=json.dumps(payload).encode('utf-8'), 
        headers={'Content-Type': 'application/json'}, 
        method='POST'
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            if response.status == 201:
                return True
    except Exception as e:
        print(f"   ❌ Network error posting data: {e}")
    return False

def trigger_prediction():
    print(f"   🧠 Triggering ML forecast (Anomaly Detection, Imputation, SHAP)...")
    req = urllib.request.Request(
        f"{API_URL}/predictions/run/{PATIENT_ID}", 
        method='POST'
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            if response.status == 201:
                print("   ✅ UI Updated! Check your mobile app screen now.")
    except Exception as e:
        print(f"   ❌ Network error triggering prediction: {e}")

def run_realtime_loop(interval_seconds=5):
    print("==================================================")
    print(f"🚀 Starting LIVE Edge Case Simulator for {PATIENT_ID}")
    print(f"⏱️ 1 Tick = 5 Minutes. Emitting every {interval_seconds} seconds.")
    print("Keep your Mobile App open and watch the screen!")
    print("==================================================")
    
    tick = 1
    while True:
        print(f"\n--- TICK {tick} ---")
        phase_name, measurement = generate_measurement_for_phase(tick)
        
        if phase_name == "MISSING":
            print("   ⚠️ PHASE 2: MISSING DATA GAP")
            print("   Watch disconnected. Skipping data transmission to test imputation.")
            # We explicitly trigger prediction so the ML has to impute the hole we just created
            trigger_prediction() 
        else:
            print(f"   {phase_name}")
            print(f"   📊 HR: {measurement['heart_rate']} | HRV: {measurement['heart_rate_variability']} | Battery: {measurement['body_battery']}")
            
            success = post_measurement(measurement)
            if success:
                print("   ✅ Data synced.")
                trigger_prediction()
                
        print(f"   ⏳ Waiting {interval_seconds} seconds...")
        time.sleep(interval_seconds)
        tick += 1

if __name__ == "__main__":
    run_realtime_loop(interval_seconds=5)

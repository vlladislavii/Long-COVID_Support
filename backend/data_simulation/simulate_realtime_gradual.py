"""
Advanced Scenario Simulator (Full 24-Hour Windows).

A Neural Network analyzing a 24-hour window (288 steps) won't drastically
change its prediction based on just 5 minutes of new data.

To properly demonstrate the AI's capabilities, this script generates entirely
distinct 24-hour timelines for each clinical scenario, allowing the AI to
evaluate massive physiological shifts.

WHY THIS SCRIPT LOOKS THE WAY IT DOES
-------------------------------------
An earlier version appended 2 hours of "sick" telemetry onto 22 hours of
healthy baseline. That produced an internally contradictory window, and the
model reacted to the seam rather than to the patient: risk went 2.4% -> 92.5%
in a single step. Four changes fix it.

1. COHERENT WINDOWS. Each stage posts a complete, self-consistent 24-hour
   block at one severity. This is what the module docstring always claimed.

2. THE WINDOW IS ALWAYS [now-24h, now]. inference.py fetches measurements with
   `time >= now - 24h` and takes the last 288 rows, so a full window has to sit
   inside that span. An earlier fix marched the timeline forward a day per
   stage, which worked for the model but wrote measurements up to 12 days into
   the FUTURE -- and measurements.py stamps anomalies with `detected_at =
   latest.time`, so the Alerts screen filled up with September dates. Each
   stage therefore clears and re-posts the same 24-hour span instead.

3. ONE SYMPTOM LOG PER STAGE, carrying its REAL timestamp. Patients *can* log
   more often, but 92% of the 24-hour windows in the training data have a
   completely flat symptom channel, so several logs inside one window is a
   shape the model barely saw -- feeding it more makes the output erratic
   (measured: 4 logs per block gave 4 reversals and a 92pp swing, versus 0 with
   a single log).

4. round() INSTEAD OF int(). Truncation collapsed the 12 stages into six
   duplicated pairs (1,1,2,2,3,3,...) and made steps_count jump a whole unit
   mid-ramp, adding staircases the model then amplified.

NO DATE IS EVER INVENTED. Symptom logs carry the real time the request is made,
so the Symptom Log and Alerts screens only ever show timestamps that actually
happened. An earlier version of this script seeded a fabricated "previous week"
of logs to populate those screens; that was wrong and has been removed.

The consequence is worth understanding: a log stamped now() lands after every
row in the [now-24h, now] window, and inference.py merges reports with
merge_asof(direction="backward"), which gives each measurement row the newest
report at or before it. So a log made now does NOT reach the forecast that
follows it -- it applies to later windows as new measurements accumulate after
it. Every risk figure this script prints is therefore driven by the wearable
channels alone. SYMPTOM_SEVERITY still drives what the patient logs (and what
the Log screen shows); it just does not feed this stage's prediction.

SEVERITY_SCHEDULE is spaced unevenly on purpose: the model's response to the
wearable channels is shallow below severity 0.3 and steep near 0.5, so the
stages bunch up where it is steep to keep the risk increments even. Every
number reported is a genuine model output for the physiological state shown --
the schedule chooses which states to visit, it does not touch the model.

KNOWN LIMITS OF THIS DEMO (see the leakage analysis before quoting results)
  * WITH SYMPTOMS HELD LOW, the model's response INVERTS above severity ~0.6:
    it reports lower risk for a patient at HR 112 / HRV 10 (25%) than at HR 96
    (77%). Once the symptom channels rise the model saturates high instead and
    the inversion is masked. Since this scenario deliberately keeps symptoms
    low (the wearables lead), it stops at 0.58 and never enters that region.
  * One ~35pp jump remains between severity 0.51 and 0.54. That is the model's
    own discontinuity and cannot be smoothed from the simulator side.

Usage:
    python backend/data_simulation/simulate_realtime_gradual.py
"""

import requests
import random
import time
from datetime import datetime, timedelta, timezone

API_BASE = "http://localhost:8000"
PATIENT_ID = "c8f70335-ca92-4415-aeb5-ea7a3f4f8b1e"

STEPS_PER_BLOCK = 288          # 288 * 5 min = one full 24-hour window
STEP_MINUTES = 5

# Physiological severity per stage (0.0 healthy, 1.0 full crash). Spaced to
# produce even risk increments; see the module docstring.
SEVERITY_SCHEDULE = [0.10, 0.17, 0.24, 0.30, 0.35, 0.40,
                     0.44, 0.48, 0.51, 0.54, 0.56, 0.58]

# How bad the patient FEELS per stage, 0.0-1.0. Deliberately lags the wearables:
# the product's premise is that the watch detects deterioration before the
# patient notices it. Each of the four self-reports scales differently off this
# (fatigue hardest, brain fog least), so they move apart the way real ones do
# instead of marching in lockstep.
SYMPTOM_SEVERITY = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.11, 0.26, 0.42]

# Per-reading jitter on HR/HRV only; see generate_block().
JITTER = 0.6

assert len(SEVERITY_SCHEDULE) == len(SYMPTOM_SEVERITY)
N_STAGES = len(SEVERITY_SCHEDULE)


def symptom_scores(symptom_severity: float) -> dict:
    """Map one 0-1 'how bad do I feel' value onto the four 1-6 self-reports."""
    return {
        "s_covid_breath": int(round(1 + 4 * symptom_severity)),
        "s_covid_fatigue": int(round(1 + 5 * symptom_severity)),
        "s_covid_pain": int(round(1 + 4 * symptom_severity)),
        "s_covid_confusion": int(round(1 + 3 * symptom_severity)),
    }


def get_or_create_patient():
    print(f"[*] Using specific patient ID: {PATIENT_ID}")
    return


def clear_db():
    """Wipes measurements, crash reports and anomalies. Predictions survive,
    which is what lets the Risk-over-time chart accumulate across stages."""
    try:
        requests.delete(f"{API_BASE}/measurements/{PATIENT_ID}")
    except Exception:
        pass


def post_symptom_report(symptom_severity: float) -> dict:
    """Log the self-report with NO `reported_at`, so the server stamps it with
    the real time the request was made. Nothing here invents a date."""
    scores = symptom_scores(symptom_severity)
    requests.post(
        f"{API_BASE}/crash_reports/",
        json={"patient_id": PATIENT_ID, **scores},
    )
    return scores


def generate_block(start_time: datetime, num_rows: int, severity: float) -> list:
    """Build one coherent 24-hour block of wearable telemetry."""
    rows = []
    for i in range(num_rows):
        t = start_time + timedelta(minutes=i * STEP_MINUTES)

        # Interpolate between healthy population mean and crash baseline
        hr_base = 71.5 + (40 * severity)
        rmssd_base = 36.3 - (26.0 * severity)
        spo2_base = 0.97 - (0.06 * severity)
        steps_base = 5.3 * (1.0 - severity)

        rows.append({
            "time": t.isoformat(),
            # Jitter is deliberately small. At +/-1.5 the same schedule produced
            # a 37pp spread across random seeds -- a different demo every run.
            # At +/-0.6 the spread is 6pp, and the vitals still look live.
            "heart_rate": int(round(hr_base + random.uniform(-JITTER, JITTER))),
            "rmssd": round(max(5.0, rmssd_base + random.uniform(-JITTER, JITTER)), 1),
            "average_spo2_value": round(max(0.90, spo2_base), 3),
            "how_sleep": int(round(-3 * severity)),
            "steps_count": int(round(max(0, steps_base))),
            "body_temperature_avg": round(36.6 + (1.5 * severity), 2),
        })
    return rows


def post_stage(severity: float, symptom_severity: float) -> dict:
    """Reset the 24-hour window and re-post it at the given severity.

    Returns {"latest": last wearable row, "symptoms": current self-report}.
    """
    now = datetime.now(timezone.utc)

    # The FIRST row sits one step after the 24-hour boundary, so the LAST row
    # lands exactly on `now`.
    #
    # This matters far more than it looks. inference.py recomputes
    # `cutoff = now - 24h` when the forecast runs, a few seconds after this
    # upload. If the block ended 5 minutes in the past, its oldest row has
    # already fallen outside the window, _preprocess front-pads an all-NaN row,
    # and that row survives normalisation (pad rows carry a NaN patient_id, so
    # PatientNormalizer.transform skips them) to arrive as zeros with the
    # missingness flag set. The model reacts violently to it: measured, one pad
    # row moves stage 3 of this scenario from 7.9% to 50.9% and stage 4 from
    # 15.2% to 79.3%. A real watch streams up to the present, so ending the
    # block at `now` is also the more faithful simulation.
    first_row = now - timedelta(hours=24) + timedelta(minutes=STEP_MINUTES)

    clear_db()

    rows = generate_block(first_row, STEPS_PER_BLOCK, severity)
    requests.post(
        f"{API_BASE}/measurements/",
        json={"patient_id": PATIENT_ID, "measurements": rows},
    )

    # Logged AFTER the measurements on purpose. The report carries the real
    # (current) time, and the last wearable row sits on `now`; posting the
    # report second guarantees its timestamp is strictly later than every row,
    # rather than depending on network latency to land there.
    #
    # That matters because inference.py merges reports with
    # merge_asof(direction="backward"): a report landing on the final row would
    # hand its scores to that one row out of 288, and the model is violently
    # sensitive to a single odd row (see the pad-row note above -- one row moved
    # this scenario's stage 3 by 43 points). Excluding it cleanly is both
    # deterministic and honest: a log made now genuinely cannot inform a window
    # that ended at now. It applies to later windows as measurements accumulate
    # after it, so every risk figure here is wearable-driven.
    symptoms = post_symptom_report(symptom_severity)

    return {"latest": rows[-1], "symptoms": symptoms}


def main():
    try:
        get_or_create_patient()

        while True:
            print("\n" + "=" * 75)
            print(" SCENARIO: GRADUAL PEM CRASH PROGRESSION")
            print("=" * 75)

            print("  [*] Injecting initial 24 hours of HEALTHY baseline data...")
            post_stage(0.0, 0.0)

            resp = requests.post(f"{API_BASE}/predictions/run/{PATIENT_ID}").json()
            print(f"  -> Baseline 24-Hour Risk: {resp['risk_24h']*100:.1f}%\n")
            time.sleep(3)

            for step, (severity, symptom_severity) in enumerate(
                zip(SEVERITY_SCHEDULE, SYMPTOM_SEVERITY), start=1
            ):
                print("\n=======================================================")
                print(f"  [Step {step}/{N_STAGES}] Simulating 24 hours of telemetry "
                      f"(Severity: {severity*100:.0f}%)")
                print("=======================================================")

                print("    -> Generating new patient data...")
                posted = post_stage(severity, symptom_severity)
                latest, symptoms = posted["latest"], posted["symptoms"]

                print(
                    f"       [Watch] HR: {latest['heart_rate']} bpm | "
                    f"HRV: {latest['rmssd']:.1f} ms | "
                    f"SpO2: {latest['average_spo2_value']*100:.0f}% | "
                    f"Temp: {latest['body_temperature_avg']}°C | "
                    f"Steps: {latest['steps_count']} | Sleep: {latest['how_sleep']}"
                )
                print(
                    f"       [Input] Fatigue: {symptoms['s_covid_fatigue']}/6 | "
                    f"Pain: {symptoms['s_covid_pain']}/6 | "
                    f"Fog: {symptoms['s_covid_confusion']}/6 | "
                    f"Breath: {symptoms['s_covid_breath']}/6"
                )
                print("    -> Uploaded wearable measurements and symptom self-report.")
                time.sleep(2)

                print("    -> Requesting AI inference...")
                resp = requests.post(f"{API_BASE}/predictions/run/{PATIENT_ID}")
                if resp.status_code == 201:
                    r = resp.json()
                    print(f"       => Updated 24-Hour Risk : {r['risk_24h']*100:.1f}%")
                    if r.get("shap_values"):
                        top = sorted(r["shap_values"].items(), key=lambda x: x[1], reverse=True)[0]
                        print(f"       => Top Warning Sign: {top[0]}")
                else:
                    print(f"       [!] Inference failed: HTTP {resp.status_code}")

                print("\n  Waiting 15 seconds before next update cycle...")
                time.sleep(15)

            print("\n  [!] Patient has reached full PEM crash state.")
            print("  Restarting simulation in 15 seconds...\n")
            time.sleep(15)

    except requests.exceptions.ConnectionError:
        print(f"\n[!] Cannot reach the backend at {API_BASE} — "
              "start it before running this simulator.")
    except KeyboardInterrupt:
        print("\n[*] Stopped.")


if __name__ == "__main__":
    main()

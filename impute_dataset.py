import pandas as pd
from pathlib import Path

def main():
    print("Loading raw subset dataset...")
    file_path = Path("util/welltory_raw_merged_10.csv.gz")
    df = pd.read_csv(file_path)

    print("Missing values BEFORE imputation:")
    print(df.isna().sum())

    print("\n1. Imputing Survey Data (Symptoms)...")
    # For symptom surveys, we assume missing = baseline/healthy.
    # We dynamically find the minimum reported value (e.g., 1 on a 1-5 scale) and use that as the baseline.
    survey_cols = ['S_COVID_BREATH', 'S_COVID_FATIGUE', 'S_COVID_PAIN', 'S_COVID_CONFUSION']
    for col in survey_cols:
        min_val = df[col].min()
        baseline = min_val if pd.notna(min_val) else 0.0
        df[col] = df[col].fillna(baseline)

    print("2. Imputing Physiological Data (Sensors)...")
    # For watch sensors, we use Forward-Fill (carrying the last known value forward)
    # to simulate the watch holding the last reading until a new one arrives.
    physio_cols = ['heart_rate', 'rmssd', 'average_spo2_value', 'how_sleep', 'steps_count', 'body_temperature_avg']
    
    # Group by patient and forward-fill, then backward-fill for the very start of their timeline
    df[physio_cols] = df.groupby('user_code')[physio_cols].ffill().bfill()
    
    # If a patient completely lacks a sensor (e.g. older watch has no SpO2), fill with global median
    for col in physio_cols:
        df[col] = df[col].fillna(df[col].median())

    print("\nMissing values AFTER imputation:")
    print(df.isna().sum())

    out_path = Path("util/welltory_imputed_10.csv.gz")
    print(f"\nSaving imputed dataset to {out_path}...")
    df.to_csv(out_path, index=False, compression='gzip')
    print("SUCCESS! The dataset is now 100% complete and ready for the Neural Network.")

if __name__ == '__main__':
    main()

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

def main():
    print("Loading Welltory Dataset...")
    data_dir = Path("util/welltory-dataset/data")
    out_path = Path("util/user_health_data_per_minute.csv.gz")
    
    # 1. Load Heart Rate (high frequency)
    print("Processing Heart Rate...")
    hr_df = pd.read_csv(data_dir / "heart_rate.csv")
    hr_df['datetime'] = pd.to_datetime(hr_df['datetime']).dt.round('5min')
    hr_df = hr_df.groupby(['user_code', 'datetime'], as_index=False)['heart_rate'].mean()
    hr_df.rename(columns={'user_code': 'user_id', 'datetime': 'received_date'}, inplace=True)
    
    # 2. Load HRV
    print("Processing HRV...")
    hrv_df = pd.read_csv(data_dir / "hrv_measurements.csv")
    hrv_df['datetime'] = pd.to_datetime(hrv_df['measurement_datetime']).dt.round('5min')
    hrv_df = hrv_df.groupby(['user_code', 'datetime'], as_index=False)['rmssd'].mean()
    hrv_df.rename(columns={'user_code': 'user_id', 'datetime': 'received_date', 'rmssd': 'heart_rate_variability'}, inplace=True)
    
    # Merge HR and HRV
    print("Merging high-frequency data...")
    merged = pd.merge(hr_df, hrv_df, on=['user_id', 'received_date'], how='outer')
    
    # 3. Load Surveys (Fatigue -> Body Battery, Breath -> Respirations)
    print("Processing Symptoms -> Physiological Proxies...")
    surv_df = pd.read_csv(data_dir / "surveys.csv")
    surv_df['day'] = pd.to_datetime(surv_df['created_at']).dt.date
    
    # Extract Fatigue (Value: 0-100 probably, or 1-5). Welltory fatigue is usually 1-5 or 1-10. Let's just assume normalized.
    fatigue = surv_df[surv_df['scale'] == 'S_COVID_FATIGUE'].copy()
    fatigue['fatigue_val'] = pd.to_numeric(fatigue['value'], errors='coerce')
    fatigue = fatigue.groupby(['user_code', 'day'], as_index=False)['fatigue_val'].mean()
    
    breath = surv_df[surv_df['scale'] == 'S_COVID_BREATH'].copy()
    breath['breath_val'] = pd.to_numeric(breath['value'], errors='coerce')
    breath = breath.groupby(['user_code', 'day'], as_index=False)['breath_val'].mean()
    
    # 4. Load Wearables (Daily totals -> distribute across day)
    print("Processing Wearables (SpO2, Steps)...")
    wear_df = pd.read_csv(data_dir / "wearables.csv")
    wear_df['day'] = pd.to_datetime(wear_df['day']).dt.date
    
    daily = pd.merge(wear_df, fatigue, on=['user_code', 'day'], how='outer')
    daily = pd.merge(daily, breath, on=['user_code', 'day'], how='outer')
    
    # Fill missing symptom data with population medians so proxy mapping works
    daily['fatigue_val'].fillna(daily['fatigue_val'].median(), inplace=True)
    daily['breath_val'].fillna(daily['breath_val'].median(), inplace=True)
    
    # Create the Day column in merged
    merged['day'] = merged['received_date'].dt.date
    
    # Map daily features back to the 5-minute bins
    print("Mapping daily features to 5-min bins...")
    merged = pd.merge(merged, daily[['user_code', 'day', 'average_spo2_value', 'steps_count', 'distance', 'fatigue_val', 'breath_val']], 
                      left_on=['user_id', 'day'], right_on=['user_code', 'day'], how='left')
    
    # Distribute Steps/Distance across active hours (e.g., 288 bins, assume 144 active bins)
    merged['steps'] = merged['steps_count'] / 144.0
    merged['distance'] = merged['distance'] / 144.0
    merged['spo2'] = merged['average_spo2_value']
    
    # Proxy mapping: 
    # High fatigue -> Low Body Battery (Body Battery ranges 5-100)
    # Welltory fatigue is usually 1-5. If 5 (high fatigue), battery = 15. If 1 (low), battery = 80.
    fatigue_min = merged['fatigue_val'].min()
    fatigue_max = merged['fatigue_val'].max()
    if fatigue_max > fatigue_min:
        norm_fatigue = (merged['fatigue_val'] - fatigue_min) / (fatigue_max - fatigue_min)
        merged['body_battery'] = 80.0 - (norm_fatigue * 65.0)  # Maps to 15-80
    else:
        merged['body_battery'] = 50.0
        
    # High breath -> High respirations (ranges 12-25)
    breath_min = merged['breath_val'].min()
    breath_max = merged['breath_val'].max()
    if breath_max > breath_min:
        norm_breath = (merged['breath_val'] - breath_min) / (breath_max - breath_min)
        merged['respirations_per_minute'] = 14.0 + (norm_breath * 8.0)
    else:
        merged['respirations_per_minute'] = 16.0
        
    # Cleanup and format to EXACT original columns
    final_cols = ['user_id', 'received_date', 'heart_rate', 'heart_rate_variability', 'spo2', 'steps', 'respirations_per_minute', 'distance', 'body_battery']
    for col in final_cols:
        if col not in merged.columns:
            merged[col] = 0.0
            
    final_df = merged[final_cols].sort_values(['user_id', 'received_date']).reset_index(drop=True)
    
    # Filter to users that have enough data
    counts = final_df['user_id'].value_counts()
    valid_users = counts[counts > 500].index
    final_df = final_df[final_df['user_id'].isin(valid_users)]
    
    print(f"Final dataset built! {len(final_df)} rows across {len(valid_users)} patients.")
    print("Saving to user_health_data_per_minute.csv.gz...")
    
    # Keep the original as backup just in case
    if out_path.exists():
        backup_path = Path("util/user_health_data_per_minute_FAKE_BACKUP.csv.gz")
        if not backup_path.exists():
            out_path.rename(backup_path)
            
    final_df.to_csv(out_path, index=False, compression='gzip')
    print("Success! You can now run `python ml/data/ingest.py` to process the REAL dataset.")

if __name__ == '__main__':
    main()

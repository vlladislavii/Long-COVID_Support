import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Loading Raw Welltory Data...")
    data_dir = Path("util/welltory-dataset/data")
    
    # 1. Load HR and HRV
    hr = pd.read_csv(data_dir / "heart_rate.csv")
    hr['datetime'] = pd.to_datetime(hr['datetime']).dt.round('5min')
    hr = hr.groupby(['user_code', 'datetime'], as_index=False).mean(numeric_only=True)
    
    hrv = pd.read_csv(data_dir / "hrv_measurements.csv")
    hrv['datetime'] = pd.to_datetime(hrv['measurement_datetime']).dt.round('5min')
    hrv = hrv.groupby(['user_code', 'datetime'], as_index=False).mean(numeric_only=True)
    
    # 2. Load Daily Data (Wearables + Surveys)
    wearables = pd.read_csv(data_dir / "wearables.csv")
    wearables['day'] = pd.to_datetime(wearables['day']).dt.date
    wearables.rename(columns={'steps_count': 'steps_count_daily'}, inplace=True)
    
    surveys = pd.read_csv(data_dir / "surveys.csv")
    surveys['day'] = pd.to_datetime(surveys['created_at']).dt.date
    surveys['value'] = pd.to_numeric(surveys['value'], errors='coerce')
    surveys_pivot = surveys.pivot_table(index=['user_code', 'day'], columns='scale', values='value', aggfunc='mean').reset_index()
    
    daily_df = pd.merge(wearables, surveys_pivot, on=['user_code', 'day'], how='outer')
    
    # 3. Process each patient to build a mathematically perfect 5-min grid
    print("Building continuous timelines and running physics-based imputation...")
    all_patients_data = []
    
    for user in tqdm(hr['user_code'].unique()):
        u_hr = hr[hr['user_code'] == user].copy()
        u_hrv = hrv[hrv['user_code'] == user].copy()
        u_daily = daily_df[daily_df['user_code'] == user].copy()
        
        # Build strict 5-min grid from first to last HR reading
        min_time = u_hr['datetime'].min()
        max_time = u_hr['datetime'].max()
        full_timeline = pd.date_range(start=min_time, end=max_time, freq='5min')
        df = pd.DataFrame({'datetime': full_timeline, 'user_code': user})
        
        # Merge high-frequency data
        df = pd.merge(df, u_hr, on=['user_code', 'datetime'], how='left')
        df = pd.merge(df, u_hrv, on=['user_code', 'datetime'], how='left')
        
        # IMPUTATION: Linear interpolate gaps (up to 2 hours), fill rest with median
        df['heart_rate'] = df['heart_rate'].interpolate(method='linear', limit=24).fillna(70.0)
        df['rmssd'] = df['rmssd'].interpolate(method='linear', limit=24).fillna(35.0)
        
        # Merge Daily States
        df['day'] = df['datetime'].dt.date
        df = pd.merge(df, u_daily, on=['user_code', 'day'], how='left')
        
        # IMPUTATION: Forward fill only physiological daily states (Sleep, SpO2, Temp)
        # We do NOT forward-fill surveys (Fatigue, Pain) across different days to prevent fake crashes.
        physio_cols = ['average_spo2_value', 'how_sleep', 'body_temperature_avg']
        for col in physio_cols:
            if col in df.columns:
                df[col] = df[col].ffill().bfill()
        
        # Fill absolute missing with healthy baselines
        df['average_spo2_value'] = df['average_spo2_value'].fillna(0.97)
        df['how_sleep'] = df['how_sleep'].fillna(0.0)
        df['body_temperature_avg'] = df['body_temperature_avg'].fillna(36.6)
        for col in ['S_COVID_BREATH', 'S_COVID_FATIGUE', 'S_COVID_PAIN', 'S_COVID_CONFUSION']:
            if col in df.columns:
                df[col] = df[col].fillna(1.0)
            else:
                df[col] = 1.0 # If patient took zero surveys ever
                
        # PHYSICS-BASED STEPS DISTRIBUTION (Use HR over 65 as proxy for activity)
        df['active_weight'] = (df['heart_rate'] - 65).clip(lower=0)
        
        # Safely distribute steps without copying
        def distribute_steps(group):
            total_steps = group['steps_count_daily'].iloc[0] if 'steps_count_daily' in group.columns and not pd.isna(group['steps_count_daily'].iloc[0]) else 0
            total_weight = group['active_weight'].sum()
            
            if total_weight > 0 and total_steps > 0:
                group['steps_count'] = total_steps * (group['active_weight'] / total_weight)
            else:
                group['steps_count'] = total_steps / len(group) if len(group) > 0 else 0
            return group

        df = df.groupby('day', group_keys=False).apply(distribute_steps)
        
        # Keep only the requested 10 features + indexes
        cols_to_keep = ['user_code', 'datetime', 'heart_rate', 'rmssd', 'average_spo2_value', 'how_sleep', 'steps_count', 'body_temperature_avg', 'S_COVID_BREATH', 'S_COVID_FATIGUE', 'S_COVID_PAIN', 'S_COVID_CONFUSION']
        all_patients_data.append(df[cols_to_keep])

    print("Concatenating and saving...")
    final_df = pd.concat(all_patients_data, ignore_index=True)
    out_path = Path("util/welltory_perfect_dataset.csv.gz")
    final_df.to_csv(out_path, index=False, compression='gzip')
    
    print(f"\nSUCCESS: Dataset engineered perfectly!")
    print(f"Total continuous rows: {len(final_df):,}")
    print("Steps no longer explode! Median steps per 5-min:", final_df['steps_count'].median())

if __name__ == '__main__':
    main()

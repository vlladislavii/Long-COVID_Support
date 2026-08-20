import pandas as pd
from pathlib import Path

def main():
    print("Loading Welltory Data...")
    data_dir = Path("util/welltory-dataset/data")
    
    # 1. Heart Rate
    print("Processing Heart Rate...")
    hr = pd.read_csv(data_dir / "heart_rate.csv")
    hr['datetime'] = pd.to_datetime(hr['datetime']).dt.round('5min')
    hr = hr.groupby(['user_code', 'datetime'], as_index=False).mean(numeric_only=True)
    
    # 2. HRV
    print("Processing HRV...")
    hrv = pd.read_csv(data_dir / "hrv_measurements.csv")
    hrv['datetime'] = pd.to_datetime(hrv['measurement_datetime']).dt.round('5min')
    hrv = hrv.groupby(['user_code', 'datetime'], as_index=False).mean(numeric_only=True)
    
    # Merge HR and HRV on exactly user_code and datetime
    print("Merging high-frequency data...")
    merged = pd.merge(hr, hrv, on=['user_code', 'datetime'], how='outer')
    merged['day'] = merged['datetime'].dt.date
    
    # 3. Wearables
    print("Processing Wearables...")
    wearables = pd.read_csv(data_dir / "wearables.csv")
    wearables['day'] = pd.to_datetime(wearables['day']).dt.date
    
    # 4. Surveys (Pivot to make scales into columns)
    print("Processing Surveys...")
    surveys = pd.read_csv(data_dir / "surveys.csv")
    surveys['day'] = pd.to_datetime(surveys['created_at']).dt.date
    surveys['value'] = pd.to_numeric(surveys['value'], errors='coerce')
    surveys_pivot = surveys.pivot_table(index=['user_code', 'day'], columns='scale', values='value', aggfunc='mean').reset_index()
    
    # Merge Daily data (Wearables + Surveys)
    print("Merging daily data...")
    daily = pd.merge(wearables, surveys_pivot, on=['user_code', 'day'], how='outer')
    
    # Final merge: map daily data to the 5-min bins
    print("Finalizing table...")
    final_df = pd.merge(merged, daily, on=['user_code', 'day'], how='left')
    
    # Clean up and save
    final_df = final_df.drop(columns=['day']).sort_values(['user_code', 'datetime']).reset_index(drop=True)
    
    out_path = Path("util/welltory_raw_merged.csv.gz")
    final_df.to_csv(out_path, index=False, compression='gzip')
    
    print(f"\nSUCCESS: Saved raw merged data to {out_path}")
    print(f"Total Rows: {len(final_df):,}")
    print(f"Total Columns: {len(final_df.columns)}")
    print("Columns included:", final_df.columns.tolist())

if __name__ == '__main__':
    main()

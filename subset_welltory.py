import pandas as pd
from pathlib import Path

def main():
    input_path = Path("util/welltory_raw_merged.csv.gz")
    output_path = Path("util/welltory_raw_merged_10.csv.gz")
    
    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    
    # Define the 10 required features + index columns
    columns_to_keep = [
        'user_code', 
        'datetime',
        'heart_rate', 
        'rmssd', 
        'average_spo2_value', 
        'how_sleep', 
        'steps_count', 
        'body_temperature_avg', 
        'S_COVID_BREATH', 
        'S_COVID_FATIGUE', 
        'S_COVID_PAIN', 
        'S_COVID_CONFUSION'
    ]
    
    # Subset the dataframe
    print(f"Subsetting to 10 features...")
    df_subset = df[columns_to_keep].copy()
    
    # Rename columns to be cleaner and match the standard ML pipeline expectations better
    # (Optional, but user said "dont scale or rename anything" earlier. Let's ask or just keep raw names)
    # Actually, user said "Lets not scale or rename anythng" for the raw merge. I will keep raw names to respect that.
    
    print(f"Saving to {output_path}...")
    df_subset.to_csv(output_path, index=False, compression='gzip')
    
    print(f"SUCCESS!")
    print(f"Saved {len(df_subset)} rows and {len(df_subset.columns)} columns.")
    print("Columns included:", df_subset.columns.tolist())

if __name__ == '__main__':
    main()

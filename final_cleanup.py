import pandas as pd
from pathlib import Path

def main():
    print("Loading dataset...")
    file_path = Path("util/welltory_perfect_dataset.csv.gz")
    df = pd.read_csv(file_path)

    print("Cleaning Heart Rate and Surveys (Converting to strict integers)...")
    int_cols = ['heart_rate', 'how_sleep', 'S_COVID_BREATH', 'S_COVID_FATIGUE', 'S_COVID_PAIN', 'S_COVID_CONFUSION']
    for col in int_cols:
        df[col] = df[col].round().astype(int)

    print("Cleaning Medical Sensors (Rounding to authentic decimal precision)...")
    # HRV to 3 decimals to match Welltory sensors
    df['rmssd'] = df['rmssd'].round(3)
    
    # SpO2 to 2 decimals (e.g., 0.97)
    df['average_spo2_value'] = df['average_spo2_value'].round(2)
    
    # Body Temp to 1 decimal (e.g., 36.6)
    df['body_temperature_avg'] = df['body_temperature_avg'].round(1)

    print("Saving cleaned dataset...")
    df.to_csv(file_path, index=False, compression='gzip')

    print("\nSUCCESS! Here is what a row of data looks like now:")
    # Print the specific row the user asked about earlier to show it is fixed
    sample_row = df[(df['user_code'] == '01bad5a519') & (df['datetime'] == '2020-04-23 06:55:00')]
    if not sample_row.empty:
        print(sample_row.to_string(index=False))
    else:
        print(df.head(1).to_string(index=False))

if __name__ == '__main__':
    main()

import pandas as pd

df = pd.read_csv('util/user_health_data_per_minute_users_41-80.csv', nrows=1000)
print("Columns:", df.columns.tolist())

if 'pem_crash_imminent' in df.columns:
    chunk = pd.read_csv('util/user_health_data_per_minute_users_41-80.csv', usecols=['pem_crash_imminent', 'patient_id'])
    print("\nCrash Value Counts:")
    print(chunk['pem_crash_imminent'].value_counts())
    print("\nUnique patients:", chunk['patient_id'].nunique())
    
    # Check if ANY of them have a crash
    crash_per_patient = chunk.groupby('patient_id')['pem_crash_imminent'].sum()
    print("\nPatients with AT LEAST ONE crash:", (crash_per_patient > 0).sum())
    print("Patients with ZERO crashes:", (crash_per_patient == 0).sum())
else:
    print("No pem_crash_imminent column found.")

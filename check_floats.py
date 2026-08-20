import pandas as pd
df = pd.read_csv('util/welltory_perfect_dataset.csv.gz')
print("Data types:")
print(df.dtypes)
print("\nSample decimal values (Floats):")
for col in df.select_dtypes(include=['float64']).columns:
    sample = df[col].dropna().head(1).values[0]
    print(f'{col}: {sample}')

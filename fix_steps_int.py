import pandas as pd
from pathlib import Path

def main():
    file_path = Path('util/welltory_perfect_dataset.csv.gz')
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    print("Converting steps to integers...")
    # Round the proportionally distributed decimals to the nearest whole step
    df['steps_count'] = df['steps_count'].round().astype(int)
    
    print("Example of the new integer steps:")
    print(df[df['steps_count'] > 0]['steps_count'].head(5))
    
    print("Saving dataset...")
    df.to_csv(file_path, index=False, compression='gzip')
    print("Done! steps_count is officially an integer.")

if __name__ == '__main__':
    main()


import pandas as pd

# Load the data
df = pd.read_csv('master_happiness_panel_2015_2025.csv')

print("=" * 60)
print("DEBUGGING YOUR DATA FILE")
print("=" * 60)

print(f"\nShape of data: {df.shape}")
print(f"Number of rows: {len(df)}")
print(f"Number of columns: {len(df.columns)}")

print(f"\nColumn names:")
for i, col in enumerate(df.columns):
    print(f"  {i+1}. {col}")

print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nData types:")
print(df.dtypes)

print(f"\nSample of first row values:")
if len(df) > 0:
    for col in df.columns:
        print(f"  {col}: {df[col].iloc[0]}")
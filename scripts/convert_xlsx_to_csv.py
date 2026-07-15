# Script to convert Excel to properly formatted CSV
import pandas as pd
import os

# Paths
xlsx_path = r"d:\COLLEGE FILES\ALL SUBJECTS\CS_Pro\Complete_Data.xlsx"
csv_path = r"d:\COLLEGE FILES\ALL SUBJECTS\CS_Pro\data\complete_dataset.csv"

# Create data directory if it doesn't exist
os.makedirs(os.path.dirname(csv_path), exist_ok=True)

# Read Excel file
print("Reading Excel file...")
df = pd.read_excel(xlsx_path)

# Display info
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(df.head())

# Save as properly formatted CSV (comma-separated)
df.to_csv(csv_path, index=False, encoding='utf-8')
print(f"\n✓ CSV saved to: {csv_path}")

# Verify the saved CSV
df_check = pd.read_csv(csv_path)
print(f"\nVerification - CSV loaded successfully with {len(df_check)} rows")

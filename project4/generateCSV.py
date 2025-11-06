# --- STEP 1: Import libraries ---
import xarray as xr
import pandas as pd

# --- STEP 2: Open dataset ---
file_path = "G10021-noram-stp-1959-2009.v01r00.nc"
ds = xr.open_dataset(file_path)

print("\nVariables disponibles:", list(ds.data_vars))

# --- STEP 3: Select variables of interest ---
variables = ['precipitation', 'temperature_max', 'temperature_min']

# Verify that all exist in dataset
for var in variables:
    if var not in ds.data_vars:
        print(f"⚠️ Variable '{var}' not found in dataset!")

# --- STEP 4: Convert each variable to DataFrame ---
dfs = []
for var in variables:
    print(f"Processing variable: {var}")
    temp_df = ds[var].to_dataframe().reset_index()
    temp_df = temp_df.rename(columns={var: f"{var}"})
    dfs.append(temp_df)

# --- STEP 5: Merge all variables on (time, latitude, longitude) ---
# We'll start merging from the first one
from functools import reduce
df = reduce(lambda left, right: pd.merge(left, right, on=["time", "latitude", "longitude"], how="inner"), dfs)

# --- STEP 6: Clean and sample ---
df['date'] = pd.to_datetime(df['time'])
df = df.drop(columns=['time'])

# Take a random sample of 100,000 rows for manageable size
df_sample = df.sample(100000, random_state=42)

# --- STEP 7: Save to CSV ---
output_csv = "nasa_precip_temp_sample.csv"
df_sample.to_csv(output_csv, index=False)

print(f"\n✅ CSV file saved as: {output_csv}")
print(f"Total rows saved: {len(df_sample)}")
print("\nData preview:")
print(df_sample.head())
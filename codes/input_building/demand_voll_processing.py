"""
demand_voll_processing

Assign demand and VoLL (value of lost load) to power network nodes from land use
and population data. Uses EIA Texas profile shares; outputs nodes with
Residential_demand, Commercial_demand, Industrial_demand, Hospital_demand.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import pandas as pd
import numpy as np

# ------------------------------------------------------------------------------
# 1. Load Node Data  (paths relative to repository root)
# ------------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODES_DIR = os.path.dirname(_THIS_DIR)
BASE = os.path.dirname(_CODES_DIR)
node_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_Node_Landuse_Pop_Data.csv")
df = pd.read_csv(node_csv)
print("Node CSV columns:", df.columns.tolist())

# ------------------------------------------------------------------------------
# 2. Fill Null LANDUSE Values with "Residential" and Initialize Demand & Hospital Count Columns to 0
# ------------------------------------------------------------------------------
df['LANDUSE'] = df['LANDUSE'].fillna("Residential")

df['Residential_demand'] = 0.0
df['Commercial_demand'] = 0.0
df['Industrial_demand'] = 0.0
df['Hospital_demand'] = 0.0  # New column for hospital demand

# Drop any existing Hospital_Count column to avoid merge conflicts
if 'Hospital_Count' in df.columns:
    df.drop(columns=['Hospital_Count'], inplace=True)

# ------------------------------------------------------------------------------
# 3. Compute Per-Node Demand (shares are based on EIA Texas Profile)
# ------------------------------------------------------------------------------
TOTAL_CONSUMPTION = 5_713_084  # MWh/year (based on https://findenergy.com/tx/galveston-county-electricity/)
RES_SHARE = 0.34 
IND_SHARE = 0.34
COM_SHARE = 0.32

res_total = TOTAL_CONSUMPTION * RES_SHARE
ind_total = TOTAL_CONSUMPTION * IND_SHARE
com_total = TOTAL_CONSUMPTION * COM_SHARE

# Define land use sets
res_lu = {"Residential", "Res/Rec", "Mixed Use"}
com_lu = {"Commercial", "Office", "Mixed Use"}
ind_lu = {"Industrial", "Mixed Use"}

# --- Residential Demand (distributed by population) ---
df_res = df[df['LANDUSE'].isin(res_lu)]
sum_pop_res = df_res['Pop_Total'].sum()

def calc_res_demand(row):
    if row['LANDUSE'] in res_lu and sum_pop_res > 0:
        return (row['Pop_Total'] / sum_pop_res) * res_total
    return 0.0

df['Residential_demand'] = df.apply(calc_res_demand, axis=1)

# --- Commercial Demand (equally distributed) ---
df_com = df[df['LANDUSE'].isin(com_lu)]
n_com = len(df_com)
com_each = com_total / n_com if n_com > 0 else 0.0

df['Commercial_demand'] = df['LANDUSE'].apply(lambda lu: com_each if lu in com_lu else 0.0)

# --- Industrial Demand (equally distributed) ---
df_ind = df[df['LANDUSE'].isin(ind_lu)]
n_ind = len(df_ind)
ind_each = ind_total / n_ind if n_ind > 0 else 0.0

df['Industrial_demand'] = df['LANDUSE'].apply(lambda lu: ind_each if lu in ind_lu else 0.0)

# ------------------------------------------------------------------------------
# 4. Count How Many Hospitals Each Node Serves
# ------------------------------------------------------------------------------
# --- Load the Hospitals CSV ---
hosp_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "Hospitals_nearest_nodes.csv")
hosp_df = pd.read_csv(hosp_csv)
print("Hospitals CSV columns:", hosp_df.columns.tolist())

# Define column names:
near_fid_col = "NEAR_FID"  # in hosp_df
node_fid_col = "#"         # in node DataFrame (df)

# Group by NEAR_FID to count hospitals
hospital_counts = hosp_df.groupby(near_fid_col).size().reset_index(name="Hospital_Count")

# Adjust NEAR_FID by adding 1 to match the node DataFrame's '#' column
hospital_counts[near_fid_col] = hospital_counts[near_fid_col] + 1

# Merge the hospital counts into the node DataFrame
df = df.merge(hospital_counts, how="left", left_on=node_fid_col, right_on=near_fid_col)

# Replace NaN with 0 for nodes with no hospitals and convert to integer
df['Hospital_Count'] = df['Hospital_Count'].fillna(0).astype(int)

# Drop the extra NEAR_FID column if not needed
df.drop(columns=[near_fid_col], inplace=True, errors='ignore')

print(df.head())

# ------------------------------------------------------------------------------
# 5. Adjust Hospital Demand
# ------------------------------------------------------------------------------
AVG_HOSPITAL_DEMAND = 7_631  # MWh/year (based on https://quickelectricity.com/hospital-electricity-rates-texas/)

for idx, row in df.iterrows():
    if row['Hospital_Count'] > 0:
        if row['Commercial_demand'] >= AVG_HOSPITAL_DEMAND:
            # Enough commercial demand to allocate hospital usage separately
            df.at[idx, 'Hospital_demand'] = AVG_HOSPITAL_DEMAND
            #df.at[idx, 'Commercial_demand'] -= AVG_HOSPITAL_DEMAND
        else:
            # Not enough commercial demand, reduce residential demand instead
            needed = AVG_HOSPITAL_DEMAND - row['Commercial_demand']
            df.at[idx, 'Hospital_demand'] = AVG_HOSPITAL_DEMAND
            #df.at[idx, 'Commercial_demand'] = 0  # Use up all commercial first
            #df.at[idx, 'Residential_demand'] = max(0, row['Residential_demand'] - needed)

# ------------------------------------------------------------------------------
# 6. Check the Sum of Demands (for verification)
# ------------------------------------------------------------------------------
res_sum = df['Residential_demand'].sum()
com_sum = df['Commercial_demand'].sum()
ind_sum = df['Industrial_demand'].sum()
hosp_sum = df['Hospital_demand'].sum()
total_sum = res_sum + com_sum + ind_sum + hosp_sum

print("\n--- DEMAND SUMS (MWh/year) ---")
print(f"Residential Demand Sum: {res_sum:,.2f}")
print(f"Commercial Demand Sum:  {com_sum:,.2f}")
print(f"Industrial Demand Sum: {ind_sum:,.2f}")
print(f"Hospital Demand Sum:    {hosp_sum:,.2f}")
print(f"TOTAL Demand Sum:       {total_sum:,.2f} (Expected ~{TOTAL_CONSUMPTION:,.2f})\n")

# ------------------------------------------------------------------------------
# 7. Calculate VoLL (based on latest ERCOT values) (https://www.brattle.com/wp-content/uploads/2024/09/Value-of-Lost-Load-Study-for-the-ERCOT-Region.pdf)
# ------------------------------------------------------------------------------
df['VoLL_yearly'] = (
    df['Residential_demand'] * 1091 +  # Residential VoLL ($/MWh)
    df['Commercial_demand'] * 239280 +  # Commercial VoLL ($/MWh)
    df['Industrial_demand'] * 9463 +  # Industrial VoLL ($/MWh)
    df['Hospital_demand'] * 957000  # Hospital VoLL ($/MWh) based on Health care during electricity failure: The hidden costs
)

# Convert yearly VoLL to hourly VoLL (divide by total hours in a year)
df['VoLL'] = df['VoLL_yearly'] / (365 * 24)

# ------------------------------------------------------------------------------
# 8. Save the Updated CSV
# ------------------------------------------------------------------------------
output_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_Node_Data_Processed.csv")
df.to_csv(output_csv, index=False)

print("Done! Updated CSV with demands and hospital counts saved at:")
print(output_csv)

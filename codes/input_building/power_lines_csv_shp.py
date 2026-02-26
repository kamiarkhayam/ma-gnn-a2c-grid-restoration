"""
power_lines_csv_shp

Convert power line connectivity CSV to shapefiles (LineString geometries).
Outputs transmission, overhead, and underground line shapefiles.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString

# ------------------------------------------------------------------------------
# 1. Paths (relative to repository root)
# ------------------------------------------------------------------------------
_this_dir = os.path.dirname(os.path.abspath(__file__))
_codes_dir = os.path.dirname(_this_dir)
_base = os.path.dirname(_codes_dir)
_galveston = os.path.join(_base, "inputs", "Galveston Power System Data")
_shapefiles = os.path.join(_base, "inputs", "Galveston Shapefiles", "Power_System_Lines")

# ------------------------------------------------------------------------------
# 2. Load Node Data (Contains Coordinates)
# ------------------------------------------------------------------------------
node_file = os.path.join(_galveston, "INCORE_EPN_Galveston_NodeData.csv")
df_nodes = pd.read_csv(node_file)

# Ensure the node data has Latitude and Longitude
print("Node Data Columns:", df_nodes.columns)

# Rename columns if necessary to ensure they match expected format
df_nodes.rename(columns={'#': 'NodeID', 'Lon': 'Longitude', 'Lat': 'Latitude'}, inplace=True)

# Convert to dictionary for fast lookup {NodeID: (Longitude, Latitude)}
df_nodes['Longitude'] = pd.to_numeric(df_nodes['Longitude'], errors='coerce')
df_nodes['Latitude'] = pd.to_numeric(df_nodes['Latitude'], errors='coerce')
node_dict = df_nodes.set_index('NodeID')[['Longitude', 'Latitude']].to_dict(orient='index')

# ------------------------------------------------------------------------------
# 2. Define Function to Convert Connectivity CSV to Shapefile
# ------------------------------------------------------------------------------
def convert_to_shapefile(connectivity_file, output_shp):
    # Load connectivity file and skip the first row
    df_lines = pd.read_csv(connectivity_file, skiprows=1)  # Skip metadata row

    # Print column names for debugging
    print(f"Processing: {connectivity_file}, Columns: {df_lines.columns}")

    # Ensure columns are correctly named
    df_lines.rename(columns={'Start Node': 'StartNode', 'End Node': 'EndNode'}, inplace=True)

    # Ensure 'StartNode' and 'EndNode' exist
    if 'StartNode' not in df_lines.columns or 'EndNode' not in df_lines.columns:
        raise ValueError("Connectivity file must have 'StartNode' and 'EndNode' columns.")

    # Generate line geometries
    line_geometries = []
    for _, row in df_lines.iterrows():
        start_id, end_id = row['StartNode'], row['EndNode']
        if start_id in node_dict and end_id in node_dict:
            start_coord = node_dict[start_id]
            end_coord = node_dict[end_id]
            # Construct tuples for coordinates
            line = LineString([
                (start_coord['Longitude'], start_coord['Latitude']),
                (end_coord['Longitude'], end_coord['Latitude'])
            ])
            line_geometries.append({'StartNode': start_id, 'EndNode': end_id, 'geometry': line})

    # Convert to GeoDataFrame
    gdf = gpd.GeoDataFrame(line_geometries, geometry='geometry', crs="EPSG:4326")

    # Save as shapefile in the specified directory
    gdf.to_file(output_shp)
    print(f" Saved: {output_shp}")
# ------------------------------------------------------------------------------
# 3. Convert Each Connectivity File to a Separate Shapefile in the Given Directory
# ------------------------------------------------------------------------------
os.makedirs(_shapefiles, exist_ok=True)
output_dir = _shapefiles

convert_to_shapefile(
    os.path.join(_galveston, "INCORE_EPN_Galveston_UndergroundDistConnectivity.csv"),
    os.path.join(output_dir, "Galveston_Underground_Lines.shp")
)

convert_to_shapefile(
    os.path.join(_galveston, "INCORE_EPN_Galveston_TransmissionConnectivity.csv"),
    os.path.join(output_dir, "Galveston_Transmission_Lines.shp")
)

convert_to_shapefile(
    os.path.join(_galveston, "INCORE_EPN_Galveston_OverheadDistConnectivity.csv"),
    os.path.join(output_dir, "Galveston_Overhead_Lines.shp")
)

print("\n All shapefiles saved in:", output_dir)

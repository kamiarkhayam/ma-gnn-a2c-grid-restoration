"""
node_data_to_shp

Convert power network node CSV to shapefile for GIS visualization.
Outputs Galveston_Nodes.shp in Galveston Shapefiles/Power_System/.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
import os

# Load CSV file (path relative to repository root)
_this_dir = os.path.dirname(os.path.abspath(__file__))
_codes_dir = os.path.dirname(_this_dir)
_base = os.path.dirname(_codes_dir)
csv_path = os.path.join(_base, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_NodeData.csv")
df = pd.read_csv(csv_path)

# Check actual column names
print("Columns in CSV:", df.columns)

# Adjust column names if necessary
longitude_col = "Lon"  # Update this based on print output
latitude_col = "Lat"  # Update this based on print output

# Ensure CSV has correct 'longitude' and 'latitude' columns
df['geometry'] = df.apply(lambda row: Point(row[longitude_col], row[latitude_col]), axis=1)

# Convert to GeoDataFrame
gdf = gpd.GeoDataFrame(df, geometry='geometry', crs="EPSG:4326")  # WGS 84

# Define output directory and shapefile path
output_dir = os.path.join(_base, "inputs", "Galveston Shapefiles", "Power_System")
shp_path = os.path.join(output_dir, "Galveston_Nodes.shp")

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# Save as Shapefile
gdf.to_file(shp_path)

print(f"Shapefile saved at: {shp_path}")

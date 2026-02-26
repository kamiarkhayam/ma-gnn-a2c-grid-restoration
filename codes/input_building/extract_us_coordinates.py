"""
extract_us_coordinates

Generate US mainland border coordinates for hurricane path validation.
Reconstructs mainland polygon from CSV; used to validate GAN-generated tracks.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point
import random

# Step 1: Load Mainland Coordinates from CSV (path relative to repository root)
_this_dir = os.path.dirname(os.path.abspath(__file__))
_codes_dir = os.path.dirname(_this_dir)
_base = os.path.dirname(_codes_dir)
csv_path = os.path.join(_base, "inputs", "us_mainland_border_coords.csv")
df_coords = pd.read_csv(csv_path)
print("Mainland coordinates loaded from CSV.")
print(df_coords.head())

# Reconstruct the mainland polygon
mainland_polygon = Polygon(zip(df_coords['Longitude'], df_coords['Latitude']))
if not mainland_polygon.is_valid:
    print("Error: Mainland polygon is invalid.")
    exit()

# Step 2: Generate Hurricane Tracks with Controlled Start and End Points
def generate_hurricane_tracks(num_tracks, num_steps, start_lon_range, start_lat_range, end_lon_range, end_lat_range):
    """
    Generates hurricane tracks that start in one region and end in another.
    """
    tracks = []
    for track_id in range(num_tracks):
        # Generate starting and ending points
        start_lon = random.uniform(*start_lon_range)
        start_lat = random.uniform(*start_lat_range)
        end_lon = random.uniform(*end_lon_range)
        end_lat = random.uniform(*end_lat_range)
        
        # Generate the track
        track = []
        for step in range(num_steps):
            # Interpolate between start and end points
            fraction = step / (num_steps - 1)
            lon = start_lon + fraction * (end_lon - start_lon)
            lat = start_lat + fraction * (end_lat - start_lat)
            track.append({'time': f'T{track_id:02d}_S{step:02d}', 'coordinates': (lon, lat)})
        tracks.append(track)
    return tracks

# Generate random hurricane tracks
num_tracks = 5
num_steps = 20
start_lon_range = (-100, -80)  # Define the starting longitude range
start_lat_range = (20, 30)     # Define the starting latitude range
end_lon_range = (-80, -100)    # Define the ending longitude range
end_lat_range = (30, 40)       # Define the ending latitude range

hurricane_tracks = generate_hurricane_tracks(
    num_tracks, num_steps, start_lon_range, start_lat_range, end_lon_range, end_lat_range
)

# Step 3: Identify Landfall
def identify_landfall(hurricane_track, mainland_polygon):
    """
    Identifies the time step of landfall for a hurricane track.
    """
    landfall_steps = []
    for step in hurricane_track:
        point = Point(step['coordinates'])
        if mainland_polygon.contains(point):
            landfall_steps.append(step)
    return landfall_steps

# Identify landfall for each hurricane track
landfall_data = []
for track in hurricane_tracks:
    landfall = identify_landfall(track, mainland_polygon)
    landfall_data.append(landfall)

# Step 4: Plot Tracks and Landfalls
plt.figure(figsize=(12, 8))
plt.title("Hurricane Tracks and Landfalls")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

# Plot mainland boundary
plt.plot(df_coords['Longitude'], df_coords['Latitude'], color='black', linestyle='-', linewidth=2, label='Mainland Border')

# Plot each hurricane track
colors = ['blue', 'green', 'red', 'purple', 'orange']
for track_id, track in enumerate(hurricane_tracks):
    track_coords = [step['coordinates'] for step in track]
    track_lon, track_lat = zip(*track_coords)
    plt.plot(track_lon, track_lat, label=f"Track {track_id+1}", color=colors[track_id % len(colors)])
    
    # Plot all points on the track
    plt.scatter(track_lon, track_lat, color=colors[track_id % len(colors)], s=20, alpha=0.5)

    # Highlight landfall points
    if landfall_data[track_id]:
        landfall_coords = [step['coordinates'] for step in landfall_data[track_id]]
        landfall_lon, landfall_lat = zip(*landfall_coords)
        plt.scatter(landfall_lon, landfall_lat, color='red', edgecolor='black', s=100, label=f"Landfall Track {track_id+1}")

# Add legend
plt.legend()
plt.grid(True)
plt.show()

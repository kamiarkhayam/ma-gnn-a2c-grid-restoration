"""
hazard_generation

Generate hurricane paths from trained GAN; identify landfall; assign wind intensity
with exponential decay; compute Rmax (Vickery & Wadhera) and wind speeds at Harris
County points via Holland model. Used for hazard scenario construction.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import sys
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from shapely.geometry import Polygon, Point
import scipy.stats as stats

# (A) Load the CSV-based Mainland Polygon  (paths relative to repository root)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODES_DIR = os.path.dirname(_THIS_DIR)
BASE = os.path.dirname(_CODES_DIR)
csv_path = os.path.join(BASE, "inputs", "us_mainland_border_coords.csv")
df_coords = pd.read_csv(csv_path)
print("Mainland coordinates loaded from CSV.")

mainland_polygon = Polygon(zip(df_coords['Longitude'], df_coords['Latitude']))
if not mainland_polygon.is_valid:
    print("Error: Mainland polygon is invalid.")
    sys.exit(1)

# (B) Harris County bounding box polygon
maxX = -94.92101
maxY = 30.189343
minX = -95.960043
minY = 29.490168
harris_bbox = Polygon([
    (minX, minY),
    (minX, maxY),
    (maxX, maxY),
    (maxX, minY)
])

################################################################################
# 1. LOAD THE MULTI-GENERATOR CLASS (CoordGenerator) IF NEEDED
#    We'll assume you have it in "gan_hurricane_path_generation.py".
################################################################################
sys.path.insert(0, os.path.join(BASE, "codes", "input_building"))
try:
    from gan_hurricane_path_generation import CoordGenerator
except ImportError:
    print("Could not import CoordGenerator from gan_hurricane_path_generation.py. "
          "Please ensure the file path is correct.")
    sys.exit(1)

################################################################################
# 2. DEFINE A UTILITY TO PICK ONE CHECKPOINT, LOAD THE GENERATOR, AND SAMPLE
################################################################################
def load_random_generator_and_sample(latent_dim=32, seq_len=100, device='cpu'):
    """
    Loads one of the three saved generator checkpoints (epochs 75, 90, 105)
    at random, creates a single track (N_SAMPLES=1) using a random latent vector,
    and returns a list of (lon, lat) points.
    """
    # Paths to your three generator checkpoints
    generator_paths = [
        os.path.join(BASE, "checkpoints", "generator_epoch75.pth"),
        os.path.join(BASE, "checkpoints", "generator_epoch90.pth"),
        os.path.join(BASE, "checkpoints", "generator_epoch105.pth")
    ]

    # Randomly pick one checkpoint
    chosen_path = random.choice(generator_paths)
    print(f"[INFO] Using checkpoint: {chosen_path}")

    # Create generator and load weights
    gen = CoordGenerator(latent_dim=latent_dim, hidden_dim=128, num_layers=3, dropout=0.3).to(device)
    gen.load_state_dict(torch.load(chosen_path, map_location=device, weights_only=True))
    gen.eval()

    # Generate one sample (N_SAMPLES=1) with a random latent vector
    z = torch.randn(1, latent_dim, device=device) * 2.0
    with torch.no_grad():
        coords = gen(z, seq_len=seq_len).cpu().numpy()  # shape (1, seq_len, 2)

    # coords[0] is shape (seq_len, 2) => (lat, lon)
    # Reorder to (lon, lat) for landfall detection
    track_array = coords[0]
    track_lonlat = [(float(pt[1]), float(pt[0])) for pt in track_array]
    return track_lonlat

################################################################################
# 3. LAND-FALL DETECTION AND DECAY LOGIC
################################################################################
def find_first_landfall(track_lonlat, polygon):
    """
    Returns the index and (lon, lat) of the first track point inside 'polygon'.
    """
    for i, (lon, lat) in enumerate(track_lonlat):
        if polygon.contains(Point(lon, lat)) and (lon <= -85):
            return i, (lon, lat)
    return None, None

def approximate_distance_km(p1, p2):
    """
    Rough approximation of distance in km between two (lon, lat) points.
    """
    lon1, lat1 = p1
    lon2, lat2 = p2
    lat_mid = np.radians((lat1 + lat2) / 2.0)
    km_per_degree_lon = 111.321 * np.cos(lat_mid)
    km_per_degree_lat = 111.0
    d_lon = lon2 - lon1
    d_lat = lat2 - lat1
    dist_x = d_lon * km_per_degree_lon
    dist_y = d_lat * km_per_degree_lat
    return np.sqrt(dist_x**2 + dist_y**2)

def intensity_decay_with_distance(I0, distance, kd=0.003):
    """
    I(d) = I0 * exp(-kd * distance)
    """
    return I0 * np.exp(-kd * distance)

def extend_track_if_needed(track_lonlat, start_index, min_speed=20.0,
                           step_km=15.0, kd=0.003):
    """
    From landfall onward, compute distance-based decay.
    If track ends but intensity is still > min_speed, keep stepping in last heading.
    """
    extended_track = track_lonlat[start_index:]
    distances = [0.0]
    intensities = []

    # Random intensity at landfall
    # Gamma distribution parameters from the fitting script (units in knots)
    gamma_params = (2.8443029489547413, 22.07726110971529, 16.20587569107012)  # (shape, loc, scale)
    
    # Define the Gamma distribution
    gamma_dist = stats.gamma
    
    # Sample from the Gamma distribution (units in knots)
    I_landfall_knots = gamma_dist.rvs(*gamma_params)
    
    # Convert sampled value from knots to m/s (1 knot = 0.514444 m/s)
    I_landfall = I_landfall_knots * 0.514444


    # Existing track
    for i in range(start_index+1, len(track_lonlat)):
        d_step = approximate_distance_km(track_lonlat[i-1], track_lonlat[i])
        distances.append(distances[-1] + d_step)

    for d in distances:
        intensities.append(intensity_decay_with_distance(I_landfall, d, kd=kd))

    # Extend if needed
    while intensities[-1] > min_speed:
        if len(extended_track) > 1:
            p1, p2 = extended_track[-2], extended_track[-1]
        else:
            p1 = p2 = extended_track[-1]

        heading_dx = p2[0] - p1[0]
        heading_dy = p2[1] - p1[1]
        heading_dist = approximate_distance_km(p1, p2)
        if heading_dist < 1e-9:
            heading_dist = 0.0001

        scale = step_km / heading_dist
        new_lon = p2[0] + heading_dx * scale
        new_lat = p2[1] + heading_dy * scale

        extended_track.append((new_lon, new_lat))
        distances.append(distances[-1] + step_km)
        intensities.append(intensity_decay_with_distance(I_landfall, distances[-1], kd=kd))

    return extended_track, intensities

################################################################################
# 4. Rmax (Vickery & Wadhera) + Holland Wind
################################################################################

def compute_rmax_atlantic(V_ms):
    """
    Rmax = 46.3 * e^(-0.0153 * Vmax_knots)
    """
    V_knots = V_ms * 1.94384
    return 46.3 * np.exp(-0.0153 * V_knots)

def holland_wind_speed(Vmax, rmax, r, B=1.5):
    """
    V(r) = Vmax * ( (Rmax / r)^B ) * exp[1 - (Rmax / r)^B ]
    """
    if r < 1e-9:
        return Vmax
    term = (rmax / r)**B
    return Vmax * term * np.exp(1 - term)

################################################################################
# 5. MAIN DEMO
################################################################################

def main():
    device = "cpu"  # or "cuda" if available
    LATENT_DIM = 32
    SEQ_LEN = 100

    # (A) Generate a single hurricane track from one random epoch
    track_lonlat = load_random_generator_and_sample(
        latent_dim=LATENT_DIM, 
        seq_len=SEQ_LEN,
        device=device
    )

    # (B) Identify the first landfall
    landfall_idx, landfall_pt = find_first_landfall(track_lonlat, mainland_polygon)
    if landfall_idx is None:
        print("[INFO] No landfall found for this generated track.")
        return
    print(f"[INFO] First landfall at idx={landfall_idx}, coords={landfall_pt}")

    # (C) Extend track if needed + compute intensities
    extended_track, intensities = extend_track_if_needed(
        track_lonlat,
        landfall_idx,
        min_speed=20.0,
        step_km=15.0,
        kd=0.003
    )

    # (D) Compute Rmax each time step
    rmax_list = [compute_rmax_atlantic(I_m_s) for I_m_s in intensities]

    # (E) Generate 20 random points in Harris County bounding box
    points_harris = []
    for _ in range(20):
        rx = random.uniform(minX, maxX)
        ry = random.uniform(minY, maxY)
        points_harris.append((rx, ry))

    # (F) Compute Holland wind speeds for each step
    B = 1.05 * np.log(intensities[0]) - 2.32 #Linear regression
    time_step_data = []
    for idx, (eye, I_t, rmax_t) in enumerate(zip(extended_track, intensities, rmax_list)):
        # eye = (lon, lat)
        winds_at_points = []
        for pt in points_harris:
            dist_km = approximate_distance_km(eye, pt)
            v_pt = holland_wind_speed(I_t, rmax_t, dist_km, B=B)
            winds_at_points.append(v_pt)

        time_step_data.append({
            'time_index': idx,
            'eye': eye,
            'intensity': I_t,
            'rmax': rmax_t,
            'winds': winds_at_points
        })

    # (G) Plot the extended track
    plt.figure(figsize=(8,6))
    track_lons, track_lats = zip(*extended_track)
    plt.plot(track_lons, track_lats, '-o', label='Extended Track', color='b')
    # Mainland border
    plt.plot(df_coords['Longitude'], df_coords['Latitude'], color='k', linewidth=2, label='Mainland Border')
    # Random points in Harris
    for pt in points_harris:
        plt.scatter(pt[0], pt[1], color='r', marker='x')
    plt.title("Hurricane Track (GAN) + Harris County Points + Mainland Border")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.legend()
    plt.grid(True)
    plt.show()

    print("[INFO] Done. Example of first time-step data:")
    print(time_step_data[0])

if __name__ == "__main__":
    main()

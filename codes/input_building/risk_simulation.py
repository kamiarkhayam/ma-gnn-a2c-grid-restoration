"""
risk_simulation

Core simulation module: build network graph, sample hurricane scenarios from
filtered HURDAT2, apply damage via fragility curves, run restoration with RL/
rule-based/GA. Exports build_full_network(), run_simulation(), etc.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point
import scipy.stats as stats
import scipy.special as sp
from scipy.stats import lognorm
import networkx as nx
import copy
import pickle

# Setup paths before importing gan_hurricane_path_generation
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODES_DIR = os.path.dirname(_THIS_DIR)
BASE = os.path.dirname(_CODES_DIR)
sys.path.insert(0, os.path.join(BASE, "codes", "input_building"))
from gan_hurricane_path_generation import build_dataset

# Set random seed for reproducibility
SEED = 32  # You can use any integer you prefer

random.seed(SEED)            # Python's built-in random module
np.random.seed(SEED)         # NumPy
torch.manual_seed(SEED)      # PyTorch CPU
torch.cuda.manual_seed(SEED) # PyTorch GPU (if available)
torch.cuda.manual_seed_all(SEED) # PyTorch multi-GPU

# Ensure deterministic behavior in PyTorch (may slow down training)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -------------- Setup File Paths  (relative to repository root) --------------
# Path to US mainland border coordinates CSV (for landfall detection)
mainland_csv = os.path.join(BASE, "inputs", "us_mainland_border_coords.csv")

# Path to GAN training data
npz_path = os.path.join(BASE, "inputs", "Data", "filtered_hurdat2_for_GAN.npz")

# Path to Galveston power system node data (assumed to be in CSV format)
node_data_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_Node_Data_Processed.csv")

# Paths for connectivity files for transmission lines
transmission_lines_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_TransmissionConnectivity.csv")
distribution_lines_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_OverheadDistConnectivity.csv")
underground_distribution_lines_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_UndergroundDistConnectivity.csv")

# Define final output file paths.
final_nodes_path = os.path.join(BASE, "inputs", "Galveston Power System Data", "nodes_final.csv")
final_dist_path = os.path.join(BASE, "inputs", "Galveston Power System Data", "dist_lines_final.csv")

mc_results_path = os.path.join(BASE, "mc_results", "mc_results_2.pkl")

# -------------- Load the Mainland Polygon --------------
df_coords = pd.read_csv(mainland_csv)
mainland_polygon = Polygon(zip(df_coords['Longitude'], df_coords['Latitude']))
if not mainland_polygon.is_valid:
    raise ValueError("Invalid mainland polygon loaded from CSV.")

# -------------- Galveston bounding box example --------------
minX, maxX = -95.1183, -94.7205
minY, maxY = 29.0879, 29.2001

# -------------- Import or Define GAN-based Hurricane Generation Functions --------------
try:
    from gan_hurricane_path_generation import CoordGenerator
except ImportError:
    raise ImportError("Could not import CoordGenerator. Check your file path.")


def load_random_generator_and_sample(latent_dim=32, seq_len=100, device='cpu',
                                     coords_all=None, npz_path=None):
    """
    With 25% probability, samples a real track from the pre-built training data (coords_all).
    With 25% probability each, samples a generated track from one of the 3 checkpoints.
    Returns a list of (lon, lat) points.
    
    Either coords_all or npz_path must be provided if the 'real' option is chosen.
    """
    # Define the four choices.
    options = ['ep75', 'ep90', 'ep105', 'real']
    chosen = random.choice(options)
    
    if chosen == 'real':
        #print("[INFO] Sampling a real training track.")
        # Use pre-built dataset if provided, else build from npz_path.
        if coords_all is None:
            if npz_path is None:
                raise ValueError("Must provide either a pre-built dataset (coords_all) or an npz_path")
            coords_all = build_dataset(npz_path)
        # Pick one random track from the dataset
        idx = random.randint(0, coords_all.shape[0] - 1)
        track = coords_all[idx]
        # Reorder from (lat, lon) to (lon, lat)
        track_lonlat = [(float(pt[1]), float(pt[0])) for pt in track]
        return track_lonlat
    else:
        # Map the option to a checkpoint path
        checkpoint_paths = {
            'ep75': os.path.join(BASE, "checkpoints", "generator_epoch75.pth"),
            'ep90': os.path.join(BASE, "checkpoints", "generator_epoch90.pth"),
            'ep105': os.path.join(BASE, "checkpoints", "generator_epoch105.pth")
        }
        chosen_path = checkpoint_paths[chosen]
        #print(f"[INFO] Using generator checkpoint: {chosen_path}")
        
        # Create generator and load weights
        gen = CoordGenerator(latent_dim=latent_dim, hidden_dim=128, num_layers=3, dropout=0.3).to(device)
        gen.load_state_dict(torch.load(chosen_path, map_location=device, weights_only=True))
        gen.eval()
        
        # Generate one sample using a random latent vector
        z = torch.randn(1, latent_dim, device=device) * 2.0
        with torch.no_grad():
            coords = gen(z, seq_len=seq_len).cpu().numpy()  # shape (1, seq_len, 2)
        
        # Reorder to (lon, lat) for consistency
        track_array = coords[0]
        track_lonlat = [(float(pt[1]), float(pt[0])) for pt in track_array]
        return track_lonlat

def find_first_landfall(track_lonlat, polygon):
    """
    Returns the index and (lon, lat) of the first track point inside 'polygon'.
    """
    for i, (lon, lat) in enumerate(track_lonlat):
        if polygon.contains(Point(lon, lat)) and (lon <= -85):
            return i, (lon, lat)
    return None, None

def landfall_within_proximity(landfall_pt, minX, maxX, minY, maxY, threshold_km=50):
    """
    Check if 'landfall_pt' (lon, lat) is within 'threshold_km' kilometers
    of the center of the Galveston bounding box defined by [minX, maxX, minY, maxY].
    """
    center_lon = (minX + maxX) / 2.0
    center_lat = (minY + maxY) / 2.0
    dist_km = approximate_distance(landfall_pt, (center_lon, center_lat))
    print(f'distance = {dist_km}')
    return (dist_km <= threshold_km)

# Helper: approximate distance between two (lon, lat) points.
def approximate_distance(p1, p2):
    lon1, lat1 = p1
    lon2, lat2 = p2
    lat_mid = np.radians((lat1 + lat2) / 2.0)
    km_per_degree_lon = 111.321 * np.cos(lat_mid)
    km_per_degree_lat = 111.0
    d_lon = lon2 - lon1
    d_lat = lat2 - lat1
    return np.sqrt((d_lon * km_per_degree_lon)**2 + (d_lat * km_per_degree_lat)**2)

# Vectorized function to compute pairwise distances and return the pair with minimum distance.
def vectorized_min_distance(comp_nodes, main_nodes, G):
    # Get coordinates for comp_nodes and main_nodes.
    comp_coords = np.array([[G.nodes[n]['lon'], G.nodes[n]['lat']] for n in comp_nodes])
    main_coords = np.array([[G.nodes[n]['lon'], G.nodes[n]['lat']] for n in main_nodes])
    # Compute pairwise differences.
    diff = comp_coords[:, np.newaxis, :] - main_coords[np.newaxis, :, :]  # shape (len(comp), len(main), 2)
    # Compute lat_mid for each pair.
    lat1 = comp_coords[:, 1][:, np.newaxis]
    lat2 = main_coords[:, 1][np.newaxis, :]
    lat_mid = np.radians((lat1 + lat2) / 2.0)
    km_per_degree_lon = 111.321 * np.cos(lat_mid)
    km_per_degree_lat = 111.0
    d_lon = diff[:, :, 0] * km_per_degree_lon
    d_lat = diff[:, :, 1] * km_per_degree_lat
    dists = np.sqrt(d_lon**2 + d_lat**2)
    min_idx = np.unravel_index(np.argmin(dists), dists.shape)
    return comp_nodes[min_idx[0]], main_nodes[min_idx[1]], dists[min_idx]

def approximate_distance_km(p1, p2):
    """
    Compute the Euclidean distance (in km) between two sets of (lon, lat) points.
    
    Parameters:
      - p1: NumPy array of shape (n, 2) containing points (lon, lat).
      - p2: NumPy array of shape (m, 2) containing points (lon, lat).
    
    Returns:
      - distances: NumPy array of shape (n, m) where distances[i, j] is the 
                   approximate distance (km) between p1[i] and p2[j].
   """
    p1 = np.atleast_2d(p1)   # shape: (n, 2)
    p2 = np.atleast_2d(p2)   # shape: (m, 2)
    lon1 = p1[:, 0][:, None]  # shape: (n, 1)
    lat1 = p1[:, 1][:, None]  # shape: (n, 1)
    lon2 = p2[:, 0][None, :]  # shape: (1, m)
    lat2 = p2[:, 1][None, :]  # shape: (1, m)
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
                           step_km=15.0, kd=0.003, intensity=None):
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
    I_landfall_knots = gamma_dist.rvs(*gamma_params).item()
    
    # Convert sampled value from knots to m/s (1 knot = 0.514444 m/s)
    I_landfall = I_landfall_knots * 0.514444
    
    # Sample intensity change multiplier
    intensity_change = (np.random.lognormal(1.6564, 0.5396) - 2.5) / 100 + 1
    
    # Adjusted intensity at landfall
    I_landfall *= intensity_change * 2
    
    if intensity:
        I_landfall = intensity * 0.514444
    print(f'landfall speed = {I_landfall}')
    

    # Existing track
    for i in range(start_index+1, len(track_lonlat)):
        d_step = approximate_distance(track_lonlat[i-1], track_lonlat[i]).item()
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
        heading_dist = approximate_distance(p1, p2)
        if heading_dist < 1e-9:
            heading_dist = 0.0001

        scale = step_km / heading_dist
        new_lon = p2[0] + heading_dx * scale
        new_lat = p2[1] + heading_dy * scale

        extended_track.append((new_lon, new_lat))
        distances.append(distances[-1] + step_km)
        intensities.append(intensity_decay_with_distance(I_landfall, distances[-1], kd=kd))

    return extended_track, intensities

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

# -------------- Damage Functions --------------
def compute_substation_damage(wind_speeds):
    """
    Vectorized version of compute_substation_damage.
    
    Parameters:
      - wind_speeds: numpy array of wind speeds (mph) at substation locations.
    
    Returns:
      - damage_states: numpy array of strings (e.g. "None", "Moderate", "Severe", "Complete")
      - functionality_status: numpy array of integers (1 = operational, 0 = not operational)
    """
    # Fragility parameters for urban terrain (type 5)
    fragility_params = {
        "Moderate": {"mu": 5.068, "sigma": 0.136},
        "Severe": {"mu": 5.204, "sigma": 0.147},
        "Complete": {"mu": 5.523, "sigma": 0.132},
    }
    
    ln_ws = np.log(wind_speeds)  # vector of log wind speeds
    
    # Compute probabilities (all are arrays of the same shape as ln_ws)
    prob_complete = stats.norm.cdf(ln_ws, loc=fragility_params["Complete"]["mu"], scale=fragility_params["Complete"]["sigma"])
    prob_severe = stats.norm.cdf(ln_ws, loc=fragility_params["Severe"]["mu"], scale=fragility_params["Severe"]["sigma"]) - prob_complete
    prob_moderate = stats.norm.cdf(ln_ws, loc=fragility_params["Moderate"]["mu"], scale=fragility_params["Moderate"]["sigma"]) - prob_complete - prob_severe
    prob_none = 1 - (prob_moderate + prob_severe + prob_complete)
    
    
    # Generate one random number per node
    rand_vals = np.random.uniform(0, 1, size=ln_ws.shape)
    
    # Initialize arrays for damage states and functionality
    damage_states = np.empty(ln_ws.shape, dtype=object)
    func_status = np.empty(ln_ws.shape, dtype=int)
    
    # Using vectorized boolean masks:
    mask_none = rand_vals < prob_none
    mask_moderate = (rand_vals >= prob_none) & (rand_vals < (prob_none + prob_moderate))
    mask_severe = (rand_vals >= (prob_none + prob_moderate)) & (rand_vals < (prob_none + prob_moderate + prob_severe))
    mask_complete = rand_vals >= (prob_none + prob_moderate + prob_severe)
    
    damage_states[mask_none] = "None"
    func_status[mask_none] = 1
    damage_states[mask_moderate] = "Moderate"
    func_status[mask_moderate] = 1
    damage_states[mask_severe] = "Severe"
    func_status[mask_severe] = 0
    damage_states[mask_complete] = "Complete"
    func_status[mask_complete] = 0
    
    return damage_states, func_status




def compute_tower_damage(wind_speeds, eye_locations, tower_locations, adj_nodes1, adj_nodes2):
    """
    Vectorized computation of the damage state and functionality status of transmission towers.
    from "Fragility Analysis of Transmission Line Subjected to Wind Loading"
    
    Parameters:
      - wind_speeds: numpy array of shape (N,) representing wind speeds (m/s) at tower locations.
      - eye_locations: either a tuple (E_x, E_y) or a NumPy array of shape (N,2) representing 
                       the hurricane eye locations for each tower.
      - tower_locations: numpy array of shape (N,2), where each row is (T_x, T_y) for each tower.
      - adj_nodes1: numpy array of shape (N,2), where each row is (A_x, A_y) for the first adjacent node of each tower.
      - adj_nodes2: numpy array of shape (N,2), where each row is (B_x, B_y) for the second adjacent node of each tower.
      
    Returns:
      - damage_states: list of damage states ('None', 'Slight', 'Moderate', 'Collapse') for each tower.
      - functionality_status: list of functionality status (1 = operational, 0 = not operational) for each tower.
    """

    N = wind_speeds.shape[0]

    # If eye_locations is a single tuple, expand it to an array of shape (N,2)
    if not isinstance(eye_locations, np.ndarray):
        eye_locations = np.tile(np.array(eye_locations), (N, 1))
    
    # Compute tower orientations (angle in degrees)
    delta_x_tower = adj_nodes2[:, 0] - adj_nodes1[:, 0]
    delta_y_tower = adj_nodes2[:, 1] - adj_nodes1[:, 1]
    theta_tower = np.degrees(np.arctan2(delta_y_tower, delta_x_tower))  # shape (N,)
    
    # Compute radial vectors from hurricane eye (per tower) to each tower
    delta_x_eye = tower_locations[:, 0] - eye_locations[:, 0]
    delta_y_eye = tower_locations[:, 1] - eye_locations[:, 1]
    
    # Compute tangential wind direction (90° counterclockwise from radial direction)
    theta_wind = np.degrees(np.arctan2(delta_x_eye, -delta_y_eye))  # shape (N,)
    
    # Compute wind attack angle (difference between wind direction and tower orientation)
    theta_attack = np.abs(theta_wind - theta_tower) % 90  # shape (N,)
    
    # Define available fragility angles and determine closest one for each tower
    available_angles = np.array([0, 22.5, 45, 67.5, 90])
    diff = np.abs(theta_attack[:, None] - available_angles[None, :])  # shape (N,5)
    closest_idx = np.argmin(diff, axis=1)  # shape (N,)
    closest_angles = available_angles[closest_idx]  # shape (N,)
    
    # Fragility curve parameters for different wind attack angles (from Fig. 17)
    fragility_params = {
        0:    {"a": 0.584, "b": -2.21, "c": 0.0991, "beta": 0.0549},
        22.5: {"a": 0.632, "b": -2.30, "c": 0.0974, "beta": 0.0502},
        45:   {"a": 0.453, "b": -0.851, "c": 0.0132, "beta": 0.0768},
        67.5: {"a": 0.342, "b": -0.0381, "c": 0.0238, "beta": 0.00515},
        90:   {"a": 0.322, "b": 0.154,  "c": 0.00409, "beta": 0.101}
    }
    # Build parameter arrays for each tower based on its closest attack angle.
    a_array = np.array([fragility_params[angle]["a"] for angle in closest_angles])
    b_array = np.array([fragility_params[angle]["b"] for angle in closest_angles])
    c_array = np.array([fragility_params[angle]["c"] for angle in closest_angles])
    beta_array = np.array([fragility_params[angle]["beta"] for angle in closest_angles])
    
    # Limit state displacements (from Table 4)
    ls_slight = 0.245    # 50% of collapse displacement
    ls_moderate = 0.368  # 75% of collapse displacement
    ls_collapse = 0.49   # 100% of collapse displacement
    
    # Compute the log-quadratic fragility function for each tower:
    ln_wind = np.log(wind_speeds)  # shape (N,)
    ln_EDP = a_array * (ln_wind ** 2) + b_array * ln_wind + np.log(c_array)  # shape (N,)
    
    # Compute probabilities for each damage state
    prob_collapse = stats.norm.cdf((ln_EDP - np.log(ls_collapse)) / beta_array)
    prob_moderate = stats.norm.cdf((ln_EDP - np.log(ls_moderate)) / beta_array) - prob_collapse
    prob_slight = stats.norm.cdf((ln_EDP - np.log(ls_slight)) / beta_array) - prob_collapse - prob_moderate
    prob_none = 1 - (prob_slight + prob_moderate + prob_collapse)                               
    
    
    # Generate one random value per tower
    rand_values = np.random.uniform(0, 1, size=N)
    
    # Determine damage state for each tower using vectorized selection.
    conditions = [rand_values < prob_none,
                  rand_values < (prob_none + prob_slight),
                  rand_values < (prob_none + prob_slight + prob_moderate)]
    choices = np.array(["None", "Slight", "Moderate"])
    damage_states = np.select(conditions, choices, default="Collapse")
    
    # Functionality: towers with "None" or "Slight" damage are functional (1); others are not (0)
    functionality_status = np.where((damage_states == "None") | (damage_states == "Slight"), 1, 0)
    
    return damage_states.tolist(), functionality_status.tolist()





def compute_pole_damage(wind_speeds, eye_locations, pole_locations, adj_nodes1, adj_nodes2, pole_data):
    """
    Vectorized computation of the damage state and functionality status of wood utility poles 
    given wind speeds and hurricane parameters.
    from "Multi-dimensional wind fragility functions for wood utility poles"
    
    Parameters:
      - wind_speeds: numpy array of shape (N,) representing wind speeds (m/s) at pole locations.
      - eye_locations: either a tuple (E_x, E_y) or a numpy array of shape (N,2) representing 
                       the hurricane eye locations for each pole.
      - pole_locations: numpy array of shape (N,2), where each row is (P_x, P_y) for each pole.
      - adj_nodes1: numpy array of shape (N,2), where each row is (A_x, A_y) for the first adjacent pole.
      - adj_nodes2: numpy array of shape (N,2), where each row is (B_x, B_y) for the second adjacent pole.
      - pole_data: dictionary with keys:
            - "class": (N,) array of ANSI class numbers (only for wood poles).
            - "height": (N,) array of pole heights in meters.
            - "span_length": (N,) array of conductor span lengths in meters.
    
    Returns:
      - damage_states: list of damage states ('None', 'Collapse') for each pole.
      - functionality_status: list of functionality status (1 = operational, 0 = not operational) for each pole.
    """

    # Ensure eye_locations is an array of shape (N,2)
    N = wind_speeds.shape[0]
    if not isinstance(eye_locations, np.ndarray):
        eye_locations = np.tile(np.array(eye_locations), (N, 1))
    elif eye_locations.ndim == 1:
        eye_locations = np.tile(eye_locations, (N, 1))
    
    # Convert inputs to arrays (if not already)
    wind_speeds = np.asarray(wind_speeds, dtype=float)  # shape (N,)
    pole_locations = np.asarray(pole_locations, dtype=float)  # shape (N,2)
    adj_nodes1 = np.asarray(adj_nodes1, dtype=float)  # shape (N,2)
    adj_nodes2 = np.asarray(adj_nodes2, dtype=float)  # shape (N,2)
    pole_class = np.asarray(pole_data["class"], dtype=int)  # shape (N,)
    height = np.asarray(pole_data["height"], dtype=float)   # shape (N,)
    span_length = np.asarray(pole_data["span_length"], dtype=float)  # shape (N,)

    # Compute pole orientation (angle in degrees) vectorized
    delta_x_pole = adj_nodes2[:, 0] - adj_nodes1[:, 0]
    delta_y_pole = adj_nodes2[:, 1] - adj_nodes1[:, 1]
    theta_pole = np.degrees(np.arctan2(delta_y_pole, delta_x_pole))  # shape (N,)

    # Compute radial vectors from hurricane eye to each pole (element-wise)
    delta_x_eye = pole_locations[:, 0] - eye_locations[:, 0]
    delta_y_eye = pole_locations[:, 1] - eye_locations[:, 1]
    # Tangential wind direction (90° counterclockwise from radial)
    theta_wind = np.degrees(np.arctan2(delta_x_eye, -delta_y_eye))  # shape (N,)

    # Compute wind attack angle (difference between wind direction and pole orientation)
    theta_attack = np.abs(theta_wind - theta_pole) % 90  # shape (N,)

    # Approximate conductor area (Assumption: 3 conductors, 11mm diameter)
    conductor_area = 3 * 0.011 * span_length  # shape (N,)

    # Fragility model coefficients for each ANSI pole class.
    fragility_params = {
        1: {"mu": [6.796, -0.0101, -0.06515, 0.00616, -0.06736, 0.00003251, -0.001243, 0.004034, 
           -0.0000005851, -0.00001203, -0.0001332, 0.0002266, 0.001649, -0.000005210, 0.0005313], 
            "sigma": [0.1522, 0.0001111, 0.0008277, -0.002052, -0.0001701, -0.0000003334, 0.000005995, 
              -0.00004556, 0.0000002687, 0.000002605, 0.00006349, -0.000002926, -0.00002166, 0.000003454, 0.000001269]},
        2: {"mu": [6.746, -0.01064, -0.06855, 0.006348, -0.06693, 0.00003592, -0.001272, 0.004316, 
           -0.000001075, -0.00001347, -0.0001306, 0.0002306, 0.001670, -0.000007642, 0.0005307], 
            "sigma": [0.1558, 0.0001138, 0.0009836, -0.002223, -0.00006356, -0.0000004662, 0.000004661, 
              -0.00005746, 0.0000005576, 0.000003573, 0.00006485, -0.000002727, -0.00002260, 0.000006245, 0.000001338]},
        3: {"mu": [6.705, -0.01128, -0.07239, 0.006587, -0.06723, 0.00004004, -0.001302, 0.004629, 
           -0.000001403, -0.00001669, -0.0001367, 0.0002341, 0.001692, -0.00001123, 0.0005356], 
            "sigma": [0.1587, 0.0001423, 0.001161, -0.002381, -0.00007346, -0.0000006022, 0.000003491, 
              -0.00006414, 0.0000004244, 0.0000008275, 0.00006645, -0.000002983, -0.00002169, 0.00001008, 0.000001676]},
        4: {"mu": [6.642, -0.01202, -0.07682, 0.006727, -0.06606, 0.00004451, -0.001331, 0.004933, 
           -0.000001737, -0.00001241, -0.0001384, 0.0002408, 0.001735, -0.00001306, 0.0005489], 
            "sigma": [0.1576, 0.0001684, 0.001518, -0.002435, -0.000001776, -0.0000006038, 0.000002644, 
              -0.00007853, 0.0000001375, 0.000005189, 0.00006768, -0.000003132, -0.00002075, 0.00001167, -0.000001115]},
        5: {"mu": [6.597, -0.01285, -0.08189, 0.00685, -0.0654, 0.00004979, -0.001368, 0.005333, 
           -0.0000007649, -0.000003429, -0.0001405, 0.0002438, 0.001743, -0.00001836, 0.0005301], 
            "sigma": [0.1497, 0.0002763, 0.002362, -0.002293, 0.00006042, -0.0000005062, 0.000001237, 
              -0.00007755, -0.000002332, -0.00002446, 0.00006829, -0.000004114, -0.00002209, 0.00001401, -0.0000002003]},
        6: {"mu": [6.512, -0.01390, -0.08843, 0.006719, -0.06103, 0.00005515, -0.001404, 0.005761, 
           0.000001329, 0.00001609, -0.0001416, 0.0002527, 0.001786, -0.00001924, 0.0004767], 
            "sigma": [0.1397, 0.0003907, 0.003414, -0.001967, -0.0001309, -0.0000002888, -0.000005460, 
              -0.00009306, -0.000005239, -0.00004671, 0.00006793, -0.000004059, -0.00001582, 0.00001275, -0.000002981]},
        7: {"mu": [6.478, -0.01502, -0.09623, 0.006447, -0.05769, 0.00006149, -0.001427, 0.006283, 
           0.000004534, 0.00004580, -0.0001420, 0.0002572, 0.001811, -0.00002027, 0.0004138], 
            "sigma": [0.1288, 0.0005202, 0.004527, -0.001592, 0.0002546, -0.00000006594, -0.00001995, 
              -0.0001031, -0.000007959, -0.00006315, 0.00006677, -0.000004626, -0.00001984, 0.00001023, -0.000001726]}

    }
    # Vectorize mapping from pole_class to parameter arrays.
    mu_params = np.array([fragility_params[c]["mu"] for c in pole_class])      # shape (N, 5)
    sigma_params = np.array([fragility_params[c]["sigma"] for c in pole_class])  # shape (N, 5)

    age = 50.0  # assume 50 years old

    # Compute mean fragility (μ) for each pole using the full response surface equation
    mu_val = (mu_params[:, 0] +
              mu_params[:, 1] * theta_attack +
              mu_params[:, 2] * conductor_area +
              mu_params[:, 3] * age +
              mu_params[:, 4] * height +
              mu_params[:, 5] * theta_attack**2 +
              mu_params[:, 6] * conductor_area * theta_attack +
              mu_params[:, 7] * conductor_area**2 +
              mu_params[:, 8] * theta_attack * age +
              mu_params[:, 9] * conductor_area * age +
              mu_params[:, 10] * age**2 +
              mu_params[:, 11] * theta_attack * height +
              mu_params[:, 12] * conductor_area * height +
              mu_params[:, 13] * age * height +
              mu_params[:, 14] * height**2)
    
    # Compute standard deviation (β) for each pole using the full response surface equation
    beta_val = (sigma_params[:, 0] +
                sigma_params[:, 1] * theta_attack +
                sigma_params[:, 2] * conductor_area +
                sigma_params[:, 3] * age +
                sigma_params[:, 4] * height +
                sigma_params[:, 5] * theta_attack**2 +
                sigma_params[:, 6] * conductor_area * theta_attack +
                sigma_params[:, 7] * conductor_area**2 +
                sigma_params[:, 8] * theta_attack * age +
                sigma_params[:, 9] * conductor_area * age +
                sigma_params[:, 10] * age**2 +
                sigma_params[:, 11] * theta_attack * height +
                sigma_params[:, 12] * conductor_area * height +
                sigma_params[:, 13] * age * height +
                sigma_params[:, 14] * height**2)
    
    # Compute probability of failure using the normal CDF on log(wind_speed)
    Z = (np.log(wind_speeds * 2.23694) - mu_val) / beta_val
    P_f = stats.norm.cdf(Z)  # shape (N,)
    
    # Generate one random value per pole
    rand_values = np.random.uniform(0, 1, size=N)
    
    # Determine damage state: if random < (1 - P_f), then no damage ("None"); else "Collapse".
    damage_states = np.where(rand_values < (1 - P_f), "None", "Collapse")
    functionality_status = np.where(rand_values < (1 - P_f), 1, 0)
    
    return damage_states.tolist(), functionality_status.tolist()



def compute_conductor_damage(wind_speeds, eye_locations, conductor_endpoints):
    """
    Vectorized computation of the failure state of transmission conductors under hurricane winds.
    from "Fragility models of electrical conductors in power transmission networks subjected to hurricanes"
    
    Parameters:
      - wind_speeds: numpy array of shape (N,) representing wind speeds (m/s) at conductor midpoints.
      - eye_locations: numpy array of shape (N,2) representing the hurricane eye locations 
                       corresponding to each conductor.
      - conductor_endpoints: numpy array of shape (N,4), where each row is (O_x, O_y, D_x, D_y) 
                             representing origin and destination locations of each conductor.
    
    Returns:
      - failure_states: list of failure status (1 = failed, 0 = operational) for each conductor.
    """
    N = wind_speeds.shape[0]
    
    # Compute conductor orientation (angle in degrees)
    delta_x_cond = conductor_endpoints[:, 2] - conductor_endpoints[:, 0]  # D_x - O_x
    delta_y_cond = conductor_endpoints[:, 3] - conductor_endpoints[:, 1]  # D_y - O_y
    theta_conductor = np.degrees(np.arctan2(delta_y_cond, delta_x_cond))  # shape (N,)
    
    # Compute conductor midpoint
    mid_x = (conductor_endpoints[:, 0] + conductor_endpoints[:, 2]) / 2
    mid_y = (conductor_endpoints[:, 1] + conductor_endpoints[:, 3]) / 2
    
    # Use vectorized hurricane eye locations: eye_locations is of shape (N,2)
    delta_x_eye = mid_x - eye_locations[:, 0]
    delta_y_eye = mid_y - eye_locations[:, 1]
    
    # Compute tangential wind direction (90° counterclockwise from radial direction)
    theta_wind = np.degrees(np.arctan2(delta_x_eye, -delta_y_eye))  # shape (N,)
    
    # Compute wind attack angle (difference between wind direction and conductor orientation)
    theta_attack = np.abs(theta_wind - theta_conductor) % 90  # shape (N,)
    theta_attack = np.minimum(theta_attack, 40)  # Cap at 40° to match fragility data
    
    # --- Fragility Parameter Interpolation ---
    keys = np.array([0, 10, 20, 30, 40], dtype=float)  # available yaw angles
    mu1_vals    = np.array([4.251, 4.266, 4.313, 4.398, 4.544])
    sigma1_vals = np.array([0.0245, 0.0244, 0.0245, 0.0283, 0.0385])
    mu2_vals    = np.array([4.267, 4.282, 4.330, 4.414, np.nan])
    sigma2_vals = np.array([0.0363, 0.0362, 0.0365, 0.0369, np.nan])
    Vcut_vals   = np.array([68, 69, 72, 77, 0])
    
    lower_idx = np.searchsorted(keys, theta_attack, side='right') - 1
    lower_idx = np.clip(lower_idx, 0, len(keys) - 1)  # Ensure within bounds
    
    upper_idx = lower_idx + 1
    upper_idx = np.clip(upper_idx, 0, len(keys) - 1)  # Ensure within bounds
    
    lower_yaw = keys[lower_idx]  # shape (N,)
    upper_yaw = keys[upper_idx]  # shape (N,)
    
    diff = upper_yaw - lower_yaw
    # Use np.divide with "where" to avoid division by zero
    weight = np.divide(theta_attack - lower_yaw, diff, out=np.zeros_like(theta_attack), where=(diff != 0))
    
    mu1_interp = mu1_vals[lower_idx]*(1 - weight) + mu1_vals[upper_idx]*weight
    sigma1_interp = sigma1_vals[lower_idx]*(1 - weight) + sigma1_vals[upper_idx]*weight
    mu2_interp = mu2_vals[lower_idx]*(1 - weight) + mu2_vals[upper_idx]*weight
    sigma2_interp = sigma2_vals[lower_idx]*(1 - weight) + sigma2_vals[upper_idx]*weight
    Vcut_interp = Vcut_vals[lower_idx]*(1 - weight) + Vcut_vals[upper_idx]*weight
    
    use_case1 = wind_speeds >= Vcut_interp
    mu_final = np.where(use_case1, mu1_interp, mu2_interp)
    sigma_final = np.where(use_case1, sigma1_interp, sigma2_interp)
    
    # Compute failure probability using vectorized operations
    Z = (np.log(wind_speeds) - mu_final) / (np.sqrt(2) * sigma_final)
    P_f = 0.5 + 0.5 * sp.erf(Z)
    
    rand_values = np.random.uniform(0, 1, size=N)
    failure_states = (rand_values < P_f).astype(int)
    func_states = (rand_values >= P_f).astype(int)
    
    return failure_states.tolist(), func_states.tolist()




# -------------- Restoration Time Mapping Functions --------------

def compute_pole_restoration_time(functionality_status, num_crews=3, mu=-0.3072, sigma=1.8404):
    """
    Compute the restoration time for each damaged pole using vectorized sampling.
    The crew-assignment step is inherently sequential and remains in a loop.
    from "Optimizing Service Restoration in Distribution Systems With Uncertain Repair Time and Demand"
    
    Parameters:
    - functionality_status: list or array of 0 (damaged) or 1 (functional) for each pole.
    - num_crews: Number of available repair crews.
    - mu: Mean parameter for the lognormal distribution (in log space).
    - sigma: Standard deviation for the lognormal distribution.
    
    Returns:
    - final_restoration_times: List of completion times (hours) for each pole.
    """
    # Convert to numpy array
    functionality_status = np.array(functionality_status)
    
    # Vectorized sampling: for functional poles, repair time = 0; for damaged ones, sample repair time.
    repair_times = np.zeros_like(functionality_status, dtype=float)
    damaged_mask = (functionality_status == 0)
    num_damaged = np.sum(damaged_mask)
    repair_times[damaged_mask] = lognorm(s=sigma, scale=np.exp(mu)).rvs(size=num_damaged)
    
    # Sort indices of damaged poles by repair time (to simulate prioritization)
    damaged_indices = np.nonzero(damaged_mask)[0]
    sorted_indices = damaged_indices[np.argsort(repair_times[damaged_indices])]
    
    # Greedy crew assignment (sequential since each assignment depends on previous crew availability)
    crew_availability = np.zeros(num_crews)
    final_restoration_times = np.copy(repair_times)
    for idx in sorted_indices:
        crew_idx = np.argmin(crew_availability)  # Find the crew that is available the earliest
        crew_availability[crew_idx] += repair_times[idx]
        final_restoration_times[idx] = crew_availability[crew_idx]
    
    return final_restoration_times.tolist()


def compute_conductor_restoration_time(functionality_states, work_crews):
    """
    Compute the estimated restoration time for each conductor such that the returned array
    has the same length as the input functionality_states. For functional conductors (1),
    the restoration time is 0. For damaged conductors (0), we sample a repair time from a
    uniform distribution between 3 and 5 hours. The total restoration time (for reporting)
    is computed by summing the repair times for damaged conductors and dividing by work_crews.

    Parameters:
      - functionality_states: list or array where 1 = functional, 0 = damaged.
      - work_crews: number of available work crews.

    Returns:
      - restoration_times: numpy array of repair times (hours) for each conductor (same length as functionality_states).
      - total_restoration_time: total estimated restoration time (hours) considering parallel work.
    """
    functionality_states = np.array(functionality_states)
    n = functionality_states.shape[0]
    restoration_times = np.zeros(n, dtype=float)
    
    # Create a mask for damaged conductors.
    damaged_mask = (functionality_states == 0)
    num_damaged = np.sum(damaged_mask)
    
    if num_damaged == 0:
        return restoration_times, 0.0
    
    # Sample repair times only for the damaged conductors.
    sampled_times = np.random.uniform(3, 5, size=num_damaged)
    # Assign these sampled times into the proper positions.
    restoration_times[damaged_mask] = sampled_times
    
    # Total restoration time (using only damaged repair times) divided by work_crews.
    total_work_hours = sampled_times.sum()
    total_restoration_time = total_work_hours / work_crews
    
    return restoration_times, total_restoration_time



def compute_substation_restoration_time(damage_states, work_crews):
    """
    Compute the estimated restoration time for all damaged substations using vectorized sampling.
    from "Modeling Electrical Grid Resilience under Hurricane Wind Conditions with Increased Solar Photovoltaic and Wind Turbine Power Generation"
    
    Parameters:
    - damage_states: list of damage states ('None', 'Moderate', 'Severe', 'Complete').
    - work_crews: number of available work crews.
    
    Returns:
    - restoration_times: numpy array of repair times (hours) for each substation.
    - total_restoration_time: total estimated restoration time (hours) considering parallel work.
    """
    damage_states = np.array(damage_states)
    
    # Define repair parameters in hours (mean and std) for each damage state.
    repair_periods = {
        "None": (0, 0),
        "Moderate": (3 * 24, 1.5 * 24),
        "Severe": (7 * 24, 3.5 * 24),
        "Complete": (30 * 24, 15 * 24),
    }
    
    # Build vectorized arrays of means and standard deviations for each damage state.
    means = np.array([repair_periods.get(state, (0, 0))[0] for state in damage_states])
    stds = np.array([repair_periods.get(state, (0, 0))[1] for state in damage_states])
    
    # Vectorized sampling from the normal distribution
    restoration_times = np.random.normal(loc=means, scale=stds)
    restoration_times = np.maximum(restoration_times, 0)  # Remove any negative times
    total_work_hours = restoration_times.sum()
    total_restoration_time = total_work_hours / work_crews
    return restoration_times, total_restoration_time


def compute_tower_restoration_time(functionality_status, work_crews):
    """
    Compute the estimated restoration time for all damaged towers using vectorized operations.
    from "Restoration and functionality assessment of a community subjected to tornado hazard"
    
    Parameters:
    - functionality_status: list or array of 0 (damaged) or 1 (functional) for each tower.
    - work_crews: number of available work crews.
    
    Returns:
    - restoration_times: numpy array of repair times (hours) for each tower.
    - total_restoration_time: total estimated restoration time (hours) considering parallel work.
    """
    functionality_status = np.array(functionality_status)
    restoration_times = np.zeros_like(functionality_status, dtype=float)
    damaged_mask = (functionality_status == 0)
    num_damaged = np.sum(damaged_mask)
    
    if num_damaged > 0:
        # For damaged towers, sample a mean repair time from U(1,2) days and convert to hours.
        mean_repair_times = np.random.uniform(1, 2, size=num_damaged) * 24
        std_dev_repair_times = mean_repair_times / 2
        repair_times = np.random.normal(loc=mean_repair_times, scale=std_dev_repair_times)
        repair_times = np.maximum(repair_times, 0)  # Ensure no negative times
        restoration_times[damaged_mask] = repair_times
    
    total_work_hours = restoration_times.sum()
    total_restoration_time = total_work_hours / work_crews
    return restoration_times, total_restoration_time


# -------------- Helper Function: Compute Wind Speed at a Location --------------
def compute_max_wind_for_nodes(node_locations, extended_track, intensities, rmax_list):
    """
    Vectorized computation of maximum wind speed at each node, along with the hurricane track point
    location that produced the maximum wind speed.
    
    Parameters:
      - node_locations: NumPy array of shape (n, 2) with each row as (lon, lat).
      - extended_track: list (or array) of shape (m, 2) for the hurricane track points.
      - intensities: list or array of length m (wind intensities in m/s at each track point).
      - rmax_list: list or array of length m (Rmax values corresponding to each track point).
    
    Returns:
      - max_wind: NumPy array of shape (n,) containing the maximum wind speed (m/s)
                  computed over all track points for each node.
      - hurricane_locs: NumPy array of shape (n, 2) containing the (lon, lat) of the track point
                        at which the maximum wind speed was reached for each node.
    
    The Holland wind speed is computed as:
        V(r) = I * ((Rmax / r)^B) * exp(1 - (Rmax / r)^B)
    where B = 1.05 * log(I_landfall) - 2.32 and I is the intensity at that track point.
    For distances below 1e-9 km, the wind is taken as the intensity directly.
    """
    # Convert extended_track to an array of shape (m, 2)
    track = np.array(extended_track)
    
    # Compute the distance matrix: shape (n, m)
    distances = approximate_distance_km(node_locations, track)
    
    # Convert intensities and rmax_list to arrays and reshape for broadcasting: shape (1, m)
    I = np.array(intensities, dtype=float).flatten()
    rmax = np.array(rmax_list, dtype=float).flatten()
    I = I.reshape(1, -1)
    rmax = rmax.reshape(1, -1)
    
    # Compute parameter B using the first intensity value (assumed to be the landfall intensity)
    B = 1.05 * np.log(np.array(intensities)[0]) - 2.32
    
    # Compute the Holland term for each (node, track) pair. Avoid division by zero.
    term = np.where(distances < 1e-9, 1.0, (rmax / distances) ** B)
    
    # Compute wind speeds for each (node, track) pair.
    winds = np.where(distances < 1e-9,
                     np.tile(I, (node_locations.shape[0], 1)),
                     I * term * np.exp(1 - term))
    
    # For each node (row), find the index of the maximum wind speed.
    max_idx = np.argmax(winds, axis=1)
    max_wind = winds[np.arange(winds.shape[0]), max_idx]
    
    # Get the hurricane track location (lon, lat) corresponding to each maximum index.
    hurricane_locs = track[max_idx]
    
    return max_wind, hurricane_locs


# -------------- Helper Function: Find adjacent nodes to each node --------------

def add_adjacent_ids(nodes_df, trans_lines_df, dist_lines_df, ug_dist_lines_df):
    """
    Using NetworkX, build a union (grid) network from all lines (transmission, overhead distribution,
    and underground distribution). Print the number and sizes of disconnected components.
    Then, for each disconnected component (other than the main), attach it to the main component by
    adding one virtual distribution line (edge) connecting the closest node in that component to a node
    in the main component. The new edge is added to the combined distribution lines DataFrame.
    
    Then, for each node in nodes_df, assign adjacent node IDs based on the grid:
      - For towers/substations: first, use neighbors whose component_type is "tower" or "substation";
        if none, use other neighbors.
      - For poles/concrete poles: first, use neighbors whose component_type is "pole" or "concrete pole";
        if none, use other neighbors.
    
    Returns:
      - nodes_df: updated nodes DataFrame with columns 'adj_node1' and 'adj_node2'.
      - dist_lines_df_new: Combined distribution lines DataFrame (overhead + underground) augmented with virtual edges.
    """


    
    # ----------------- Build Union (Grid) Network -----------------
    all_lines_df = pd.concat([trans_lines_df, dist_lines_df, ug_dist_lines_df], ignore_index=True)
    grid_G = nx.Graph()
    for _, row in nodes_df.iterrows():
        grid_G.add_node(row['ID'], lon=row['Longitude'], lat=row['Latitude'], comp=row['component_type'].lower())
    for _, row in all_lines_df.iterrows():
        n1, n2 = row['start_node'], row['end_node']
        if n1 in grid_G and n2 in grid_G:
            grid_G.add_edge(n1, n2)
    
    grid_components = list(nx.connected_components(grid_G))
    print("Grid network: {} disconnected components with sizes: {}".format(
          len(grid_components), [len(c) for c in grid_components]))
    
    # ----------------- Connect Disconnected Components -----------------
    if len(grid_components) > 1:
        main_comp = max(grid_components, key=len)
        # Sort other components by size (largest first).
        other_comps = sorted([comp for comp in grid_components if comp != main_comp], key=len, reverse=True)
        combined_virtual_edges = []
        for comp in other_comps:
            # Use vectorized distance computation.
            comp_nodes = list(comp)
            main_nodes = list(main_comp)
            node_from, node_to, best_dist = vectorized_min_distance(comp_nodes, main_nodes, grid_G)
            grid_G.add_edge(node_from, node_to, virtual=True)
            combined_virtual_edges.append((node_from, node_to))
            new_row = pd.DataFrame({'start_node': [node_from], 'end_node': [node_to]})
            # We add the virtual edge to the distribution lines DataFrame.
            dist_lines_df = pd.concat([dist_lines_df, new_row], ignore_index=True)
            # Update main_comp to include this component.
            main_comp = main_comp.union(comp)
        print("Added virtual distribution edges to connect disconnected components:", combined_virtual_edges)
    else:
        print("Grid network is fully connected.")
    
    # One-line checker: ensure grid_G is connected.
    assert nx.is_connected(grid_G), "Error: Grid network is not fully connected!"
    
    # ----------------- Assign Adjacent Node IDs -----------------
    # Build lookup for component type.
    comp_lookup = nodes_df.set_index('ID')['component_type'].str.lower().to_dict()
    
    adj1 = []
    adj2 = []
    for idx, row in nodes_df.iterrows():
        node_id = row['ID']
        node_type = row['component_type'].lower()
        if node_id in grid_G:
            nbrs = list(grid_G.neighbors(node_id))
        else:
            nbrs = []
        preferred = []
        if node_type in ['tower', 'substation']:
            preferred = [n for n in nbrs if comp_lookup.get(n, '') in ['tower', 'substation']]
            if len(preferred) == 0:
                preferred = nbrs
        elif node_type in ['pole', 'concrete pole']:
            preferred = [n for n in nbrs if comp_lookup.get(n, '') in ['pole', 'concrete pole']]
            if len(preferred) == 0:
                preferred = nbrs
        else:
            preferred = nbrs
        
        if len(preferred) == 0 and len(nbrs) == 0:
            best_dist = np.inf
            best_node = None
            curr_point = (row['Longitude'], row['Latitude'])
            for candidate, data in grid_G.nodes(data=True):
                if candidate == node_id:
                    continue
                cand_point = (data['lon'], data['lat'])
                d = approximate_distance(curr_point, cand_point)
                if d < best_dist:
                    best_dist = d
                    best_node = candidate
            if best_node is not None:
                preferred = [best_node]
        if len(preferred) == 0:
            preferred = [node_id, node_id]
        elif len(preferred) == 1:
            preferred.append(node_id)
        adj1.append(preferred[0])
        adj2.append(preferred[1])
    
    nodes_df['adj_node1'] = adj1
    nodes_df['adj_node2'] = adj2

    return nodes_df, dist_lines_df




# -------------- Helper Function: Component type decoder --------------
def map_component_type(t):
    if t == 1:
        return "pole"       # wood pole
    elif t == 2:
        return "concrete pole"       # concrete pole
    elif t == 3:
        return "tower"
    elif t == 4:
        return "substation"
    else:
        return "unknown"

# -------------- Helper Function: Build the network graph --------------
def build_full_network(nodes_df, trans_lines_df, dist_lines_df, ug_dist_lines_df):
    """
    Build a full union NetworkX graph from nodes and lines.
    
    Nodes are added with the following attributes:
      - 'Longitude'
      - 'Latitude'
      - 'component_type'
      - 'Hospital_Count' (if available; otherwise, None)
      - 'VoLL' (if available; otherwise, None)
      - 'adj_node1'
      - 'adj_node2'
    
    Edges are added from:
      - trans_lines_df with attribute line_type = "trans"
      - dist_lines_df with attribute line_type = "dist"
      - ug_dist_lines_df with attribute line_type = "ug_dist"
    
    Parameters:
      - nodes_df: DataFrame with at least columns: 'ID', 'Longitude', 'Latitude',
                  'component_type', 'adj_node1', 'adj_node2', and optionally 'Hospital_Count' and 'VoLL'.
      - trans_lines_df: DataFrame for transmission lines (must contain 'start_node' and 'end_node').
      - dist_lines_df: DataFrame for overhead distribution lines.
      - ug_dist_lines_df: DataFrame for underground distribution lines.
      
    Returns:
      - G: A NetworkX graph where each node has the specified attributes and each edge has a 'line_type' attribute.
    """

    G = nx.Graph()
    
    # Add nodes with attributes.
    for _, row in nodes_df.iterrows():
        node_id = row['ID']
        attrs = {
            'Longitude': row.get('Longitude'),
            'Latitude': row.get('Latitude'),
            'component_type': row.get('component_type'),
            'adj_node1': row.get('adj_node1'),
            'adj_node2': row.get('adj_node2')
        }
        # Add hospital count if available.
        if 'Hospital_Count' in nodes_df.columns:
            attrs['Hospital_Count'] = row['Hospital_Count']
        elif 'hospital_count' in nodes_df.columns:
            attrs['Hospital_Count'] = row['hospital_count']
        else:
            attrs['Hospital_Count'] = None
        # Add VoLL if available.
        if 'VoLL' in nodes_df.columns:
            attrs['VoLL'] = row['VoLL']
        elif 'voll' in nodes_df.columns:
            attrs['VoLL'] = row['voll']
        else:
            attrs['VoLL'] = None
        
        G.add_node(node_id, **attrs)
    
    # Helper function to add edges from a given DataFrame with a specified line type.
    def add_edges_from_df(df, line_type):
        for _, row in df.iterrows():
            n1 = row['start_node']
            n2 = row['end_node']
            if n1 in G and n2 in G:
                G.add_edge(n1, n2, line_type=line_type)
    
    # Add transmission edges.
    add_edges_from_df(trans_lines_df, 'trans')
    # Add overhead distribution edges.
    add_edges_from_df(dist_lines_df, 'dist')
    # Add underground distribution edges.
    add_edges_from_df(ug_dist_lines_df, 'ug_dist')
    
    return G



# -------------- Helper Function: Discrete event simulation --------------

def simulate_restoration(
    nodes_df, trans_lines_df, full_graph,
    demand_cols=['Residential_demand','Commercial_demand','Industrial_demand','Hospital_demand'],
    voll_col='VoLL'
):
    """
    Discrete-event simulation of restoration on a power system network with BOTH damaged nodes and
    damaged transmission lines, using a subgraph approach each step based on the *original* graph.

    We also ensure that the set of powered nodes never shrinks from one iteration to the next
    (a "monotonic" check), and we log both:
      - 'voll_lost' :  unpowered_VoLL * rtime for that event
      - 'voll_lost_rate' : the instantaneous unpowered VoLL per hour (i.e., unpowered_VoLL with no time multiplication)

    Returns:
      - restoration_log (DataFrame): columns
          [
            'time_hr',           # Simulation time after repairing the next component
            'repaired_id',       # Which component got repaired
            'component_type',    # Type of that component
            'voll_lost_rate',    # Sum of VoLL for unpowered nodes (instantaneous rate)
            'voll_lost',         # The total lost VoLL over the event duration = voll_lost_rate * rtime
            'demand_met_...'     # For each demand column
          ]
      - sim_df (DataFrame): final table merging nodes and lines, with updated func_status, etc.
    """

    # --- 1) Copy DataFrames, ensure needed columns ---
    sim_nodes = nodes_df.copy()
    sim_lines = trans_lines_df.copy()

    if 'func_status' not in sim_lines.columns:
        sim_lines['func_status'] = 1
    if 'restoration_time_hr' not in sim_lines.columns:
        sim_lines['restoration_time_hr'] = 0.0
    if 'component_type' not in sim_lines.columns:
        sim_lines['component_type'] = 'trans_line'

    sim_nodes['restoration_time_hr'] = pd.to_numeric(sim_nodes['restoration_time_hr'], errors='coerce').fillna(0)
    sim_lines['restoration_time_hr'] = pd.to_numeric(sim_lines['restoration_time_hr'], errors='coerce').fillna(0)

    # Priority ordering: lower => higher priority
    priority_map = {
        'substation': 1,
        'tower': 2,
        'trans_line': 2,
        'pole': 3,
        'concrete pole': 3
    }

    # --- 2) Merge nodes + lines in a single table (sim_df) ---
    comp_list = []

    # 2A) Add node components
    for _, row in sim_nodes.iterrows():
        comp_id = row['ID']
        ctype = str(row.get('component_type','unknown')).lower()
        func_stat = row.get('func_status', 1)
        rest_time = row.get('restoration_time_hr', 0.0)
        pval = priority_map.get(ctype, 999)

        comp_info = {
            'ID': comp_id,
            'is_node': True,
            'component_type': ctype,
            'func_status': func_stat,
            'restoration_time_hr': rest_time,
            'priority': pval
        }
        # store node demands + VoLL
        for dcol in demand_cols:
            comp_info[dcol] = row.get(dcol, 0.0)
        comp_info[voll_col] = row.get(voll_col, 0.0)

        comp_list.append(comp_info)

    # 2B) Add line components
    for i, row in sim_lines.iterrows():
        ctype = str(row.get('component_type','trans_line')).lower()
        func_stat = row.get('func_status', 1)
        rest_time = row.get('restoration_time_hr', 0.0)
        pval = priority_map.get(ctype, 999)

        line_id = f"line_{i}"
        comp_info = {
            'ID': line_id,
            'is_node': False,
            'component_type': ctype,
            'func_status': func_stat,
            'restoration_time_hr': rest_time,
            'priority': pval,
            'start_node': row['start_node'],
            'end_node': row['end_node']
        }
        # lines have no direct demand
        for dcol in demand_cols:
            comp_info[dcol] = 0.0
        comp_info[voll_col] = 0.0

        comp_list.append(comp_info)

    sim_df = pd.DataFrame(comp_list)

    # Helper function: build the current "functional" subgraph by removing damaged components
    def build_functional_subgraph_original():
        """
        Make a copy of the *original* full_graph, then remove
        - any node with func_status=0
        - any line with func_status=0
        """
        # For subgraph each step, you can do a shallow copy or deep copy.
        # deep copy is safer if you worry about mutating attributes.

        G_sub = copy.deepcopy(full_graph)

        # 1) Remove damaged nodes
        damaged_nodes = sim_df[(sim_df['is_node'] == True) & (sim_df['func_status'] == 0)]['ID']
        for dn in damaged_nodes:
            if dn in G_sub:
                G_sub.remove_node(dn)

        # 2) Remove edges for lines that are damaged (func_status=0)
        damaged_lines = sim_df[(sim_df['is_node'] == False) & (sim_df['func_status'] == 0)]
        for _, lrow in damaged_lines.iterrows():
            s = lrow['start_node']
            e = lrow['end_node']
            if G_sub.has_edge(s, e):
                G_sub.remove_edge(s, e)

        return G_sub

    current_time = 0.0
    log_events = []

    # For the monotonic check: track powered set from last iteration
    previous_powered_nodes = set()

    # --- 3) Main event loop ---
    while (sim_df['func_status'] == 0).any():
        # Gather all still-damaged components (nodes or lines).
        damaged_comps = sim_df[sim_df['func_status'] == 0].copy()
        if damaged_comps.empty:
            break

        # sort by (priority, rest_time)
        damaged_comps['priority'] = damaged_comps['component_type'].map(priority_map).fillna(999)
        damaged_comps.sort_values(by=['priority','restoration_time_hr'], inplace=True)
        next_comp = damaged_comps.iloc[0]
        comp_id = next_comp['ID']
        comp_type = next_comp['component_type']
        rtime = next_comp['restoration_time_hr']

        # increment time
        current_time += rtime
        # mark repaired
        sim_df.loc[sim_df['ID'] == comp_id, 'func_status'] = 1
        sim_df.loc[sim_df['ID'] == comp_id, 'restoration_time_hr'] = 0.0

        # rebuild functional subgraph
        G_func = build_functional_subgraph_original()

        # find functional substations
        functional_subs = sim_df[
            (sim_df['is_node'] == True) &
            (sim_df['func_status'] == 1) &
            (sim_df['component_type'] == 'substation')
        ]['ID'].tolist()

        # union of connected components that contain a substation
        powered_nodes = set()
        for sub in functional_subs:
            if sub in G_func:
                ccomp = nx.node_connected_component(G_func, sub)
                powered_nodes.update(ccomp)

        # --- Monotonic check: ensure powered_nodes >= previous_powered_nodes
        # (No node that was powered before should become unpowered now.)
        if not previous_powered_nodes.issubset(powered_nodes):
            lost = previous_powered_nodes - powered_nodes
            print(f"[WARNING] The following nodes lost power from last iteration to this one: {lost}")

        previous_powered_nodes = powered_nodes  # update

        # separate the nodes that are in sim_df (is_node=True)
        node_mask = (sim_df['is_node'] == True)
        powered_df = sim_df[node_mask & sim_df['ID'].isin(powered_nodes)]
        unpowered_df = sim_df[node_mask & ~sim_df['ID'].isin(powered_nodes)]

        # Summation of demands for powered
        demands_met = {}
        for dcol in demand_cols:
            demands_met[f'demand_met_{dcol}'] = powered_df[dcol].sum()

        # The 'per hour' lost load rate:
        voll_lost_rate = unpowered_df[voll_col].sum()
        # Then the actual total lost VoLL for this event is multiplied by rtime
        voll_lost_total = voll_lost_rate * rtime

        # Build the event dictionary
        event = {
            'time_hr': current_time,
            'repaired_id': comp_id,
            'component_type': comp_type,
            # Store the “instantaneous” lost load rate separately
            'voll_lost_rate': voll_lost_rate,  
            # This is total lost over the last interval
            'voll_lost': voll_lost_total
        }
        event.update(demands_met)
        log_events.append(event)

    # --- 4) Final check of unpowered nodes in the final scenario ---
    G_final = build_functional_subgraph_original()  # after all repairs
    final_subs = sim_df[
        (sim_df['is_node'] == True) &
        (sim_df['func_status'] == 1) &
        (sim_df['component_type'] == 'substation')
    ]['ID'].tolist()

    final_powered = set()
    for sub in final_subs:
        if sub in G_final:
            ccomp = nx.node_connected_component(G_final, sub)
            final_powered.update(ccomp)

    all_func_nodes = sim_df[(sim_df['is_node'] == True) & (sim_df['func_status'] == 1)]['ID'].tolist()
    unpowered_at_end = set(all_func_nodes) - final_powered
    if unpowered_at_end:
        print("Functional but unpowered nodes at end of simulation:")
        unpowered_df = sim_df[sim_df['ID'].isin(unpowered_at_end)].copy()
        print(unpowered_df[['ID','component_type'] + demand_cols])
    else:
        print("All functional nodes are powered at the end of the simulation!")
        
    # Finally, build the final log
    restoration_log = pd.DataFrame(log_events)
    return restoration_log, sim_df


if __name__ == "__main__":
    # -------------- Load Galveston Node and Transmission Line Data --------------
    trans_lines_df = pd.read_csv(transmission_lines_csv)
    ug_dist_lines_df = pd.read_csv(underground_distribution_lines_csv)
    
    trans_lines_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
    ug_dist_lines_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
    
    trans_lines_df["start_node"] = pd.to_numeric(trans_lines_df["start_node"], errors="coerce")
    trans_lines_df["end_node"] = pd.to_numeric(trans_lines_df["end_node"], errors="coerce")
    
    ug_dist_lines_df["start_node"] = pd.to_numeric(ug_dist_lines_df["start_node"], errors="coerce")
    ug_dist_lines_df["end_node"] = pd.to_numeric(ug_dist_lines_df["end_node"], errors="coerce")
    
    # Load final nodes and distribution lines if they exist;
    # Otherwise, process the raw nodes data.
    if os.path.exists(final_nodes_path) and os.path.exists(final_dist_path):
        nodes_df = pd.read_csv(final_nodes_path)
        dist_lines_df = pd.read_csv(final_dist_path)
        print("Loaded final nodes and distribution lines from file.")
    else:
        # Otherwise, load raw data.
        nodes_df = pd.read_csv(node_data_csv)
        dist_lines_df = pd.read_csv(distribution_lines_csv)
        
        # --- 1) Rename columns in nodes_df ---
        nodes_df.rename(columns={
            '#': 'ID',           # old column '#' becomes 'ID'
            'Lon': 'Longitude',  # old 'Lon' => 'Longitude'
            'Lat': 'Latitude'    # old 'Lat' => 'Latitude'
        }, inplace=True)
        
        # For lines: rename 'Start Node' => 'start_node' and 'End Node' => 'end_node'
        dist_lines_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
        
        # --- 2) Create a "component_type" column using map_component_type ---
        if "Type" in nodes_df.columns:
            nodes_df["component_type"] = nodes_df["Type"].apply(map_component_type)
        else:
            nodes_df["component_type"] = "substation"
        
        # --- 3) Ensure ID columns are numeric ---
        nodes_df["ID"] = pd.to_numeric(nodes_df["ID"], errors="coerce")
        dist_lines_df["start_node"] = pd.to_numeric(dist_lines_df["start_node"], errors="coerce")
        dist_lines_df["end_node"] = pd.to_numeric(dist_lines_df["end_node"], errors="coerce")
    
        
        # --- 4) Call helper function to add adjacent node IDs.
        # (Assuming add_adjacent_ids is defined as in the new version.)
        nodes_df, dist_lines_df = add_adjacent_ids(nodes_df, trans_lines_df, dist_lines_df, ug_dist_lines_df)
        
        # --- 5) Save the final DataFrames for future runs.
        nodes_df.to_csv(final_nodes_path, index=False)
        dist_lines_df.to_csv(final_dist_path, index=False)
        print("Computed and saved final nodes and distribution lines.")
    
    G = build_full_network(nodes_df, trans_lines_df, dist_lines_df, ug_dist_lines_df)
    
    # Build the hurricane path dataset only once.
    coords_all = build_dataset(npz_path)
    # -------------- Monte Carlo Simulation --------------
    MC_ITER = 2  # or however many iterations you want
    results = []
    
    for sim in range(MC_ITER):
        print(f"--- Monte Carlo iteration {sim+1} ---")
        
        MAX_ATTEMPTS = 1000  # max number of times we'll try to generate a suitable track
        attempts = 0
        
        # Keep trying to generate a suitable hurricane track
        while True:
            attempts += 1
            if attempts > MAX_ATTEMPTS:
                print(f"[WARNING] Could not find a suitable landfall track after {MAX_ATTEMPTS} attempts.")
                break  # We'll skip this iteration
            
            # (1) Generate hurricane hazard (track, intensities, and Rmax)
            track_lonlat = load_random_generator_and_sample(latent_dim=32, seq_len=100, device="cpu", coords_all=coords_all)
            landfall_idx, landfall_pt = find_first_landfall(track_lonlat, mainland_polygon)
            
            # Must have landfall on the mainland
            if landfall_idx is None:
                continue
            
            # Must also be within proximity of Galveston bounding box
            if landfall_within_proximity(landfall_pt, minX, maxX, minY, maxY, threshold_km=100):
                # Found a suitable track => break out of the while loop
                break
            else:
                # Otherwise, keep trying
                continue
        
        # If we failed to find a suitable track in time, skip this iteration
        if attempts > MAX_ATTEMPTS:
            continue
        
        # We now have a valid track that meets both conditions:
        # 1) landfall on the mainland
        # 2) within threshold_km of Galveston bounding box center
    
        extended_track, intensities = extend_track_if_needed(
            track_lonlat, landfall_idx, min_speed=20.0, step_km=15.0, kd=0.003
        )
        rmax_list = [compute_rmax_atlantic(I) for I in intensities]
        
        # (2) Compute wind speeds at all nodes in one vectorized operation.
        node_locations = nodes_df[['Longitude', 'Latitude']].values  # shape (n, 2)
        node_wind_speeds, node_hurricane_locs = compute_max_wind_for_nodes(node_locations, extended_track, intensities, rmax_list)
        nodes_df['wind_speed'] = node_wind_speeds
    
        # (3) Compute damage for each node based on its type
        # Convert node wind speeds (in m/s) and component types to arrays.
        ws = nodes_df['wind_speed'].values           # in m/s
        comp = nodes_df['component_type'].str.lower().values  # as lowercase strings
        n_nodes = ws.shape[0]
        
        # Prepare output arrays.
        damage_array = np.empty(n_nodes, dtype=object)
        rest_array = np.empty(n_nodes, dtype=float)
        func_array = np.empty(n_nodes, dtype=int)
        
        # --- Process Substations ---
        sub_idx = np.where(comp == 'substation')[0]
        if sub_idx.size > 0:
            # Convert wind speeds for substations to mph.
            ws_sub_mph = ws[sub_idx] * 2.23694
            
            # Compute damage and functionality (vectorized).
            dmg_sub, func_sub = compute_substation_damage(ws_sub_mph)
            
            # Compute restoration times for substations (restoration function expects damage state).
            rest_sub, _ = compute_substation_restoration_time(dmg_sub, work_crews=2)
            
            damage_array[sub_idx] = dmg_sub
            rest_array[sub_idx] = rest_sub
            func_array[sub_idx] = func_sub
        
        # --- Process Towers ---
        tower_idx = np.where(nodes_df['component_type'].str.lower() == 'tower')[0]
        if tower_idx.size > 0:
            # For towers, use wind speeds in m/s.
            ws_tower = nodes_df.loc[tower_idx, 'wind_speed'].values  # shape (Nt,)
            tower_locations = nodes_df.loc[tower_idx, ['Longitude', 'Latitude']].values  # shape (Nt,2)
            
            # Use the hurricane locations computed earlier for all nodes.
            tower_eye_locations = node_hurricane_locs[tower_idx]  # shape (Nt,2)
            
            # Get adjacent node IDs from the new columns (set by add_adjacent_ids)
            tower_adj_ids1 = nodes_df.loc[tower_idx, 'adj_node1'].values
            tower_adj_ids2 = nodes_df.loc[tower_idx, 'adj_node2'].values
            
            # Build a lookup for node coordinates from nodes_df.
            coords_lookup = nodes_df.set_index('ID')[['Longitude', 'Latitude']]
            
            # Convert adjacent node IDs into coordinate arrays.
            # If an adjacent node ID is missing in the lookup, this will raise an error.
            adj_nodes1 = coords_lookup.loc[tower_adj_ids1].values  # shape (Nt,2)
            adj_nodes2 = coords_lookup.loc[tower_adj_ids2].values  # shape (Nt,2)
            
            # Call the vectorized compute_tower_damage function.
            dmg_tower, func_tower = compute_tower_damage(ws_tower, tower_eye_locations, tower_locations, adj_nodes1, adj_nodes2)
            # Compute restoration times for towers.
            # Note: The tower restoration function expects the functionality status.
            rest_tower, _ = compute_tower_restoration_time(func_tower, work_crews=2)
            
            damage_array[tower_idx] = dmg_tower
            rest_array[tower_idx] = rest_tower
            func_array[tower_idx] = func_tower
    
        
        # --- Process Poles ---
        pole_idx = np.where(comp == 'pole')[0]
        if pole_idx.size > 0:
            # For poles, use wind speeds in m/s.
            ws_pole = ws[pole_idx]
            pole_locations = nodes_df.loc[pole_idx, ['Longitude', 'Latitude']].values  # shape (Np,2)
            pole_eye_locations = node_hurricane_locs[pole_idx]  # shape (Np,2)
            
            # Retrieve adjacent node IDs for poles from the nodes_df (set by your helper)
            pole_adj_ids1 = nodes_df.loc[pole_idx, 'adj_node1'].values
            pole_adj_ids2 = nodes_df.loc[pole_idx, 'adj_node2'].values
            
            # Build a lookup (DataFrame) from node ID to coordinates.
            coords_lookup = nodes_df.set_index('ID')[['Longitude', 'Latitude']]
            # Get adjacent node coordinates; if an adjacent node is missing, the helper should have filled in the pole's own ID.
            adj_nodes1 = coords_lookup.loc[pole_adj_ids1].values  # shape (Np,2)
            adj_nodes2 = coords_lookup.loc[pole_adj_ids2].values  # shape (Np,2)
            
            # Build the pole_data dictionary from the nodes DataFrame.
            # Make sure the columns are named appropriately (e.g., "Class", "Height (m)", "Span Length (m)")
            pole_data = {
                "class": nodes_df.loc[pole_idx, "Class"].values,           # ANSI class numbers
                "height": nodes_df.loc[pole_idx, "Height (m)"].values,       # pole heights in meters
                "span_length": nodes_df.loc[pole_idx, "Span Length (m)"].values  # span lengths in meters
            }
            
            # Call the vectorized compute_pole_damage function with all inputs.
            dmg_pole, func_pole = compute_pole_damage(ws_pole, pole_eye_locations, pole_locations, adj_nodes1, adj_nodes2, pole_data)
            # Compute restoration times for poles; the restoration function receives functionality status.
            rest_pole = compute_pole_restoration_time(func_pole, num_crews=3)
            
            damage_array[pole_idx] = dmg_pole
            rest_array[pole_idx] = rest_pole
            func_array[pole_idx] = func_pole
    
        
        # Assign results back to the DataFrame.
        nodes_df['damage_state'] = damage_array.tolist()
        nodes_df['restoration_time_hr'] = rest_array.tolist()
        nodes_df['func_status'] = func_array.tolist()
    
    
        # (4) For each transmission line, compute wind speed at midpoint + damage
        # 1. Create a lookup (Series) from node ID to coordinates.
        coords = nodes_df.set_index('ID')[['Longitude', 'Latitude']]
        
        # 2. Map start and end node coordinates to trans_lines_df.
        trans_lines_df['start_lon'] = trans_lines_df['start_node'].map(coords['Longitude'])
        trans_lines_df['start_lat'] = trans_lines_df['start_node'].map(coords['Latitude'])
        trans_lines_df['end_lon']   = trans_lines_df['end_node'].map(coords['Longitude'])
        trans_lines_df['end_lat']   = trans_lines_df['end_node'].map(coords['Latitude'])
        
        # 3. Identify rows with valid coordinate data.
        valid_mask = trans_lines_df[['start_lon', 'start_lat', 'end_lon', 'end_lat']].notnull().all(axis=1)
        
        # 4. Compute midpoints for valid transmission lines.
        trans_lines_df.loc[valid_mask, 'mid_lon'] = (
            trans_lines_df.loc[valid_mask, 'start_lon'] + trans_lines_df.loc[valid_mask, 'end_lon']
        ) / 2.0
        trans_lines_df.loc[valid_mask, 'mid_lat'] = (
            trans_lines_df.loc[valid_mask, 'start_lat'] + trans_lines_df.loc[valid_mask, 'end_lat']
        ) / 2.0
        
        # 5. Build an array of midpoints for valid rows (shape: (M,2)).
        midpoints = trans_lines_df.loc[valid_mask, ['mid_lon', 'mid_lat']].values
        
        # 6. Compute wind speeds and corresponding hurricane locations at midpoints.
        line_wind_speeds, lines_hurricane_locs = compute_max_wind_for_nodes(midpoints, extended_track, intensities, rmax_list)
        
        # 7. Assign computed wind speeds to the DataFrame for valid rows.
        trans_lines_df.loc[valid_mask, 'wind_speed'] = line_wind_speeds
        
        # 8. Define conductor_endpoints for valid transmission lines.
        # Each row is (start_lon, start_lat, end_lon, end_lat)
        conductor_endpoints = trans_lines_df.loc[valid_mask, ['start_lon', 'start_lat', 'end_lon', 'end_lat']].values
        
        # 9. Compute conductor damage and functionality vectorized.
        line_failure, line_func = compute_conductor_damage(line_wind_speeds, lines_hurricane_locs, conductor_endpoints)
        trans_lines_df.loc[valid_mask, 'damage_state'] = line_failure
        trans_lines_df.loc[valid_mask, 'func_status'] = line_func
    
        
        # 10. Compute restoration times for conductors.
        rest_times, total_rest = compute_conductor_restoration_time(line_func, work_crews=2)
        try:
            trans_lines_df.loc[valid_mask, 'restoration_time_hr'] = rest_times
        except Exception as e:
            print("Error during assignment:", e)
            print("valid_mask shape:", valid_mask.shape)
            print("Number of True in valid_mask:", np.sum(valid_mask))
            print("rest_times shape:", np.array(rest_times).shape)
            raise
    
        # --- Discrete Event Simulation for Restoration ---
        des_log = simulate_restoration(
            nodes_df,
            trans_lines_df,  # pass the updated trans_lines_df
            G,
            voll_col='VoLL'
        )
        
        # Combine all results for this iteration into one dictionary.
        iteration_result = {
            'iteration': sim + 1,
            'nodes': nodes_df.copy(),
            'transmission_lines': trans_lines_df.copy(),
            'hurricane_track': extended_track,
            'intensities': intensities,
            'rmax': rmax_list,
            'des_log': des_log  # discrete event simulation log
        }
        
        # Append the combined result and then overwrite the file with cumulative results.
        results.append(iteration_result)
        with open(mc_results_path, "wb") as f:
            pickle.dump(results, f)
    
        print("Monte Carlo simulation in progress. Total iterations:", len(results))
    
    print("Monte Carlo simulation complete. Total iterations:", len(results))
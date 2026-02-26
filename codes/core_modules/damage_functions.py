"""
damage_functions

Damage-state and functionality computation for substations, poles, and conductors
given wind speeds. Uses fragility curves from Hazus and related literature.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import numpy as np
import scipy.stats as stats
import scipy.special as sp

def compute_substation_damage(wind_speeds):
    """
    Compute the damage state and functionality status of substations given wind speeds.
    from "Modeling Electrical Grid Resilience under Hurricane Wind Conditions with Increased Solar Photovoltaic and Wind Turbine Power Generation"

    Parameters:
    - wind_speeds: numpy array of wind speeds (mph) at substation locations

    Returns:
    - damage_states: list of damage states ('None', 'Moderate', 'Severe', 'Complete')
    - functionality_status: list of functionality status (1 = operational, 0 = not operational)
    """
    
    # Logarithmic mean (mu) and standard deviation (sigma) for urban terrain (terrain type 5)
    fragility_params = {
        "Moderate": {"mu": 5.068, "sigma": 0.136},
        "Severe": {"mu": 5.204, "sigma": 0.147},
        "Complete": {"mu": 5.523, "sigma": 0.132},
    }
    
    # Convert wind speed to logarithmic scale
    ln_wind_speed = np.log(wind_speeds)
    
    damage_states = []
    functionality_status = []

    for ln_ws in ln_wind_speed:
        prob_moderate = stats.norm.cdf(ln_ws, loc=fragility_params["Moderate"]["mu"], scale=fragility_params["Moderate"]["sigma"])
        prob_severe = stats.norm.cdf(ln_ws, loc=fragility_params["Severe"]["mu"], scale=fragility_params["Severe"]["sigma"]) - prob_moderate
        prob_complete = stats.norm.cdf(ln_ws, loc=fragility_params["Complete"]["mu"], scale=fragility_params["Complete"]["sigma"]) - (prob_moderate + prob_severe)
        
        # Ensuring sum of probabilities is 1
        prob_none = 1 - (prob_moderate + prob_severe + prob_complete)

        # Generate a uniform random number between 0 and 1
        rand_value = np.random.uniform(0, 1)

        # Determine damage state based on probability thresholds
        if rand_value < prob_none:
            damage_state = "None"
            functional = 1
        elif rand_value < prob_none + prob_moderate:
            damage_state = "Moderate"
            functional = 1  # Moderate damage is still functional
        elif rand_value < prob_none + prob_moderate + prob_severe:
            damage_state = "Severe"
            functional = 0
        else:
            damage_state = "Complete"
            functional = 0

        damage_states.append(damage_state)
        functionality_status.append(functional)

    return damage_states, functionality_status



def compute_tower_damage(wind_speeds, eye_location, tower_locations, adj_nodes1, adj_nodes2):
    """
    Compute the damage state and functionality status of transmission towers given wind speeds and hurricane parameters.
    from "Fragility Analysis of Transmission Line Subjected to Wind Loading"

    Parameters:
    - wind_speeds: numpy array of shape (N,) representing wind speeds (m/s) at tower locations.
    - eye_location: tuple (E_x, E_y) representing the hurricane eye coordinates.
    - tower_locations: numpy array of shape (N,2), where each row is (T_x, T_y) for each tower.
    - adj_nodes1: numpy array of shape (N,2), where each row is (A_x, A_y) for the first adjacent node of each tower.
    - adj_nodes2: numpy array of shape (N,2), where each row is (B_x, B_y) for the second adjacent node of each tower.

    Returns:
    - damage_states: list of damage states ('None', 'Slight', 'Moderate', 'Collapse') for each tower.
    - functionality_status: list of functionality status (1 = operational, 0 = not operational) for each tower.
    """

    # Compute tower orientations (angle in degrees)
    delta_x_tower = adj_nodes2[:, 0] - adj_nodes1[:, 0]
    delta_y_tower = adj_nodes2[:, 1] - adj_nodes1[:, 1]
    theta_tower = np.degrees(np.arctan2(delta_y_tower, delta_x_tower))  # Tower orientation angle

    # Compute radial vectors from hurricane eye to each tower
    delta_x_eye = tower_locations[:, 0] - eye_location[0]
    delta_y_eye = tower_locations[:, 1] - eye_location[1]

    # Compute tangential wind direction (90° counterclockwise from radial direction)
    theta_wind = np.degrees(np.arctan2(delta_x_eye, -delta_y_eye))  # 90° counterclockwise rotation

    # Compute wind attack angle (difference between wind direction and tower orientation)
    theta_attack = np.abs(theta_wind - theta_tower) % 180  # Keep within 0-180 degrees

    # Define available fragility angles and select closest one
    available_angles = np.array([0, 22.5, 45, 67.5, 90])
    closest_angles = available_angles[np.argmin(np.abs(theta_attack[:, None] - available_angles), axis=1)]

    # Fragility curve parameters for different wind attack angles (from Fig. 17)
    fragility_params = {
        0: {"a": 0.584, "b": -2.21, "c": 0.0991, "beta": 0.0549},
        22.5: {"a": 0.632, "b": -2.30, "c": 0.0974, "beta": 0.0502},
        45: {"a": 0.453, "b": -0.851, "c": 0.0132, "beta": 0.0768},
        67.5: {"a": 0.342, "b": -0.0381, "c": 0.0238, "beta": 0.00515},
        90: {"a": 0.322, "b": 0.154, "c": 0.00409, "beta": 0.101}
    }

    # Limit state displacements (from Table 4)
    limit_states = {
        "Slight": 0.245,   # 50% of collapse displacement
        "Moderate": 0.368, # 75% of collapse displacement
        "Collapse": 0.49   # 100% of collapse displacement
    }

    damage_states = []
    functionality_status = []

    # Process each tower
    for i in range(len(wind_speeds)):
        # Get parameters for closest fragility curve
        params = fragility_params[closest_angles[i]]
        a, b, c, beta_EDP_IM = params["a"], params["b"], params["c"], params["beta"]

        # Compute log-quadratic fragility function
        V10 = wind_speeds[i]
        ln_EDP = a * (np.log(V10))**2 + b * np.log(V10) + np.log(c)

        # Compute probability of exceeding each damage state
        prob_slight = stats.norm.cdf((ln_EDP - np.log(limit_states["Slight"])) / beta_EDP_IM)
        prob_moderate = stats.norm.cdf((ln_EDP - np.log(limit_states["Moderate"])) / beta_EDP_IM) - prob_slight
        prob_collapse = stats.norm.cdf((ln_EDP - np.log(limit_states["Collapse"])) / beta_EDP_IM) - (prob_slight + prob_moderate)

        # Ensure probability sum is 1
        prob_none = 1 - (prob_slight + prob_moderate + prob_collapse)

        # Generate a uniform random number to determine the damage state
        rand_value = np.random.uniform(0, 1)

        if rand_value < prob_none:
            damage_state = "None"
            functional = 1
        elif rand_value < prob_none + prob_slight:
            damage_state = "Slight"
            functional = 1  # Slight damage is assumed to be functional
        elif rand_value < prob_none + prob_slight + prob_moderate:
            damage_state = "Moderate"
            functional = 0
        else:
            damage_state = "Collapse"
            functional = 0

        damage_states.append(damage_state)
        functionality_status.append(functional)

    return damage_states, functionality_status



def compute_pole_damage(wind_speeds, eye_location, pole_locations, adj_nodes1, adj_nodes2, pole_data):
    """
    Compute the damage state and functionality status of wood utility poles given wind speeds and hurricane parameters.
    from "Multi-dimensional wind fragility functions for wood utility poles"

    Parameters:
    - wind_speeds: numpy array of shape (N,) representing wind speeds (m/s) at pole locations.
    - eye_location: tuple (E_x, E_y) representing the hurricane eye coordinates.
    - pole_locations: numpy array of shape (N,2), where each row is (P_x, P_y) for each pole.
    - adj_nodes1: numpy array of shape (N,2), where each row is (A_x, A_y) for the first adjacent pole.
    - adj_nodes2: numpy array of shape (N,2), where each row is (B_x, B_y) for the second adjacent pole.
    - pole_data: dictionary with keys:
        - "class": (N,) array of ANSI class numbers (only for wood poles).
        - "height": (N,) array of pole heights in meters.
        - "span_length": (N,) array of conductor span lengths in meters.

    Returns:
    - damage_states: list of damage states ('None', 'Slight', 'Moderate', 'Collapse') for each pole.
    - functionality_status: list of functionality status (1 = operational, 0 = not operational) for each pole.
    """

    # Compute pole orientation (angle in degrees)
    delta_x_pole = adj_nodes2[:, 0] - adj_nodes1[:, 0]
    delta_y_pole = adj_nodes2[:, 1] - adj_nodes1[:, 1]
    theta_pole = np.degrees(np.arctan2(delta_y_pole, delta_x_pole))  # Pole conductor orientation angle

    # Compute radial vectors from hurricane eye to each pole
    delta_x_eye = pole_locations[:, 0] - eye_location[0]
    delta_y_eye = pole_locations[:, 1] - eye_location[1]

    # Compute tangential wind direction (90° counterclockwise from radial direction)
    theta_wind = np.degrees(np.arctan2(delta_x_eye, -delta_y_eye))  # 90° counterclockwise rotation

    # Compute wind attack angle (difference between wind direction and pole orientation)
    theta_attack = np.abs(theta_wind - theta_pole) % 180  # Keep within 0-180 degrees

    # Approximate conductor area (Assumption: 3 conductors, 11mm diameter)
    conductor_area = 3 * 0.011 * pole_data["span_length"]  # A_C = n_C * d_C * L_C

    # Fragility model coefficients (Tables 5-11 for each pole class)
    fragility_params = {
        1: {"mu": [6.796, -0.0101, -0.06515, 0.00616, -0.06736], "sigma": [0.1522, 0.000111, 0.0008277, -0.002052, 0.0001701]},
        2: {"mu": [6.746, -0.01064, -0.06855, 0.006348, -0.06693], "sigma": [0.1558, 0.0001138, 0.0009836, -0.002223, 0.00006356]},
        3: {"mu": [6.705, -0.01128, -0.07239, 0.006587, -0.06723], "sigma": [0.1587, 0.0001423, 0.001161, -0.002381, -0.00007346]},
        4: {"mu": [6.642, -0.01202, -0.07682, 0.006727, -0.06606], "sigma": [0.1576, 0.0001684, 0.001518, -0.002435, -0.000001776]},
        5: {"mu": [6.597, -0.01285, -0.08189, 0.00685, -0.0654], "sigma": [0.1497, 0.0002763, 0.002362, -0.002293, 0.00006042]},
        6: {"mu": [6.512, -0.01390, -0.08843, 0.006719, -0.06103], "sigma": [0.1397, 0.0003907, 0.003414, -0.001967, 0.0001309]},
        7: {"mu": [6.478, -0.01502, -0.09623, 0.006447, -0.05769], "sigma": [0.1288, 0.0005202, 0.004527, -0.001592, 0.0002546]},
    }


    damage_states = []
    functionality_status = []

    # Process each pole
    for i in range(len(wind_speeds)):
        pole_class = pole_data["class"][i]
        height = pole_data["height"][i]
        V10 = wind_speeds[i]
        A_C = conductor_area[i]
        theta = theta_attack[i]  # Wind attack angle for this pole

        # Ensure class is valid
        if pole_class not in fragility_params:
            damage_states.append("Unknown")
            functionality_status.append(1)
            continue

        # Get fragility coefficients
        mu_params = fragility_params[pole_class]["mu"]
        sigma_params = fragility_params[pole_class]["sigma"]

        # Compute mean fragility (μ)
        age = 50  # Assume poles are 50 years old
        mu = (
            mu_params[0] + mu_params[1] * A_C + mu_params[2] * age +
            mu_params[3] * height + mu_params[4] * theta
        )

        # Compute standard deviation (β)
        beta = (
            sigma_params[0] + sigma_params[1] * A_C + sigma_params[2] * age +
            sigma_params[3] * height + sigma_params[4] * theta
        )

        # Compute probability of failure using lognormal CDF
        Z = (np.log(V10) - mu) / beta
        P_f = stats.norm.cdf(Z)

        # Monte Carlo sampling for damage state
        rand_value = np.random.uniform(0, 1)

        if rand_value < (1 - P_f):
            damage_state = "None"
            functional = 1
        else:
            damage_state = "Collapse"
            functional = 0

        damage_states.append(damage_state)
        functionality_status.append(functional)

    return damage_states, functionality_status




def compute_conductor_damage(wind_speeds, eye_location, conductor_endpoints):
    
    """
    Compute the failure state of transmission conductors under hurricane winds.
    from "Fragility models of electrical conductors in power transmission networks subjected to hurricanes"

    Parameters:
    - wind_speeds: numpy array of shape (N,) representing wind speeds (m/s) at conductor midpoints.
    - eye_location: tuple (E_x, E_y) representing the hurricane eye coordinates.
    - conductor_endpoints: numpy array of shape (N,4), where each row is (O_x, O_y, D_x, D_y) 
                           representing origin and destination locations of each conductor.

    Returns:
    - failure_states: list of failure status (1 = failed, 0 = operational) for each conductor.
    """

    # Compute conductor orientation (angle in degrees)
    delta_x_cond = conductor_endpoints[:, 2] - conductor_endpoints[:, 0]  # D_x - O_x
    delta_y_cond = conductor_endpoints[:, 3] - conductor_endpoints[:, 1]  # D_y - O_y
    theta_conductor = np.degrees(np.arctan2(delta_y_cond, delta_x_cond))  # Conductor orientation angle

    # Compute radial vectors from hurricane eye to conductor midpoint
    mid_x = (conductor_endpoints[:, 0] + conductor_endpoints[:, 2]) / 2
    mid_y = (conductor_endpoints[:, 1] + conductor_endpoints[:, 3]) / 2
    delta_x_eye = mid_x - eye_location[0]
    delta_y_eye = mid_y - eye_location[1]

    # Compute tangential wind direction (90° counterclockwise from radial direction)
    theta_wind = np.degrees(np.arctan2(delta_x_eye, -delta_y_eye))  # 90° counterclockwise rotation

    # Compute wind attack angle (difference between wind direction and conductor orientation)
    theta_attack = np.abs(theta_wind - theta_conductor) % 180  # Keep within 0-180 degrees

    # Define failure probability parameters for Drake conductor at different yaw angles (Drake is considered to be the most common conductor type)
    fragility_params = {
        0: {"mu1": 4.251, "sigma1": 0.0245, "mu2": 4.267, "sigma2": 0.0363, "Vcut": 68},
        10: {"mu1": 4.266, "sigma1": 0.0244, "mu2": 4.282, "sigma2": 0.0362, "Vcut": 69},
        20: {"mu1": 4.313, "sigma1": 0.0245, "mu2": 4.330, "sigma2": 0.0365, "Vcut": 72},
        30: {"mu1": 4.398, "sigma1": 0.0283, "mu2": 4.414, "sigma2": 0.0369, "Vcut": 77},
        40: {"mu1": 4.544, "sigma1": 0.0385, "mu2": 4.544, "sigma2": 0.0385, "Vcut": np.inf},  # No Vcut
    }

    failure_states = []

    # Process each conductor
    for i in range(len(wind_speeds)):
        V_in = wind_speeds[i]  # Wind speed at conductor location
        yaw_angle = theta_attack[i]

        # Find closest yaw angles for interpolation
        yaw_keys = np.array(list(fragility_params.keys()))
        lower_yaw = yaw_keys[yaw_keys <= yaw_angle].max()
        upper_yaw = yaw_keys[yaw_keys >= yaw_angle].min()

        # Interpolate \(\mu_1, \sigma_1, \mu_2, \sigma_2, V_{cut}\) based on yaw angle
        if lower_yaw == upper_yaw:
            params = fragility_params[lower_yaw]
        else:
            weight = (yaw_angle - lower_yaw) / (upper_yaw - lower_yaw)
            params = {
                key: fragility_params[lower_yaw][key] * (1 - weight) + fragility_params[upper_yaw][key] * weight
                for key in ["mu1", "sigma1", "mu2", "sigma2", "Vcut"]
            }

        # Select appropriate mean and std deviation
        if V_in >= params["Vcut"]:
            mu = params["mu1"]
            sigma = params["sigma1"]
        else:
            mu = params["mu2"]
            sigma = params["sigma2"]

        # Compute failure probability using error function (erf)
        Z = (np.log(V_in) - mu) / (np.sqrt(2) * sigma)
        P_f = 0.5 + 0.5 * sp.erf(Z)

        # Monte Carlo sampling for failure state
        rand_value = np.random.uniform(0, 1)
        failure_state = 1 if rand_value < P_f else 0

        failure_states.append(failure_state)

    return failure_states
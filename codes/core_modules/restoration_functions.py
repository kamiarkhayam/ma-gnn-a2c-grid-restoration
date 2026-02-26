"""
restoration_functions

Restoration time computation for poles, conductors, and substations.
Implements lognormal repair-time sampling and crew assignment.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import numpy as np
from scipy.stats import lognorm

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
    Compute the estimated restoration time for all damaged conductors with vectorized operations.
    from"Modelling major failures in power grids in the whole range"
    
    Parameters:
    - functionality_states: list or array where 1 = functional, 0 = damaged.
    - work_crews: number of available work crews.
    
    Returns:
    - restoration_times: numpy array of repair times (hours) for each damaged conductor.
    - total_restoration_time: total estimated restoration time (hours) considering parallel work.
    """
    functionality_states = np.array(functionality_states)
    damaged_mask = (functionality_states == 0)
    num_damaged = np.sum(damaged_mask)
    
    if num_damaged == 0:
        return np.array([]), 0.0
    
    # Vectorized sampling from U(3,5) hours for damaged conductors
    restoration_times = np.random.uniform(3, 5, size=num_damaged)
    total_work_hours = restoration_times.sum()
    total_restoration_time = total_work_hours / work_crews
    return restoration_times, total_restoration_time


def compute_substation_restoration_time(damage_states, work_crews):
    """
    Compute the estimated restoration time for all damaged substations using vectorized sampling.
    from "Hazus Technical EarthquakeIEEE 34-bus"
    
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

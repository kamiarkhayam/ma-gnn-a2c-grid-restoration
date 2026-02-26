"""
rb_landuse - P0/P1/P2 land-use rule baseline (hospital → res+commercial → industrial).
Partitioned; top N repairs per step.
MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import networkx as nx
from collections import deque
import copy
from typing import List, Dict, Tuple
import risk_simulation as rs
from shapely.geometry import Polygon, Point
import pickle
import matplotlib.pyplot as plt
import time

# Set random seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -------------- Setup File Paths  (relative to repository root) --------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODES_DIR = os.path.dirname(_THIS_DIR)
BASE = os.path.dirname(_CODES_DIR)
sys.path.insert(0, os.path.join(BASE, "codes", "input_building"))

# Path to US mainland border coordinates CSV (for landfall detection)
mainland_csv = os.path.join(BASE, "inputs", "us_mainland_border_coords.csv")

# Path to GAN training data
npz_path = os.path.join(BASE, "inputs", "Data", "filtered_hurdat2_for_GAN.npz")

transmission_lines_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_TransmissionConnectivity.csv")
distribution_lines_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_OverheadDistConnectivity.csv")
underground_distribution_lines_csv = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_UndergroundDistConnectivity.csv")

# Define final output file paths.
final_nodes_path = os.path.join(BASE, "inputs", "Galveston Power System Data", "nodes_final.csv")
final_dist_path = os.path.join(BASE, "inputs", "Galveston Power System Data", "dist_lines_final.csv")

# Load the mainland polygon
df_coords = pd.read_csv(mainland_csv)
mainland_polygon = Polygon(zip(df_coords['Longitude'], df_coords['Latitude']))
if not mainland_polygon.is_valid:
    raise ValueError("Invalid mainland polygon loaded from CSV.")

# Galveston bounding box
minX, maxX = -95.1183, -94.7265
minY, maxY = 29.0820, 29.337

# Import GAN module
try:
    from gan_hurricane_path_generation import CoordGenerator
except ImportError:
    raise ImportError("Could not import CoordGenerator. Check your file path.")

# -------------- Power System Environment Definition --------------
class PowerSystemEnvironment:
    def __init__(self, nodes_df, transmission_df, distribution_df, underground_df, scenario):
        self.nodes_df = nodes_df.copy()
        self.transmission_df = transmission_df.copy()
        self.distribution_df = distribution_df.copy()
        self.underground_df = underground_df.copy()
        self.scenario = scenario
        
        # Build the full network using risk_simulation functions
        self.full_graph = rs.build_full_network(
            self.nodes_df,
            self.transmission_df,
            self.distribution_df,
            self.underground_df
        )
        # No reset call here
        
    def reset(self):
        """
        Reset the environment to the initial state based on the current scenario.
        
        Returns:
            state: The initial state representation
        """
        # Get the nodes and transmission lines dataframes from the scenario
        scenario_nodes_df = self.scenario['nodes']
        scenario_transmission_df = self.scenario['transmission_lines']
        
        # Create copies for the current state
        self.current_nodes_df = scenario_nodes_df.copy()
        self.current_transmission_df = scenario_transmission_df.copy()
        
        # Build the damaged graph based on functional status in the dataframes
        self.current_graph = self._build_functional_subgraph()
        
        # Extract damaged components for tracking
        self.damaged_components = list(self.current_nodes_df[self.current_nodes_df['func_status'] == 0].index)
        
        # Extract restoration times
        self.restoration_times = {}
        # Vectorized operation to extract restoration times for damaged components
        damaged_mask = self.current_nodes_df['func_status'] == 0
        self.restoration_times = dict(zip(
            self.current_nodes_df[damaged_mask].index,
            self.current_nodes_df.loc[damaged_mask, 'restoration_time_hr']
        ))
        
        # Reset time tracking
        self.current_time = 0
        self.partition_times = {}  # Reset partition times
        
        # Calculate current VoLL rate
        self.current_voll_rate = self._compute_voll_rate()
        
        return self._get_state()
    
    def _build_functional_subgraph(self, sim_df=None):
        """
        Build a functional subgraph by removing damaged nodes and lines.
        
        Args:
            sim_df: DataFrame with node and line information. If None, will be created from current state.
            
        Returns:
            G_sub: NetworkX graph with only functional components
        """
        # If sim_df is not provided, create it from current state
        if sim_df is None:
            sim_df = self._create_simulation_df()
        
        # Start with a copy of the full graph
        G_sub = copy.deepcopy(self.full_graph)
        
        # 1) Remove damaged nodes - vectorized approach
        damaged_nodes = sim_df[(sim_df['is_node'] == True) & (sim_df['func_status'] == 0)]['ID']
        # Filter to only nodes that exist in the graph
        nodes_to_remove = [int(node) for node in damaged_nodes if int(node) in G_sub]
        G_sub.remove_nodes_from(nodes_to_remove)
        
        # 2) Remove edges for lines that are damaged (func_status=0) - vectorized approach
        damaged_lines = sim_df[(sim_df['is_node'] == False) & (sim_df['func_status'] == 0)]
        # Create list of (start, end) tuples for edges to remove
        edges_to_remove = [(row['start_node'], row['end_node']) 
                          for _, row in damaged_lines.iterrows() 
                          if G_sub.has_edge(row['start_node'], row['end_node'])]
        G_sub.remove_edges_from(edges_to_remove)
        
        return G_sub
    
    def _create_simulation_df(self):
        """
        Create a simulation dataframe that combines nodes and lines.
        
        Returns:
            sim_df: DataFrame with node and line information
        """
        demand_cols = ['Residential_demand', 'Commercial_demand', 'Industrial_demand', 'Hospital_demand']
        voll_col = 'VoLL'
        
        # --- 1) Prepare node data using vectorized operations ---
        # Create a copy of the nodes dataframe with required columns
        nodes_df = self.current_nodes_df.copy()
        
        # Add constant columns
        nodes_df['is_node'] = True
        
        # Ensure component_type is lowercase and handle missing values
        nodes_df['component_type'] = nodes_df.get('component_type', 'unknown').str.lower()
        
        # Ensure func_status exists with default value 1
        if 'func_status' not in nodes_df.columns:
            nodes_df['func_status'] = 1
            
        # Ensure demand columns exist with default value 0.0
        for dcol in demand_cols:
            if dcol not in nodes_df.columns:
                nodes_df[dcol] = 0.0
                
        # Ensure VoLL column exists with default value 0.0
        if voll_col not in nodes_df.columns:
            nodes_df[voll_col] = 0.0
            
        # Use the existing 'ID' column if available; otherwise, create one from the index
        if 'ID' not in nodes_df.columns:
            nodes_df = nodes_df.reset_index(drop=True)
            nodes_df['ID'] = nodes_df.index.astype(str)
        
        
        # Select only the columns we need
        node_cols = ['ID', 'is_node', 'component_type', 'func_status'] + demand_cols + [voll_col]
        nodes_df = nodes_df[node_cols]
        
        # --- 2) Prepare line data using vectorized operations ---
        # Create a copy of the transmission dataframe
        lines_df = self.current_transmission_df.copy()
        
        # Add constant columns
        lines_df['is_node'] = False
        if 'component_type' in lines_df.columns:
            lines_df['component_type'] = lines_df['component_type'].str.lower()
        else:
            lines_df['component_type'] = 'trans_line'
        
        # Ensure func_status exists with default value 1
        if 'func_status' not in lines_df.columns:
            lines_df['func_status'] = 1
            
        # Add demand columns with zeros
        for dcol in demand_cols:
            lines_df[dcol] = 0.0
        lines_df[voll_col] = 0.0
        
        # Create ID column
        lines_df['ID'] = 'line_' + lines_df.index.astype(str)
        
        # Select only the columns we need
        line_cols = ['ID', 'is_node', 'component_type', 'func_status', 'start_node', 'end_node'] + demand_cols + [voll_col]
        lines_df = lines_df[line_cols]
        
        # Combine into a single dataframe
        return pd.concat([nodes_df, lines_df], ignore_index=True)
    
    def _compute_voll_rate(self):
        """
        Compute the current VoLL rate based on the current state of the system.
        """
        # Create simulation dataframe
        sim_df = self._create_simulation_df()
        
        # Build functional subgraph
        G_func = self._build_functional_subgraph(sim_df)
        
        # Calculate VoLL rate using the helper method
        return self._calculate_voll_rate_from_graph(sim_df, G_func)
    
    def _calculate_voll_rate_from_graph(self, sim_df, graph):
        """
        Calculate the VoLL rate based on the provided simulation dataframe and graph.
        
        Args:
            sim_df: DataFrame with node and line information
            graph: NetworkX graph representing the current state
            
        Returns:
            voll_rate: The calculated VoLL rate
        """
        # Find functional substations
        functional_subs = sim_df[
            (sim_df['is_node'] == True) &
            (sim_df['func_status'] == 1) &
            (sim_df['component_type'] == 'substation')
        ]['ID'].tolist()
        
        # Union of connected components that contain a substation
        powered_nodes = set()
        for sub in functional_subs:
            if sub in graph:
                ccomp = nx.node_connected_component(graph, sub)
                powered_nodes.update(ccomp)
        
        # VoLL values for all nodes
        total_voll = 0
        powered_voll = 0
        
        # Calculate total VoLL (all nodes)
        node_mask = (sim_df['is_node'] == True)
        total_voll = sim_df.loc[node_mask, 'VoLL'].sum()
        
        # Calculate powered VoLL (only nodes in powered_nodes)
        for idx, row in sim_df[node_mask].iterrows():
            node_id = row['ID']
            if node_id in powered_nodes:
                powered_voll += row['VoLL']
        
        # VoLL rate (VoLL lost per hour)
        voll_rate = total_voll - powered_voll
        
        return voll_rate
    
    def _get_state(self):
        """
        Get the current state representation.
        
        Returns:
            state: State representation
        """
        # In the rule-based method, we're using the current graph and VoLL rates directly
        # so a simple state representation is sufficient
        return {
            'current_graph': self.current_graph,
            'current_voll_rate': self.current_voll_rate,
            'damaged_components': self.damaged_components,
            'current_nodes_df': self.current_nodes_df,
            'current_transmission_df': self.current_transmission_df
        }
    
    def multi_step(self, actions_dict):
        """
        Take multiple steps in the environment, one per partition.
        
        Args:
            actions_dict: Dictionary mapping partition indices to node IDs to repair
            
        Returns:
            next_state: The next state after all actions
            rewards_dict: Dictionary mapping partition indices to rewards
            done: Boolean indicating if episode is done
            info: Additional information
        """
        if not actions_dict:
            return self._get_state(), {}, True, {}
        
        # Store the current VoLL rate before repairs
        old_voll_rate = self.current_voll_rate
        
        # Identify valid actions and determine repair times
        repaired_components = []
        repair_times = {}
        
        # If we don't have partition times yet, initialize them
        if not hasattr(self, 'partition_times'):
            self.partition_times = {partition_idx: 0 for partition_idx in actions_dict.keys()}
        
        for partition_idx, action in actions_dict.items():
            if action in self.damaged_components:
                repair_time = self.restoration_times[action]
                repair_times[partition_idx] = repair_time
                repaired_components.append((partition_idx, action))
                
                # Update partition time
                if partition_idx not in self.partition_times:
                    self.partition_times[partition_idx] = 0
                self.partition_times[partition_idx] += repair_time
        
        # If no valid actions, return current state
        if not repaired_components:
            return self._get_state(), {}, False, {}
        
        # Determine the maximum repair time (time elapsed in this step)
        max_repair_time = max(repair_times.values()) if repair_times else 0
        
        # Calculate expected VoLL reductions for each component
        expected_reductions = {}
        for partition_idx, component in repaired_components:
            if component in self.current_nodes_df.index:
                # For nodes, use their VoLL value as an estimate of their importance
                expected_reductions[partition_idx] = self.nodes_df.loc[component, 'VoLL'] / sum(self.nodes_df['VoLL']) * old_voll_rate
            else:
                # For lines, use a default expectation based on average node importance
                expected_reductions[partition_idx] = old_voll_rate / len(self.damaged_components)
        
        # Calculate individual contributions to VoLL reduction
        individual_contributions = {}
        for partition_idx, component in repaired_components:
            # Create a simulation dataframe for repairing just this component
            sim_df = self._create_simulation_df()
            
            # Mark just this component as repaired
            if component in self.current_nodes_df.index:
                sim_df.loc[sim_df['ID'] == component, 'func_status'] = 1
            else:
                # It might be a line ID
                for idx, row in self.current_transmission_df.iterrows():
                    line_id = f"line_{idx}"
                    if line_id == component:
                        sim_df.loc[sim_df['ID'] == component, 'func_status'] = 1
                        break
            
            # Build a functional subgraph for this repair
            individual_graph = self._build_functional_subgraph(sim_df)
            
            # Calculate the VoLL rate after just this repair
            individual_voll_rate = self._calculate_voll_rate_from_graph(sim_df, individual_graph)
            
            # Calculate this partition's contribution
            individual_contributions[partition_idx] = old_voll_rate - individual_voll_rate
        
        # Now actually update the environment state
        self.current_time = max(self.partition_times.values())  # Global time is the max of all partition times
        
        for _, component in repaired_components:
            self.damaged_components.remove(component)
            
            # Update node status
            if component in self.current_nodes_df.index:
                self.current_nodes_df.loc[component, 'func_status'] = 1
            
            # Update transmission lines connected to the repaired component
            for idx, row in self.current_transmission_df.iterrows():
                start_node = row['start_node']
                end_node = row['end_node']
                if (start_node == component or end_node == component) and row['func_status'] == 0:
                    # Only repair the line if the other end is also functional
                    other_end = end_node if start_node == component else start_node
                    if other_end not in self.damaged_components:
                        self.current_transmission_df.loc[idx, 'func_status'] = 1
        
        # Rebuild the current graph
        self.current_graph = self._build_functional_subgraph()
        
        # Calculate the new VoLL rate after all repairs
        new_voll_rate = self._compute_voll_rate()
        self.current_voll_rate = new_voll_rate
        
        # Calculate the total VoLL reduction
        total_voll_reduction = old_voll_rate - new_voll_rate
        
        # If the sum of individual contributions doesn't match the total reduction,
        # adjust the contributions proportionally
        if sum(individual_contributions.values()) > 0:
            adjustment_factor = total_voll_reduction / sum(individual_contributions.values())
            for partition_idx in individual_contributions:
                individual_contributions[partition_idx] *= adjustment_factor
        
        # Calculate the total step cost: VoLL rate × max repair time
        total_step_cost = old_voll_rate * max_repair_time
        
        # Compute rewards for each partition with bonus for significant reductions
        rewards = {}
        base_rewards = {}
        bonus_rewards = {}
        for partition_idx, repair_time in repair_times.items():
            # Each partition's cost is directly proportional to its own repair time
            partition_cost = old_voll_rate * repair_time
            
            # Base reward is negative of the cost
            base_reward = -partition_cost
            base_rewards[partition_idx] = base_reward
            
            # Calculate bonus for significant VoLL reduction
            voll_reduction = individual_contributions.get(partition_idx, 0)
            expected_reduction = expected_reductions.get(partition_idx, 0)
            
            if voll_reduction > expected_reduction:
                # Bonus is proportional to the excess reduction
                excess_reduction = voll_reduction - expected_reduction
                bonus_factor = 0.5  # Adjust this parameter to control the bonus strength
                bonus_reward = bonus_factor * excess_reduction
            else:
                bonus_reward = 0
            
            bonus_rewards[partition_idx] = bonus_reward
            
            # Total reward is base reward plus bonus
            rewards[partition_idx] = base_reward + bonus_reward
        
        done = len(self.damaged_components) == 0
        info = {
            'voll_rate_decrease': total_voll_reduction,
            'max_repair_time': max_repair_time,
            'new_voll_rate': new_voll_rate,
            'repaired_components': [comp for _, comp in repaired_components],
            'partition_times': self.partition_times.copy(),
            'total_step_cost': total_step_cost,
            'individual_contributions': individual_contributions,
            'expected_reductions': expected_reductions,
            'base_rewards': base_rewards,
            'bonus_rewards': bonus_rewards,
            'old_voll_rate': old_voll_rate
        }
        return self._get_state(), rewards, done, info

def simulate_hurricane_damage(hurricane_track, nodes_df, transmission_df, full_graph):
    """
    Simulate hurricane damage to the power system using the existing damage and restoration time functions from risk_simulation.py.
    
    Args:
        hurricane_track: List of (lon, lat) points representing the hurricane track
        nodes_df: DataFrame with node information
        transmission_df: DataFrame with transmission line information
        full_graph: NetworkX graph of the full power system
        
    Returns:
        damaged_graph: NetworkX graph of the damaged power system
        damaged_components: List of damaged components
        restoration_times: Dictionary mapping component IDs to restoration times
    """
    # Find landfall point
    landfall_idx, landfall_pt = rs.find_first_landfall(hurricane_track, rs.mainland_polygon)
    if landfall_idx is None:
        # If no landfall, use the closest point to the study area
        distances = []
        center_x = (minX + maxX) / 2
        center_y = (minY + maxY) / 2
        for i, (lon, lat) in enumerate(hurricane_track):
            dist = ((lon - center_x) ** 2 + (lat - center_y) ** 2) ** 0.5
            distances.append((i, dist))
        landfall_idx = min(distances, key=lambda x: x[1])[0]
        landfall_pt = hurricane_track[landfall_idx]
    
    # Extend track if needed
    extended_track = rs.extend_track_if_needed(hurricane_track, landfall_idx)
    
    # Compute wind speeds at each node location
    node_locations = np.array([(nodes_df.loc[node_id, 'Longitude'], nodes_df.loc[node_id, 'Latitude']) 
                              for node_id in full_graph.nodes()])
    wind_speeds = rs.compute_wind_speeds(extended_track, node_locations)
    
    # Create a copy of the full graph to represent the damaged system
    damaged_graph = copy.deepcopy(full_graph)
    damaged_components = []
    restoration_times = {}
    
    # Process each component type
    
    # 1. Substations
    substation_mask = nodes_df['component_type'] == 'substation'
    substation_ids = nodes_df[substation_mask].index.tolist()
    substation_wind_speeds = [wind_speeds[list(full_graph.nodes()).index(node_id)] for node_id in substation_ids]
    
    # Compute substation damage
    substation_damage_states, substation_func_status = rs.compute_substation_damage(substation_wind_speeds)
    substation_restoration_times, _ = rs.compute_substation_restoration_time(substation_damage_states, work_crews=3)
    
    # Update damaged components and restoration times
    for i, node_id in enumerate(substation_ids):
        if substation_func_status[i] == 0:  # If damaged
            damaged_components.append(node_id)
            restoration_times[node_id] = substation_restoration_times[i]
            damaged_graph.remove_node(node_id)
    
    # 2. Towers
    tower_mask = nodes_df['component_type'] == 'tower'
    tower_ids = nodes_df[tower_mask].index.tolist()
    
    if tower_ids:  # Only process if there are towers
        tower_locations = np.array([(nodes_df.loc[node_id, 'Longitude'], nodes_df.loc[node_id, 'Latitude']) 
                                  for node_id in tower_ids])
        tower_wind_speeds = [wind_speeds[list(full_graph.nodes()).index(node_id)] for node_id in tower_ids]
        
        # Get adjacent nodes for towers
        adj_nodes1 = []
        adj_nodes2 = []
        for node_id in tower_ids:
            neighbors = list(full_graph.neighbors(node_id))
            if len(neighbors) >= 2:
                adj1 = neighbors[0]
                adj2 = neighbors[1]
            elif len(neighbors) == 1:
                adj1 = neighbors[0]
                adj2 = adj1  # Use the same neighbor if only one exists
            else:
                adj1 = node_id  # Use self if no neighbors
                adj2 = node_id
            
            adj_nodes1.append((nodes_df.loc[adj1, 'Longitude'], nodes_df.loc[adj1, 'Latitude']))
            adj_nodes2.append((nodes_df.loc[adj2, 'Longitude'], nodes_df.loc[adj2, 'Latitude']))
        
        adj_nodes1 = np.array(adj_nodes1)
        adj_nodes2 = np.array(adj_nodes2)
        
        # Compute tower damage
        eye_locations = np.array([(track_pt[0], track_pt[1]) for track_pt in extended_track])
        tower_damage_states, tower_func_status = rs.compute_tower_damage(
            tower_wind_speeds, eye_locations, tower_locations, adj_nodes1, adj_nodes2
        )
        tower_restoration_times, _ = rs.compute_tower_restoration_time(tower_func_status, work_crews=3)
        
        # Update damaged components and restoration times
        for i, node_id in enumerate(tower_ids):
            if tower_func_status[i] == 0:  # If damaged
                damaged_components.append(node_id)
                restoration_times[node_id] = tower_restoration_times[i]
                damaged_graph.remove_node(node_id)
    
    # 3. Poles (including concrete poles)
    pole_mask = (nodes_df['component_type'] == 'pole') | (nodes_df['component_type'] == 'concrete pole')
    pole_ids = nodes_df[pole_mask].index.tolist()
    
    if pole_ids:  # Only process if there are poles
        pole_locations = np.array([(nodes_df.loc[node_id, 'Longitude'], nodes_df.loc[node_id, 'Latitude']) 
                                 for node_id in pole_ids])
        pole_wind_speeds = [wind_speeds[list(full_graph.nodes()).index(node_id)] for node_id in pole_ids]
        
        # Get adjacent nodes for poles
        adj_nodes1 = []
        adj_nodes2 = []
        for node_id in pole_ids:
            neighbors = list(full_graph.neighbors(node_id))
            if len(neighbors) >= 2:
                adj1 = neighbors[0]
                adj2 = neighbors[1]
            elif len(neighbors) == 1:
                adj1 = neighbors[0]
                adj2 = adj1  # Use the same neighbor if only one exists
            else:
                adj1 = node_id  # Use self if no neighbors
                adj2 = node_id
            
            adj_nodes1.append((nodes_df.loc[adj1, 'Longitude'], nodes_df.loc[adj1, 'Latitude']))
            adj_nodes2.append((nodes_df.loc[adj2, 'Longitude'], nodes_df.loc[adj2, 'Latitude']))
        
        adj_nodes1 = np.array(adj_nodes1)
        adj_nodes2 = np.array(adj_nodes2)
        
        # Prepare pole data
        pole_data = {
            "class": np.ones(len(pole_ids), dtype=int) * 3,  # Assume class 3 poles
            "height": np.ones(len(pole_ids)) * 12,  # Assume 12m height
            "span_length": np.ones(len(pole_ids)) * 50  # Assume 50m span length
        }
        
        # Compute pole damage
        eye_locations = np.array([(track_pt[0], track_pt[1]) for track_pt in extended_track])
        pole_damage_states, pole_func_status = rs.compute_pole_damage(
            pole_wind_speeds, eye_locations, pole_locations, adj_nodes1, adj_nodes2, pole_data
        )
        pole_restoration_times = rs.compute_pole_restoration_time(pole_func_status, num_crews=3)
        
        # Update damaged components and restoration times
        for i, node_id in enumerate(pole_ids):
            if pole_func_status[i] == 0:  # If damaged
                damaged_components.append(node_id)
                restoration_times[node_id] = pole_restoration_times[i]
                damaged_graph.remove_node(node_id)
    
    # 4. Transmission lines
    if not transmission_df.empty:
        # Extract transmission line endpoints
        conductor_endpoints = []
        line_indices = []
        
        for idx, row in transmission_df.iterrows():
            start_node = row['start_node']
            end_node = row['end_node']
            
            if start_node in full_graph.nodes() and end_node in full_graph.nodes():
                start_lon = nodes_df.loc[start_node, 'Longitude']
                start_lat = nodes_df.loc[start_node, 'Latitude']
                end_lon = nodes_df.loc[end_node, 'Longitude']
                end_lat = nodes_df.loc[end_node, 'Latitude']
                
                conductor_endpoints.append([start_lon, start_lat, end_lon, end_lat])
                line_indices.append(idx)
        
        if conductor_endpoints:  # Only process if there are valid transmission lines
            conductor_endpoints = np.array(conductor_endpoints)
            
            # Compute midpoints for wind speed calculation
            midpoints = np.array([
                ((ep[0] + ep[2]) / 2, (ep[1] + ep[3]) / 2)
                for ep in conductor_endpoints
            ])
            
            # Get wind speeds at midpoints
            line_wind_speeds = rs.compute_wind_speeds(extended_track, midpoints)
            
            # Compute conductor damage
            eye_locations = np.array([(track_pt[0], track_pt[1]) for track_pt in extended_track])
            conductor_failure_states, conductor_func_status = rs.compute_conductor_damage(
                line_wind_speeds, eye_locations, conductor_endpoints
            )
            
            conductor_restoration_times, _ = rs.compute_conductor_restoration_time(conductor_func_status, work_crews=3)
            
            # Update damaged edges in the graph
            for i, idx in enumerate(line_indices):
                if conductor_func_status[i] == 0:  # If damaged
                    start_node = transmission_df.loc[idx, 'start_node']
                    end_node = transmission_df.loc[idx, 'end_node']
                    
                    # Only remove edge if both nodes still exist in the damaged graph
                    if damaged_graph.has_node(start_node) and damaged_graph.has_node(end_node):
                        if damaged_graph.has_edge(start_node, end_node):
                            damaged_graph.remove_edge(start_node, end_node)
    
    return damaged_graph, damaged_components, restoration_times

def generate_and_store_scenarios(num_scenarios, nodes_df, trans_lines_df, dist_lines_df, ug_lines_df, scenarios_dir=None, min_damage=10, storm_name=None, intensity=None):
    """
    Generate and store damage scenarios for training, sorted by complexity.
    
    Args:
        num_scenarios: Number of scenarios to generate (default: 500)
        nodes_df: DataFrame with node information
        trans_lines_df: DataFrame with transmission line information
        dist_lines_df: DataFrame with distribution line information
        ug_lines_df: DataFrame with underground line information
        scenarios_dir: Optional directory to save scenarios
        min_damage: Minimum number of damaged components required (default: 10)
        storm_name: If provided, use this specific storm instead of random sampling (e.g., 'JERRY')
        
    Returns:
        List of scenarios sorted by complexity (number of damaged components)
    """
    # Force CPU for scenario generation
    device = torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    scenarios = []
    coords_all = rs.build_dataset(npz_path)
    G = rs.build_full_network(nodes_df, trans_lines_df, dist_lines_df, ug_lines_df)
    
    scenario_count = 0
    attempt_count = 0
    while scenario_count < num_scenarios:
        attempt_count += 1
        print(f"Generating scenario attempt {attempt_count} (accepted: {scenario_count}/{num_scenarios}) on CPU")
        
        # Keep trying to generate a suitable hurricane track
        while True:
            # If storm_name is provided, use extract_storm_coordinates function
            if storm_name:
                print(f"Using specific storm: {storm_name}")
                track_lonlat = extract_storm_coordinates(storm_name, npz_path)
                if track_lonlat is None:
                    print(f"Could not find storm {storm_name}, falling back to random generation")
                    track_lonlat = rs.load_random_generator_and_sample(latent_dim=32, seq_len=100, device="cpu", coords_all=coords_all)
            else:
                # Otherwise use random generator sampling
                track_lonlat = rs.load_random_generator_and_sample(latent_dim=32, seq_len=100, device="cpu", coords_all=coords_all)
            
            landfall_idx, landfall_pt = rs.find_first_landfall(track_lonlat, mainland_polygon)
            
            # Must have landfall on the mainland
            if landfall_idx is None:
                continue
            
            # Must also be within proximity of Galveston bounding box
            if rs.landfall_within_proximity(landfall_pt, minX, maxX, minY, maxY, threshold_km=100):
                break
        
        # Generate extended track and intensities
        if intensity:
            extended_track, intensities = rs.extend_track_if_needed(
                track_lonlat, landfall_idx, min_speed=20.0, step_km=15.0, kd=0.003, intensity=intensity
            )
        else:
            extended_track, intensities = rs.extend_track_if_needed(
                track_lonlat, landfall_idx, min_speed=20.0, step_km=15.0, kd=0.003
            )
        rmax_list = [rs.compute_rmax_atlantic(I) for I in intensities]
        
        # Compute wind speeds at nodes
        node_locations = nodes_df[['Longitude', 'Latitude']].values
        node_wind_speeds, node_hurricane_locs = rs.compute_max_wind_for_nodes(
            node_locations, extended_track, intensities, rmax_list
        )
        nodes_df['wind_speed'] = node_wind_speeds
        
        # Compute damage for each component type
        ws = nodes_df['wind_speed'].values
        comp = nodes_df['component_type'].str.lower().values
        n_nodes = ws.shape[0]
        
        damage_array = np.empty(n_nodes, dtype=object)
        rest_array = np.empty(n_nodes, dtype=float)
        func_array = np.empty(n_nodes, dtype=int)
        
        # Process substations
        sub_idx = np.where(comp == 'substation')[0]
        if sub_idx.size > 0:
            ws_sub_mph = ws[sub_idx] * 2.23694
            dmg_sub, func_sub = rs.compute_substation_damage(ws_sub_mph)
            rest_sub, _ = rs.compute_substation_restoration_time(dmg_sub, work_crews=2)
            
            damage_array[sub_idx] = dmg_sub
            rest_array[sub_idx] = rest_sub
            func_array[sub_idx] = func_sub
        
        # Process towers
        tower_idx = np.where(comp == 'tower')[0]
        if tower_idx.size > 0:
            ws_tower = nodes_df.loc[tower_idx, 'wind_speed'].values
            tower_locations = nodes_df.loc[tower_idx, ['Longitude', 'Latitude']].values
            tower_eye_locations = node_hurricane_locs[tower_idx]
            
            tower_adj_ids1 = nodes_df.loc[tower_idx, 'adj_node1'].values
            tower_adj_ids2 = nodes_df.loc[tower_idx, 'adj_node2'].values
            
            coords_lookup = nodes_df.set_index('ID')[['Longitude', 'Latitude']]
            adj_nodes1 = coords_lookup.loc[tower_adj_ids1].values
            adj_nodes2 = coords_lookup.loc[tower_adj_ids2].values
            
            dmg_tower, func_tower = rs.compute_tower_damage(
                ws_tower, tower_eye_locations, tower_locations, adj_nodes1, adj_nodes2
            )
            rest_tower, _ = rs.compute_tower_restoration_time(func_tower, work_crews=2)
            
            damage_array[tower_idx] = dmg_tower
            rest_array[tower_idx] = rest_tower
            func_array[tower_idx] = func_tower
        
        # Process poles
        pole_idx = np.where(comp == 'pole')[0]
        if pole_idx.size > 0:
            ws_pole = ws[pole_idx]
            pole_locations = nodes_df.loc[pole_idx, ['Longitude', 'Latitude']].values
            pole_eye_locations = node_hurricane_locs[pole_idx]
            
            pole_adj_ids1 = nodes_df.loc[pole_idx, 'adj_node1'].values
            pole_adj_ids2 = nodes_df.loc[pole_idx, 'adj_node2'].values
            
            coords_lookup = nodes_df.set_index('ID')[['Longitude', 'Latitude']]
            adj_nodes1 = coords_lookup.loc[pole_adj_ids1].values
            adj_nodes2 = coords_lookup.loc[pole_adj_ids2].values
            
            pole_data = {
                "class": nodes_df.loc[pole_idx, "Class"].values,
                "height": nodes_df.loc[pole_idx, "Height (m)"].values,
                "span_length": nodes_df.loc[pole_idx, "Span Length (m)"].values
            }
            
            dmg_pole, func_pole = rs.compute_pole_damage(
                ws_pole, pole_eye_locations, pole_locations, adj_nodes1, adj_nodes2, pole_data
            )
            rest_pole = rs.compute_pole_restoration_time(func_pole, num_crews=3)
            
            damage_array[pole_idx] = dmg_pole
            rest_array[pole_idx] = rest_pole
            func_array[pole_idx] = func_pole
        
        # Process concrete poles - set them as functional with no damage
        concrete_pole_idx = np.where(comp == 'concrete pole')[0]
        if concrete_pole_idx.size > 0:
            damage_array[concrete_pole_idx] = 0
            rest_array[concrete_pole_idx] = 0
            func_array[concrete_pole_idx] = 1
        
        # Assign results to nodes DataFrame
        nodes_df_scenario = nodes_df.copy()
        nodes_df_scenario['damage_state'] = damage_array.tolist()
        nodes_df_scenario['restoration_time_hr'] = rest_array.tolist()
        nodes_df_scenario['func_status'] = func_array.tolist()
        
        # Process transmission lines - COMMENTED OUT, mark all as functional
        coords = nodes_df.set_index('ID')[['Longitude', 'Latitude']]
        trans_lines_df_scenario = trans_lines_df.copy()
        
        # Instead, mark all transmission lines as functional
        trans_lines_df_scenario['damage_state'] = 0
        trans_lines_df_scenario['func_status'] = 1
        trans_lines_df_scenario['restoration_time_hr'] = 0
        
        # Count damaged components (now only from nodes since transmission lines are all functional)
        n_damaged = (nodes_df_scenario['func_status'] == 0).sum()
        
        # Skip scenarios with fewer than min_damage damaged components
        if n_damaged < min_damage:
            print(f"Scenario has only {n_damaged} damaged components (minimum: {min_damage}), skipping...")
            continue
        
        # Store scenario
        scenario = {
            'hurricane_track': extended_track,
            'intensities': intensities,
            'rmax_list': rmax_list,
            'nodes': nodes_df_scenario,
            'transmission_lines': trans_lines_df_scenario,
            'complexity': n_damaged
        }
        scenarios.append(scenario)
        scenario_count += 1
        
        print(f"Accepted scenario {scenario_count}/{num_scenarios} with {n_damaged} damaged components")
        
        # Save intermediate results
        if scenarios_dir and scenario_count % 50 == 0:  # Save more frequently (every 50 scenarios)
            intermediate_path = os.path.join(scenarios_dir, f"scenarios_{num_scenarios}_intermediate.pkl")
            with open(intermediate_path, 'wb') as f:
                pickle.dump(scenarios, f)
            print(f"Saved intermediate scenarios ({scenario_count}/{num_scenarios})")
    
    # Sort scenarios by complexity
    scenarios.sort(key=lambda x: x['complexity'])
    
    # Save final scenarios
    if scenarios_dir:
        final_path = os.path.join(scenarios_dir, f"scenarios_{num_scenarios}.pkl")
        with open(final_path, 'wb') as f:
            pickle.dump(scenarios, f)
        print(f"Saved final scenarios to {final_path}")
        
        # Remove intermediate file if it exists
        intermediate_path = os.path.join(scenarios_dir, f"scenarios_{num_scenarios}_intermediate.pkl")
        if os.path.exists(intermediate_path):
            os.remove(intermediate_path)
    
    return scenarios

def check_scenarios(num_scenarios, scenarios_dir):
    """
    Check if scenarios exist in the specified directory.
    
    Args:
        num_scenarios: Number of scenarios to check for
        scenarios_dir: Directory to check
        
    Returns:
        Tuple (exists, path) where exists is a boolean and path is the file path
    """
    scenarios_path = os.path.join(scenarios_dir, f"scenarios_{num_scenarios}.pkl")
    intermediate_path = os.path.join(scenarios_dir, f"scenarios_{num_scenarios}_intermediate.pkl")
    
    # Check for final scenarios file
    if os.path.exists(scenarios_path):
        return True, scenarios_path
    
    # Check for intermediate scenarios file
    if os.path.exists(intermediate_path):
        return True, intermediate_path
    
    return False, scenarios_path

def check_or_create_partitions(G, num_partitions=10, partitions_dir="partitions"):
    """
    Check for existing partitions or create new ones.
    
    Args:
        G: NetworkX graph to partition
        num_partitions: Number of partitions to create
        partitions_dir: Directory to store partitions
        
    Returns:
        Dictionary mapping node IDs to partition indices
    """
    # Create partitions directory if it doesn't exist
    os.makedirs(partitions_dir, exist_ok=True)
    
    # Define the path for the partitions file
    partitions_path = os.path.join(partitions_dir, f"partitions_{num_partitions}.pkl")
    
    # Check if partitions file exists
    if os.path.exists(partitions_path):
        print(f"Loading existing partitions from {partitions_path}")
        with open(partitions_path, 'rb') as f:
            partitions = pickle.load(f)
            
        # Verify the partitions match the current graph
        if set(partitions.keys()) == set(G.nodes()):
            print(f"Loaded partitions for {len(partitions)} nodes with {max(partitions.values()) + 1} partitions")
            return partitions
        else:
            print("Warning: Loaded partitions don't match current graph nodes. Creating new partitions.")
    
    # If we get here, we need to create new partitions
    print(f"Creating new partitions with {num_partitions} clusters...")
    
    # Use Kernighan-Lin bisection for partitioning
    start_time = time.time()
    partitions = partition_network_kernighan_lin(G, num_partitions=num_partitions)
    end_time = time.time()
    
    print(f"Partitioning completed in {end_time - start_time:.2f} seconds")
    
    # Save the partitions
    with open(partitions_path, 'wb') as f:
        pickle.dump(partitions, f)
    print(f"Saved partitions to {partitions_path}")
    
    return partitions

def check_network_connectivity(G):
    """
    Check if a network is connected and provide information about components.
    
    Args:
        G: NetworkX graph to check
        
    Returns:
        is_connected: Boolean indicating if the graph is connected
        components_info: Dictionary with component information
    """
    # Check if the graph is connected
    is_connected = nx.is_connected(G)
    
    # Get connected components
    connected_components = list(nx.connected_components(G))
    num_components = len(connected_components)
    
    # Create information dictionary
    components_info = {
        'num_components': num_components,
        'components_sizes': [len(component) for component in connected_components],
        'largest_component_size': len(max(connected_components, key=len)),
        'smallest_component_size': len(min(connected_components, key=len)),
        'isolated_nodes': [list(component)[0] for component in connected_components if len(component) == 1]
    }
    
    # Print connectivity information
    if is_connected:
        print(f"Network is fully connected with {len(G.nodes())} nodes and {len(G.edges())} edges.")
    else:
        print(f"Network is NOT fully connected! Found {num_components} separate components.")
        print(f"  - Largest component has {components_info['largest_component_size']} nodes "
              f"({components_info['largest_component_size']/len(G.nodes())*100:.1f}% of the network)")
        
        if components_info['isolated_nodes']:
            print(f"  - Found {len(components_info['isolated_nodes'])} isolated nodes: "
                  f"{components_info['isolated_nodes'][:5]}{'...' if len(components_info['isolated_nodes']) > 5 else ''}")
        
        print(f"  - Component sizes: {components_info['components_sizes'][:5]}{'...' if len(components_info['components_sizes']) > 5 else ''}")
    
    return is_connected, components_info

def partition_network_kernighan_lin(G, num_partitions=10):
    """
    Partition a network using the Kernighan-Lin algorithm.
    
    Args:
        G: NetworkX graph to partition
        num_partitions: Number of partitions to create
        
    Returns:
        Dictionary mapping node IDs to partition indices
    """
    import networkx as nx
    import time
    import numpy as np
    
    print(f"Applying Kernighan-Lin bisection to create {num_partitions} partitions...")
    start_time = time.time()
    
    # Initialize with all nodes in partition 0
    partitions = {node: 0 for node in G.nodes()}
    current_partitions = 1
    
    # Function to get subgraph for a specific partition
    def get_partition_subgraph(G, partitions, partition_id):
        nodes = [node for node, part in partitions.items() if part == partition_id]
        return G.subgraph(nodes)
    
    # Keep bisecting until we reach the desired number of partitions
    while current_partitions < num_partitions:
        # Find the largest partition
        partition_sizes = {}
        for part_id in range(current_partitions):
            partition_sizes[part_id] = sum(1 for p in partitions.values() if p == part_id)
        
        largest_partition = max(partition_sizes, key=partition_sizes.get)
        
        # Get subgraph for the largest partition
        subgraph = get_partition_subgraph(G, partitions, largest_partition)
        
        # Skip if the subgraph is too small to bisect
        if len(subgraph) <= 2:
            print(f"Partition {largest_partition} too small to bisect further. Skipping.")
            break
            
        # Apply Kernighan-Lin bisection
        try:
            sets = nx.algorithms.community.kernighan_lin_bisection(subgraph)
            
            # If bisection successful, update partitions
            if len(sets) == 2 and len(sets[0]) > 0 and len(sets[1]) > 0:
                # Keep first set in the original partition
                # Move second set to a new partition
                for node in sets[1]:
                    partitions[node] = current_partitions
                
                current_partitions += 1
                print(f"Bisected partition {largest_partition}, created new partition {current_partitions-1}")
            else:
                print(f"Bisection of partition {largest_partition} failed. Skipping.")
                break
                
        except Exception as e:
            print(f"Error during bisection: {e}")
            break
    
    end_time = time.time()
    print(f"Partitioning completed in {end_time - start_time:.2f} seconds")
    
    # Verify the number of partitions
    actual_partitions = len(set(partitions.values()))
    print(f"Created {actual_partitions} partitions using Kernighan-Lin bisection")
    
    # Count nodes per partition
    partition_counts = {}
    for partition_id in range(actual_partitions):
        count = list(partitions.values()).count(partition_id)
        partition_counts[partition_id] = count
        print(f"Partition {partition_id}: {count} nodes")
    
    return partitions

def plot_cumulative_cost(episode_infos, initial_voll_rate):
    """
    Plot the cumulative cost over time.
    
    Args:
        episode_infos: List of step info dictionaries
        initial_voll_rate: Initial VoLL rate
    """
    import matplotlib.pyplot as plt
    
    # Extract time and VoLL rate from episode_infos
    times = [0]  # Start at time 0
    voll_rates = [initial_voll_rate]  # Start with initial VoLL rate
    
    current_time = 0
    for info in episode_infos:
        current_time += info['max_repair_time']
        times.append(current_time)
        voll_rates.append(info['new_voll_rate'])
    
    # Calculate cumulative cost at each time point
    cumulative_costs = [0]  # Start with 0 cost
    for i in range(len(episode_infos)):
        step_cost = episode_infos[i]['total_step_cost']
        cumulative_costs.append(cumulative_costs[-1] + step_cost)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Plot VoLL rate over time
    ax1.step(times, voll_rates, where='post', label='VoLL Rate')
    ax1.fill_between(times, voll_rates, step='post', alpha=0.3, label='Area = Cost')
    ax1.set_xlabel('Time')
    ax1.set_ylabel('VoLL Rate')
    ax1.set_title('VoLL Rate Over Time')
    ax1.legend()
    ax1.grid(True)
    
    # Plot cumulative cost over time
    ax2.plot(times, cumulative_costs, label='Cumulative Cost')
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Cumulative Cost')
    ax2.set_title('Cumulative Cost Over Time')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()
    plt.close()
    
    return fig

def compare_repair_sequences(sequences, initial_voll_rate, restoration_times):
    """
    Compare different repair sequences.
    
    Args:
        sequences: List of repair sequences
        initial_voll_rate: Initial VoLL rate
        restoration_times: Dictionary mapping component IDs to restoration times
    """
    # Simulate each sequence and calculate cumulative cost
    sequence_results = []
    
    for seq_idx, sequence in enumerate(sequences):
        # Initialize simulation
        current_time = 0
        current_voll_rate = initial_voll_rate
        times = [0]
        voll_rates = [current_voll_rate]
        cumulative_cost = 0
        
        # Simulate repairs in sequence
        for component in sequence:
            repair_time = restoration_times.get(component, 0)
            step_cost = current_voll_rate * repair_time
            cumulative_cost += step_cost
            
            # Update time and VoLL rate
            current_time += repair_time
            # In a real simulation, you would calculate the new VoLL rate
            # Here we'll use a simple approximation
            current_voll_rate *= 0.9  # Assume each repair reduces VoLL by 10%
            
            times.append(current_time)
            voll_rates.append(current_voll_rate)
        
        sequence_results.append({
            'sequence': sequence,
            'times': times,
            'voll_rates': voll_rates,
            'cumulative_cost': cumulative_cost
        })
    
    # Plot results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot VoLL rate over time for each sequence
    for idx, result in enumerate(sequence_results):
        ax1.step(result['times'], result['voll_rates'], where='post', 
                 label=f'Sequence {idx+1} (Cost: {result["cumulative_cost"]:.2f})')
    
    ax1.set_xlabel('Time')
    ax1.set_ylabel('VoLL Rate')
    ax1.set_title('VoLL Rate Over Time for Different Repair Sequences')
    ax1.legend()
    ax1.grid(True)
    
    # Plot cumulative cost over time for each sequence
    for idx, result in enumerate(sequence_results):
        # Calculate cumulative cost at each time point
        cum_costs = [0]
        for i in range(len(result['times']) - 1):
            step_cost = result['voll_rates'][i] * (result['times'][i+1] - result['times'][i])
            cum_costs.append(cum_costs[-1] + step_cost)
        
        ax2.plot(result['times'], cum_costs, label=f'Sequence {idx+1}')
    
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Cumulative Cost')
    ax2.set_title('Cumulative Cost Over Time for Different Repair Sequences')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()
    plt.close()
    
    return fig, sequence_results

def analyze_reward_shaping(episode_infos):
    """
    Analyze the effect of reward shaping.
    
    Args:
        episode_infos: List of step info dictionaries
    """
    # Extract data from episode_infos
    steps = range(1, len(episode_infos) + 1)
    voll_reductions = [info['voll_rate_decrease'] for info in episode_infos]
    expected_reductions = [sum(info.get('expected_reductions', {}).values()) for info in episode_infos]
    base_rewards = [sum(info.get('base_rewards', {}).values()) for info in episode_infos]
    bonus_rewards = [sum(info.get('bonus_rewards', {}).values()) for info in episode_infos]
    total_rewards = [base + bonus for base, bonus in zip(base_rewards, bonus_rewards)]
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    
    # Plot VoLL reductions vs. expected reductions
    axes[0].bar(steps, voll_reductions, alpha=0.7, label='Actual Reduction')
    axes[0].bar(steps, expected_reductions, alpha=0.5, label='Expected Reduction')
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('VoLL Reduction')
    axes[0].set_title('VoLL Reduction vs. Expected Reduction')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot base rewards vs. bonus rewards
    axes[1].bar(steps, base_rewards, alpha=0.7, label='Base Reward')
    axes[1].bar(steps, bonus_rewards, bottom=base_rewards, alpha=0.7, label='Bonus Reward')
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('Reward')
    axes[1].set_title('Base Reward vs. Bonus Reward')
    axes[1].legend()
    axes[1].grid(True)
    
    # Plot total rewards
    axes[2].plot(steps, total_rewards, marker='o', label='Total Reward')
    axes[2].set_xlabel('Step')
    axes[2].set_ylabel('Total Reward')
    axes[2].set_title('Total Reward per Step')
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.show()
    plt.close()
    
    return fig

def plot_training_progress(step_num, rewards, costs=None, voll_rates=None, plots_dir="rule_based_plots"):
    """
    Plot the progress of the rule-based method.
    
    Args:
        step_num: Current step number
        rewards: List of rewards
        costs: List of costs (optional)
        voll_rates: List of VoLL rates (optional)
        plots_dir: Directory to save plots
    """
    os.makedirs(plots_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 8))
    
    # Plot rewards
    plt.subplot(2, 1, 1)
    plt.plot(range(1, len(rewards) + 1), rewards, label='Reward', color='blue')
    plt.xlabel('Step')
    plt.ylabel('Cumulative Reward')
    plt.title('Rule-based Method: Reward over Steps')
    plt.grid(True)
    
    # Plot costs if provided
    if costs:
        plt.subplot(2, 1, 2)
        plt.plot(range(1, len(costs) + 1), costs, label='Cost', color='red')
        plt.xlabel('Step')
        plt.ylabel('Cumulative Cost')
        plt.title('Rule-based Method: Cost over Steps')
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'rule_based_progress.png'))
    plt.close()
    
    # Plot VoLL rates if provided
    if voll_rates:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(voll_rates) + 1), voll_rates, label='VoLL Rate', color='green')
        plt.xlabel('Step')
        plt.ylabel('VoLL Rate')
        plt.title('Rule-based Method: VoLL Rate over Steps')
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, 'rule_based_voll_rate.png'))
        plt.close()

def extract_storm_coordinates(storm_name, npz_path):
    """
    Build dataset from NPZ file and extract coordinates for a specific storm.
    
    Args:
        storm_name: Name of the hurricane (e.g., 'JERRY')
        npz_path: Path to the NPZ file
        
    Returns:
        List of (lon, lat) points for the specified storm
    """
    # Load the NPZ file to get storm names
    data = np.load(npz_path, allow_pickle=True)
    
    # Find the storm index in the original data
    if 'storm_names' in data:
        storm_names = data['storm_names']
        storm_indices = [i for i, name in enumerate(storm_names) if name.upper() == storm_name.upper()]
        
        if not storm_indices:
            print(f"Storm {storm_name} not found in dataset")
            return None
            
        # Get the first match
        storm_idx = storm_indices[0]
        print(f"Found {storm_name} at index {storm_idx}")
        
        # Build the full dataset
        coords_all = rs.build_dataset(npz_path)
        
        # Each original track becomes 7 tracks (original + 6 augmentations)
        augmented_idx = storm_idx * 7  # First index of the storm (original track)
        
        # Extract the track
        track = coords_all[augmented_idx]
        
        # Convert from (lat, lon) to (lon, lat)
        track_lonlat = [(float(pt[1]), float(pt[0])) for pt in track]
        
        return track_lonlat
    else:
        print("No 'storm_names' key found in the NPZ file")
        return None

def run_rule_based_method(nodes_df, transmission_df, distribution_df, underground_df, scenario, partitions=None, plots_dir="rule_based_plots"):
    """
    Run a rule-based prioritization method for power system restoration.
    
    Args:
        nodes_df: DataFrame with node information
        transmission_df: DataFrame with transmission line information
        distribution_df: DataFrame with distribution line information
        underground_df: DataFrame with underground line information
        scenario: Scenario to run
        partitions: Dictionary mapping node IDs to partition indices
        plots_dir: Directory to save plots
        
    Returns:
        Dictionary of performance metrics
    """
    # Create environment
    env = PowerSystemEnvironment(
        nodes_df=nodes_df,
        transmission_df=transmission_df,
        distribution_df=distribution_df,
        underground_df=underground_df,
        scenario=scenario
    )
    state = env.reset()
    
    # Initialize metrics
    total_reward = 0
    cumulative_cost = 0
    step_rewards = []
    voll_rates = [env.current_voll_rate]  # Include initial VoLL rate
    episode_infos = []
    initial_voll_rate = env.current_voll_rate
    
    # Log initial state
    print(f"Initial VoLL rate: {initial_voll_rate:.2f}")
    print(f"Number of damaged components: {len(env.damaged_components)}")
    
    # Track damaged components by partition
    damaged_by_partition = {}
    if partitions:
        for node in env.damaged_components:
            if node in partitions:
                partition_idx = partitions[node]
                if partition_idx not in damaged_by_partition:
                    damaged_by_partition[partition_idx] = []
                damaged_by_partition[partition_idx].append(node)
    else:
        # If no partitions provided, use a single partition
        damaged_by_partition = {0: env.damaged_components}
    
    # Store progress data for plotting
    steps = []
    rewards = []
    costs = []
    
    # Run the simulation until all components are repaired
    step = 0
    while len(env.damaged_components) > 0:
        step += 1
        steps.append(step)
        
        # Actions dictionary: partition_idx -> node to repair
        actions_per_partition = {}
        
        # For each partition, select action based on the new rule-based priority
        for partition_idx, damaged_nodes in damaged_by_partition.items():
            # Skip if no damaged components in this partition
            if not damaged_nodes:
                continue
                
            # Get the nodes in the partition that are still damaged
            partition_damaged = [node for node in damaged_nodes if node in env.damaged_components]
            
            # Skip if none are damaged
            if not partition_damaged:
                continue
                
            # Create a filtered DataFrame with only the damaged nodes in this partition
            df_damaged = env.current_nodes_df.loc[partition_damaged].copy()
            
            # If some columns are missing, add them with default values
            required_columns = ['Hospital_demand', 'Hospital_Count', 'Residential_demand', 
                               'Commercial_demand', 'Industrial_demand', 'VoLL']
            for col in required_columns:
                if col not in df_damaged.columns:
                    df_damaged[col] = 0
            
            # Apply prioritization rules
            selected_node = None
            
            # P0: Hospital demand > 0 OR Hospital_Count > 0
            p0_mask = (df_damaged['Hospital_demand'] > 0) | (df_damaged['Hospital_Count'] > 0)
            p0_nodes = df_damaged[p0_mask]
            if not p0_nodes.empty:
                # Sort by Hospital_demand (descending), then by VoLL (descending)
                p0_nodes = p0_nodes.sort_values(['Hospital_demand', 'VoLL'], ascending=[False, False])
                selected_node = p0_nodes.index[0]
            
            # P1: (Hospital_demand == 0) & (Hospital_Count == 0) & ((Residential_demand + Commercial_demand) > 0)
            if selected_node is None:
                df_damaged['Combined_RC_demand'] = df_damaged['Residential_demand'] + df_damaged['Commercial_demand']
                p1_mask = (df_damaged['Hospital_demand'] == 0) & \
                          (df_damaged['Hospital_Count'] == 0) & \
                          (df_damaged['Combined_RC_demand'] > 0)
                p1_nodes = df_damaged[p1_mask]
                if not p1_nodes.empty:
                    # Sort by Combined Residential & Commercial demand (descending)
                    p1_nodes = p1_nodes.sort_values('Combined_RC_demand', ascending=False)
                    selected_node = p1_nodes.index[0]
            
            # P2: (Hospital_demand == 0) & (Hospital_Count == 0) & (Residential_demand + Commercial_demand == 0) & (Industrial_demand > 0)
            if selected_node is None:
                df_damaged['Combined_RC_demand'] = df_damaged['Residential_demand'] + df_damaged['Commercial_demand']
                p2_mask = (df_damaged['Hospital_demand'] == 0) & \
                          (df_damaged['Hospital_Count'] == 0) & \
                          (df_damaged['Combined_RC_demand'] == 0) & \
                          (df_damaged['Industrial_demand'] > 0)
                p2_nodes = df_damaged[p2_mask]
                if not p2_nodes.empty:
                    # Sort by Industrial_demand (descending)
                    p2_nodes = p2_nodes.sort_values('Industrial_demand', ascending=False)
                    selected_node = p2_nodes.index[0]
            
            # For any remaining components, use VoLL as default
            if selected_node is None and not df_damaged.empty:
                # Sort by VoLL (descending)
                remaining_nodes = df_damaged.sort_values('VoLL', ascending=False)
                selected_node = remaining_nodes.index[0]
            
            # Add selected action to dictionary
            if selected_node is not None:
                actions_per_partition[partition_idx] = selected_node
        
        # Take step in environment with selected actions
        next_state, rewards_dict, done, info = env.multi_step(actions_per_partition)
        
        # Store info for later analysis
        episode_infos.append(info)
        
        # Update metrics
        step_reward = sum(rewards_dict.values()) if rewards_dict else 0
        total_reward += step_reward
        
        # Update step cost
        step_cost = info.get('total_step_cost', 0)
        cumulative_cost += step_cost
        
        # Update tracking lists
        rewards.append(total_reward)
        costs.append(cumulative_cost)
        voll_rates.append(env.current_voll_rate)
        
        # Log step information
        print(f"Step {step}: Repaired {len(info.get('repaired_components', []))} components")
        print(f"  VoLL Rate: {env.current_voll_rate:.2f}, Change: {info.get('voll_rate_decrease', 0):.2f}")
        
        # Print detailed rewards if available
        if 'base_rewards' in info and 'bonus_rewards' in info:
            base_rewards_sum = sum(info['base_rewards'].values())
            bonus_rewards_sum = sum(info['bonus_rewards'].values())
            print(f"  Base Rewards: {base_rewards_sum:.2f}, Bonus Rewards: {bonus_rewards_sum:.2f}")
            print(f"  Step Reward: {step_reward:.2f}, Total Reward: {total_reward:.2f}")
        
        # Update damaged components by partition
        for partition_idx, node in actions_per_partition.items():
            if partition_idx in damaged_by_partition and node in damaged_by_partition[partition_idx]:
                damaged_by_partition[partition_idx].remove(node)
        
        # Update state
        state = next_state
        
        if done:
            break
    
    # Calculate performance metrics
    final_voll_rate = env.current_voll_rate
    voll_reduction = initial_voll_rate - final_voll_rate
    voll_reduction_percentage = voll_reduction / initial_voll_rate if initial_voll_rate > 0 else 0
    
    # Calculate theoretical worst cost (if no repairs were made until the end)
    max_possible_time = sum(env.restoration_times.values())  # Sum of all repair times
    theoretical_worst_cost = initial_voll_rate * max_possible_time
    
    # Calculate normalized performance score (0-1, higher is better)
    normalized_cost = cumulative_cost / theoretical_worst_cost if theoretical_worst_cost > 0 else 0
    performance_score = 1 - normalized_cost  # Convert to a score where 1 is best
    
    # Print final metrics
    print(f"\nRule-based method completed in {step} steps")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Cumulative Cost: {cumulative_cost:.2f}")
    print(f"Initial VoLL Rate: {initial_voll_rate:.2f}")
    print(f"Final VoLL Rate: {final_voll_rate:.2f}")
    print(f"VoLL Reduction: {voll_reduction:.2f} ({voll_reduction_percentage:.2%})")
    print(f"Performance Score: {performance_score:.2%}")
    
    # Create plots directory if it doesn't exist
    os.makedirs(plots_dir, exist_ok=True)
    
    # Plot reward over steps
    plt.figure(figsize=(10, 6))
    plt.plot(steps, rewards, marker='o')
    plt.title('Rule-based Method: Reward over Steps')
    plt.xlabel('Step')
    plt.ylabel('Cumulative Reward')
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, 'rule_based_reward.png'))
    plt.close()
    
    # Plot cost over steps
    plt.figure(figsize=(10, 6))
    plt.plot(steps, costs, marker='o', color='red')
    plt.title('Rule-based Method: Cost over Steps')
    plt.xlabel('Step')
    plt.ylabel('Cumulative Cost')
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, 'rule_based_cost.png'))
    plt.close()
    
    # Plot VoLL rate over steps
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(voll_rates)), voll_rates, marker='o', color='green')
    plt.title('Rule-based Method: VoLL Rate over Steps')
    plt.xlabel('Step')
    plt.ylabel('VoLL Rate')
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, 'rule_based_voll_rate.png'))
    plt.close()
    
    # Plot cumulative cost curve
    fig = plot_cumulative_cost(episode_infos, initial_voll_rate)
    plt.savefig(os.path.join(plots_dir, 'rule_based_cumulative_cost.png'))
    plt.close(fig)
    
    # Analyze reward shaping
    if all('base_rewards' in info and 'bonus_rewards' in info for info in episode_infos):
        fig = analyze_reward_shaping(episode_infos)
        plt.savefig(os.path.join(plots_dir, 'rule_based_reward_shaping.png'))
        plt.close(fig)
    
    return {
        'total_reward': total_reward,
        'cumulative_cost': cumulative_cost,
        'initial_voll_rate': initial_voll_rate,
        'final_voll_rate': final_voll_rate,
        'voll_reduction': voll_reduction,
        'voll_reduction_percentage': voll_reduction_percentage,
        'performance_score': performance_score,
        'steps': step,
        'voll_rates': voll_rates,
        'rewards': rewards,
        'costs': costs,
        'episode_infos': episode_infos
    }

if __name__ == "__main__":
    # ---------- Load and prepare the data ----------
    # Force CPU for initial data loading and scenario generation/loading (to match the RL file)
    device = torch.device("cpu")
    torch.set_default_tensor_type('torch.FloatTensor')  # Force CPU tensors
    
    # Load all required data - EXACTLY as in RL file
    nodes_df = pd.read_csv(final_nodes_path)
    distribution_df = pd.read_csv(final_dist_path)
    
    transmission_df = pd.read_csv(transmission_lines_csv)
    underground_df = pd.read_csv(underground_distribution_lines_csv)
    
    # Rename columns to match the expected format for build_full_network - EXACTLY as in RL file
    transmission_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
    underground_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
    
    # Convert node IDs to numeric values
    transmission_df["start_node"] = pd.to_numeric(transmission_df["start_node"], errors="coerce")
    transmission_df["end_node"] = pd.to_numeric(transmission_df["end_node"], errors="coerce")
    
    underground_df["start_node"] = pd.to_numeric(underground_df["start_node"], errors="coerce")
    underground_df["end_node"] = pd.to_numeric(underground_df["end_node"], errors="coerce")
    
    print(f"Loaded {len(nodes_df)} nodes")
    print(f"Loaded {len(transmission_df)} transmission lines")
    print(f"Loaded {len(distribution_df)} distribution lines")
    print(f"Loaded {len(underground_df)} underground distribution lines")
    
    # Check the network connectivity
    G = rs.build_full_network(nodes_df, transmission_df, distribution_df, underground_df)
    is_connected, components_info = check_network_connectivity(G)
    print(f"Network is connected: {is_connected}")
    print(f"Components info: {components_info}")
    
    # Set desired number of partitions
    NUM_PARTITIONS = 10  # Adjust this parameter as needed
    
    # Check for existing partitions or create new ones
    partitions = check_or_create_partitions(G, num_partitions=NUM_PARTITIONS, partitions_dir=os.path.join(BASE, "inputs", "partitions"))
    num_partitions = max(partitions.values()) + 1
    print(f"Network partitioned into {num_partitions} parts")
    
    # ---------- Load Specific Scenario ----------
    # Use the specific scenario file provided by the user
    scenarios_path = os.path.join(BASE, "inputs", "jerry100_hurricane_scenario", "scenarios_1.pkl")
    
    print(f"Loading specific scenario from {scenarios_path}")
    with open(scenarios_path, 'rb') as f:
        scenarios = pickle.load(f)
    
    print(f"Total scenarios available: {len(scenarios)}")
    
    # ---------- Run Rule-Based Method ----------
    # Always use the first (and only) scenario from the file
    scenario_idx = 0
    scenario = scenarios[scenario_idx]
    
    print(f"Running rule-based method on scenario {scenario_idx} (complexity: {scenario['complexity']})")
    
    # Create directory for rule-based plots
    rule_based_plots_dir = "rule_based_plots"
    os.makedirs(rule_based_plots_dir, exist_ok=True)
    
    # Run the rule-based method
    metrics = run_rule_based_method(
        nodes_df=nodes_df,
        transmission_df=transmission_df,
        distribution_df=distribution_df,
        underground_df=underground_df,
        scenario=scenario,
        partitions=partitions,
        plots_dir=rule_based_plots_dir
    )
    
    # Print summary
    print("\nRule-Based Method Summary:")
    print(f"Scenario Complexity: {scenario['complexity']}")
    print(f"Performance Score: {metrics['performance_score']:.2%}")
    print(f"Total Steps: {metrics['steps']}")
    print(f"Final VoLL Rate: {metrics['final_voll_rate']:.2f}")
    
    # Don't run on multiple scenarios
    run_multiple = False
"""
graph_radiality_check

Compute radiality and graph-structure metrics for the Galveston power network:
circuit rank, tree-likeness, approximate tree-width, radial-edge ratio.
Terminal output only.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import pandas as pd
import networkx as nx
from networkx.algorithms.approximation import treewidth_min_degree
import risk_simulation as rs  # ensure this points at your local module

# -------------- File Paths  (relative to repository root) --------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODES_DIR = os.path.dirname(_THIS_DIR)
BASE = os.path.dirname(_CODES_DIR)

nodes_csv         = os.path.join(BASE, "inputs", "Galveston Power System Data", "nodes_final.csv")
transmission_csv  = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_TransmissionConnectivity.csv")
final_dist_path   = os.path.join(BASE, "inputs", "Galveston Power System Data", "dist_lines_final.csv")
underground_csv   = os.path.join(BASE, "inputs", "Galveston Power System Data", "INCORE_EPN_Galveston_UndergroundDistConnectivity.csv")

# -------------- Load DataFrames --------------
nodes_df = pd.read_csv(nodes_csv)
trans_df = pd.read_csv(transmission_csv)
dist_df  = pd.read_csv(final_dist_path)
ug_df    = pd.read_csv(underground_csv)

# -------------- Normalize column names --------------
for df in (trans_df, dist_df, ug_df):
    df.rename(columns={'Start Node':'start_node', 'End Node':'end_node'}, inplace=True)
    df['start_node'] = pd.to_numeric(df['start_node'], errors='coerce')
    df['end_node']   = pd.to_numeric(df['end_node'],   errors='coerce')

# -------------- Build the full graph --------------
G = rs.build_full_network(
    nodes_df,
    trans_df,
    dist_df,
    ug_df
)

# -------------- Compute radiality metrics --------------
n, m = G.number_of_nodes(), G.number_of_edges()
c    = nx.number_connected_components(G)

# circuit rank = |E| − |V| + (#components)
circuit_rank = m - n + c

# tree-likeness = (|V| − #components) / |E|
radial_edges  = n - c
tree_likeness = radial_edges / m if m else float('nan')

# approximate tree-width
tw, _ = treewidth_min_degree(G)

# radial-edge ratio = radial_edges / total_edges
radial_ratio = radial_edges / m if m else float('nan')

# -------------- Output --------------
print(f"Nodes:                {n}")
print(f"Edges:                {m}")
print(f"Connected components: {c}\n")

print(f"Circuit rank:         {circuit_rank}")
print(f"Tree-likeness:        {tree_likeness:.4f}  "
      f"({radial_edges}/{m})")
print(f"Tree width (TW):      {tw}")
print(f"Radial-edge ratio:    {radial_ratio:.4f}")

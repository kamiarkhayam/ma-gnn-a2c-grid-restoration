"""
a2c_method_fullstate_evaluation_generic

Evaluate MAGNN-A2C checkpoints on hurricane scenarios. Loads DecentralizedActor
and PowerSystemEnvironment from power_system_rl_single_hurricane_a2c_gnn_fullstate.
Exports load_actor() for evaluation.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODES_DIR = os.path.dirname(_THIS_DIR)
_BASE = os.path.dirname(_CODES_DIR)
sys.path.insert(0, os.path.join(_BASE, "codes", "training"))
sys.path.insert(0, os.path.join(_BASE, "codes", "input_building"))
import argparse
import pickle
from pathlib import Path
from typing import Tuple, List, Dict, Any

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Import A2C ablation components
from power_system_rl_single_hurricane_a2c_gnn_fullstate import (
    DecentralizedActor,
    PowerSystemEnvironment,
    generate_and_store_scenarios
)

# -----------------------------------------------------------------------------
#  File paths and constants  (relative to repository root)
# -----------------------------------------------------------------------------
BASE = _BASE
GALVESTON = os.path.join(BASE, "inputs", "Galveston Power System Data")
CHECKPOINT_PATH = os.path.join(
    BASE,
    "jerry100_checkpoints_a2c_ablation_fullstate",
    "jerry100_a2c_ablation_fullstate.pt"
)
MODEL_LABEL = "A2C Ablation"

FINAL_NODES_CSV   = os.path.join(GALVESTON, "nodes_final.csv")
FINAL_DIST_CSV    = os.path.join(GALVESTON, "dist_lines_final.csv")
TRANS_LINES_CSV   = os.path.join(GALVESTON, "INCORE_EPN_Galveston_TransmissionConnectivity.csv")
UG_DIST_LINES_CSV = os.path.join(GALVESTON, "INCORE_EPN_Galveston_UndergroundDistConnectivity.csv")

# -----------------------------------------------------------------------------
#  Helper: load network data
# -----------------------------------------------------------------------------
def load_network_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("Loading Galveston network …")
    nodes_df = pd.read_csv(FINAL_NODES_CSV)
    distribution_df = pd.read_csv(FINAL_DIST_CSV)

    transmission_df = pd.read_csv(TRANS_LINES_CSV)
    transmission_df.rename(columns={"Start Node": "start_node", "End Node": "end_node"}, inplace=True)

    underground_df = pd.read_csv(UG_DIST_LINES_CSV)
    underground_df.rename(columns={"Start Node": "start_node", "End Node": "end_node"}, inplace=True)

    for df in (transmission_df, underground_df):
        df["start_node"] = pd.to_numeric(df["start_node"], errors="coerce")
        df["end_node"]   = pd.to_numeric(df["end_node"],   errors="coerce")

    print(f"→ {len(nodes_df):,} nodes | {len(transmission_df):,} Tx lines | "
          f"{len(distribution_df):,} OH Dist lines | {len(underground_df):,} UG Dist lines")
    return nodes_df, transmission_df, distribution_df, underground_df

# -----------------------------------------------------------------------------
#  Load decentralized A2C actors from checkpoint
# -----------------------------------------------------------------------------
def load_actor(path: str, device: torch.device) -> List[DecentralizedActor]:
    ckpt = torch.load(path, map_location=device)
    # Handle single or multi-actor state dict
    if 'actor_state_dicts' in ckpt:
        state_dicts = ckpt['actor_state_dicts']
    elif 'actor_state_dict' in ckpt:
        state_dicts = [ckpt['actor_state_dict']]
    else:
        state_dicts = [ckpt]

    actors: List[DecentralizedActor] = []
    for state in state_dicts:
        # Infer conv1 weight tensor
        weight = None
        if 'conv1' in state and isinstance(state['conv1'], dict):
            conv1_dict = state['conv1']
            # pick first weight in conv1
            for key, val in conv1_dict.items():
                if key.endswith('weight'):
                    weight = val
                    break
        if weight is None and 'conv1.weight' in state:
            weight = state['conv1.weight']
        if weight is None:
            raise KeyError(f"Could not infer conv1 weight shape from checkpoint keys: {list(state.keys())}")
        hidden_dim, in_feats = weight.shape[0], weight.shape[1]
        num_actions = max(1, len(state.get('node_map', [])))

        actor = DecentralizedActor(
            num_node_features=in_feats,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            device=device
        )
        # Load weights
        actor.load_state_dict(state)
        actor.node_map = state.get('node_map', [])
        actor.node_indices_map = state.get('node_indices_map', {})
        actor.to(device)
        actors.append(actor)
    return actors

# -----------------------------------------------------------------------------
#  Evaluate a single scenario
# -----------------------------------------------------------------------------
def evaluate_model(
    actors: List[DecentralizedActor],
    scenario: Dict[str, Any],
    distribution_df: pd.DataFrame,
    underground_df: pd.DataFrame,
    device: torch.device
) -> Tuple[float, float]:
    env = PowerSystemEnvironment(
        nodes_df=scenario['nodes'],
        transmission_df=scenario['transmission_lines'],
        distribution_df=distribution_df,
        underground_df=underground_df,
        scenario=scenario
    )
    state = env.reset()
    done = False
    total_reward = 0.0
    cumulative_cost = 0.0

    while not done:
        actions_dict: Dict[int, int] = {}
        for idx, actor in enumerate(actors):
            if not actor.node_map:
                continue
        
            # build a boolean mask of length N = number of nodes in state
            num_nodes = state[0].size(0)               # state[0] is your node_features tensor of shape [N, F]
            mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
            for nid in actor.node_map:                 # actor.node_map holds the global node IDs this actor cares about
                if nid in env.damaged_components:
                    node_idx = actor.node_indices_map[nid]  # maps global ID → index into the feature tensor
                    mask[node_idx] = True
        
            if not mask.any():
                continue
        
            with torch.no_grad():
                action, _ = actor.get_action(state, mask)
            if action is not None:
                actions_dict[idx] = action

        if not actions_dict:
            break

        state, rewards_dict, done, info = env.multi_step(actions_dict)
        total_reward += sum(rewards_dict.values())
        cumulative_cost += info['total_step_cost']

    return total_reward, cumulative_cost

# -----------------------------------------------------------------------------
#  Main entry‑point
# -----------------------------------------------------------------------------
def main():
    # No scenario generation here – reuse the 100 precomputed scenarios
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Evaluate A2C ablation on Hurricane Jerry")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # 1) Load network data
    nodes_df, tx_df, dist_df, ug_df = load_network_data()

    # 2) Load exactly the 100 proposed scenarios
    SCENARIOS_FILE = os.path.join(BASE, "jerry100_evaluation_scenarios", "scenarios_100.pkl")
    print(f"Loading 100 scenarios from {SCENARIOS_FILE} …")
    with open(SCENARIOS_FILE, 'rb') as f:
        scenarios = pickle.load(f)
    scenarios = scenarios[:100]
    print(f"Ready {len(scenarios)} scenarios")

    # 3) Load A2C ablation actor(s)
    print(f"Loading A2C ablation actor from {CHECKPOINT_PATH}")
    actors = load_actor(CHECKPOINT_PATH, device)

    # 4) Evaluate
    results = {'A2C ablation': {'rewards': [], 'costs': []}}
    for sc in tqdm(scenarios, desc="A2C ablation"):
        r, c = evaluate_model(actors, sc, dist_df, ug_df, device)
        results['A2C ablation']['rewards'].append(r)
        results['A2C ablation']['costs'].append(c)

    # 5) Save results
    od = Path('a2c_fullstate_100_jerry100_damage_evaluation')
    od.mkdir(parents=True, exist_ok=True)
    with open(od / 'results.pkl', 'wb') as f:
        pickle.dump(results, f)

    # 6) Plot distributions
    cost_df = pd.DataFrame({'Cost': results['A2C ablation']['costs']})
    rew_df  = pd.DataFrame({'Reward': results['A2C ablation']['rewards']})

    sns.set(style='whitegrid')
    plt.rcParams['font.family'] = 'Times New Roman'

    plt.figure(figsize=(12,6))
    sns.kdeplot(data=cost_df, x='Cost', fill=True, alpha=0.5)
    plt.title('Cumulative Cost Distribution — A2C ablation')
    plt.tight_layout()
    plt.savefig(od / 'cost_distribution.png', dpi=300)
    plt.close()

    plt.figure(figsize=(12,6))
    sns.kdeplot(data=rew_df, x='Reward', fill=True, alpha=0.5)
    plt.title('Final Reward Distribution — A2C ablation')
    plt.tight_layout()
    plt.savefig(od / 'reward_distribution.png', dpi=300)
    plt.close()

    # 7) Print statistics
    mean_cost   = np.mean(results['A2C ablation']['costs'])
    mean_reward = np.mean(results['A2C ablation']['rewards'])
    print(f"A2C ablation — Mean Cost: {mean_cost:.2f}, Mean Reward: {mean_reward:.4f}")
    print(f"Results saved to {od}")

if __name__ == "__main__":
    start = time.time()
    main()
    print(f"Total run-time: {(time.time() - start)/60:.1f} min")

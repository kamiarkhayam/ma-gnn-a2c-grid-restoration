"""
ppo_method_fullstate_evaluation_generic

Evaluate PPO (MAGNN-PPO) checkpoints on hurricane scenarios. Loads DecentralizedActor
and PowerSystemEnvironment from power_system_rl_single_hurricane_ppo_fullstate;
outputs cost/reward distributions and figures.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

from __future__ import annotations

import argparse
import os
import sys
import pickle

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODES_DIR = os.path.dirname(_THIS_DIR)
_BASE = os.path.dirname(_CODES_DIR)
sys.path.insert(0, os.path.join(_BASE, "codes", "training"))
sys.path.insert(0, os.path.join(_BASE, "codes", "input_building"))
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from tqdm import tqdm

# -----------------------------------------------------------------------------
#  Import PPO-ablation components
# -----------------------------------------------------------------------------
from power_system_rl_single_hurricane_ppo_fullstate import (
    DecentralizedActor,
    PowerSystemEnvironment,
)

# -----------------------------------------------------------------------------
#  File paths and constants  (relative to repository root)
# -----------------------------------------------------------------------------
BASE = _BASE
GALVESTON = os.path.join(BASE, "inputs", "Galveston Power System Data")

CHECKPOINT_PATH = os.path.join(
    BASE,
    "jerry100_ppo_pure_checkpoints_fullstate_fixed",
    "jerry100_ppo_pure.pt",
)



MODEL_LABEL = "MAGNN-PPO"

FINAL_NODES_CSV = os.path.join(GALVESTON, "nodes_final.csv")
FINAL_DIST_CSV = os.path.join(GALVESTON, "dist_lines_final.csv")
TRANS_LINES_CSV = os.path.join(GALVESTON, "INCORE_EPN_Galveston_TransmissionConnectivity.csv")
UG_DIST_LINES_CSV = os.path.join(GALVESTON, "INCORE_EPN_Galveston_UndergroundDistConnectivity.csv")

# -----------------------------------------------------------------------------
#  Helpers
# -----------------------------------------------------------------------------

def load_network_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return nodes, transmission, overhead-dist, and underground-dist DataFrames."""
    print("Loading Galveston network …")
    nodes_df = pd.read_csv(FINAL_NODES_CSV)
    distribution_df = pd.read_csv(FINAL_DIST_CSV)

    transmission_df = pd.read_csv(TRANS_LINES_CSV)
    transmission_df.rename(columns={"Start Node": "start_node", "End Node": "end_node"}, inplace=True)

    underground_df = pd.read_csv(UG_DIST_LINES_CSV)
    underground_df.rename(columns={"Start Node": "start_node", "End Node": "end_node"}, inplace=True)

    # Ensure numeric node ids for edges
    for df in (transmission_df, underground_df):
        df["start_node"] = pd.to_numeric(df["start_node"], errors="coerce")
        df["end_node"] = pd.to_numeric(df["end_node"], errors="coerce")

    print(
        f"→ {len(nodes_df):,} nodes | {len(transmission_df):,} Tx lines | "
        f"{len(distribution_df):,} OH Dist lines | {len(underground_df):,} UG Dist lines"
    )
    return nodes_df, transmission_df, distribution_df, underground_df


def load_actor(path: str, device: torch.device) -> List[DecentralizedActor]:
    """Load one or more *DecentralizedActor* instances from *path*.

    Accepts any of the three formats produced in your workflow:
    1.  *Raw* `actor.state_dict()` (single-file, evaluation-time export).
    2.  Evaluation bundles: `{\'actor_state_dict\': ...}` or `{\'actor_state_dicts\': [...]}`.
    3.  Full training checkpoints saved by `save_checkpoint` with top-level key `'actors'`.
    """
    ckpt = torch.load(path, map_location=device)

    # --- select the list of actor state-dicts -------------------------------
    if isinstance(ckpt, dict) and "actors" in ckpt:
        # full training checkpoint
        state_dicts = ckpt["actors"]
    elif isinstance(ckpt, dict) and "actor_state_dicts" in ckpt:
        state_dicts = ckpt["actor_state_dicts"]
    elif isinstance(ckpt, dict) and "actor_state_dict" in ckpt:
        state_dicts = [ckpt["actor_state_dict"]]
    else:
        # assume the file *is* a raw actor.state_dict()
        state_dicts = [ckpt]

    actors: List[DecentralizedActor] = []
    for sd in state_dicts:
        # recover layer sizes from first conv weight
        try:
            weight = next(v for k, v in sd["conv1"].items() if k.endswith("weight"))
        except (KeyError, StopIteration):
            raise KeyError("Expected 'conv1' weights not found in state-dict, cannot rebuild network.")

        hidden_dim, in_feats = weight.shape  # out, in
        # if the checkpoint saved a node_indices_map, use it to size the output head
        idx_map = sd.get("node_indices_map", {})
        if idx_map:
            # find the highest local index and add 1
            max_local = max(idx_map.values())
            num_actions = max_local + 1
        else:
            # fallback to node_map size if no indices map present
            num_actions = max(1, len(sd.get("node_map", [])))

        actor = DecentralizedActor(
            num_node_features=in_feats,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            device=device,
        )
        actor.load_state_dict(sd)
        actor.node_map = sd.get("node_map", [])
        actor.node_indices_map = sd.get("node_indices_map", {})
        # build reverse map: local index → global node ID
        if actor.node_indices_map:
            # preallocate a list of length == num_actions
            actor.idx_to_node = [None] * actor.num_actions
            for node_id, local_idx in actor.node_indices_map.items():
                actor.idx_to_node[local_idx] = node_id
        else:
            actor.idx_to_node = []
    
        actor.to(device)
        actors.append(actor)
    print(f"Loaded {len(actors)} partition actors from checkpoint")
    return actors


def evaluate_model(
    actors: List[DecentralizedActor],
    scenario: Dict[str, Any],
    distribution_df: pd.DataFrame,
    underground_df: pd.DataFrame,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one scenario to completion and return (total_reward, cumulative_cost)."""
    env = PowerSystemEnvironment(
        nodes_df=scenario["nodes"],
        transmission_df=scenario["transmission_lines"],
        distribution_df=distribution_df,
        underground_df=underground_df,
        scenario=scenario,
    )

    state = env.reset()
    done = False
    total_reward = 0.0
    cumulative_cost = 0.0

    while not done:
        actions: Dict[int, int] = {}

        for idx, actor in enumerate(actors):
            # Build a full-state mask of length == actor.num_actions
            # based on which global nodes are still damaged.
            mask_np = np.zeros(actor.num_actions, dtype=bool)
            for node in env.damaged_components:
                if node in actor.node_indices_map:
                    local_idx = actor.node_indices_map[node]
                    mask_np[local_idx] = True

            # Skip if this actor has no valid actions remaining
            if not mask_np.any():
                continue

            mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
            with torch.no_grad():
                action, _ = actor.get_action(state, mask)
            if action is not None:
                actions[idx] = action

        # If no actor wants to act, we’re done
        if not actions:
            break

        state, reward_dict, done, info = env.multi_step(actions)
        total_reward += sum(reward_dict.values())
        cumulative_cost += info["total_step_cost"]

    return total_reward, cumulative_cost


# -----------------------------------------------------------------------------
#  Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PPO ablation on Hurricane Jerry scenarios")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", default=CHECKPOINT_PATH, help="Path to .pt model file")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # 1) Network static data
    nodes_df, tx_df, dist_df, ug_df = load_network_data()

    # 2) Scenarios
    SCENARIOS_FILE = os.path.join(BASE, "proposed_shift_evaluation_scenarios", "scenarios_100.pkl")
    print(f"Loading scenarios from {SCENARIOS_FILE} …")
    with open(SCENARIOS_FILE, "rb") as f:
        scenarios = pickle.load(f)
    scenarios = scenarios[:100]  # use first 100 to match training curriculum
    print(f"Ready {len(scenarios)} scenarios")

    # 3) Actors
    print(f"Loading actor(s) from {args.checkpoint}")
    actors = load_actor(args.checkpoint, device)

    # 4) Evaluate
    results: Dict[str, Dict[str, List[float]]] = {MODEL_LABEL: {"rewards": [], "costs": []}}
    for sc in tqdm(scenarios, desc=MODEL_LABEL):
        r, c = evaluate_model(actors, sc, dist_df, ug_df, device)
        results[MODEL_LABEL]["rewards"].append(r)
        results[MODEL_LABEL]["costs"].append(c)

    # 5) Persist raw numbers
    out_dir = Path("ppo_fullstate_100_jerry85_hurricane_evaluation_fixed")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "results.pkl", "wb") as f:
        pickle.dump(results, f)

    # 6) Plots
    sns.set(style="whitegrid")
    plt.rcParams["font.family"] = "Times New Roman"

    cost_df = pd.DataFrame({"Cost": results[MODEL_LABEL]["costs"]})
    rew_df = pd.DataFrame({"Reward": results[MODEL_LABEL]["rewards"]})

    plt.figure(figsize=(12, 6))
    sns.kdeplot(data=cost_df, x="Cost", fill=True, alpha=0.5)
    plt.title(f"Cumulative Cost Distribution — {MODEL_LABEL}")
    plt.tight_layout()
    plt.savefig(out_dir / "cost_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(12, 6))
    sns.kdeplot(data=rew_df, x="Reward", fill=True, alpha=0.5)
    plt.title(f"Total Reward Distribution — {MODEL_LABEL}")
    plt.tight_layout()
    plt.savefig(out_dir / "reward_distribution.png", dpi=300)
    plt.close()

    # 7) Summary statistics
    mean_cost = float(np.mean(results[MODEL_LABEL]["costs"]))
    mean_reward = float(np.mean(results[MODEL_LABEL]["rewards"]))
    print(f"{MODEL_LABEL} — Mean Cost: {mean_cost:,.2f} | Mean Reward: {mean_reward:,.4f}")
    print(f"Results saved to {out_dir.resolve()}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"Total run-time: {(time.time() - t0) / 60:.1f} min")

"""
power_system_rl_single_hurricane_a2c_cnn_fullstate

MACNN-A2C training: A2C with CNN encoder (no GNN). Full state; graph partitioning.
Checkpoints to jerry100_a2c_cnn_ablation_checkpoints/.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch_geometric
from torch_geometric.nn import GCNConv, global_mean_pool
import networkx as nx
from collections import deque
from community import community_louvain
import copy
from typing import List, Dict, Tuple
import risk_simulation as rs
from shapely.geometry import Polygon, Point
import pickle
from sklearn.cluster import SpectralClustering
import time
import torch.optim as optim
import matplotlib.pyplot as plt
import math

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

class GNNEncoder(nn.Module):
    def __init__(self, num_node_features, hidden_dim=64):
        super(GNNEncoder, self).__init__()
        # Proper GNN layers that use graph structure
        self.conv1 = GCNConv(num_node_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
    def forward(self, x, edge_index):
        """
        Two layers of GNN to encode graph structure and make embeddings for each node.
        Then average pooling to create a 1D vector of node features.
        
        Args:
            x: Node features tensor of shape [num_nodes, num_features]
            edge_index: Graph connectivity in COO format with shape [2, num_edges]
        
        Returns:
            pooled: Graph-level embedding tensor of shape [1, hidden_dim]
        """
        # First GNN layer with ReLU activation
        x = F.relu(self.conv1(x, edge_index))
        # Second GNN layer to create node embeddings
        x = self.conv2(x, edge_index)
        # Global mean pooling to create a single vector representation
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        pooled = global_mean_pool(x, batch)
        return pooled

class CNNEncoder(nn.Module):
    def __init__(self, num_node_features, hidden_dim=64):
        super(CNNEncoder, self).__init__()
        # Feature projection layer
        self.feature_proj = nn.Linear(num_node_features, hidden_dim)
        
        # 1D CNN layers - note the correct channel dimensions
        # For Conv1d, the input shape should be [batch_size, in_channels, sequence_length]
        # We'll use hidden_dim as our initial channel dimension
        self.conv1 = nn.Conv1d(in_channels=hidden_dim, out_channels=128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=hidden_dim, kernel_size=3, padding=1)
        
        # Global pooling
        self.pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x, edge_index=None):
        """
        Process node features using CNN layers.
        
        Args:
            x: Node features tensor of shape [num_nodes, num_features]
            edge_index: Graph connectivity (not used in CNN)
        
        Returns:
            pooled: Graph-level embedding tensor of shape [1, hidden_dim]
        """
        # Project features to hidden dimension
        x = F.relu(self.feature_proj(x))  # [num_nodes, hidden_dim]
        
        # Transpose for Conv1d
        # We need to convert from [num_nodes, hidden_dim] to [batch, channels, length]
        # For our case, this means [1, hidden_dim, num_nodes]
        x = x.transpose(0, 1).unsqueeze(0)  # Shape: [1, hidden_dim, num_nodes]
        
        # Apply convolutions
        x = F.relu(self.conv1(x))  # Shape: [1, 128, num_nodes]
        x = F.relu(self.conv2(x))  # Shape: [1, hidden_dim, num_nodes]
        
        # Global pooling
        x = self.pool(x)  # Shape: [1, hidden_dim, 1]
        
        # Remove last dimension
        pooled = x.squeeze(-1)  # Shape: [1, hidden_dim]
        
        return pooled

class Actor(nn.Module):
    def __init__(self, hidden_dim, num_actions):
        super(Actor, self).__init__()
        # Since we're working with pooled representation, we can use a simpler architecture
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, num_actions)
        
    def forward(self, x, action_mask):
        # x shape: (batch_size, hidden_dim)
        x = F.relu(self.fc1(x))  # (batch_size, hidden_dim//2)
        action_logits = self.fc2(x)  # (batch_size, num_actions)
        action_logits[~action_mask] = float('-inf')  # Mask impossible actions
        return F.softmax(action_logits, dim=-1)  # (batch_size, num_actions)

class Critic(nn.Module):
    def __init__(self, hidden_dim):
        super(Critic, self).__init__()
        # Since we're working with pooled representation, we can use a simpler architecture
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, 1)
        
    def forward(self, x):
        # x shape: (batch_size, hidden_dim)
        x = F.relu(self.fc1(x))  # (batch_size, hidden_dim//2)
        return self.fc2(x)  # (batch_size, 1)

class PPOBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.action_masks = []
        
        self.returns = []
        self.advantages = []
    
    def add(self, state, action, log_prob, reward, value, action_mask=None, done=False):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        if action_mask is not None:
            self.action_masks.append(action_mask)
    
    def compute_returns_and_advantages(self, gamma=0.99, lam=0.95, last_value=0):
        # GAE calculation
        self.returns = []
        self.advantages = []
        
        gae = 0
        next_value = last_value
        next_done = False
        
        for i in reversed(range(len(self.rewards))):
            if i == len(self.rewards) - 1:
                next_non_terminal = 1.0 - next_done
            else:
                next_non_terminal = 1.0 - self.dones[i + 1]
            
            delta = self.rewards[i] + gamma * next_value * next_non_terminal - self.values[i]
            gae = delta + gamma * lam * next_non_terminal * gae
            
            self.returns.insert(0, gae + self.values[i])
            self.advantages.insert(0, gae)
            
            next_value = self.values[i]
        
        return self.returns, self.advantages
    
    def get_batches(self, batch_size):
        indices = np.arange(len(self.states))
        np.random.shuffle(indices)
        
        for start_idx in range(0, len(indices), batch_size):
            batch_indices = indices[start_idx:start_idx + batch_size]
            
            batch_states = [self.states[i] for i in batch_indices]
            batch_actions = [self.actions[i] for i in batch_indices]
            batch_log_probs = [self.log_probs[i] for i in batch_indices]
            batch_advantages = [self.advantages[i] for i in batch_indices]
            batch_returns = [self.returns[i] for i in batch_indices]
            
            # Always include action_masks, even if it's None
            batch_action_masks = None
            if hasattr(self, 'action_masks') and self.action_masks:
                batch_action_masks = [self.action_masks[i] for i in batch_indices if i < len(self.action_masks)]
            
            yield batch_states, batch_actions, batch_log_probs, batch_advantages, batch_returns, batch_action_masks
    
    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.action_masks = []
        self.returns = []
        self.advantages = []

class DecentralizedActor:
    """
    Decentralized actor for multi-agent PPO using CNN instead of GNN
    """
    def __init__(self, num_node_features, num_actions, hidden_dim=64, lr=3e-4, clip_param=0.1, entropy_coef=0.01, device='cpu'):
        self.device = device
        self.initial_clip_param = clip_param
        self.clip_param = clip_param
        self.entropy_coef = entropy_coef
        self.initial_lr = lr
        self.current_lr = lr
        
        self.num_actions = num_actions
        self.node_indices_map = {}  # global‑ID → tensor‑index
        self.idx_to_node = {}       # tensor‑index → global‑ID
        
        # CNN layers instead of GNN
        self.num_node_features = num_node_features
        self.hidden_dim = hidden_dim
        
        # Feature projection layer
        self.feature_proj = nn.Linear(num_node_features, hidden_dim)
        
        # 1D CNN layers - note the correct channel dimensions
        # For Conv1d, the input shape should be [batch_size, in_channels, sequence_length]
        # We'll use hidden_dim as our initial channel dimension
        self.conv1 = nn.Conv1d(in_channels=hidden_dim, out_channels=128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=hidden_dim, kernel_size=3, padding=1)
        
        # Policy head - using nn.Sequential instead of Actor class
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Move model to device
        self.to(device)
        
        # Create buffer for trajectory data
        self.buffer = PPOBuffer()
        
        # Create optimizer
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
    
    def forward(self, state, action_mask=None):
        # Unpack state - now we only need node features, edge_index is ignored for CNN
        x, _ = state
        x = x.to(self.device)
        
        # Extract features for nodes in this partition
        partition_features = x            # every actor sees all nodes
        
        # Apply CNN architecture
        # First project each node's features to hidden_dim
        x = F.relu(self.feature_proj(partition_features))  # [num_partition_nodes, hidden_dim]
        
        # For policy, we want to treat each node separately, not pool them together
        # We'll apply convolutional layers across the features dimension
        batch_size = x.size(0)  # Number of nodes in this partition
        
        # If we have only one node, we can't apply convolution in a meaningful way
        # Just use the embeddings directly
        if batch_size == 1:
            node_embeddings = x
        else:
            # Reshape for 1D convolution
            # For Conv1d, shape should be [batch, channels, length]
            # Here we treat hidden_dim as channels and the nodes as the sequence length
            x = x.transpose(0, 1).unsqueeze(0)  # Shape: [1, hidden_dim, batch_size]
            
            # Apply convolutions
            x = F.relu(self.conv1(x))  # Shape: [1, 128, batch_size]
            x = F.relu(self.conv2(x))  # Shape: [1, hidden_dim, batch_size]
            
            # Reshape back to [batch_size, hidden_dim]
            node_embeddings = x.squeeze(0).transpose(0, 1)
        
        # Apply policy head to each node embedding
        logits = self.policy_head(node_embeddings).squeeze(-1)  # Shape: [batch_size]
        
        # Apply action mask if provided
        if action_mask is not None:
            action_mask = action_mask.to(self.device).view(-1)
            logits = logits.masked_fill(~action_mask, -1e9)
        
        # Return action probabilities (softmax over the nodes)
        return F.softmax(logits, dim=0)

    
    def get_action(self, state, action_mask=None):
        """
        Get action for nodes in this partition.
        
        Args:
            state: The current state of the environment
            action_mask: Boolean mask of valid actions within this partition
            
        Returns:
            action: Global node ID to repair
            log_prob: Log probability of the selected action
        """
        with torch.no_grad():
            # Get probabilities for nodes in this partition
            probs = self.forward(state, action_mask)  # Shape: [num_partition_nodes, num_actions]
            
            if probs.numel() == 0:
                # Handle empty partition case
                return None, 0.0
            
            # Create categorical distribution
            dist = torch.distributions.Categorical(probs)
            
            # Sample local action index
            local_action = dist.sample()
            
            # Get log probability
            log_prob = dist.log_prob(local_action).item()
            
            # Convert local action index to global node ID
            global_action = self.idx_to_node[local_action.item()]
            
        return global_action, log_prob
    
    def get_log_prob(self, state, global_action, action_mask=None, enable_grad=False):
        """
        Get log probability of an action.
        
        Args:
            state: The current state of the environment
            global_action: Global node ID that was selected
            action_mask: Boolean mask of valid actions within this partition
            enable_grad: Whether to enable gradient tracking (True for training, False for inference)
            
        Returns:
            log_prob: Log probability of the selected action
        """
        context = torch.enable_grad if enable_grad else torch.no_grad
        
        with context():
            # Convert global action to local index
            if global_action in self.node_indices_map:
                local_action = self.node_indices_map[global_action]
            else:
                # Action not in this partition
                return float('-inf')
            
            # Get probabilities for nodes in this partition using CNN-based forward method
            probs = self.forward(state, action_mask)
            
            if probs.numel() == 0:
                # Handle empty partition case
                return float('-inf')
            
            # Create categorical distribution
            dist = torch.distributions.Categorical(probs)
            
            # Get log probability
            local_action_tensor = torch.tensor(local_action, device=self.device)
            log_prob = dist.log_prob(local_action_tensor)
            
            if not enable_grad:
                log_prob = log_prob.item()
            
        return log_prob
    
    def update(self, last_state=None, last_value=0, gamma=0.99, lam=0.95, ppo_epochs=10, batch_size=64, action_masks=None, replay_buffer=None, replay_ratio=0.25):
        """
        Update the actor using PPO with mini-batches.
        
        Args:
            last_state: The state after the last one in the buffer (optional)
            last_value: The value of the last state (optional, default=0)
            gamma: Discount factor
            lam: GAE lambda parameter
            ppo_epochs: Number of PPO epochs
            batch_size: Mini-batch size
            action_masks: Action masks for the trajectories (optional)
            replay_buffer: Experience replay buffer (optional)
            replay_ratio: Ratio of replay samples to use in each update
            
        Returns:
            dict: Dictionary with update metrics, including average actor loss
        """
        # Early return if buffer is empty
        if len(self.buffer.states) == 0:
            return {'actor_loss': 0.0, 'entropy': 0.0}
            
        # Self-buffer data
        returns, advantages = self.buffer.compute_returns_and_advantages(gamma, lam, last_value)
        
        # Main PPO update loop
        actor_losses = []
        entropies = []
        
        for _ in range(ppo_epochs):
            # Process batches from current buffer
            for batch_states, batch_actions, batch_old_log_probs, _, batch_advantages, batch_masks in self.buffer.get_batches(batch_size):
                batch_actor_loss, batch_entropy = self._process_update_batch(
                    batch_states, batch_actions, batch_old_log_probs, 
                    batch_advantages, batch_masks
                )
                actor_losses.append(batch_actor_loss)
                entropies.append(batch_entropy)
            
            # Process replay buffer samples if available
            if replay_buffer is not None and not replay_buffer.is_empty():
                # Determine how many replay samples to use (based on replay_ratio)
                replay_batch_size = int(batch_size * replay_ratio)
                if replay_batch_size > 0:
                    # Sample from replay buffer
                    replay_data = replay_buffer.sample_batch(replay_batch_size)
                    if replay_data is not None:
                        replay_states, replay_actions, _, _, replay_advantages, replay_masks = replay_data
                        
                        # We need to compute log probs for the actions since we don't store them in replay buffer
                        replay_old_log_probs = []
                        for i, (state, action) in enumerate(zip(replay_states, replay_actions)):
                            # Use without gradients for old log probs
                            log_prob = self.get_log_prob(state, action, replay_masks[i] if replay_masks else None, enable_grad=False)
                            replay_old_log_probs.append(log_prob)
                        
                        # Process replay batch
                        replay_actor_loss, replay_entropy = self._process_update_batch(
                            replay_states, replay_actions, replay_old_log_probs, 
                            replay_advantages, replay_masks
                        )
                        actor_losses.append(replay_actor_loss)
                        entropies.append(replay_entropy)
        
        # Clear buffer after update
        self.buffer.clear()
        
        # Calculate mean losses
        mean_actor_loss = sum(actor_losses) / len(actor_losses) if actor_losses else 0
        mean_entropy = sum(entropies) / len(entropies) if entropies else 0
        
        return {'actor_loss': mean_actor_loss, 'entropy': mean_entropy}
    
    def _process_update_batch(self, batch_states, batch_actions, batch_old_log_probs, batch_advantages, batch_masks):
        """Process a batch of samples for PPO update."""
        total_actor_loss = 0
        total_entropy = 0
        batch_size = len(batch_states)
        
        if batch_size == 0:
            return 0, 0
            
        self.optimizer.zero_grad()
        
        for i in range(batch_size):
            state = batch_states[i]
            action = batch_actions[i]
            old_log_prob = batch_old_log_probs[i]
            advantage = batch_advantages[i]
            action_mask = batch_masks[i] if batch_masks else None
            
            # Skip if the old log probability is invalid
            if old_log_prob == float('-inf'):
                continue
                
            # Convert tensors
            if not isinstance(advantage, torch.Tensor):
                advantage = torch.tensor(advantage, dtype=torch.float32, device=self.device)
            
            # Forward pass to get new log probability with gradients enabled
            new_log_prob = self.get_log_prob(state, action, action_mask, enable_grad=True)
            
            if new_log_prob == float('-inf'):
                continue
                
            # Convert to tensor if not already
            if not isinstance(old_log_prob, torch.Tensor):
                old_log_prob = torch.tensor(old_log_prob, dtype=torch.float32, device=self.device)
            
            # Calculate ratio and clipped ratio
            ratio = torch.exp(new_log_prob - old_log_prob.detach())
            clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            
            # Calculate actor loss
            actor_loss = -torch.min(ratio * advantage, clipped_ratio * advantage)
            
            # Estimate entropy for this batch
            # For simplicity, use a proxy for entropy based on the ratio
            entropy = (1.0 - torch.abs(ratio.detach() - 1.0)).mean()
            
            total_actor_loss += actor_loss
            total_entropy += entropy
        
        # Average the losses
        if batch_size > 0:
            avg_actor_loss = total_actor_loss / batch_size
            avg_entropy = total_entropy / batch_size
            
            # Compute total loss
            total_loss = avg_actor_loss - self.entropy_coef * avg_entropy
            
            # Backward pass and optimizer step
            total_loss.backward()
            self.optimizer.step()
            
            return avg_actor_loss.item(), avg_entropy.item()
        else:
            return 0, 0
    
    def to(self, device):
        self.device = device
        self.conv1 = self.conv1.to(device)
        self.conv2 = self.conv2.to(device)
        self.policy_head = self.policy_head.to(device)
        return self
    
    def parameters(self):
        """Get all parameters of the actor model"""
        return list(self.conv1.parameters()) + list(self.conv2.parameters()) + list(self.policy_head.parameters())
        
    def state_dict(self):
        """Get state dictionary for saving in checkpoint"""
        return {
            'conv1': self.conv1.state_dict(),
            'conv2': self.conv2.state_dict(),
            'feature_proj': self.feature_proj.state_dict(),
            'policy_head': self.policy_head.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'clip_param': self.clip_param,
            'initial_clip_param': self.initial_clip_param,
            'entropy_coef': self.entropy_coef,
            'initial_lr': self.initial_lr,
            'current_lr': self.current_lr,
            'node_indices_map': self.node_indices_map,
            'idx_to_node': self.idx_to_node
        }
        
    def load_state_dict(self, state_dict):
        """Load state from dictionary"""
        if 'conv1' in state_dict:
            self.conv1.load_state_dict(state_dict['conv1'])
        if 'conv2' in state_dict:
            self.conv2.load_state_dict(state_dict['conv2'])
        if 'policy_head' in state_dict:
            self.policy_head.load_state_dict(state_dict['policy_head'])
        if 'optimizer' in state_dict:
            self.optimizer.load_state_dict(state_dict['optimizer'])
        if 'clip_param' in state_dict:
            self.clip_param = state_dict['clip_param']
        if 'initial_clip_param' in state_dict:
            self.initial_clip_param = state_dict['initial_clip_param']
        if 'entropy_coef' in state_dict:
            self.entropy_coef = state_dict['entropy_coef']
        if 'initial_lr' in state_dict:
            self.initial_lr = state_dict['initial_lr']
        if 'current_lr' in state_dict:
            self.current_lr = state_dict['current_lr']
        if 'node_indices_map' in state_dict:
            self.node_indices_map = state_dict['node_indices_map']
        if 'idx_to_node' in state_dict:
            self.idx_to_node = state_dict['idx_to_node']
        # Handle the renamed feature embedding layer
        if 'feature_embedding' in state_dict and hasattr(self, 'feature_proj'):
            # Try to load feature_embedding into feature_proj
            try:
                self.feature_proj.load_state_dict(state_dict['feature_embedding'])
                print("Loaded feature_embedding weights into feature_proj")
            except:
                print("Could not load feature_embedding weights into feature_proj - size mismatch")
        if 'feature_proj' in state_dict:
            self.feature_proj.load_state_dict(state_dict['feature_proj'])
    
    def adjust_clip_param(self, progress_fraction):
        """
        Adjust clip parameter based on training progress to prevent divergence
        
        Args:
            progress_fraction: Value between 0 and 1 indicating training progress
        """
        # Start with small clip param (0.1) and gradually increase to 0.2 for stability
        # The annealing starts from 0.1 as requested
        self.clip_param = 0.1 + progress_fraction * 0.1
        return self.clip_param
        
    def adjust_learning_rate(self, progress_fraction):
        """
        Adjust learning rate based on training progress
        
        Args:
            progress_fraction: Value between 0 and 1 indicating training progress
        """
        # Enhanced learning rate annealing - cosine annealing
        # Begin with initial learning rate and gradually decrease it
        # Cosine annealing provides smoother decay with better performance in later stages
        min_lr_factor = 0.05  # Minimum learning rate will be 5% of initial
        self.current_lr = self.initial_lr * (min_lr_factor + 
                                           (1 - min_lr_factor) * 
                                           (1 + math.cos(math.pi * progress_fraction)) / 2)
        
        # Update optimizer's learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.current_lr
            
        return self.current_lr

class CentralizedCritic:
    """
    Centralized critic that evaluates the global state using CNN instead of GNN.
    """
    def __init__(self, num_node_features, hidden_dim=64, learning_rate=3e-4, device="cuda"):
        self.device = device
        self.initial_lr = learning_rate
        self.current_lr = learning_rate
        
        # Use CNN encoder instead of GNN
        self.cnn = CNNEncoder(num_node_features, hidden_dim).to(device)
        self.critic = Critic(hidden_dim).to(device)
        
        # Create buffer for trajectory data
        self.buffer = PPOBuffer()
        
        # Create optimizer
        self.optimizer = torch.optim.Adam(
            list(self.cnn.parameters()) + list(self.critic.parameters()),
            lr=learning_rate
        )
        
    def get_value(self, state):
        """
        Get value estimate for the given state
        
        Args:
            state: Environment state (node features, edge index)
            
        Returns:
            Value estimate
        """
        with torch.no_grad():
            # Unpack state - we only need node features for CNN
            if isinstance(state, tuple) and len(state) >= 2:
                node_features, _ = state[0], state[1]  # edge_index is not used
            else:
                # Handle case where state is not in expected format
                raise ValueError("State should be a tuple of (node_features, edge_index)")
                
            # Move tensors to device
            node_features = node_features.to(self.device)
                
            # Pass node features to CNN
            pooled = self.cnn(node_features)
            value = self.critic(pooled)
        
        return value.cpu().item()
        
    def update(self, last_state=None, gamma=0.99, lam=0.95, ppo_epochs=10, batch_size=64):
        """
        Update the centralized critic using PPO with mini-batches.
        
        Args:
            last_state: The state after the last one in the buffer (for proper GAE calculation)
            gamma: Discount factor
            lam: GAE lambda parameter
            ppo_epochs: Number of PPO epochs
            batch_size: Mini-batch size
            
        Returns:
            float: Average critic loss across all updates
        """
        # Get the value of the last state for proper GAE calculation
        last_value = 0
        if last_state is not None:
            last_value = self.get_value(last_state)
        
        # Compute returns and advantages
        returns, _ = self.buffer.compute_returns_and_advantages(gamma, lam, last_value)
        
        # Multiple epochs of PPO updates
        total_critic_loss = 0
        num_updates = 0
        
        for _ in range(ppo_epochs):
            # Generate mini-batches
            for states, _, _, _, returns_batch, _ in self.buffer.get_batches(batch_size):
                # Process batch
                batch_states = []
                batch_returns = []
                
                for i, state in enumerate(states):
                    node_features, _ = state  # We only need node features for CNN
                    
                    if not isinstance(node_features, torch.Tensor):
                        node_features = torch.tensor(node_features, dtype=torch.float32)
                        
                    batch_states.append(node_features.to(self.device))
                    batch_returns.append(torch.tensor(returns[i], dtype=torch.float32).to(self.device))
                
                # Compute critic loss for the batch
                critic_loss = 0
                for i in range(len(batch_states)):
                    node_features = batch_states[i]
                    ret = batch_returns[i]
                    
                    # Forward pass with CNN
                    pooled = self.cnn(node_features)
                    value = self.critic(pooled)
                    
                    # Ensure value and ret have the same shape
                    if value.dim() > ret.dim():
                        value = value.squeeze()
                    elif ret.dim() > value.dim():
                        ret = ret.unsqueeze(0)
                    
                    # MSE loss
                    critic_loss += F.mse_loss(value, ret)
                
                # Normalize by batch size
                critic_loss /= len(batch_states)
                
                # Update critic
                self.optimizer.zero_grad()
                critic_loss.backward()
                self.optimizer.step()
                
                # Track total loss
                total_critic_loss += critic_loss.item()
                num_updates += 1
        
        # Clear buffer after update
        self.buffer.clear()
        
        # Return average loss
        avg_critic_loss = total_critic_loss / num_updates if num_updates > 0 else 0
        return avg_critic_loss
        
    def state_dict(self):
        """Get state dictionary for saving in checkpoint"""
        return {
            'cnn': self.cnn.state_dict(),
            'critic': self.critic.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'initial_lr': self.initial_lr,
            'current_lr': self.current_lr
        }
        
    def load_state_dict(self, state_dict):
        """Load state from dictionary"""
        if 'cnn' in state_dict:
            # Try to load with possible errors due to architecture changes
            try:
                self.cnn.load_state_dict(state_dict['cnn'])
                print("Successfully loaded CNN checkpoint")
            except Exception as e:
                print(f"Warning: Could not load CNN state_dict: {e}")
                # The CNN architecture has changed, so we'll ignore loading it
                print("CNN architecture has been updated - starting with fresh weights")
        elif 'gnn' in state_dict:
            # For compatibility with GNN checkpoints, just ignore
            print("Warning: Loading from GNN checkpoint to CNN model, ignoring GNN weights")
            
        if 'critic' in state_dict:
            self.critic.load_state_dict(state_dict['critic'])
        if 'optimizer' in state_dict:
            # Try loading optimizer with possible errors
            try:
                self.optimizer.load_state_dict(state_dict['optimizer'])
            except Exception as e:
                print(f"Warning: Could not load optimizer state_dict: {e}")
                print("Starting with fresh optimizer")
        if 'initial_lr' in state_dict:
            self.initial_lr = state_dict['initial_lr']
        if 'current_lr' in state_dict:
            self.current_lr = state_dict['current_lr']
            
    def adjust_learning_rate(self, progress_fraction):
        """
        Adjust learning rate based on training progress
        
        Args:
            progress_fraction: Value between 0 and 1 indicating training progress
        """
        # Enhanced learning rate annealing - cosine annealing
        # Begin with initial learning rate and gradually decrease it
        # Cosine annealing provides smoother decay with better performance in later stages
        min_lr_factor = 0.05  # Minimum learning rate will be 5% of initial
        self.current_lr = self.initial_lr * (min_lr_factor + 
                                           (1 - min_lr_factor) * 
                                           (1 + math.cos(math.pi * progress_fraction)) / 2)
        
        # Update optimizer's learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.current_lr
            
        return self.current_lr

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
        
        # Calculate VoLL rate
        node_mask = (sim_df['is_node'] == True)
        unpowered_df = sim_df[node_mask & ~sim_df['ID'].isin(powered_nodes)]
        voll_lost_rate = unpowered_df['VoLL'].sum()
        
        return voll_lost_rate
    
    def _compute_repair_impact(self, component):
        """
        Compute the impact of repairing a single component on the VoLL rate.
        
        Args:
            component: The component to repair
            
        Returns:
            old_voll_rate: The VoLL rate before the repair
            new_voll_rate: The VoLL rate after the repair
            repair_time: The time required to repair the component
        """
        if component not in self.damaged_components:
            return self.current_voll_rate, self.current_voll_rate, 0
        
        # Store the current state
        old_voll_rate = self.current_voll_rate
        repair_time = self.restoration_times[component]
        
        # Create simulation dataframe
        sim_df = self._create_simulation_df()
        
        # Mark the component as repaired
        if component in self.current_nodes_df.index:
            # It's a node
            sim_df.loc[sim_df['ID'] == component, 'func_status'] = 1
        else:
            # It might be a line ID (we need to find it in the line data)
            for idx, row in self.current_transmission_df.iterrows():
                line_id = f"line_{idx}"
                if line_id == component:
                    sim_df.loc[sim_df['ID'] == component, 'func_status'] = 1
                    break
        
        # Build functional subgraph
        G_func = self._build_functional_subgraph(sim_df)
        
        # Calculate new VoLL rate using the helper method
        new_voll_rate = self._calculate_voll_rate_from_graph(sim_df, G_func)
        
        return old_voll_rate, new_voll_rate, repair_time
    
    def _get_state(self):
        """
        Convert graph to PyTorch Geometric format with node features and edge indices.
        For the CNN ablation study, we still return both node features and edge indices
        to maintain the same API, but the CNN will only use the node features.
        """
        # Use the full graph for state representation, not just the functional subgraph
        nodes = list(self.full_graph.nodes())
        node_indices = {node: i for i, node in enumerate(nodes)}
        
        # Create a mapping for component types
        comp_type_mapping = {
            'substation': 1,
            'tower': 2,
            'pole': 3,
            'concrete pole': 4
        }
        
        # Extract node features in a vectorized way
        node_df = self.nodes_df[self.nodes_df['ID'].isin(nodes)]
        
        # Convert component types to integers
        comp_types = node_df['component_type'].map(lambda x: comp_type_mapping.get(x, 0) if isinstance(x, str) else x)
        
        # Create damage status array - 1 if damaged, 0 if functional
        damage_status = np.array([1 if node in self.damaged_components else 0 for node in nodes])
        
        # Create restoration times array
        restoration_times = np.array([self.restoration_times.get(node, 0) for node in nodes])
        
        # Combine all features into a matrix
        node_features = np.column_stack([
            comp_types.values,
            node_df['VoLL'].values,
            node_df['Residential_demand'].values,
            node_df['Commercial_demand'].values,
            node_df['Industrial_demand'].values,
            node_df['Hospital_demand'].values,
            damage_status,
            restoration_times
        ])
        
        # Convert to tensor
        node_features = torch.tensor(node_features, dtype=torch.float32)
        
        # Get edge indices from the current functional graph
        # This shows which connections are currently active
        if self.current_graph.edges():
            # Extract edges as a list of tuples
            edges = list(self.current_graph.edges())
            
            # Convert to source and destination arrays
            src_nodes = np.array([node_indices[src] for src, _ in edges])
            dst_nodes = np.array([node_indices[dst] for _, dst in edges])
            
            # Create bidirectional edge index
            edge_index = np.vstack([
                np.concatenate([src_nodes, dst_nodes]),  # All source nodes, then all destination nodes
                np.concatenate([dst_nodes, src_nodes])   # All destination nodes, then all source nodes
            ])
            
            edge_index = torch.tensor(edge_index, dtype=torch.long)
        else:
            # If no edges, create empty edge index tensor
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        return node_features, edge_index
    
    def step(self, action):
        """
        Repair a single component and update the environment.
        """
        if action not in self.damaged_components:
            return self._get_state(), 0, True, {}
        
        # Store the current VoLL rate before repair
        old_voll_rate = self.current_voll_rate
        
        # Get repair time for this component
        repair_time = self.restoration_times[action]
        
        # Repair the component
        component = action
        self.current_time += repair_time
        self.damaged_components.remove(component)
        
        # Update current_nodes_df
        if component in self.current_nodes_df.index:
            self.current_nodes_df.loc[component, 'func_status'] = 1
        
        # Vectorized update of transmission lines connected to the repaired component
        if component in self.current_nodes_df.index:  # Only if it's a node
            # Find lines where either start or end node is the repaired component
            connected_lines = (
                (self.current_transmission_df['start_node'] == component) | 
                (self.current_transmission_df['end_node'] == component)
            ) & (self.current_transmission_df['func_status'] == 0)
            
            if connected_lines.any():
                # For each connected line, check if the other end is functional
                for idx in self.current_transmission_df[connected_lines].index:
                    row = self.current_transmission_df.loc[idx]
                    other_end = row['end_node'] if row['start_node'] == component else row['start_node']
                    if other_end not in self.damaged_components:
                        self.current_transmission_df.loc[idx, 'func_status'] = 1
        
        # Rebuild the current graph using our consolidated function
        sim_df = self._create_simulation_df()
        self.current_graph = self._build_functional_subgraph(sim_df)
        
        # Calculate the new VoLL rate after repair
        new_voll_rate = self._compute_voll_rate()
        self.current_voll_rate = new_voll_rate
        
        # Calculate the VoLL reduction
        voll_reduction = old_voll_rate - new_voll_rate
        
        # Calculate the step cost: VoLL rate × repair time
        # This represents the area under the VoLL-time curve for this step
        step_cost = old_voll_rate * repair_time
        
        # Base reward is negative of the cost (since RL maximizes reward)
        base_reward = -step_cost
        
        # --- Reward Shaping: Add bonus for significant VoLL reductions ---
        
        # Calculate the expected VoLL reduction based on component's properties
        # This is a simple heuristic - in practice, you might use a more sophisticated approach
        if component in self.current_nodes_df.index:
            # For nodes, use their VoLL value as an estimate of their importance
            expected_reduction = self.nodes_df.loc[component, 'VoLL'] / sum(self.nodes_df['VoLL']) * old_voll_rate
        else:
            # For lines, use a default expectation based on average node importance
            expected_reduction = old_voll_rate / len(self.damaged_components)
        
        # Calculate the bonus based on how much the actual reduction exceeds the expected reduction
        # Only apply bonus if the reduction is better than expected
        if voll_reduction > expected_reduction:
            # Bonus is proportional to the excess reduction
            excess_reduction = voll_reduction - expected_reduction
            bonus_factor = 0.5  # Adjust this parameter to control the bonus strength
            bonus_reward = bonus_factor * excess_reduction
        else:
            bonus_reward = 0
        
        # Total reward is the base reward plus the bonus
        total_reward = base_reward + bonus_reward
        
        done = len(self.damaged_components) == 0
        info = {
            'voll_rate_decrease': voll_reduction,
            'repair_time': repair_time,
            'new_voll_rate': new_voll_rate,
            'step_cost': step_cost,
            'expected_reduction': expected_reduction,
            'bonus_reward': bonus_reward,
            'base_reward': base_reward,
            'total_reward': total_reward
        }
        return self._get_state(), total_reward, done, info
    
    def multi_step(self, actions_per_partition):
        """
        Repair multiple components simultaneously (one per partition) and update the environment.
        Each partition's time is tracked separately, and rewards are based on the cost incurred.
        
        Args:
            actions_per_partition: Dictionary mapping partition_idx to action (component to repair)
        
        Returns:
            next_state: The new state after all repairs
            rewards: Dictionary mapping partition_idx to reward
            done: Whether the episode is done
            info: Additional information
        """
        if not actions_per_partition:
            return self._get_state(), {}, True, {}
        
        # Store the current VoLL rate before repairs
        old_voll_rate = self.current_voll_rate
        
        # Identify valid actions and determine repair times
        repaired_components = []
        repair_times = {}
        
        # If we don't have partition times yet, initialize them
        if not hasattr(self, 'partition_times'):
            self.partition_times = {partition_idx: 0 for partition_idx in actions_per_partition.keys()}
        
        for partition_idx, action in actions_per_partition.items():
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
            if component in self.damaged_components:  # prevent double-removal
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
            'bonus_rewards': bonus_rewards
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

def save_checkpoint(checkpoint_path, episode, actors, critic, curriculum, metrics, replay_buffer=None):
    """
    Save a checkpoint of the training progress.
    
    Args:
        checkpoint_path: Path to save the checkpoint
        episode: Current episode number
        actors: List of DecentralizedActor objects
        critic: CentralizedCritic object
        curriculum: CurriculumScheduler object
        metrics: Dictionary of training metrics
        replay_buffer: Experience replay buffer (optional)
    """
    print(f"Saving checkpoint at episode {episode} to {checkpoint_path}")
    
    # Create checkpoint directory if it doesn't exist
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    # Extract actor and critic state dicts
    actor_state_dicts = [actor.state_dict() for actor in actors]
    critic_state_dict = critic.state_dict()
    
    # Extract curriculum state
    curriculum_state = curriculum.get_state_dict()
    
    # Create checkpoint dictionary
    checkpoint = {
        'episode': episode,
        'actor_state_dicts': actor_state_dicts,
        'critic_state_dict': critic_state_dict,
        'curriculum_state': curriculum_state,
        'metrics': metrics,
    }
    
    # Add replay buffer if provided
    if replay_buffer is not None:
        checkpoint['replay_buffer'] = {
            'states': replay_buffer.states,
            'actions': replay_buffer.actions,
            'rewards': replay_buffer.rewards,
            'action_masks': replay_buffer.action_masks,
            'returns': replay_buffer.returns,
            'advantages': replay_buffer.advantages,
            'total_rewards': replay_buffer.total_rewards
        }
    
    # Save checkpoint
    torch.save(checkpoint, checkpoint_path)

def load_checkpoint(checkpoint_path, actors, critic, curriculum, replay_buffer=None):
    """
    Load a checkpoint of the training progress.
    
    Args:
        checkpoint_path: Path to load the checkpoint from
        actors: List of DecentralizedActor objects to load weights into
        critic: CentralizedCritic object to load weights into
        curriculum: CurriculumScheduler object to load state into
        replay_buffer: Experience replay buffer to load data into (optional)
        
    Returns:
        Tuple of (episode_number, metrics)
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path)
    
    # Extract episode number
    episode = checkpoint['episode']
    
    # Load actor state dicts
    actor_state_dicts = checkpoint['actor_state_dicts']
    for i, actor in enumerate(actors):
        if i < len(actor_state_dicts):
            actor.load_state_dict(actor_state_dicts[i])
    
    # Load critic state dict
    critic.load_state_dict(checkpoint['critic_state_dict'])
    
    # Load curriculum state
    curriculum.load_state_dict(checkpoint['curriculum_state'])
    
    # Load metrics
    metrics = checkpoint.get('metrics', {})
    
    # Load replay buffer if provided and checkpoint has it
    if replay_buffer is not None and 'replay_buffer' in checkpoint:
        replay_data = checkpoint['replay_buffer']
        replay_buffer.states = replay_data['states']
        replay_buffer.actions = replay_data['actions']
        replay_buffer.rewards = replay_data['rewards']
        replay_buffer.action_masks = replay_data['action_masks']
        replay_buffer.returns = replay_data['returns']
        replay_buffer.advantages = replay_data['advantages']
        replay_buffer.total_rewards = replay_data['total_rewards']
        print(f"Loaded {len(replay_buffer.states)} experiences into replay buffer")
    
    return episode, metrics

class CurriculumScheduler:
    """
    Curriculum scheduler for selecting training scenarios based on agent performance.
    """
    def __init__(self, scenarios, num_tiers=5, performance_threshold=0.7, min_repetitions=3, max_repetitions=10):
        self.scenarios = scenarios
        self.num_tiers = num_tiers
        self.performance_threshold = performance_threshold
        self.min_repetitions = min_repetitions
        self.max_repetitions = max_repetitions
        
        # Sort scenarios by complexity
        self.scenario_complexities = [scenario['complexity'] for scenario in scenarios]
        self.sorted_indices = np.argsort(self.scenario_complexities)
        
        # Initialize tier boundaries
        self.tier_boundaries = self._compute_tier_boundaries()
        
        # Initialize current tier and performance tracking
        self.current_tier = 0
        self.scenario_performances = {i: 0.0 for i in range(len(scenarios))}
        self.scenario_counts = {i: 0 for i in range(len(scenarios))}
    
    def _compute_tier_boundaries(self):
        """Compute the boundaries for each tier based on scenario complexities"""
        min_complexity = min(self.scenario_complexities)
        max_complexity = max(self.scenario_complexities)
        tier_width = (max_complexity - min_complexity) / self.num_tiers
        
        boundaries = []
        for i in range(self.num_tiers):
            boundary = min_complexity + (i + 1) * tier_width
            boundaries.append(boundary)
        
        return boundaries
    
    def get_available_scenarios(self):
        """Get scenarios available in the current tier"""
        available_indices = []
        
        # Get complexity boundary for current tier
        if self.current_tier < self.num_tiers - 1:
            boundary = self.tier_boundaries[self.current_tier]
        else:
            boundary = float('inf')
        
        # Get scenarios in the current tier
        for idx in self.sorted_indices:
            complexity = self.scenario_complexities[idx]
            if complexity <= boundary:
                available_indices.append(idx)
        
        return [self.scenarios[i] for i in available_indices]
    
    def get_repetitions(self, scenario):
        """Get number of repetitions for a scenario based on performance"""
        idx = self.scenarios.index(scenario)
        performance = self.scenario_performances.get(idx, 0.0)
        
        # Scale repetitions based on performance
        # Lower performance -> more repetitions
        repetitions = int(self.max_repetitions - (self.max_repetitions - self.min_repetitions) * performance)
        return max(self.min_repetitions, min(repetitions, self.max_repetitions))
    
    def update_performance(self, scenario_idx, performance):
        """
        Update performance for a scenario based on the normalized cumulative cost.
        
        Args:
            scenario_idx: Index of the scenario
            performance: Performance score (1 - normalized_cost)
        """
        # Update performance using exponential moving average
        alpha = 0.3  # Weight for new performance
        old_performance = self.scenario_performances.get(scenario_idx, 0.0)
        new_performance = alpha * performance + (1 - alpha) * old_performance
        
        self.scenario_performances[scenario_idx] = new_performance
        self.scenario_counts[scenario_idx] = self.scenario_counts.get(scenario_idx, 0) + 1
    
    def should_advance_tier(self):
        """Check if we should advance to the next tier"""
        if self.current_tier >= self.num_tiers - 1:
            return False
        
        # Get scenarios in the current tier
        available_scenarios = self.get_available_scenarios()
        available_indices = [self.scenarios.index(s) for s in available_scenarios]
        
        # Check if we have enough data for all scenarios in the tier
        for idx in available_indices:
            if self.scenario_counts.get(idx, 0) < self.min_repetitions:
                return False
        
        # Check if average performance exceeds threshold
        performances = [self.scenario_performances.get(idx, 0.0) for idx in available_indices]
        avg_performance = sum(performances) / len(performances) if performances else 0
        
        if avg_performance >= self.performance_threshold:
            self.current_tier += 1
            return True
        
        return False
    
    def get_curriculum_progress(self):
        """
        Get information about current curriculum progress.
        
        Returns:
            Dictionary with curriculum progress information
        """
        return {
            'current_tier': self.current_tier,
            'total_tiers': self.num_tiers,
            'scenario_performances': self.scenario_performances.copy(),
            'scenario_counts': self.scenario_counts.copy()
        }
        
    def get_state_dict(self):
        """
        Get a state dictionary for saving in checkpoints.
        
        Returns:
            Dictionary containing state information
        """
        return {
            'current_tier': self.current_tier,
            'scenario_performances': self.scenario_performances,
            'scenario_counts': self.scenario_counts,
            'tier_boundaries': self.tier_boundaries
        }
        
    def load_state_dict(self, state_dict):
        """
        Load state from a dictionary.
        
        Args:
            state_dict: Dictionary containing state information
        """
        if 'current_tier' in state_dict:
            self.current_tier = state_dict['current_tier']
        if 'scenario_performances' in state_dict:
            self.scenario_performances = state_dict['scenario_performances']
        if 'scenario_counts' in state_dict:
            self.scenario_counts = state_dict['scenario_counts']
        if 'tier_boundaries' in state_dict:
            self.tier_boundaries = state_dict['tier_boundaries']

def train_agents(num_episodes, scenarios, performance_threshold=0.7, num_tiers=5, min_repetitions=3, max_repetitions=10, 
                checkpoint_path=None, checkpoint_frequency=100, resume_from_checkpoint=False, plots_dir="jerry100_plots",
                use_experience_replay=True, replay_buffer_size=5000, replay_ratio=0.25):
    """
    Train actors and critic using PPO on power system restoration.
    
    Args:
        num_episodes: Maximum number of episodes to train for
        scenarios: List of scenarios to train on
        performance_threshold: Performance threshold for curriculum advancement
        num_tiers: Number of tiers in the curriculum
        min_repetitions: Minimum repetitions per scenario
        max_repetitions: Maximum repetitions per scenario
        checkpoint_path: Path to save checkpoints
        checkpoint_frequency: How often to save checkpoints (in episodes)
        resume_from_checkpoint: Whether to resume from a checkpoint
        plots_dir: Directory to save plots
        use_experience_replay: Whether to use experience replay
        replay_buffer_size: Maximum size of the experience replay buffer
        replay_ratio: Ratio of replay samples to include in each update
        
    Returns:
        Dictionary of training metrics
    """
    # Create agents based on graph partitioning
    G = rs.build_full_network(nodes_df, transmission_df, distribution_df, underground_df)
    is_connected, components_info = check_network_connectivity(G)
    print(f"Network is connected: {is_connected}")
    print(f"Components info: {components_info}")
    
    # Set your desired number of partitions
    NUM_PARTITIONS = 10  # Adjust this parameter as needed

    # Check for existing partitions or create new ones
    partitions = check_or_create_partitions(G, num_partitions=NUM_PARTITIONS, partitions_dir=os.path.join(BASE, "inputs", "partitions"))
    num_partitions = max(partitions.values()) + 1

    print(f"Network partitioned into {num_partitions} parts")
    
    # Move models to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Count nodes in each partition
    partition_sizes = {}
    for node, part_idx in partitions.items():
        if part_idx not in partition_sizes:
            partition_sizes[part_idx] = 0
        partition_sizes[part_idx] += 1

    # Create mapping from partition-local indices to global node IDs
    partition_node_maps = {}
    for part_idx in range(num_partitions):
        partition_node_maps[part_idx] = []

    for node, part_idx in partitions.items():
        partition_node_maps[part_idx].append(node)

    # Create a global mapping from node IDs to their indices in the state
    node_indices_map = {node: i for i, node in enumerate(list(G.nodes()))}
    
    total_nodes = len(G.nodes())        # ←‑‑‑ add this line

    # Create decentralized actors with partition-specific action spaces
    actors = []
    for part_idx in range(num_partitions):
        num_actions = total_nodes
        if num_actions > 0:
            actor = DecentralizedActor(
                num_node_features=8,
                num_actions=num_actions,
                device=device
            )
            actor.node_indices_map = node_indices_map  # Store mapping from node IDs to indices
            actor.idx_to_node = {i: n for n, i in node_indices_map.items()}
            actors.append(actor)
        else:
            # Create a dummy actor for empty partitions
            actor = DecentralizedActor(
                num_node_features=8,
                num_actions=1,  # Minimum size
                device=device
            )
            actor.node_indices_map = node_indices_map
            actor.idx_to_node = {i: n for n, i in node_indices_map.items()}
            actors.append(actor)

    print(f"Created {len(actors)} actors with partition-specific action spaces")
    
    # Create centralized critic
    critic = CentralizedCritic(
        num_node_features=8,
        hidden_dim=64,
        device=device
    )
    
    # Initialize experience replay buffer if enabled
    replay_buffer = None
    if use_experience_replay:
        replay_buffer = ExperienceReplayBuffer(max_size=replay_buffer_size)
        print(f"Experience replay enabled with buffer size {replay_buffer_size}")
    
    # PPO hyperparameters
    ppo_epochs = 10
    batch_size = 64
    rollout_length = 512  # Extended to 512 from the original value
    gamma = 0.99
    lam = 0.95
    
    # Initialize curriculum scheduler
    curriculum = CurriculumScheduler(
        scenarios=scenarios,
        num_tiers=num_tiers,
        performance_threshold=performance_threshold,
        min_repetitions=min_repetitions,
        max_repetitions=max_repetitions
    )
    
    # Training metrics
    episode_rewards = []
    voll_reductions = []
    cumulative_costs = []
    performance_scores = []
    actor_losses = []
    critic_losses = []
    
    # Starting episode
    start_episode = 0
    
    # Resume from checkpoint if specified
    if resume_from_checkpoint and checkpoint_path and os.path.exists(checkpoint_path):
        try:
            start_episode, metrics = load_checkpoint(checkpoint_path, actors, critic, curriculum, replay_buffer)
            episode_rewards = metrics['episode_rewards']
            voll_reductions = metrics['voll_reductions']
            cumulative_costs = metrics['cumulative_costs']
            performance_scores = metrics['performance_scores']
            actor_losses = metrics.get('actor_losses', [])  # Get actor losses if available
            critic_losses = metrics.get('critic_losses', [])  # Get critic losses if available
            print(f"Resumed training from episode {start_episode}")
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            print("Starting training from scratch")
    
    # Create plots directory if it doesn't exist
    os.makedirs(plots_dir, exist_ok=True)
    
    # Training loop with curriculum learning
    for episode in range(start_episode, num_episodes):
        # Calculate training progress for epsilon and learning rate annealing
        progress_fraction = episode / num_episodes
        
        # Adjust clip parameters and learning rates based on training progress
        current_clip_param = 0
        current_actor_lr = 0
        for actor in actors:
            current_clip_param = actor.adjust_clip_param(progress_fraction)
            current_actor_lr = actor.adjust_learning_rate(progress_fraction)
        
        # Adjust critic learning rate
        current_critic_lr = critic.adjust_learning_rate(progress_fraction)
        
        if episode % 10 == 0:
            print(f"Current clip parameter: {current_clip_param:.4f}")
            print(f"Current actor learning rate: {current_actor_lr:.6f}")
            print(f"Current critic learning rate: {current_critic_lr:.6f}")
        
        # Get available scenarios based on curriculum
        available_scenarios = curriculum.get_available_scenarios()
        
        # Log curriculum progress
        progress_info = curriculum.get_curriculum_progress()
        print(f"Episode {episode}/{num_episodes} - Tier: {progress_info['current_tier'] + 1}/{progress_info['total_tiers']}")
        
        # Randomly select a scenario from available ones
        scenario = random.choice(available_scenarios)
        scenario_idx = scenarios.index(scenario)
        
        # Determine number of repetitions for this scenario
        repetitions = curriculum.get_repetitions(scenario)
        
        # Track performance across repetitions for this scenario
        scenario_performances = []
        
        for rep in range(repetitions):
            env = PowerSystemEnvironment(
                nodes_df=nodes_df,
                transmission_df=transmission_df,
                distribution_df=distribution_df,
                underground_df=underground_df,
                scenario=scenario
            )
            state = env.reset()
            
            # Initialize metrics for this repetition
            episode_reward = 0
            cumulative_cost = 0  # Track the cumulative cost throughout the episode
            episode_infos = []
            initial_voll_rate = env.current_voll_rate

            # Run the episode
            done = False
            steps = 0
            while not done:
                # Each agent selects an action for its partition
                actions_dict = {}
                action_masks = {}
                
                # Get the critic's value prediction for the current state
                critic_value = critic.get_value(state)
                
                for actor_idx, actor in enumerate(actors):
                    # Skip if this partition has no nodes
                    if not hasattr(actor, 'node_indices_map'):
                        continue
                    
                    # Create action mask for this partition
                    # Only allow actions for damaged components in this partition
                    action_mask = torch.zeros(actor.num_actions, dtype=torch.bool, device=device)
                    for damaged_node in env.damaged_components:
                        if damaged_node in node_indices_map:
                            action_mask[node_indices_map[damaged_node]] = True
                    
                    # Skip if no valid actions for this partition
                    if not action_mask.any():
                        continue
                    
                    # Store the action mask in the dictionary
                    action_masks[actor_idx] = action_mask.cpu()  # Store CPU version for later use
                    
                    # Get action and log probability
                    action, log_prob = actor.get_action(state, action_mask)
                    
                    # Skip if no valid action was returned
                    if action is None:
                        continue
                    
                    # Store experience in actor's buffer
                    actor.buffer.add(state, action, log_prob, 0, critic_value, action_mask.cpu(), False)
                    
                    # Add to actions dictionary for multi-step
                    actions_dict[actor_idx] = action
                
                # Take multi-step in environment
                next_state, rewards_dict, done, info = env.multi_step(actions_dict)
                
                # Update cumulative cost
                cumulative_cost += info['total_step_cost']
                
                # Track base and bonus rewards
                base_rewards = info.get('base_rewards', {})
                bonus_rewards = info.get('bonus_rewards', {})
                total_base_reward = sum(base_rewards.values())
                total_bonus_reward = sum(bonus_rewards.values())
                
                # Store info for later analysis
                episode_infos.append(info)
                
                # Update total episode reward
                total_reward = sum(rewards_dict.values())
                episode_reward += total_reward
                
                # Store experience in critic's buffer
                critic.buffer.add(state, 0, 0, total_reward, critic_value, None, done)
                
                # Store experience in each actor's buffer
                for actor_idx, actor in enumerate(actors):
                    if actor_idx in actions_dict:
                        # Get the action node
                        action_node = actions_dict[actor_idx]
                        
                        # Get the reward for this partition
                        reward = rewards_dict.get(actor_idx, 0)
                        
                        # Get the action mask
                        if actor_idx in action_masks:
                            action_mask = action_masks[actor_idx]
                        else:
                            # Handle the case where the actor doesn't have an action mask
                            print(f"Warning: Actor {actor_idx} doesn't have an action mask")
                            continue
                        
                        global_node = action_node            # keep as node‑ID
                        log_prob = actor.get_log_prob(state, global_node, action_mask)
                        
                        # Add to buffer
                        actor.buffer.add(state, global_node, log_prob, reward, critic_value, action_mask.cpu(), done)
                
                # Store the last state for proper GAE calculation
                last_state = state
                state = next_state
                
                # Increment steps counter
                steps += 1
                
                # Check if we should update the policy
                if steps >= rollout_length or done:
                    print('-----------------------updating actors and critic-----------------------')
                    # Get the value of the final state for proper GAE calculation
                    final_value = 0 if done else critic.get_value(state)
                    
                    # Update centralized critic
                    critic.buffer.compute_returns_and_advantages(last_value=final_value, gamma=gamma, lam=lam)
                    critic_loss = critic.update(last_state=state, gamma=gamma, lam=lam, ppo_epochs=ppo_epochs, batch_size=batch_size)
                    if isinstance(critic_loss, dict):
                        critic_losses.append(critic_loss.get('critic_loss', 0))
                    elif isinstance(critic_loss, torch.Tensor):
                        critic_losses.append(critic_loss.item())
                    elif critic_loss is not None:
                        critic_losses.append(critic_loss)
                    
                    # Update decentralized actors
                    total_actor_loss = 0
                    active_actors = 0
                    for actor_idx, actor in enumerate(actors):
                        if len(actor.buffer.states) > 0:
                            actor.buffer.compute_returns_and_advantages(last_value=final_value, gamma=gamma, lam=lam)
                            update_results = actor.update(
                                last_state=state, 
                                gamma=gamma, 
                                lam=lam, 
                                ppo_epochs=ppo_epochs, 
                                batch_size=batch_size, 
                                action_masks=actor.buffer.action_masks,
                                replay_buffer=replay_buffer,
                                replay_ratio=replay_ratio
                            )
                            if isinstance(update_results, dict) and 'actor_loss' in update_results:
                                total_actor_loss += update_results['actor_loss']
                                active_actors += 1
                    
                    # Record average actor loss if there were active actors
                    if active_actors > 0:
                        actor_losses.append(total_actor_loss / active_actors)
                    
                    # Reset steps counter
                    steps = 0
                
            # Calculate performance metrics for this repetition
            final_voll_rate = env.current_voll_rate
            voll_reduction = initial_voll_rate - final_voll_rate
            voll_reduction_percentage = voll_reduction / initial_voll_rate if initial_voll_rate > 0 else 0

            # Calculate a theoretical worst cost (if no repairs were made until the end)
            # This assumes all components would be repaired at the very end
            max_possible_time = sum(env.restoration_times.values())  # Sum of all repair times
            theoretical_worst_cost = initial_voll_rate * max_possible_time

            # Calculate a normalized performance score (0-1, higher is better)
            normalized_cost = cumulative_cost / theoretical_worst_cost if theoretical_worst_cost > 0 else 0
            performance_score = 1 - normalized_cost  # Convert to a score where 1 is best

            # Store metrics
            episode_rewards.append(episode_reward)
            voll_reductions.append(voll_reduction)
            cumulative_costs.append(cumulative_cost)
            performance_scores.append(performance_score)

            # Print detailed metrics
            print(f"Episode {episode}/{num_episodes}, Rep {rep+1}/{repetitions} - "
                  f"Reward: {episode_reward:.2f} (Base: {total_base_reward:.2f}, Bonus: {total_bonus_reward:.2f}), "
                  f"Cumulative Cost: {cumulative_cost:.2f}, "
                  f"Performance Score: {performance_score:.2%}")

            # Update curriculum with average performance for this scenario
            avg_performance = sum(performance_scores) / len(performance_scores)
            curriculum.update_performance(scenario_idx, avg_performance)
            
            plot_training_progress(episode + 1, episode_rewards, actor_losses, critic_losses, rep + 1, plots_dir)
            
            # Comment out scheduler steps
            # for actor in actors:
            #     actor.scheduler.step()
            # critic.scheduler.step()
            
            # Check if we should advance to the next tier
            if curriculum.should_advance_tier():
                print(f"CURRICULUM ADVANCED TO TIER {curriculum.current_tier + 1}/{curriculum.num_tiers}")
            
            # Add checkpoint saving
            if checkpoint_path and (episode + 1) % checkpoint_frequency == 0:
                print(f"Saving checkpoint at episode {episode + 1}...")
                metrics = {
                    'episode_rewards': episode_rewards,
                    'voll_reductions': voll_reductions,
                    'cumulative_costs': cumulative_costs,
                    'performance_scores': performance_scores,
                    'actor_losses': actor_losses,
                    'critic_losses': critic_losses
                }
                save_checkpoint(checkpoint_path, episode + 1, actors, critic, curriculum, metrics, replay_buffer)
                
                # Generate loss plots when saving checkpoints
                plot_training_losses(actor_losses, critic_losses, plots_dir)
        
        # Add experience to replay buffer if it was a good episode
        if replay_buffer is not None and performance_score > 0.5:  # Only add above-average experiences
            print(f"Adding good experience to replay buffer (score: {performance_score:.4f})")
            # Add data from all actors' buffers
            for actor in actors:
                replay_buffer.add_episode(actor.buffer, episode_reward)
            
            # Also add critic buffer data
            replay_buffer.add_episode(critic.buffer, episode_reward)
            
            # Log replay buffer size
            print(f"Replay buffer size: {replay_buffer.size()} samples")
    
    # Save final checkpoint
    print(f"Training complete. Saving final checkpoint...")
    metrics = {
        'episode_rewards': episode_rewards,
        'voll_reductions': voll_reductions,
        'cumulative_costs': cumulative_costs,
        'performance_scores': performance_scores,
        'actor_losses': actor_losses,
        'critic_losses': critic_losses,
        'replay_buffer_size': replay_buffer.size() if replay_buffer is not None else 0
    }
    save_checkpoint(checkpoint_path, num_episodes, actors, critic, curriculum, metrics, replay_buffer)
    
    # Generate final loss plots
    plot_training_losses(actor_losses, critic_losses, plots_dir)
    
    # Return training metrics
    return {
        'episode_rewards': episode_rewards,
        'voll_reductions': voll_reductions,
        'cumulative_costs': cumulative_costs,
        'performance_scores': performance_scores,
        'actor_losses': actor_losses,
        'critic_losses': critic_losses,
        'replay_buffer_size': replay_buffer.size() if replay_buffer is not None else 0
    }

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
        
        # # The following code for computing transmission line damage is commented out
        # trans_lines_df_scenario['start_lon'] = trans_lines_df_scenario['start_node'].map(coords['Longitude'])
        # trans_lines_df_scenario['start_lat'] = trans_lines_df_scenario['start_node'].map(coords['Latitude'])
        # trans_lines_df_scenario['end_lon'] = trans_lines_df_scenario['end_node'].map(coords['Longitude'])
        # trans_lines_df_scenario['end_lat'] = trans_lines_df_scenario['end_node'].map(coords['Latitude'])
        # 
        # valid_mask = trans_lines_df_scenario[['start_lon', 'start_lat', 'end_lon', 'end_lat']].notnull().all(axis=1)
        # 
        # trans_lines_df_scenario.loc[valid_mask, 'mid_lon'] = (
        #     trans_lines_df_scenario.loc[valid_mask, 'start_lon'] + 
        #     trans_lines_df_scenario.loc[valid_mask, 'end_lon']
        # ) / 2.0
        # trans_lines_df_scenario.loc[valid_mask, 'mid_lat'] = (
        #     trans_lines_df_scenario.loc[valid_mask, 'start_lat'] + 
        #     trans_lines_df_scenario.loc[valid_mask, 'end_lat']
        # ) / 2.0
        # 
        # midpoints = trans_lines_df_scenario.loc[valid_mask, ['mid_lon', 'mid_lat']].values
        # line_wind_speeds, lines_hurricane_locs = rs.compute_max_wind_for_nodes(
        #     midpoints, extended_track, intensities, rmax_list
        # )
        # 
        # trans_lines_df_scenario.loc[valid_mask, 'wind_speed'] = line_wind_speeds
        # conductor_endpoints = trans_lines_df_scenario.loc[valid_mask, 
        #     ['start_lon', 'start_lat', 'end_lon', 'end_lat']].values
        # 
        # line_failure, line_func = rs.compute_conductor_damage(
        #     line_wind_speeds, lines_hurricane_locs, conductor_endpoints
        # )
        # rest_times, _ = rs.compute_conductor_restoration_time(line_func, work_crews=2)
        # 
        # trans_lines_df_scenario.loc[valid_mask, 'damage_state'] = line_failure
        # trans_lines_df_scenario.loc[valid_mask, 'func_status'] = line_func
        # trans_lines_df_scenario.loc[valid_mask, 'restoration_time_hr'] = rest_times
        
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



# Update the check_or_create_partitions function to use METIS
def check_or_create_partitions(G, num_partitions=10, partitions_dir="partitions"):
    """
    Check if partitions exist in the specified directory, load them if they do,
    or create and save new partitions if they don't.
    
    Args:
        G: NetworkX graph of the power system
        num_partitions: Desired number of partitions
        partitions_dir: Directory to save/load partitions
        
    Returns:
        partitions: Dictionary mapping node IDs to partition IDs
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
    Check if the network graph is fully connected and provide information about components.
    
    Args:
        G: NetworkX graph of the power system
        
    Returns:
        is_connected: Boolean indicating if the graph is fully connected
        components_info: Dictionary with information about connected components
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
    Partition the network using recursive Kernighan-Lin bisection.
    
    Args:
        G: NetworkX graph of the power system
        num_partitions: Desired number of partitions (default: 10)
        
    Returns:
        partitions: Dictionary mapping node IDs to partition IDs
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
    Plot the cumulative cost over time for an episode.
    
    Args:
        episode_infos: List of info dictionaries from each step
        initial_voll_rate: Initial VoLL rate at the start of the episode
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
    Compare different repair sequences in terms of cumulative cost.
    
    Args:
        sequences: List of repair sequences (each sequence is a list of component IDs)
        initial_voll_rate: Initial VoLL rate at the start
        restoration_times: Dictionary mapping component IDs to repair times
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
    Analyze the impact of reward shaping on the agent's behavior.
    
    Args:
        episode_infos: List of info dictionaries from each step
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

def plot_training_progress(episode_num, all_episode_rewards, actor_losses=None, critic_losses=None, repetition_num=None, plots_dir="jerry100_plots"):
    """
    Plot and save training progress metrics showing rewards and losses for the current episode.
    
    Args:
        episode_num: Current episode number
        all_episode_rewards: List of all episode rewards so far
        actor_losses: List of actor losses (optional)
        critic_losses: List of critic losses (optional)
        repetition_num: Current repetition number within the episode (optional)
        plots_dir: Directory to save plots
    """
    # Create plots directory if it doesn't exist
    episode_plots_dir = "episode_reward_losses"
    os.makedirs(episode_plots_dir, exist_ok=True)
    
    # Also maintain the original plots directory for backward compatibility
    os.makedirs(plots_dir, exist_ok=True)
    
    # For the per-episode plots, we'll make a simplifying assumption:
    # We'll consider all rewards after the last episode's rewards as belonging to the current episode
    
    if episode_num <= 1:
        # If we're on the first episode, all rewards belong to this episode
        current_episode_rewards = all_episode_rewards
    else:
        # Try to estimate how many rewards belong to previous episodes vs. current
        # As a simple approach, we'll assume each episode has roughly the same length as the average so far
        avg_rewards_per_episode = len(all_episode_rewards) // (episode_num - 1) if episode_num > 1 else len(all_episode_rewards)
        
        # Get rewards for the current episode (the most recent ones)
        start_idx = max(0, len(all_episode_rewards) - avg_rewards_per_episode)
        current_episode_rewards = all_episode_rewards[start_idx:]
    
    # Check if we have any data for the current episode
    if not current_episode_rewards:
        return  # No data to plot for the current episode
    
    # Get corresponding losses for the current episode, if available
    current_episode_actor_losses = []
    current_episode_critic_losses = []
    
    if actor_losses and critic_losses:
        # Use the same approach to get the losses for the current episode
        if episode_num <= 1:
            current_episode_actor_losses = actor_losses
            current_episode_critic_losses = critic_losses
        else:
            avg_losses_per_episode = len(actor_losses) // (episode_num - 1) if episode_num > 1 else len(actor_losses)
            start_idx = max(0, len(actor_losses) - avg_losses_per_episode)
            current_episode_actor_losses = actor_losses[start_idx:]
            
            avg_critic_losses_per_episode = len(critic_losses) // (episode_num - 1) if episode_num > 1 else len(critic_losses)
            start_idx = max(0, len(critic_losses) - avg_critic_losses_per_episode)
            current_episode_critic_losses = critic_losses[start_idx:]
    
    # Create repetition numbers for x-axis
    repetitions = list(range(1, len(current_episode_rewards) + 1))
    
    # Create a figure with primary and secondary y-axes
    fig, ax1 = plt.subplots(figsize=(16, 9))
    
    # Configure primary y-axis (Rewards)
    ax1.set_xlabel('Repetition', fontsize=14)
    ax1.set_ylabel('Reward', color='blue', fontsize=14)
    ax1.plot(repetitions, current_episode_rewards, marker='o', linestyle='-', color='blue', label='Reward')
    ax1.tick_params(axis='y', labelcolor='blue')
    
    # Add moving average for rewards if we have enough repetitions
    if len(current_episode_rewards) >= 5:
        window_size = min(5, len(current_episode_rewards) // 2)
        # Make sure window size is at least 1
        window_size = max(1, window_size)
        
        # Use a backward-looking moving average so we don't need future data
        moving_avg = []
        for i in range(len(current_episode_rewards)):
            start_idx = max(0, i - window_size + 1)
            moving_avg.append(np.mean(current_episode_rewards[start_idx:i+1]))
        
        ax1.plot(repetitions, moving_avg, color='cyan', linestyle='--', label=f'Reward MA ({window_size})')
    
    # Configure secondary y-axis for losses, if available
    if current_episode_actor_losses or current_episode_critic_losses:
        ax2 = ax1.twinx()
        ax2.set_ylabel('Loss', color='red', fontsize=14)
        
        # Plot actor losses if available
        if current_episode_actor_losses:
            # Ensure x-axis matches
            actor_x = list(range(1, len(current_episode_actor_losses) + 1))
            ax2.plot(actor_x, current_episode_actor_losses, marker='s', linestyle='-', color='red', label='Actor Loss')
            
            # Add moving average for actor losses if we have enough data
            if len(current_episode_actor_losses) >= 5:
                window_size = min(5, len(current_episode_actor_losses) // 2)
                window_size = max(1, window_size)
                
                # Backward-looking moving average
                actor_ma = []
                for i in range(len(current_episode_actor_losses)):
                    start_idx = max(0, i - window_size + 1)
                    actor_ma.append(np.mean(current_episode_actor_losses[start_idx:i+1]))
                
                ax2.plot(actor_x, actor_ma, color='orange', linestyle='--', label=f'Actor Loss MA ({window_size})')
        
        # Plot critic losses if available
        if current_episode_critic_losses:
            # Ensure x-axis matches
            critic_x = list(range(1, len(current_episode_critic_losses) + 1))
            ax2.plot(critic_x, current_episode_critic_losses, marker='^', linestyle='-', color='green', label='Critic Loss')
            
            # Add moving average for critic losses if we have enough data
            if len(current_episode_critic_losses) >= 5:
                window_size = min(5, len(current_episode_critic_losses) // 2)
                window_size = max(1, window_size)
                
                # Backward-looking moving average
                critic_ma = []
                for i in range(len(current_episode_critic_losses)):
                    start_idx = max(0, i - window_size + 1)
                    critic_ma.append(np.mean(current_episode_critic_losses[start_idx:i+1]))
                
                ax2.plot(critic_x, critic_ma, color='lightgreen', linestyle='--', label=f'Critic Loss MA ({window_size})')
        
        ax2.tick_params(axis='y', labelcolor='red')
    
    # Add title and grid
    if repetition_num is not None:
        plt.title(f'Episode {episode_num} - Training Progress (Repetition {repetition_num})', fontsize=16)
    else:
        plt.title(f'Episode {episode_num} - Training Progress (Repetition {len(current_episode_rewards)})', fontsize=16)
    ax1.grid(True, alpha=0.3)
    
    # Add combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    if current_episode_actor_losses or current_episode_critic_losses:
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', frameon=False, fontsize=12)
    else:
        ax1.legend(loc='upper left', frameon=False, fontsize=12)
    
    plt.tight_layout()
    
    # Save the figure (will overwrite the previous one for the same episode)
    episode_plot_path = os.path.join(episode_plots_dir, f'episode_{episode_num}_metrics_experience_replay.png')
    plt.savefig(episode_plot_path)
    
    # Save the original rewards plot as well for backward compatibility
    # Create episode numbers for x-axis for all episodes
    all_episodes = list(range(1, len(all_episode_rewards) + 1))
    
    plt.figure(figsize=(10, 6))
    plt.plot(all_episodes, all_episode_rewards, marker='o', linestyle='-', color='blue')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title(f'Reward per Episode (Episode {episode_num})')
    plt.grid(True)
    
    # Add moving average if we have enough episodes
    if len(all_episode_rewards) > 5:
        window_size = min(10, len(all_episode_rewards) // 2)
        moving_avg = np.convolve(all_episode_rewards, np.ones(window_size)/window_size, mode='valid')
        plt.plot(range(window_size, len(all_episode_rewards) + 1), moving_avg, 
                 color='red', linestyle='--', label=f'{window_size}-Episode Moving Average')
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'rewards_experience_replay.png'))
    plt.close()
    
    # Also create the dedicated loss plots when losses are available
    if actor_losses is not None or critic_losses is not None:
        plot_training_losses(actor_losses, critic_losses, plots_dir)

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
    
def plot_training_losses(actor_losses, critic_losses, plots_dir):
    """Plot the training losses and save the plots."""
    try:
        os.makedirs(plots_dir, exist_ok=True)
        iterations = list(range(1, len(actor_losses) + 1))
        
        # Create a logarithmic plot
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.semilogy(iterations, actor_losses, label='Actor Loss')
        plt.xlabel('Iteration')
        plt.ylabel('Loss (log scale)')
        plt.title('Actor and Critic Losses')
        plt.grid(True)
        
        # Set reasonable y limits for log scale
        actor_min = min([l for l in actor_losses if l > 0]) if any(l > 0 for l in actor_losses) else 0.001
        critic_min = min([l for l in critic_losses if l > 0]) if any(l > 0 for l in critic_losses) else 0.001
        y_min = max(0.1 * min(actor_min, critic_min), 0.00001)
        
        # Ensure max value is not too large to avoid scaling issues
        actor_max = max(actor_losses) if actor_losses else 1
        critic_max = max(critic_losses) if critic_losses else 1
        y_max = 10 * max(actor_max, critic_max)
        
        plt.ylim(y_min, y_max)
        
        plt.subplot(1, 2, 2)
        plt.semilogy(iterations, critic_losses, label='Critic Loss', color='orange')
        plt.xlabel('Iteration')
        plt.ylabel('Loss (log scale)')
        plt.title('Actor and Critic Losses')
        plt.grid(True)
        plt.ylim(y_min, y_max)
        
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(plots_dir, 'losses_experience_replay.png'))
        except Exception as e:
            print(f"Warning: Could not save losses plot: {e}")
        
        # Create a linear plot as well
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.plot(iterations, actor_losses, label='Actor Loss')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title('Actor and Critic Losses (Linear Scale)')
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(iterations, critic_losses, label='Critic Loss', color='orange')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title('Actor and Critic Losses (Linear Scale)')
        plt.grid(True)
        
        plt.tight_layout()
        try:
            plt.savefig(os.path.join(plots_dir, 'losses_linear_experience_replay.png'))
        except Exception as e:
            print(f"Warning: Could not save linear losses plot: {e}")
            
    except Exception as e:
        print(f"Warning: Error in plot_training_losses: {e}")
    finally:
        plt.close('all')

def plot_losses_per_episode(actor_losses, critic_losses, plots_dir="jerry100_plots"):
    """
    Aggregate and plot losses per episode rather than per repetition.
    This helps show loss trends across episodes, which is more relevant for training progress.
    
    Args:
        actor_losses: List of actor losses
        critic_losses: List of critic losses
        plots_dir: Directory to save plots
    """
    try:
        # Create plots directory if it doesn't exist
        os.makedirs(plots_dir, exist_ok=True)
        
        # Check if we have enough data
        if not actor_losses or len(actor_losses) < 10:
            print("Not enough loss data to plot per episode")
            return
        
        # Estimate number of episodes based on repetitions
        # Typical value is about 120 repetitions per episode
        est_repetitions_per_episode = 120
        
        # If we have an unusual number of repetitions, try to estimate better
        if len(actor_losses) > 1000:
            # For very long runs, adjust the estimate
            est_repetitions_per_episode = max(120, len(actor_losses) // 100)
        
        # Create episode buckets
        num_episodes = len(actor_losses) // est_repetitions_per_episode
        if num_episodes < 2:
            print("Not enough complete episodes to plot")
            return
            
        # Aggregate losses per episode
        episode_actor_losses = []
        episode_critic_losses = []
        
        for i in range(num_episodes):
            start_idx = i * est_repetitions_per_episode
            end_idx = min((i + 1) * est_repetitions_per_episode, len(actor_losses))
            
            # Get average losses for this episode
            ep_actor_loss = np.mean(actor_losses[start_idx:end_idx])
            ep_critic_loss = np.mean(critic_losses[start_idx:end_idx])
            
            episode_actor_losses.append(ep_actor_loss)
            episode_critic_losses.append(ep_critic_loss)
        
        # Create episodes for x-axis
        episodes = list(range(1, num_episodes + 1))
        
        # Create the log plot
        plt.figure(figsize=(12, 8))
        
        # Plot actor losses
        plt.plot(episodes, episode_actor_losses, marker='o', linestyle='-', color='red', label='Actor Loss')
        
        # Plot critic losses
        plt.plot(episodes, episode_critic_losses, marker='s', linestyle='-', color='blue', label='Critic Loss')
        
        # Add grid, legend, and labels
        plt.grid(True, alpha=0.3)
        plt.xlabel('Episode', fontsize=14)
        plt.ylabel('Average Loss', fontsize=14)
        plt.title('Average Losses per Episode', fontsize=16)
        plt.legend(loc='upper right', fontsize=12)
        
        # Log scale
        plt.yscale('log')
        
        # Set reasonable y-axis limits for log scale
        all_losses = episode_actor_losses + episode_critic_losses
        if all_losses:
            min_loss = min([l for l in all_losses if l > 0]) if any(l > 0 for l in all_losses) else 0.001
            max_loss = max(all_losses) if all_losses else 1
            
            # Add buffer to the limits
            plt.ylim(min_loss * 0.5, max_loss * 2.0)
        
        # Save the log plot
        try:
            plt.savefig(os.path.join(plots_dir, 'episode_losses_experience_replay.png'))
        except Exception as e:
            print(f"Warning: Could not save episode losses plot: {e}")
        
        # Create a linear scale version
        plt.yscale('linear')
        plt.title('Average Losses per Episode (Linear Scale)', fontsize=16)
        
        try:
            plt.savefig(os.path.join(plots_dir, 'episode_losses_linear_experience_replay.png'))
        except Exception as e:
            print(f"Warning: Could not save linear episode losses plot: {e}")
        
        plt.close()
            
    except Exception as e:
        print(f"Warning: Error in plot_losses_per_episode: {e}")
    finally:
        plt.close('all')

class ExperienceReplayBuffer:
    """
    Experience replay buffer to store and sample successful experiences
    """
    def __init__(self, max_size=1000):
        self.max_size = max_size
        self.states = []
        self.actions = []
        self.rewards = []
        self.action_masks = []
        self.returns = []
        self.advantages = []
        self.total_rewards = []  # To track episode rewards for each experience
        
    def add_episode(self, ppo_buffer, episode_reward):
        """Add an entire episode worth of experience if it meets criteria"""
        # Only add experiences with positive rewards
        if episode_reward > 0:
            # Add experience data
            self.states.extend(ppo_buffer.states)
            self.actions.extend(ppo_buffer.actions)
            self.rewards.extend(ppo_buffer.rewards)
            if hasattr(ppo_buffer, 'action_masks') and ppo_buffer.action_masks:
                self.action_masks.extend(ppo_buffer.action_masks)
            if hasattr(ppo_buffer, 'returns') and ppo_buffer.returns:
                self.returns.extend(ppo_buffer.returns)
            if hasattr(ppo_buffer, 'advantages') and ppo_buffer.advantages:
                self.advantages.extend(ppo_buffer.advantages)
                
            # Track episode reward for each timestep added
            self.total_rewards.extend([episode_reward] * len(ppo_buffer.states))
            
            # Trim buffer if it exceeds max size
            if len(self.states) > self.max_size:
                excess = len(self.states) - self.max_size
                self.states = self.states[excess:]
                self.actions = self.actions[excess:]
                self.rewards = self.rewards[excess:]
                if self.action_masks:
                    self.action_masks = self.action_masks[excess:]
                if self.returns:
                    self.returns = self.returns[excess:]
                if self.advantages:
                    self.advantages = self.advantages[excess:]
                self.total_rewards = self.total_rewards[excess:]
    
    def sample_batch(self, batch_size):
        """Sample a batch of experience"""
        if len(self.states) == 0:
            return None
            
        # Sample indices
        size = min(batch_size, len(self.states))
        indices = np.random.choice(len(self.states), size=size, replace=False)
        
        # Sample batches
        states_batch = [self.states[i] for i in indices]
        actions_batch = [self.actions[i] for i in indices]
        rewards_batch = [self.rewards[i] for i in indices]
        returns_batch = [self.returns[i] for i in indices] if self.returns else None
        advantages_batch = [self.advantages[i] for i in indices] if self.advantages else None
        action_masks_batch = [self.action_masks[i] for i in indices] if self.action_masks else None
        
        return states_batch, actions_batch, rewards_batch, returns_batch, advantages_batch, action_masks_batch
        
    def is_empty(self):
        """Check if the buffer is empty"""
        return len(self.states) == 0
        
    def size(self):
        """Get current size of buffer"""
        return len(self.states)

if __name__ == "__main__":
    # Force CPU for initial data loading and scenario generation/loading
    device = torch.device("cpu")
    torch.set_default_tensor_type('torch.FloatTensor')  # Force CPU tensors
    
    # Load all required data
    nodes_df = pd.read_csv(final_nodes_path)
    distribution_df = pd.read_csv(final_dist_path)
    
    transmission_df = pd.read_csv(transmission_lines_csv)
    underground_df = pd.read_csv(underground_distribution_lines_csv)
    
    transmission_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
    underground_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
    
    transmission_df["start_node"] = pd.to_numeric(transmission_df["start_node"], errors="coerce")
    transmission_df["end_node"] = pd.to_numeric(transmission_df["end_node"], errors="coerce")
    
    underground_df["start_node"] = pd.to_numeric(underground_df["start_node"], errors="coerce")
    underground_df["end_node"] = pd.to_numeric(underground_df["end_node"], errors="coerce")
    
    # Set up scenarios directory
    scenarios_dir = os.path.join(BASE, "inputs", "jerry100_hurricane_scenario")
    os.makedirs(scenarios_dir, exist_ok=True)
    
    # Check for existing scenarios
    NUM_SCENARIOS = 1  # Only need one scenario for Jerry
    scenarios_exist, scenarios_path = check_scenarios(NUM_SCENARIOS, scenarios_dir)
    
    print("=== Scenario Generation/Loading (CPU) ===")
    if scenarios_exist:
        print(f"Loading existing scenarios from {scenarios_path}")
        with open(scenarios_path, 'rb') as f:
            scenarios = pickle.load(f)
        print(f"Loaded {len(scenarios)} existing scenarios")
    else:
        print(f"Generating Hurricane Jerry scenario on CPU...")
        scenarios = generate_and_store_scenarios(
            NUM_SCENARIOS,
            nodes_df,
            transmission_df,
            distribution_df,
            underground_df,
            scenarios_dir=scenarios_dir,
            storm_name="JERRY",  # Specify Jerry as the storm to use
            intensity=100 #knots
        )
        print(f"Generated Hurricane Jerry scenario")
    
    print("Using Hurricane Jerry for training - CNN ABLATION STUDY")
    
    # Switch to GPU for training if available
    print("\n=== Training CNN Model (GPU) ===")
    if torch.cuda.is_available():
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        device = torch.device("cuda")
        print("CUDA is available. Training will be performed on GPU")
    else:
        print("CUDA is not available. Training will be performed on CPU")
    
    # Training parameters
    NUM_EPISODES = 500
    
    # Set up checkpoint path for Jerry-specific training with CNN
    checkpoint_dir = "jerry100_checkpoints_cnn_fullstate_revised_ablation"
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "jerry100_cnn_fullstate_revised_ablation.pt")
    
    # Use a local directory for plots to avoid OneDrive permission issues
    plots_dir = "jerry100_plots_cnn_fullstate_revised_ablation"
    os.makedirs(plots_dir, exist_ok=True)
    
    # Train agents with checkpointing
    print("Starting CNN ablation study with Hurricane Jerry scenario (Revised CNN Architecture)...")
    print("Configuration: Revised CNN architecture instead of GNN, Reward clip annealing from 0.1, Rollout length 512, Cosine LR annealing")
    print("GPU Memory Usage: ", torch.cuda.memory_allocated() / 1024**2, "MB")
    training_results = train_agents(
        num_episodes=NUM_EPISODES, 
        scenarios=scenarios,
        performance_threshold=0.7,
        num_tiers=5,
        min_repetitions=1,
        max_repetitions=1,
        checkpoint_path=checkpoint_path,
        checkpoint_frequency=1,
        resume_from_checkpoint=True,
        plots_dir=plots_dir
    )
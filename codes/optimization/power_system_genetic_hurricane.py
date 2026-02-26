"""
power_system_genetic_hurricane

Genetic algorithm optimization for power distribution system restoration.
Uses graph-based partitioning (same as rule-based and RL) for fair comparison.
Includes timing instrumentation (appends to revision_results/training_times.json).

Outputs:
  - jerry100_checkpoints_ga_revision/jerry100_ga_revision.pt
  - jerry100_plots_ga_revision/
  - revision_results/training_times.json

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
from collections import deque, defaultdict
from community import community_louvain
import copy
from typing import List, Dict, Tuple
import risk_simulation as rs
from shapely.geometry import Polygon, Point
import pickle
from sklearn.cluster import SpectralClustering
import time
import json
import math
import argparse
import multiprocessing
from functools import partial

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
sys.path.insert(0, os.path.join(BASE, "codes", "baselines"))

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

# Import partitioning from baselines (same as RL for fair comparison)
from rb_cumulative import (
    check_or_create_partitions,
    check_network_connectivity,
)

# Import GAN module (input_building already on path)
try:
    from gan_hurricane_path_generation import CoordGenerator
except ImportError:
    raise ImportError("Could not import CoordGenerator. Check your file path.")

# Removed RL-specific classes (GNNEncoder, Actor, Critic, PPOBuffer, DecentralizedActor, CentralizedCritic)

# Define genetic algorithm classes and functions
class GeneticOperator:
    """Base class for genetic algorithm operators"""
    
    @staticmethod
    def ordered_crossover(parent1, parent2):
        """
        Ordered Crossover (OX) for permutation problems.
        Takes two parent permutations and creates child permutations.
        
        Args:
            parent1: First parent permutation list
            parent2: Second parent permutation list
        
        Returns:
            child1, child2: Two new permutations
        """
        size = len(parent1)
        
        # Handle special cases of very small permutations
        if size <= 1:
            return parent1.copy(), parent2.copy()
            
        child1 = [None] * size
        child2 = [None] * size
        
        # Select random segment
        start, end = sorted(random.sample(range(size), 2))
        
        # Copy segment from parents to children
        child1[start:end+1] = parent1[start:end+1]
        child2[start:end+1] = parent2[start:end+1]
        
        # Fill remaining positions
        remaining1 = [item for item in parent2 if item not in child1[start:end+1]]
        remaining2 = [item for item in parent1 if item not in child2[start:end+1]]
        
        # Fill positions before segment
        child1[:start] = remaining1[:start]
        child2[:start] = remaining2[:start]
        
        # Fill positions after segment
        child1[end+1:] = remaining1[start:]
        child2[end+1:] = remaining2[start:]
        
        return child1, child2
    
    @staticmethod
    def pmx_crossover(parent1, parent2):
        """
        Partially Mapped Crossover (PMX) for permutation problems.
        
        Args:
            parent1: First parent permutation list
            parent2: Second parent permutation list
            
        Returns:
            child1, child2: Two new permutations
        """
        size = len(parent1)
        
        # Handle special cases of very small permutations
        if size <= 1:
            return parent1.copy(), parent2.copy()
        
        # Initialize children with copies of parents
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        # Select random segment
        start, end = sorted(random.sample(range(size), 2))
        
        # Create mapping between segments
        mapping1 = {parent1[i]: parent2[i] for i in range(start, end+1)}
        mapping2 = {parent2[i]: parent1[i] for i in range(start, end+1)}
        
        # Apply crossover for positions outside the segment
        for i in range(size):
            if i < start or i > end:
                # Apply mapping to child1
                current = child1[i]
                while current in mapping1:
                    current = mapping1[current]
                child1[i] = current
                
                # Apply mapping to child2
                current = child2[i]
                while current in mapping2:
                    current = mapping2[current]
                child2[i] = current
        
        return child1, child2
    
    @staticmethod
    def swap_mutation(individual, mutation_rate=0.1):
        """
        Swap mutation for permutation problems.
        Swaps two random positions with probability mutation_rate.
        
        Args:
            individual: Permutation list to mutate
            mutation_rate: Probability of mutation
            
        Returns:
            Mutated individual
        """
        individual = individual.copy()
        size = len(individual)
        
        # Handle special cases of very small permutations
        if size <= 1:
            return individual
        
        if random.random() < mutation_rate:
            # Select two random positions
            pos1, pos2 = random.sample(range(size), 2)
            
            # Swap elements
            individual[pos1], individual[pos2] = individual[pos2], individual[pos1]
        
        return individual
    
    @staticmethod
    def inversion_mutation(individual, mutation_rate=0.1):
        """
        Inversion mutation for permutation problems.
        Inverts a random segment with probability mutation_rate.
        
        Args:
            individual: Permutation list to mutate
            mutation_rate: Probability of mutation
            
        Returns:
            Mutated individual
        """
        individual = individual.copy()
        size = len(individual)
        
        # Handle special cases of very small permutations
        if size <= 1:
            return individual
        
        if random.random() < mutation_rate and size > 2:
            # Select two random positions
            pos1, pos2 = sorted(random.sample(range(size), 2))
            
            # Invert segment
            individual[pos1:pos2+1] = individual[pos1:pos2+1][::-1]
        
        return individual
    
    @staticmethod
    def tournament_selection(population, fitness_values, tournament_size=3):
        """
        Tournament selection for selecting parents.
        
        Args:
            population: List of individuals
            fitness_values: List of fitness values corresponding to population
            tournament_size: Number of individuals in each tournament
            
        Returns:
            Selected individual
        """
        # Handle cases where population is smaller than tournament_size
        actual_tournament_size = min(tournament_size, len(population))
        if actual_tournament_size <= 0:
            return random.choice(population) if population else None
            
        # Randomly select tournament_size individuals
        tournament_indices = random.sample(range(len(population)), actual_tournament_size)
        
        # Find the individual with the highest fitness
        best_idx = max(tournament_indices, key=lambda idx: fitness_values[idx])
        
        return population[best_idx]
    
    @staticmethod
    def roulette_wheel_selection(population, fitness_values):
        """
        Roulette wheel selection for selecting parents.
        
        Args:
            population: List of individuals
            fitness_values: List of fitness values corresponding to population
            
        Returns:
            Selected individual
        """
        # Handle empty population
        if not population:
            return None
            
        # Handle when only one individual
        if len(population) == 1:
            return population[0]
            
        # Handle negative fitness values by scaling
        min_fitness = min(fitness_values)
        shifted_fitness = fitness_values.copy()
        
        if min_fitness < 0:
            # Shift all fitness values to be positive
            shifted_fitness = [f - min_fitness + 1e-6 for f in fitness_values]
        
        # Calculate total fitness
        total_fitness = sum(shifted_fitness)
        
        if total_fitness <= 0:
            # If all individuals have zero fitness, select randomly
            return random.choice(population)
        
        # Calculate selection probability
        selection_probs = [f / total_fitness for f in shifted_fitness]
        
        # Select an individual based on probabilities
        return population[np.random.choice(len(population), p=selection_probs)]


class GeneticAlgorithm:
    """Genetic Algorithm for a single partition"""
    
    def __init__(self, 
                 damaged_nodes,
                 population_size=50, 
                 crossover_rate=0.8, 
                 mutation_rate=0.1, 
                 num_generations=100, 
                 tournament_size=3,
                 elitism_count=2,
                 initial_mutation_rate=0.4,
                 final_mutation_rate=0.1,
                 nodes_df=None):  # Add nodes_df parameter for prioritized population
        """
        Initialize the genetic algorithm.
        
        Args:
            damaged_nodes: List of damaged node IDs
            population_size: Size of the population
            crossover_rate: Probability of crossover
            mutation_rate: Probability of mutation
            num_generations: Number of generations to run
            tournament_size: Size of tournament for selection
            elitism_count: Number of best individuals to preserve
            initial_mutation_rate: Higher mutation rate for early exploration
            final_mutation_rate: Lower mutation rate for later exploitation
            nodes_df: DataFrame with node information (for prioritized population)
        """
        self.damaged_nodes = damaged_nodes if damaged_nodes else []
        self.population_size = population_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.num_generations = num_generations
        self.tournament_size = tournament_size
        self.elitism_count = elitism_count
        self.initial_mutation_rate = initial_mutation_rate
        self.final_mutation_rate = final_mutation_rate
        self.current_generation = 0
        self.nodes_df = nodes_df  # Store nodes_df for prioritized population
        
        # Initialize with prioritized population if nodes_df is provided
        if self.nodes_df is not None and not self.nodes_df.empty and len(self.damaged_nodes) > 0:
            self.population = self.initialize_prioritized_population()
        else:
            # Initialize population with random permutations of damaged nodes
            self.population = self.initialize_population()
        
        # Initialize with more diverse initial population
        self.initialize_diverse_population()
        
        # Best individual found so far
        self.best_individual = None if not self.population else self.population[0].copy()
        self.best_fitness = float('-inf')
    
    def get_current_mutation_rate(self, generation):
        """
        Calculate the current mutation rate based on the generation.
        Higher in early generations, lower in later generations.
        
        Args:
            generation: Current generation number
            
        Returns:
            Current mutation rate
        """
        # Calculate what percentage of the way through we are (0 to 1)
        progress = min(1.0, generation / (self.num_generations * self.initial_mutation_rate))
        
        # Linear interpolation between initial and final rates
        current_rate = self.initial_mutation_rate - progress * (self.initial_mutation_rate - self.final_mutation_rate)
        
        return current_rate
        
    def initialize_population(self):
        """
        Initialize population with random permutations of damaged nodes.
        
        Returns:
            List of permutations (chromosomes)
        """
        population = []
        
        # Handle case with no damaged nodes
        if not self.damaged_nodes:
            return [[] for _ in range(self.population_size)]
        
        # Generate random permutations
        for _ in range(self.population_size):
            # Create a random permutation of damaged nodes
            permutation = random.sample(self.damaged_nodes, len(self.damaged_nodes))
            population.append(permutation)
        
        return population
        
    def initialize_diverse_population(self):
        """
        Enhance the initial population with more diverse solutions.
        Adds individuals with diverse characteristics to improve exploration.
        """
        if not self.damaged_nodes or len(self.damaged_nodes) <= 1:
            return  # Nothing to diversify for very small problems
            
        # Replace a portion of the population with diverse solutions
        diverse_portion = min(int(self.population_size * 0.3), 10)  # Replace up to 30% or 10 individuals
        
        if diverse_portion <= 0:
            return
            
        # Generate diverse solutions using different strategies
        diverse_solutions = []
        
        # 1. Add some greedy solutions (e.g., sorted by node ID)
        diverse_solutions.append(sorted(self.damaged_nodes))
        
        # 2. Add reversed solution
        diverse_solutions.append(sorted(self.damaged_nodes, reverse=True))
        
        # 3. Add solutions clustered by proximity (if we have more than just IDs)
        # This is a placeholder; in a real system you might cluster by geographic proximity
        mid = len(self.damaged_nodes) // 2
        diverse_solutions.append(self.damaged_nodes[:mid] + self.damaged_nodes[mid:])
        diverse_solutions.append(self.damaged_nodes[mid:] + self.damaged_nodes[:mid])
        
        # 4. Add some highly mutated solutions for exploration
        for _ in range(diverse_portion - len(diverse_solutions)):
            # Start with a random permutation
            solution = random.sample(self.damaged_nodes, len(self.damaged_nodes))
            
            # Apply multiple mutations to create diverse variants
            for _ in range(5):  # Apply 5 mutations to each
                if len(solution) > 1:
                    # Apply inversion mutation with high probability
                    if random.random() < 0.8:
                        pos1, pos2 = sorted(random.sample(range(len(solution)), 2))
                        solution[pos1:pos2+1] = solution[pos1:pos2+1][::-1]
            
            diverse_solutions.append(solution)
        
        # Replace some random individuals in the population with diverse solutions
        if self.population and diverse_solutions:
            replace_indices = random.sample(range(len(self.population)), min(len(diverse_solutions), diverse_portion))
            for i, idx in enumerate(replace_indices):
                if i < len(diverse_solutions):
                    self.population[idx] = diverse_solutions[i]
    
    def initialize_prioritized_population(self):
        """
        Initialize population with the first solution following the priority order:
        1. Substations first
        2. Towers second 
        3. Poles sorted by VoLL impact
        
        Returns:
            List of permutations (chromosomes)
        """
        population = []
        
        # Handle case with no damaged nodes or no nodes_df
        if not self.damaged_nodes or self.nodes_df is None or self.nodes_df.empty:
            return self.initialize_population()
        
        # Create a prioritized solution
        # Filter damaged_nodes that exist in the nodes_df
        valid_damaged_nodes = [node for node in self.damaged_nodes if node in self.nodes_df.index]
        
        if not valid_damaged_nodes:
            return self.initialize_population()
            
        # Create dataframe with only damaged nodes
        damaged_df = self.nodes_df.loc[valid_damaged_nodes].copy()
        
        # Create a priority sequence: substations, towers, poles sorted by VoLL
        # 1. Get substations
        substations = damaged_df[damaged_df['component_type'].str.lower() == 'substation'].index.tolist()
        
        # 2. Get towers
        towers = damaged_df[damaged_df['component_type'].str.lower() == 'tower'].index.tolist()
        
        # 3. Get poles and sort by VoLL
        poles_df = damaged_df[damaged_df['component_type'].str.lower().isin(['pole', 'concrete pole'])]
        # Sort poles by VoLL in descending order
        poles_df = poles_df.sort_values(by='VoLL', ascending=False)
        poles = poles_df.index.tolist()
        
        # 4. Get any other components
        others = [node for node in valid_damaged_nodes 
                 if node not in substations and node not in towers and node not in poles]
        
        # Create prioritized sequence
        prioritized_sequence = substations + towers + poles + others
        
        # Ensure all damaged nodes are included
        missing_nodes = [node for node in self.damaged_nodes if node not in prioritized_sequence]
        prioritized_sequence.extend(missing_nodes)
        
        # Print information about the prioritized sequence
        print(f"Partition prioritized sequence - {len(prioritized_sequence)} components:")
        print(f"- {len(substations)} substations")
        print(f"- {len(towers)} towers")
        print(f"- {len(poles)} poles (sorted by VoLL impact)")
        print(f"- {len(others) + len(missing_nodes)} other components")
        
        # Add the prioritized solution to the population
        population.append(prioritized_sequence)
        
        # Generate rest of the population with random permutations
        for _ in range(self.population_size - len(population)):
            # Create a random permutation of damaged nodes
            permutation = random.sample(self.damaged_nodes, len(self.damaged_nodes))
            population.append(permutation)
        
        return population
    
    def evaluate_population(self, evaluate_func):
        """
        Evaluate fitness of each individual in the population.
        
        Args:
            evaluate_func: Function to evaluate an individual's fitness
            
        Returns:
            List of fitness values
        """
        fitness_values = []
        
        for individual in self.population:
            fitness = evaluate_func(individual)
            fitness_values.append(fitness)
            
            # Update best individual if better
            if fitness > self.best_fitness:
                self.best_fitness = fitness
                self.best_individual = individual.copy()
        
        return fitness_values
    
    def evolve(self, evaluate_func):
        """
        Evolve the population for one generation.
        
        Args:
            evaluate_func: Function to evaluate an individual's fitness
            
        Returns:
            Best individual and its fitness
        """
        # Evaluate current population
        fitness_values = self.evaluate_population(evaluate_func)
        
        # Create new population
        new_population = []
        
        # Elitism: preserve best individuals
        if self.elitism_count > 0:
            elites = []
            elite_indices = sorted(range(len(fitness_values)), 
                                 key=lambda i: fitness_values[i], 
                                 reverse=True)[:self.elitism_count]
            
            for idx in elite_indices:
                elites.append(self.population[idx].copy())
            
            new_population.extend(elites)
        
        # Generate rest of the population
        while len(new_population) < self.population_size:
            # Selection
            parent1 = GeneticOperator.tournament_selection(
                self.population, fitness_values, self.tournament_size)
            parent2 = GeneticOperator.tournament_selection(
                self.population, fitness_values, self.tournament_size)
            
            # Crossover
            if random.random() < self.crossover_rate:
                child1, child2 = GeneticOperator.ordered_crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            
            # Mutation
            child1 = GeneticOperator.swap_mutation(child1, self.mutation_rate)
            child2 = GeneticOperator.inversion_mutation(child2, self.mutation_rate)
            
            # Add to new population
            new_population.append(child1)
            if len(new_population) < self.population_size:
                new_population.append(child2)
        
        # Replace population
        self.population = new_population
        
        # Return best individual from current generation
        best_idx = max(range(len(new_population)), 
                      key=lambda i: evaluate_func(new_population[i]))
        best_fitness = evaluate_func(new_population[best_idx])
        
        # Update best individual if better
        if best_fitness > self.best_fitness:
            self.best_fitness = best_fitness
            self.best_individual = new_population[best_idx].copy()
        
        return self.best_individual, self.best_fitness


class MultiPartitionGA:
    """
    Multi-Partition Genetic Algorithm that evolves repair sequences for each partition.
    """
    def __init__(self, partitions, ga_args=None, nodes_df=None):
        """
        Initialize MultiPartitionGA with partitions.
        
        Args:
            partitions: Dictionary mapping partition_idx to list of nodes in that partition
            ga_args: Dictionary of GA parameters or dictionary mapping partition_idx to parameter dict
            nodes_df: DataFrame with node information (for prioritized population)
        """
        self.partitions = partitions
        self.num_partitions = len(partitions)
        self.nodes_df = nodes_df  # Store nodes_df for creating prioritized populations
        
        # Default GA args
        default_args = {
            'population_size': 50,
            'crossover_rate': 0.8,
            'mutation_rate': 0.1, 
            'num_generations': 100,
            'tournament_size': 3,
            'elitism_count': 2,
            'initial_mutation_rate': 0.4,  # Higher initial mutation rate for exploration
            'final_mutation_rate': 0.1,    # Lower final mutation rate for exploitation
            'exploration_phase': 0.3       # Percentage of generations for exploration phase
        }
        
        # Create partition-specific parameters
        partition_params = {}
        
        # If ga_args is a nested dictionary (partition_idx -> params), use that
        if isinstance(ga_args, dict) and any(isinstance(v, dict) for v in ga_args.values()):
            # Handle case where ga_args contains partition-specific parameters
            for part_idx in self.partitions:
                if part_idx in ga_args:
                    # Create params for this partition
                    part_params = default_args.copy()
                    part_params.update(ga_args[part_idx])
                    partition_params[part_idx] = part_params
                else:
                    # Use global params if none specified for this partition
                    partition_params[part_idx] = default_args.copy()
            
            # Extract global parameters for self properties
            global_params = default_args.copy()
            if 'global' in ga_args:
                global_params.update(ga_args['global'])
        else:
            # Handle case where ga_args contains global parameters only
            global_params = default_args.copy()
            if ga_args:
                global_params.update(ga_args)
                
            # Apply same parameters to all partitions
            for part_idx in self.partitions:
                partition_params[part_idx] = global_params.copy()
        
        # Extract global parameters for class properties
        self.population_size = global_params['population_size']
        self.crossover_rate = global_params['crossover_rate']
        self.mutation_rate = global_params['mutation_rate']
        self.num_generations = global_params['num_generations']
        self.tournament_size = global_params['tournament_size']
        self.elitism_count = global_params['elitism_count']
        self.initial_mutation_rate = global_params.get('initial_mutation_rate', 0.4)
        self.final_mutation_rate = global_params.get('final_mutation_rate', 0.1)
        self.exploration_phase = global_params.get('exploration_phase', 0.3)
        
        # Set default max_steps for simulations
        self.max_steps = 200
        
        # Solution cache to avoid re-evaluating the same solutions
        self.solution_cache = {}
        
        # Flag for parallel evaluation
        self.parallel = False
        self.num_workers = 1
        
        # Create a GA for each partition
        self.partition_gas = {}
        for part_idx, damaged_nodes in self.partitions.items():
            # Use partition-specific parameters
            part_params = partition_params[part_idx]
            
            # Adjust population size based on number of damaged nodes
            nodes_count = len(damaged_nodes)
            if nodes_count <= 2:
                # For very small partitions, use smaller population
                part_params['population_size'] = max(5, part_params['population_size'] // 3)
            elif nodes_count <= 4:
                # For medium partitions, use moderate population
                part_params['population_size'] = max(10, part_params['population_size'] // 2)
            
            # Create GA for this partition
            self.partition_gas[part_idx] = GeneticAlgorithm(
                damaged_nodes=damaged_nodes,
                population_size=part_params['population_size'],
                crossover_rate=part_params['crossover_rate'],
                mutation_rate=part_params['mutation_rate'],
                num_generations=part_params['num_generations'],
                tournament_size=part_params['tournament_size'],
                elitism_count=part_params['elitism_count'],
                initial_mutation_rate=part_params.get('initial_mutation_rate', self.initial_mutation_rate),
                final_mutation_rate=part_params.get('final_mutation_rate', self.final_mutation_rate),
                nodes_df=self.nodes_df
            )
        
        # Tracking variables
        self.best_solution = {}
        self.best_fitness = float('-inf')
        self.fitness_history = []
        
    def _evaluate_individual(self, env, partition_idx, individual, other_partitions_solution):
        """
        Evaluate a single individual in parallel.
        
        Args:
            env: PowerSystemEnvironment instance (should be a copy for thread safety)
            partition_idx: Index of the partition
            individual: The individual to evaluate
            other_partitions_solution: Solutions from other partitions
            
        Returns:
            Fitness value
        """
        # Create solution dictionary with this individual
        solution_dict = other_partitions_solution.copy()
        solution_dict[partition_idx] = individual
        
        # Create cache key
        cache_key = tuple(sorted([
            (part_idx, tuple(perm)) 
            for part_idx, perm in solution_dict.items()
            if perm  # Skip empty permutations
        ]))
        
        # Check if in cache (we'll check this outside too, but double-checking for safety)
        if cache_key in self.solution_cache:
            return self.solution_cache[cache_key]
            
        # Evaluate in environment
        fitness = self.evaluate_combined_solution(env, solution_dict, self.max_steps)
        
        # Update cache (thread-safe as it's just a dict update)
        self.solution_cache[cache_key] = fitness
        
        return fitness
        
    def evaluate_partition_population_parallel(self, env, partition_idx, num_workers=4):
        """
        Evaluate population in parallel using multiprocessing.
        
        Args:
            env: PowerSystemEnvironment instance
            partition_idx: Index of the partition to evaluate
            num_workers: Number of worker processes
            
        Returns:
            List of fitness values
        """
        if partition_idx not in self.partition_gas:
            print(f"Warning: Partition {partition_idx} not found in partition_gas.")
            return []
            
        ga = self.partition_gas[partition_idx]
        
        # Handle case where no damaged nodes in this partition
        if not ga.damaged_nodes or not ga.population:
            return []
            
        # Pre-cache other partitions solutions
        other_partitions_solution = {}
        for p_idx, p_ga in self.partition_gas.items():
            if p_idx != partition_idx and p_ga.best_individual:
                other_partitions_solution[p_idx] = p_ga.best_individual
        
        total_individuals = len(ga.population)
        print(f"Parallel evaluating {total_individuals} individuals with {num_workers} workers")
        
        # First, check what's already in cache to avoid redundant computation
        fitness_values = []
        individuals_to_evaluate = []
        cached_count = 0
        
        for individual in ga.population:
            # Create solution dict and cache key
            solution_dict = other_partitions_solution.copy()
            solution_dict[partition_idx] = individual
            
            cache_key = tuple(sorted([
                (part_idx, tuple(perm)) 
                for part_idx, perm in solution_dict.items()
                if perm
            ]))
            
            if cache_key in self.solution_cache:
                fitness_values.append(self.solution_cache[cache_key])
                cached_count += 1
            else:
                # Need to evaluate this individual
                individuals_to_evaluate.append((len(fitness_values), individual))
                fitness_values.append(None)  # Placeholder
        
        print(f"Cache hits: {cached_count}/{total_individuals} ({cached_count/total_individuals*100:.1f}%)")
        
        if not individuals_to_evaluate:
            print("All individuals were in cache, no parallel evaluation needed")
            return fitness_values
            
        # Create a partial function for parallel evaluation
        eval_func = partial(
            self._evaluate_individual,
            copy.deepcopy(env),  # Create a copy of environment for thread safety
            partition_idx,
            other_partitions_solution=other_partitions_solution
        )
        
        start_time = time.time()
        
        # Use multiprocessing pool to evaluate remaining individuals
        with multiprocessing.Pool(processes=num_workers) as pool:
            # Map individuals to evaluation function
            results = []
            for idx, individual in individuals_to_evaluate:
                result = pool.apply_async(eval_func, (individual,))
                results.append((idx, result))
                
            # Process results as they complete
            completed = 0
            total_to_evaluate = len(individuals_to_evaluate)
            
            for idx, result in results:
                fitness = result.get()  # This will block until the result is ready
                fitness_values[idx] = fitness
                completed += 1
                
                # Update progress
                elapsed = time.time() - start_time
                avg_time = elapsed / completed if completed > 0 else 0
                remaining = (total_to_evaluate - completed) * avg_time
                
                print(f"\rEvaluated {completed}/{total_to_evaluate} individuals "
                      f"[{elapsed:.1f}s elapsed, ~{remaining:.1f}s remaining]", end="", flush=True)
                
        print(f"\nParallel evaluation completed in {time.time() - start_time:.2f}s")
        
        # Update best solution if found
        best_idx = max(range(len(fitness_values)), key=lambda i: fitness_values[i])
        best_fitness = fitness_values[best_idx]
        
        if best_fitness > self.best_fitness:
            self.best_fitness = best_fitness
            
            # Create the best solution
            solution_dict = other_partitions_solution.copy()
            solution_dict[partition_idx] = ga.population[best_idx].copy()
            
            self.best_solution = {
                part_idx: solution_dict[part_idx].copy()
                for part_idx in solution_dict
            }
        
        return fitness_values
        
    def evaluate_partition_population(self, env, partition_idx, evaluate_func=None):
        """
        Evaluate fitness of population for a specific partition using the environment.
        
        Args:
            env: PowerSystemEnvironment instance
            partition_idx: Index of the partition to evaluate
            evaluate_func: Optional custom evaluation function
            
        Returns:
            List of fitness values for the partition's population
        """
        # Use parallel evaluation if enabled
        if self.parallel and self.num_workers > 1:
            return self.evaluate_partition_population_parallel(env, partition_idx, self.num_workers)
        
        # Check if partition exists in our GAs
        if partition_idx not in self.partition_gas:
            print(f"Warning: Partition {partition_idx} not found in partition_gas.")
            return []
            
        ga = self.partition_gas[partition_idx]
        
        # Handle case where no damaged nodes in this partition
        if not ga.damaged_nodes or not ga.population:
            return []
            
        fitness_values = []
        total_individuals = len(ga.population)
        
        # Pre-cache the best solution from other partitions to avoid recomputing
        other_partitions_solution = {}
        for p_idx, p_ga in self.partition_gas.items():
            if p_idx != partition_idx and p_ga.best_individual:
                other_partitions_solution[p_idx] = p_ga.best_individual
        
        # Cache hit/miss counters for diagnostics
        cache_hits = 0
        cache_misses = 0
        
        start_time = time.time()
        for i, individual in enumerate(ga.population):
            # More frequent progress updates
            if i % 2 == 0:  # Update progress every 2 individuals
                elapsed = time.time() - start_time
                avg_time_per_individual = elapsed / (i+1) if i > 0 else 0
                est_remaining = avg_time_per_individual * (total_individuals - i - 1)
                
                # Print more detailed progress
                print(f"\rEvaluating partition {partition_idx} individual {i+1}/{total_individuals} "
                      f"[{elapsed:.1f}s elapsed, ~{est_remaining:.1f}s remaining] "
                      f"Cache: {cache_hits}/{cache_hits+cache_misses} hits", end="", flush=True)
                
            # Create solution dictionary with this individual
            solution_dict = other_partitions_solution.copy()
            solution_dict[partition_idx] = individual
            
            # Determine whether to force evaluation or check cache
            if i == 0:
                # Force evaluation for the first individual
                env_copy = copy.deepcopy(env)  # Create a copy to avoid state contamination
                fitness = self.evaluate_combined_solution(env_copy, solution_dict, self.max_steps)
                cache_misses += 1
            else:
                # Create cache key to check if we've evaluated this before
                cache_key = tuple(sorted([
                    (part_idx, tuple(perm)) 
                    for part_idx, perm in solution_dict.items()
                    if perm  # Skip empty permutations
                ]))
                
                if cache_key in self.solution_cache:
                    fitness = self.solution_cache[cache_key]
                    cache_hits += 1
                else:
                    # Evaluate combined solution
                    if evaluate_func:
                        fitness = evaluate_func(individual)
                    else:
                        env_copy = copy.deepcopy(env)  # Create a copy to avoid state contamination
                        fitness = self.evaluate_combined_solution(env_copy, solution_dict, self.max_steps)
                    cache_misses += 1
            
            fitness_values.append(fitness)
            
            # Update best solution if found
            if fitness > self.best_fitness:
                self.best_fitness = fitness
                self.best_solution = {
                    part_idx: solution_dict[part_idx].copy()
                    for part_idx in solution_dict
                }
        
        # Print final statistics
        final_time = time.time() - start_time
        print(f"\nPartition {partition_idx} evaluation completed in {final_time:.2f}s "
              f"({cache_hits}/{cache_hits+cache_misses} cache hits, "
              f"{cache_hits/(cache_hits+cache_misses)*100:.1f}% hit rate)")
        
        return fitness_values
    
    def co_evolve(self, env, active_partitions=None, early_stopping_generations=5, min_generations=10):
        """
        Run the co-evolutionary process for all partitions.
        
        Args:
            env: PowerSystemEnvironment instance
            active_partitions: List of partition indices to evolve (None=all)
            early_stopping_generations: Stop if no improvement after this many generations
            min_generations: Minimum number of generations to run before early stopping
            
        Returns:
            Best solution found and its fitness
        """
        # If no partitions have damaged components, return empty solution
        if not self.partition_gas:
            print("No partitions have damaged components to repair.")
            return {}, 0.0
        
        # If active_partitions is None, use all partitions
        if active_partitions is None:
            active_partitions = list(self.partition_gas.keys())
        else:
            # Filter to only include partitions that exist
            active_partitions = [p for p in active_partitions if p in self.partition_gas]
            
        print(f"Starting co-evolution with {len(active_partitions)}/{len(self.partition_gas)} active partitions")
        print(f"Global parameters: Population size: {self.population_size}, Generations: {self.num_generations}")
        print(f"Exploration parameters: Initial mutation rate: {self.initial_mutation_rate}, Final mutation rate: {self.final_mutation_rate}")
        
        # Evaluate the initial prioritized solutions
        prioritized_results = self.evaluate_prioritized_solutions(env)
        if prioritized_results:
            prioritized_fitness = prioritized_results['fitness']
            print(f"\nPrioritized solutions fitness: {prioritized_fitness:.2f}")
            print(f"This is our baseline 'heuristic' solution using domain knowledge")
            
            # Initialize best solution with prioritized solution if no other solution exists
            if not self.best_solution:
                self.best_solution = prioritized_results['solution']
                self.best_fitness = prioritized_fitness
        
        # Evaluate random solutions for comparison
        random_results = self.evaluate_random_solutions(env)
        if random_results and prioritized_results:
            random_fitness = random_results['fitness']
            print(f"\nRandom solutions fitness: {random_fitness:.2f}")
            
            # Calculate improvement of prioritized over random
            improvement = ((prioritized_fitness - random_fitness) / abs(random_fitness)) * 100 if random_fitness != 0 else float('inf')
            print(f"Prioritized solution is {improvement:.1f}% better than random solution")
            print(f"Now starting evolutionary optimization to improve further...\n")
        
        # Print partition-specific parameters
        print("\nPartition-specific parameters:")
        for part_idx in active_partitions:
            if part_idx in self.partition_gas:
                ga = self.partition_gas[part_idx]
                dam_nodes = len(ga.damaged_nodes)
                print(f"  Partition {part_idx} ({dam_nodes} nodes): "
                      f"Pop={ga.population_size}, "
                      f"Mut={ga.mutation_rate:.2f}, "
                      f"Tour={ga.tournament_size}")
        print("")
        
        # Variables for early stopping
        generations_without_improvement = 0
        last_best_fitness = float('-inf')
        
        start_time = time.time()
        for generation in range(self.num_generations):
            generation_start = time.time()
            generation_fitness = []
            
            # Evolve each active partition separately
            for part_idx in active_partitions:
                ga = self.partition_gas[part_idx]
                partition_start = time.time()
                print(f"\rProcessing generation {generation+1}/{self.num_generations}, partition {part_idx+1}/{len(active_partitions)}", end="", flush=True)
                
                # Skip partitions with no damaged nodes
                if not ga.damaged_nodes:
                    continue
                    
                # Create a fresh environment for this partition
                fresh_env = copy.deepcopy(env)
                
                # Define evaluation function that uses the environment
                def evaluate_func(individual):
                    solution_dict = {}
                    for p_idx, p_ga in self.partition_gas.items():
                        if p_idx != part_idx and p_ga.best_individual:
                            solution_dict[p_idx] = p_ga.best_individual
                    solution_dict[part_idx] = individual
                    return self.evaluate_combined_solution(fresh_env, solution_dict, self.max_steps)
                
                # Evaluate population
                fitness_values = self.evaluate_partition_population(fresh_env, part_idx, evaluate_func)
                if fitness_values:  # Only add if we got valid fitness values
                    generation_fitness.extend(fitness_values)
                
                # Skip evolution if population is empty or too small
                if len(ga.population) <= 1:
                    continue
                
                # Update current generation for dynamic parameters
                ga.current_generation = generation
                
                # Calculate dynamic mutation rate based on generation
                current_mutation_rate = ga.get_current_mutation_rate(generation)
                
                # Create new population
                new_population = []
                
                # Elitism: preserve best individuals
                if ga.elitism_count > 0 and ga.best_individual:
                    new_population.append(ga.best_individual.copy())
                    # Fill remaining elite slots with copies or first population members
                    for _ in range(ga.elitism_count - 1):
                        if ga.population:
                            new_population.append(ga.population[0].copy())
                
                # Determine selection pressure based on generation
                # Early generations: more roulette wheel (exploration)
                # Later generations: more tournament selection (exploitation)
                roulette_probability = max(0.1, 0.5 - (0.4 * generation / self.num_generations))
                
                # Generate rest of the population
                while len(new_population) < ga.population_size:
                    # Selection with dynamic probability
                    if random.random() < roulette_probability:  # Dynamic probability for roulette wheel
                        parent1 = GeneticOperator.roulette_wheel_selection(
                            ga.population, fitness_values)
                        parent2 = GeneticOperator.roulette_wheel_selection(
                            ga.population, fitness_values)
                    else:  # Tournament selection with dynamic tournament size
                        # Early generations: smaller tournaments
                        # Later generations: larger tournaments
                        effective_tournament_size = max(2, round(ga.tournament_size * (0.5 + 0.5 * generation / self.num_generations)))
                        parent1 = GeneticOperator.tournament_selection(
                            ga.population, fitness_values, effective_tournament_size)
                        parent2 = GeneticOperator.tournament_selection(
                            ga.population, fitness_values, effective_tournament_size)
                    
                    if not parent1 or not parent2:  # Skip if we couldn't select valid parents
                        if ga.population:
                            new_population.append(ga.population[0].copy())
                        continue
                        
                    # Crossover - higher probability in early generations for exploration
                    crossover_prob = ga.crossover_rate
                    if generation < self.num_generations * 0.3:
                        crossover_prob = min(1.0, ga.crossover_rate * 1.2)  # Up to 20% higher in early generations
                    
                    if random.random() < crossover_prob:
                        # Alternate between crossover operators for diversity
                        if random.random() < 0.5:
                            child1, child2 = GeneticOperator.ordered_crossover(parent1, parent2)
                        else:
                            child1, child2 = GeneticOperator.pmx_crossover(parent1, parent2)
                    else:
                        child1, child2 = parent1.copy(), parent2.copy()
                    
                    # Mutation with dynamic rate
                    child1 = GeneticOperator.swap_mutation(child1, current_mutation_rate)
                    child2 = GeneticOperator.inversion_mutation(child2, current_mutation_rate)
                    
                    # Add to new population
                    new_population.append(child1)
                    if len(new_population) < ga.population_size:
                        new_population.append(child2)
                
                # Replace population
                ga.population = new_population
                
                partition_end = time.time()
                partition_time = partition_end - partition_start
                if partition_time > 5.0:  # Only log if partition took more than 5 seconds
                    print(f"\nPartition {part_idx} evolution took {partition_time:.2f} seconds")
                    
                # Print cache statistics
                print(f"Solution cache size: {len(self.solution_cache)} entries")
            
            generation_end = time.time()
            
            # Calculate average fitness for this generation
            avg_fitness = sum(generation_fitness) / len(generation_fitness) if generation_fitness else 0
            self.fitness_history.append((avg_fitness, self.best_fitness))
            
            # Print progress
            gen_time = generation_end - generation_start
            print(f"\nGeneration {generation + 1}/{self.num_generations}, "
                  f"Best Fitness: {self.best_fitness:.2f}, "
                  f"Avg Fitness: {avg_fitness:.2f}, "
                  f"Time: {gen_time:.2f}s, "
                  f"Elapsed: {(generation_end - start_time)/60:.1f}min")
                  
            # Check for improvement
            if self.best_fitness > last_best_fitness:
                print(f"Fitness improved from {last_best_fitness:.2f} to {self.best_fitness:.2f}")
                last_best_fitness = self.best_fitness
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1
                print(f"No improvement for {generations_without_improvement} generations")
                
                # Early stopping but only after minimum number of generations
                if generation >= min_generations - 1 and generations_without_improvement >= early_stopping_generations:
                    print(f"Early stopping after {generation + 1} generations due to no improvement")
                    break
        
        total_time = time.time() - start_time
        print(f"Co-evolution completed in {total_time/60:.2f} minutes")
        return self.best_solution, self.best_fitness

    def evaluate_combined_solution(self, env, solution_dict, max_steps=500):
        """
        Evaluate a combined solution from all partitions using the environment.
        
        Args:
            env: PowerSystemEnvironment instance
            solution_dict: Dictionary mapping partition_idx to permutation
            max_steps: Maximum number of simulation steps to run
            
        Returns:
            Fitness value (negative of cost)
        """
        # Handle empty solution dictionary
        if not solution_dict:
            return 0
            
        # Reset environment
        env.reset()
        
        # Check if there are any damaged components to repair
        if not env.damaged_components:
            return 0
            
        # Create a cache key from the solution
        # We need a hashable representation of the solution dictionary
        cache_key = tuple(sorted([
            (part_idx, tuple(permutation)) 
            for part_idx, permutation in solution_dict.items()
            if permutation  # Skip empty permutations
        ]))
        
        # Check cache first
        if cache_key in self.solution_cache:
            return self.solution_cache[cache_key]
        
        # Initialize tracking variables
        done = False
        episode_reward = 0
        step_count = 0
        
        # Create repair order dicts for each partition
        repair_order = {}
        for part_idx, permutation in solution_dict.items():
            # Skip empty permutations
            if not permutation:
                continue
                
            repair_order[part_idx] = {node: i for i, node in enumerate(permutation)}
        
        # Pre-compute all actions to take
        all_actions = []
        remaining_nodes = {part_idx: list(nodes) for part_idx, nodes in solution_dict.items() 
                         if nodes}  # Start with all nodes per partition
        
        # Keep track of which nodes are still damaged
        damaged_nodes = set(env.damaged_components)
        
        # Simulate repairs until all components are fixed or max steps reached
        while not done and step_count < max_steps and damaged_nodes:
            step_count += 1
            
            # Determine which component to repair from each partition
            actions_per_partition = {}
            
            for part_idx in solution_dict:
                # Skip partitions with empty permutations
                if not solution_dict[part_idx]:
                    continue
                
                # Filter remaining nodes to only those that are still damaged
                part_remaining = [node for node in remaining_nodes.get(part_idx, []) 
                                if node in damaged_nodes]
                
                # Update the remaining nodes for this partition
                remaining_nodes[part_idx] = part_remaining
                
                if part_remaining:
                    # Choose the node with the lowest repair order
                    next_node = min(part_remaining, 
                                   key=lambda node: repair_order[part_idx].get(node, float('inf')))
                    actions_per_partition[part_idx] = next_node
                    # Remove this node from the remaining nodes
                    remaining_nodes[part_idx].remove(next_node)
            
            # If no actions left, we're done
            if not actions_per_partition:
                break
                
            # Take step in environment
            _, rewards_dict, done, _ = env.multi_step(actions_per_partition)
            
            # Update total reward
            step_reward = sum(rewards_dict.values())
            episode_reward += step_reward
            
            # Update damaged nodes list - remove the ones we just repaired
            for node in actions_per_partition.values():
                if node in damaged_nodes:
                    damaged_nodes.remove(node)
        
        # Store result in cache
        self.solution_cache[cache_key] = episode_reward
        
        return episode_reward  # Higher reward means better solution

    def evaluate_prioritized_solutions(self, env):
        """
        Evaluate just the prioritized solutions from each partition to see their performance
        before any evolution.
        
        Args:
            env: PowerSystemEnvironment instance
            
        Returns:
            Dictionary with prioritized solution fitness and repair sequence
        """
        print("\nEvaluating prioritized solutions (before evolution)...")
        
        # Get first solution from each partition (the prioritized one)
        prioritized_solutions = {}
        for part_idx, ga in self.partition_gas.items():
            if ga.population and len(ga.damaged_nodes) > 0:
                # The first solution should be the prioritized one
                prioritized_solutions[part_idx] = ga.population[0]
        
        if not prioritized_solutions:
            print("No prioritized solutions found")
            return None
        
        # Reset environment
        env_copy = copy.deepcopy(env)
        env_copy.reset()
        
        # Evaluate the combined prioritized solution
        fitness = self.evaluate_combined_solution(env_copy, prioritized_solutions, self.max_steps)
        
        # Organize the repair sequence for display
        repair_sequence = []
        for part_idx, solution in prioritized_solutions.items():
            for node in solution:
                repair_sequence.append((part_idx, node))
        
        return {
            'fitness': fitness,
            'solution': prioritized_solutions,
            'repair_sequence': repair_sequence
        }

    def evaluate_random_solutions(self, env):
        """
        Evaluate random solutions from each partition to compare with prioritized solutions.
        
        Args:
            env: PowerSystemEnvironment instance
            
        Returns:
            Dictionary with random solution fitness and repair sequence
        """
        print("\nEvaluating random solutions for comparison...")
        
        # Create random solutions for each partition
        random_solutions = {}
        for part_idx, ga in self.partition_gas.items():
            if ga.damaged_nodes:
                # Create a random permutation of damaged nodes
                random_solutions[part_idx] = random.sample(ga.damaged_nodes, len(ga.damaged_nodes))
        
        if not random_solutions:
            print("No random solutions could be created")
            return None
        
        # Reset environment
        env_copy = copy.deepcopy(env)
        env_copy.reset()
        
        # Evaluate the combined random solution
        fitness = self.evaluate_combined_solution(env_copy, random_solutions, self.max_steps)
        
        # Organize the repair sequence for display
        repair_sequence = []
        for part_idx, solution in random_solutions.items():
            for node in solution:
                repair_sequence.append((part_idx, node))
        
        return {
            'fitness': fitness,
            'solution': random_solutions,
            'repair_sequence': repair_sequence
        }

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
        Convert graph to PyTorch Geometric format with node features and edge indices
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
        # Advance wall-clock by max_repair_time so trajectory time matches cost (cost = old_voll * max_repair_time).
        # Using max(partition_times) can advance less than max_repair_time when partitions are unbalanced, causing
        # saved trajectory to integrate to less than cumulative_cost; use consistent time advance.
        self.current_time += max_repair_time
        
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

def save_checkpoint(checkpoint_path, generation, multi_partition_ga, curriculum, metrics):
    """
    Save a checkpoint of the GA progress.
    
    Args:
        checkpoint_path: Path to save the checkpoint
        generation: Current generation number
        multi_partition_ga: MultiPartitionGA object
        curriculum: CurriculumScheduler object
        metrics: Dictionary of training metrics
    """
    print(f"Saving checkpoint at generation {generation} to {checkpoint_path}")
    
    # Create checkpoint directory if it doesn't exist
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    # Extract best solutions and fitness values
    best_solutions = {}
    best_fitness = {}
    for part_idx, ga in multi_partition_ga.partition_gas.items():
        best_solutions[part_idx] = ga.best_individual
        best_fitness[part_idx] = ga.best_fitness
    
    # Extract curriculum state
    curriculum_state = curriculum.get_state_dict()
    
    # Create checkpoint dictionary
    checkpoint = {
        'generation': generation,
        'best_solutions': best_solutions,
        'best_fitness': best_fitness,
        'curriculum_state': curriculum_state,
        'metrics': metrics,
        'overall_best_solution': multi_partition_ga.best_solution,
        'overall_best_fitness': multi_partition_ga.best_fitness,
        'fitness_history': multi_partition_ga.fitness_history
        }
    
    # Save checkpoint
    torch.save(checkpoint, checkpoint_path)

def load_checkpoint(checkpoint_path, multi_partition_ga, curriculum):
    """
    Load a checkpoint of the GA progress.
    
    Args:
        checkpoint_path: Path to load the checkpoint from
        multi_partition_ga: MultiPartitionGA object to load weights into
        curriculum: CurriculumScheduler object to load state into
        
    Returns:
        Tuple of (generation_number, metrics)
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path)
    
    # Extract generation number
    generation = checkpoint['generation']
    
    # Load best solutions and fitness values
    best_solutions = checkpoint['best_solutions']
    best_fitness = checkpoint['best_fitness']
    
    for part_idx, ga in multi_partition_ga.partition_gas.items():
        if part_idx in best_solutions:
            ga.best_individual = best_solutions[part_idx]
            ga.best_fitness = best_fitness[part_idx]
    
    # Load curriculum state
    curriculum.load_state_dict(checkpoint['curriculum_state'])
    
    # Load overall best solution
    multi_partition_ga.best_solution = checkpoint['overall_best_solution']
    multi_partition_ga.best_fitness = checkpoint['overall_best_fitness']
    multi_partition_ga.fitness_history = checkpoint['fitness_history']
    
    # Load metrics
    metrics = checkpoint.get('metrics', {})
    
    return generation, metrics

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

def run_ga_for_partitions(scenarios, nodes_df, transmission_df, distribution_df, underground_df,
                   population_size=50, crossover_rate=0.8, mutation_rate=0.1, num_generations=100,
                   tournament_size=3, elitism_count=2, shared_fitness=True,
                   performance_threshold=0.7, num_tiers=5, min_repetitions=3, max_repetitions=10,
                   checkpoint_path=None, checkpoint_frequency=10, resume_from_checkpoint=False, 
                   plots_dir="ga_plots"):
    """
    Run genetic algorithm to find optimal repair sequences for partitioned power system.
    
    Args:
        scenarios: List of scenarios to train on
        nodes_df: DataFrame with node information
        transmission_df: DataFrame with transmission line information
        distribution_df: DataFrame with distribution line information
        underground_df: DataFrame with underground line information
        population_size: Size of each partition's population
        crossover_rate: Probability of crossover
        mutation_rate: Probability of mutation
        num_generations: Number of generations to run
        tournament_size: Size of tournament for selection
        elitism_count: Number of best individuals to preserve
        shared_fitness: Whether to use shared fitness across partitions
        performance_threshold: Performance threshold for curriculum advancement
        num_tiers: Number of tiers in the curriculum
        min_repetitions: Minimum repetitions per scenario
        max_repetitions: Maximum repetitions per scenario
        checkpoint_path: Path to save checkpoints
        checkpoint_frequency: How often to save checkpoints (in generations)
        resume_from_checkpoint: Whether to resume from a checkpoint
        plots_dir: Directory to save plots
        
    Returns:
        Dictionary of training metrics
    """
    # Create partitions based on graph partitioning
    G = rs.build_full_network(nodes_df, transmission_df, distribution_df, underground_df)
    is_connected, components_info = check_network_connectivity(G)
    print(f"Network is connected: {is_connected}")
    print(f"Components info: {components_info}")
    
    # Set your desired number of partitions
    NUM_PARTITIONS = 10  # Adjust this parameter as needed

    # Check for existing partitions or create new ones (same as A2C/rule-based for fair comparison)
    node_to_partition = check_or_create_partitions(
        G, num_partitions=NUM_PARTITIONS, partitions_dir=os.path.join(BASE, "inputs", "partitions")
    )
    partitions = node_to_partition
    num_partitions = max(partitions.values()) + 1

    print(f"Network partitioned into {num_partitions} parts (graph-based, same as A2C/rule-based)")
    
    # Create mapping from partition index to nodes
    partition_node_maps = {}
    for part_idx in range(num_partitions):
        partition_node_maps[part_idx] = []

    for node, part_idx in partitions.items():
        partition_node_maps[part_idx].append(node)
    
    # Initialize curriculum scheduler
    curriculum = CurriculumScheduler(
        scenarios=scenarios,
        num_tiers=num_tiers,
        performance_threshold=performance_threshold,
        min_repetitions=min_repetitions,
        max_repetitions=max_repetitions
    )
    
    # Training metrics
    ga_performance_scores = []
    ga_best_fitness_history = []
    ga_avg_fitness_history = []
    cumulative_costs = []
    performance_scores = []
    # Store per-evaluation trajectories for later analysis (times, VoLL, cumulative cost)
    ga_trajectories = []
    
    # Starting generation
    start_generation = 0
    
    # Resume from checkpoint if specified
    if resume_from_checkpoint and checkpoint_path and os.path.exists(checkpoint_path):
        try:
            # We'll initialize the MultiPartitionGA later, so we can't load it yet
            # We'll just set a flag to load after initialization
            load_checkpoint_flag = True
            print(f"Will resume training from checkpoint: {checkpoint_path}")
        except Exception as e:
            print(f"Error preparing to load checkpoint: {e}")
            print("Starting training from scratch")
            load_checkpoint_flag = False
    else:
        load_checkpoint_flag = False
    
    # Create plots directory if it doesn't exist
    os.makedirs(plots_dir, exist_ok=True)

    # Optimization time tracking (this GA run can take a long time)
    optimization_start_time = time.perf_counter()
    
    # Training loop with curriculum learning
    scenario_idx = 0
    while scenario_idx < len(scenarios):
        # Get available scenarios based on curriculum
        available_scenarios = curriculum.get_available_scenarios()
        
        # Log curriculum progress
        progress_info = curriculum.get_curriculum_progress()
        print(f"Tier: {progress_info['current_tier'] + 1}/{progress_info['total_tiers']}")
        
        # Randomly select a scenario from available ones
        scenario = random.choice(available_scenarios)
        scenario_idx = scenarios.index(scenario)
        
        # Determine number of repetitions for this scenario
        repetitions = curriculum.get_repetitions(scenario)
        
        # Track performance across repetitions for this scenario
        scenario_performances = []
        
        for rep in range(repetitions):
            rep_start_time = time.perf_counter()
            # Create environment for this scenario
            env = PowerSystemEnvironment(
                nodes_df=nodes_df,
                transmission_df=transmission_df,
                distribution_df=distribution_df,
                underground_df=underground_df,
                scenario=scenario
            )
            state = env.reset()
            
            # Get damaged components from the scenario
            damaged_components = env.damaged_components
            print(f"Number of damaged components: {len(damaged_components)}")
            
            if not damaged_components:
                print("Warning: No damaged components found in the scenario.")
                print("Nothing to optimize. Exiting.")
                sys.exit(0)
            
            # Create partitions using graph-based assignment (same as A2C/rule-based for fair comparison)
            partitions = defaultdict(list)
            for node in damaged_components:
                part_idx = node_to_partition.get(node, node % NUM_PARTITIONS)
                partitions[part_idx].append(node)
            
            # Check if any partitions were created
            if not partitions:
                print("Warning: No partitions were created. Nothing to optimize. Exiting.")
                sys.exit(0)
                
            print(f"Created {len(partitions)} partitions:")
            for part_idx, nodes in partitions.items():
                print(f"Partition {part_idx}: {len(nodes)} damaged nodes")
            
            # Create multi-partition GA
            
            # Create partition-specific parameters based on number of damaged nodes in each partition
            part_specific_params = {}
            for part_idx, nodes in partitions.items():
                # Create parameters based on partition size
                nodes_count = len(nodes)
                
                # Base all parameters on global settings
                part_params = {
                    'population_size': population_size,
                    'num_generations': num_generations,
                    'crossover_rate': crossover_rate,
                    'mutation_rate': mutation_rate,
                    'tournament_size': tournament_size,
                    'elitism_count': elitism_count,
                    'initial_mutation_rate': min(0.5, mutation_rate * 2.0),  # Start with higher mutation rate
                    'final_mutation_rate': mutation_rate                     # End with base mutation rate
                }
                
                # Adjust mutation rates based on partition size
                if nodes_count >= 4:
                    part_params['mutation_rate'] = min(0.3, mutation_rate * 1.2)  # Increase mutation for diversity
                    part_params['initial_mutation_rate'] = min(0.6, mutation_rate * 2.5)  # Even higher initial rate
                
                # Adjust tournament size based on partition size
                if nodes_count <= 2:
                    part_params['tournament_size'] = max(2, tournament_size - 1)
                elif nodes_count >= 5:
                    part_params['tournament_size'] = min(7, tournament_size + 1)
                
                part_specific_params[part_idx] = part_params
            
            # Add global parameters
            part_specific_params['global'] = {
                'population_size': population_size,
                'num_generations': num_generations,
                'crossover_rate': crossover_rate,
                'mutation_rate': mutation_rate,
                'tournament_size': tournament_size,
                'elitism_count': elitism_count,
                'initial_mutation_rate': min(0.5, mutation_rate * 2.0),
                'final_mutation_rate': mutation_rate,
                'exploration_phase': 0.3  # Early 30% of generations focus on exploration
            }
            
            # Create multi-partition GA
            multi_ga = MultiPartitionGA(
                partitions=partitions,
                ga_args=part_specific_params,
                nodes_df=nodes_df
            )
            
            # Print info about prioritized initialization
            print("\nUsing prioritized population initialization:")
            print("- Substations will be repaired first")
            print("- Towers will be repaired second")
            print("- Poles will be repaired third, prioritized by VoLL impact")
            print("This prioritized solution is seeded into the initial population for each partition\n")
            
            # Store max_steps for use during evaluation
            multi_ga.max_steps = 200
            
            # Enable parallel processing if requested
            if args.parallel:
                multi_ga.parallel = True
                multi_ga.num_workers = num_workers
                print(f"Parallel processing enabled with {num_workers} workers")
            
            # Run GA optimization
            print("\nRunning GA optimization...")
            start_time = time.time()
            best_solution, best_fitness = multi_ga.co_evolve(
                env, 
                active_partitions=active_partitions,
                early_stopping_generations=args.early_stopping,
                min_generations=args.min_generations
            )
            end_time = time.time()
            
            # Print optimization results
            print("\nGA Optimization Results:")
            print(f"Best Fitness: {best_fitness}")
            print(f"Optimization Time: {end_time - start_time:.2f} seconds")
            
            # Run best solution to get final metrics and record trajectory
            env.reset()  # Reset environment
            
            # Convert best solution into a sequence of actions
            repair_sequence = []
            for part_idx, solution in best_solution.items():
                for node in solution:
                    repair_sequence.append((part_idx, node))
            
            # Simulate the repair sequence
            total_reward = 0
            cumulative_cost = 0
            done = False
            # Trajectory recording: time, VoLL rate, per-step cost
            times = [env.current_time]
            voll_rates = [env.current_voll_rate]
            step_costs = []
            
            # Execute repairs in rounds (one from each partition per round)
            while repair_sequence and not done:
                actions_per_partition = {}
                for part_idx, node in repair_sequence[:num_partitions]:
                    if node in env.damaged_components:
                        actions_per_partition[part_idx] = node
                
                # Execute the multi-step
                _, rewards, done, info = env.multi_step(actions_per_partition)
                
                # Update metrics
                total_reward += sum(rewards.values())
                step_cost = info.get('total_step_cost', 0)
                cumulative_cost += step_cost
                step_costs.append(step_cost)
                times.append(env.current_time)
                voll_rates.append(env.current_voll_rate)
                
                # Remove executed actions from sequence
                repair_sequence = [
                    (part_idx, node) for part_idx, node in repair_sequence 
                    if node in env.damaged_components
                ]
            
            # Build cumulative cost trajectory starting from 0 for consistency
            if step_costs:
                cum_cost_traj = [0.0]
                running = 0.0
                for c in step_costs:
                    running += c
                    cum_cost_traj.append(running)
            else:
                cum_cost_traj = [0.0]
            
            # Calculate performance metrics
            final_voll_rate = env.current_voll_rate
            voll_reduction = env.current_voll_rate - final_voll_rate
            voll_reduction_percentage = voll_reduction / env.current_voll_rate if env.current_voll_rate > 0 else 0

            # Calculate theoretical worst cost
            max_possible_time = sum(env.restoration_times.values())
            theoretical_worst_cost = env.current_voll_rate * max_possible_time

            # Calculate performance score
            normalized_cost = cumulative_cost / theoretical_worst_cost if theoretical_worst_cost > 0 else 0
            performance_score = 1 - normalized_cost

            # Verify trajectory and cost match (integral of VoLL over time = sum of step costs)
            if len(times) >= 2 and step_costs:
                integral_left = sum(voll_rates[i] * (times[i + 1] - times[i]) for i in range(len(times) - 1))
                if abs(integral_left - cumulative_cost) > 0.01 * max(cumulative_cost, 1):
                    print(f"  WARNING: trajectory integral {integral_left:.2e} != cumulative_cost {cumulative_cost:.2e}")
            # Store metrics (save list copies so references are not reused)
            ga_performance_scores.append(performance_score)
            cumulative_costs.append(cumulative_cost)
            performance_scores.append(performance_score)
            ga_trajectories.append({
                'scenario_idx': scenario_idx,
                'rep': rep,
                'times': list(times),
                'voll_rates': list(voll_rates),
                'cum_cost': list(cum_cost_traj),
                'total_cost': cumulative_cost,
            })

            # Extract fitness history for plotting
            for avg_fitness, best_fitness in multi_ga.fitness_history:
                ga_avg_fitness_history.append(avg_fitness)
                ga_best_fitness_history.append(best_fitness)
            
            # Print metrics
            print(f"Scenario {scenario_idx}, Rep {rep+1}/{repetitions} - "
                  f"Final Reward: {total_reward:.2f}, "
                  f"Cumulative Cost: {cumulative_cost:.2f}, "
                  f"Performance Score: {performance_score:.2%}")

            # Plot fitness history
            plot_ga_fitness_evolution(
                ga_avg_fitness_history, ga_best_fitness_history, 
                rep + 1, plots_dir
            )
            
            # Update curriculum with performance
            curriculum.update_performance(scenario_idx, performance_score)
            
            # Save checkpoint
            if checkpoint_path and (rep + 1) % checkpoint_frequency == 0:
                metrics = {
                    'ga_performance_scores': ga_performance_scores,
                    'ga_best_fitness_history': ga_best_fitness_history,
                    'ga_avg_fitness_history': ga_avg_fitness_history,
                    'cumulative_costs': cumulative_costs,
                    'performance_scores': performance_scores,
                    'ga_trajectories': ga_trajectories,
                }
                save_checkpoint(checkpoint_path, num_generations, multi_ga, curriculum, metrics)
            
            # Check if we should advance to the next tier
            if curriculum.should_advance_tier():
                print(f"CURRICULUM ADVANCED TO TIER {curriculum.current_tier + 1}/{curriculum.num_tiers}")

            # Timing report (per repetition + total elapsed)
            rep_elapsed_s = time.perf_counter() - rep_start_time
            total_elapsed_s = time.perf_counter() - optimization_start_time
            print(
                f"[Timing] Rep elapsed: {rep_elapsed_s/60.0:.2f} min | "
                f"Total elapsed: {total_elapsed_s/3600.0:.2f} h"
            )
            
        # Move to next scenario
        scenario_idx += 1
    
    # Save final checkpoint
    print("Training complete. Saving final checkpoint...")
    metrics = {
        'ga_performance_scores': ga_performance_scores,
        'ga_best_fitness_history': ga_best_fitness_history,
        'ga_avg_fitness_history': ga_avg_fitness_history,
        'cumulative_costs': cumulative_costs,
        'performance_scores': performance_scores,
        # Last-known trajectories for best solutions evaluated
        'ga_trajectories': ga_trajectories,
    }
    save_checkpoint(checkpoint_path, num_generations, multi_ga, curriculum, metrics)
    
    total_elapsed_s = time.perf_counter() - optimization_start_time
    return {
        'ga_performance_scores': ga_performance_scores,
        'ga_best_fitness_history': ga_best_fitness_history,
        'ga_avg_fitness_history': ga_avg_fitness_history,
        'cumulative_costs': cumulative_costs,
        'performance_scores': performance_scores,
        'total_elapsed_s': total_elapsed_s,
        'num_repetitions': num_repetitions,
        'num_generations': num_generations,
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
    Check if scenarios exist in the specified directory and load them.
    
    Args:
        num_scenarios: Number of scenarios to check for
        scenarios_dir: Directory to check
        
    Returns:
        List of scenario objects if they exist, otherwise empty list
    """
    scenarios_path = os.path.join(scenarios_dir, f"scenarios_{num_scenarios}.pkl")
    intermediate_path = os.path.join(scenarios_dir, f"scenarios_{num_scenarios}_intermediate.pkl")
    
    # Check for final scenarios file
    if os.path.exists(scenarios_path):
        print(f"Loading existing scenarios from {scenarios_path}")
        with open(scenarios_path, 'rb') as f:
            scenarios = pickle.load(f)
        print(f"Loaded {len(scenarios)} existing scenarios")
        return scenarios
    
    # Check for intermediate scenarios file
    if os.path.exists(intermediate_path):
        print(f"Loading intermediate scenarios from {intermediate_path}")
        with open(intermediate_path, 'rb') as f:
            scenarios = pickle.load(f)
        print(f"Loaded {len(scenarios)} intermediate scenarios")
        return scenarios
    
    print(f"No existing scenarios found for num_scenarios={num_scenarios}")
    return []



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

def plot_training_progress(episode_num, all_episode_rewards, actor_losses=None, critic_losses=None, repetition_num=None, plots_dir="jerry85_plots"):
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

def plot_losses_per_episode(actor_losses, critic_losses, plots_dir="jerry85_plots"):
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

def plot_ga_fitness_evolution(avg_fitness_history, best_fitness_history, repetition_num=None, plots_dir="ga_plots"):
    """
    Plot the evolution of average and best fitness over generations.
    
    Args:
        avg_fitness_history: List of average fitness values for each generation
        best_fitness_history: List of best fitness values for each generation
        repetition_num: Current repetition number (optional)
        plots_dir: Directory to save plots
    """
    plt.figure(figsize=(12, 6))
    
    # Plot average fitness
    plt.plot(avg_fitness_history, label="Average Fitness", color="blue", alpha=0.7)
    
    # Plot best fitness
    plt.plot(best_fitness_history, label="Best Fitness", color="red", linewidth=2)
    
    # Add title and labels
    if repetition_num is not None:
        plt.title(f"Genetic Algorithm Fitness Evolution (Repetition {repetition_num})")
    else:
        plt.title("Genetic Algorithm Fitness Evolution")
    
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    
    # Save figure
    os.makedirs(plots_dir, exist_ok=True)
    if repetition_num is not None:
        save_path = os.path.join(plots_dir, f"ga_fitness_evolution_rep_{repetition_num}.png")
    else:
        save_path = os.path.join(plots_dir, "ga_fitness_evolution.png")
    
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Saved fitness evolution plot to {save_path}")


def plot_ga_partition_fitness(partition_fitness_dict, plots_dir="ga_plots"):
    """
    Plot the best fitness found for each partition.
    
    Args:
        partition_fitness_dict: Dictionary mapping partition indices to best fitness values
        plots_dir: Directory to save plots
    """
    plt.figure(figsize=(12, 6))
    
    # Extract partition indices and fitness values
    partitions = list(partition_fitness_dict.keys())
    fitness_values = [partition_fitness_dict[p] for p in partitions]
    
    # Create bar plot
    plt.bar(partitions, fitness_values, color="skyblue")
    
    # Add title and labels
    plt.title("Best Fitness by Partition")
    plt.xlabel("Partition Index")
    plt.ylabel("Best Fitness")
    plt.grid(True, linestyle="--", alpha=0.3, axis="y")
    
    # Set x-axis ticks to integer values
    plt.xticks(partitions)
    
    # Save figure
    os.makedirs(plots_dir, exist_ok=True)
    save_path = os.path.join(plots_dir, "ga_partition_fitness.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Saved partition fitness plot to {save_path}")


def plot_damage_vs_optimization(scenario_damages, scenario_costs, plots_dir="ga_plots"):
    """
    Plot the relationship between number of damaged components and optimization performance.
    
    Args:
        scenario_damages: List of number of damaged components for each scenario
        scenario_costs: List of optimized costs for each scenario
        plots_dir: Directory to save plots
    """
    plt.figure(figsize=(10, 6))
    
    # Create scatter plot
    plt.scatter(scenario_damages, scenario_costs, color="green", alpha=0.7)
    
    # Add best fit line
    if len(scenario_damages) > 1:
        z = np.polyfit(scenario_damages, scenario_costs, 1)
        p = np.poly1d(z)
        plt.plot(scenario_damages, p(scenario_damages), "r--", alpha=0.7)
    
    # Add title and labels
    plt.title("Optimization Performance vs. Damage Complexity")
    plt.xlabel("Number of Damaged Components")
    plt.ylabel("Optimized Cost")
    plt.grid(True, linestyle="--", alpha=0.5)
    
    # Save figure
    os.makedirs(plots_dir, exist_ok=True)
    save_path = os.path.join(plots_dir, "damage_vs_optimization.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Saved damage vs. optimization plot to {save_path}")


def compare_with_baseline(ga_costs, baseline_costs, scenario_indices, plots_dir="ga_plots"):
    """
    Compare GA performance with baseline heuristic performance.
    
    Args:
        ga_costs: List of costs achieved by GA
        baseline_costs: List of costs achieved by baseline heuristic
        scenario_indices: List of scenario indices
        plots_dir: Directory to save plots
    """
    plt.figure(figsize=(12, 6))
    
    # Calculate improvement percentage
    improvements = [(baseline - ga) / baseline * 100 for baseline, ga in zip(baseline_costs, ga_costs)]
    
    # Create bar plot
    x = np.arange(len(scenario_indices))
    width = 0.35
    
    plt.bar(x - width/2, ga_costs, width, label="GA", color="blue")
    plt.bar(x + width/2, baseline_costs, width, label="Baseline", color="orange")
    
    # Add improvement percentage as text
    for i, imp in enumerate(improvements):
        plt.text(i, max(ga_costs[i], baseline_costs[i]) * 1.05, 
                f"{imp:.1f}%", ha="center", fontsize=8)
    
    # Add title and labels
    plt.title("GA vs. Baseline Performance")
    plt.xlabel("Scenario")
    plt.ylabel("Cost")
    plt.xticks(x, scenario_indices)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3, axis="y")
    
    # Save figure
    os.makedirs(plots_dir, exist_ok=True)
    save_path = os.path.join(plots_dir, "ga_vs_baseline.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Saved GA vs. baseline plot to {save_path}")
    
    # Also create a summary statistics plot
    plt.figure(figsize=(8, 5))
    
    # Calculate summary statistics
    avg_ga = np.mean(ga_costs)
    avg_baseline = np.mean(baseline_costs)
    avg_improvement = np.mean(improvements)
    
    # Create summary bar plot
    plt.bar(["GA", "Baseline"], [avg_ga, avg_baseline], color=["blue", "orange"])
    
    # Add average improvement text
    plt.text(0.5, (avg_ga + avg_baseline)/2, 
            f"Avg. Improvement: {avg_improvement:.1f}%", 
            ha="center", fontsize=10, bbox=dict(facecolor="white", alpha=0.7))
    
    # Add title and labels
    plt.title("Average Performance Comparison")
    plt.ylabel("Average Cost")
    plt.grid(True, linestyle="--", alpha=0.3, axis="y")
    
    # Save figure
    save_path = os.path.join(plots_dir, "ga_vs_baseline_summary.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Saved average performance comparison plot to {save_path}")

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description='Genetic algorithm for power system optimization')
    
    # Add arguments
    parser.add_argument('--population_size', type=int, default=25,
                        help='Population size for genetic algorithm')
    parser.add_argument('--num_generations', type=int, default=25,
                        help='Number of generations for genetic algorithm')
    parser.add_argument('--crossover_rate', type=float, default=0.85,
                        help='Crossover rate for genetic algorithm')
    parser.add_argument('--mutation_rate', type=float, default=0.25,
                        help='Mutation rate for genetic algorithm')
    parser.add_argument('--tournament_size', type=int, default=5,
                        help='Tournament size for selection')
    parser.add_argument('--elitism_count', type=int, default=2,
                        help='Number of top individuals to preserve in each generation')
    parser.add_argument('--num_partitions', type=int, default=10,
                        help='Number of partitions for the power system')
    parser.add_argument('--seed', type=int, default=42, 
                        help='Random seed for reproducibility')
    # New argument for max_steps to limit simulation length
    parser.add_argument('--max_steps', type=int, default=300,
                        help='Maximum number of steps for each simulation')
    # New argument for active partitions
    parser.add_argument('--active_partitions', type=str, default=None,
                        help='Comma-separated list of partition indices to evolve (e.g., "0,1,2")')
    # New argument for early stopping
    parser.add_argument('--early_stopping', type=int, default=5,
                        help='Stop if no improvement after this many generations')
    # New argument for minimum generations before early stopping
    parser.add_argument('--min_generations', type=int, default=10,
                        help='Minimum number of generations to run before early stopping can activate')
    # New argument for parallel evaluation
    parser.add_argument('--parallel', action='store_true',
                        help='Enable parallel evaluation of individuals')
    parser.add_argument('--num_workers', type=int, default=None,
                        help='Number of parallel workers (default: number of CPU cores - 1)')
    # New argument for initial exploration phase mutation rate
    parser.add_argument('--initial_mutation_rate', type=float, default=0.5,
                        help='Initial mutation rate for exploration phase')
    # New argument for final exploitation phase mutation rate
    parser.add_argument('--final_mutation_rate', type=float, default=0.25,
                        help='Final mutation rate for exploitation phase')
    # New argument for exploration phase duration
    parser.add_argument('--exploration_phase', type=float, default=0.3,
                        help='Fraction of generations dedicated to exploration phase (0-1)')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Process active_partitions argument
    active_partitions = None
    if args.active_partitions:
        try:
            active_partitions = [int(x.strip()) for x in args.active_partitions.split(',')]
            print(f"Active partitions: {active_partitions}")
        except ValueError:
            print("Error parsing active_partitions, using all partitions")
            active_partitions = None
            
    # Set number of workers for parallel processing
    if args.parallel:
        num_workers = args.num_workers if args.num_workers else max(1, multiprocessing.cpu_count() - 1)
        print(f"Using parallel evaluation with {num_workers} workers")
    else:
        num_workers = 1
    
    # Directories for plots and checkpoints
    PLOTS_DIR = "jerry85_plots_ga"
    CHECKPOINTS_DIR = "jerry85_checkpoints_ga"
    
    # Create directories if they don't exist
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    
    # Fixed parameters
    NUM_SCENARIOS = 1  # Just using 1 scenario (Hurricane Jerry)
    STORM_NAME = "JERRY"  # Using Hurricane Jerry
    STORM_INTENSITY = 100  # 100 knots (match A2C / jerry100 scenario)
    NUM_PARTITIONS = args.num_partitions
    MAX_STEPS = args.max_steps
    
    # Optimization parameters
    POPULATION_SIZE = args.population_size
    NUM_GENERATIONS = args.num_generations
    CROSSOVER_RATE = args.crossover_rate
    MUTATION_RATE = args.mutation_rate
    TOURNAMENT_SIZE = args.tournament_size
    ELITISM_COUNT = args.elitism_count
    
    # Print parameters
    print("\nGenetic Algorithm Parameters:")
    print(f"Population Size: {POPULATION_SIZE}")
    print(f"Number of Generations: {NUM_GENERATIONS}")
    print(f"Crossover Rate: {CROSSOVER_RATE}")
    print(f"Mutation Rate: {MUTATION_RATE}")
    print(f"Tournament Size: {TOURNAMENT_SIZE}")
    print(f"Elitism Count: {ELITISM_COUNT}")
    print(f"Number of Partitions: {NUM_PARTITIONS}")
    print(f"Max Simulation Steps: {MAX_STEPS}")
    print(f"Random Seed: {args.seed}\n")
    
    print("Loading power system data...")
    
    # Load node and line data
    nodes_df = pd.read_csv(final_nodes_path)
    distribution_df = pd.read_csv(final_dist_path)
    
    transmission_df = pd.read_csv(transmission_lines_csv)
    underground_df = pd.read_csv(underground_distribution_lines_csv)
    
    # Rename columns in transmission and underground dataframes
    transmission_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
    underground_df.rename(columns={'Start Node': 'start_node', 'End Node': 'end_node'}, inplace=True)
    
    # Convert node IDs to numeric
    transmission_df["start_node"] = pd.to_numeric(transmission_df["start_node"], errors="coerce")
    transmission_df["end_node"] = pd.to_numeric(transmission_df["end_node"], errors="coerce")
    
    underground_df["start_node"] = pd.to_numeric(underground_df["start_node"], errors="coerce")
    underground_df["end_node"] = pd.to_numeric(underground_df["end_node"], errors="coerce")
    
    # Set up scenarios directory - use the same directory as A2C version
    scenarios_dir = os.path.join(BASE, "inputs", "jerry100_hurricane_scenario")
    os.makedirs(scenarios_dir, exist_ok=True)
    
    # Check for existing Jerry scenario
    NUM_SCENARIOS = 1  # Only need one scenario for Jerry
    scenarios_path = os.path.join(scenarios_dir, f"scenarios_{NUM_SCENARIOS}.pkl")
    
    print("=== Scenario Loading (CPU) ===")
    if os.path.exists(scenarios_path):
        print(f"Loading Hurricane Jerry scenario from {scenarios_path}")
        with open(scenarios_path, 'rb') as f:
            scenarios = pickle.load(f)
        print(f"Loaded Hurricane Jerry scenario")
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
            intensity=100  # knots (match A2C training)
        )
        print(f"Generated Hurricane Jerry scenario")
    
    print("Using Hurricane Jerry for optimization")
    
    # Set up checkpoint path (fixed name for post_processing compatibility)
    checkpoint_dir = "jerry100_checkpoints_ga_revision"
    os.makedirs(checkpoint_dir, exist_ok=True)
    run_tag = time.strftime("%Y%m%d_%H%M%S")
    checkpoint_path = os.path.join(checkpoint_dir, "jerry100_ga_revision.pt")
    
    # Create plots directory (same as main GA)
    plots_dir = "jerry100_plots_ga_revision"
    os.makedirs(plots_dir, exist_ok=True)
    
    print(f"Starting Genetic Algorithm optimization with Hurricane Jerry scenario...")
    
    # Run genetic algorithm on the Jerry scenario
    metrics = run_ga_for_partitions(
        scenarios=scenarios,
        nodes_df=nodes_df,
        transmission_df=transmission_df,
        distribution_df=distribution_df,
        underground_df=underground_df,
        population_size=POPULATION_SIZE,
        crossover_rate=CROSSOVER_RATE,
        mutation_rate=MUTATION_RATE,
        num_generations=NUM_GENERATIONS,
        tournament_size=TOURNAMENT_SIZE,
        elitism_count=ELITISM_COUNT,
        performance_threshold=0.7,  # Same as A2C version
        num_tiers=5,                # Same as A2C version
        min_repetitions=1,          # Same as A2C version
        max_repetitions=1,          # Same as A2C version
        checkpoint_path=checkpoint_path,
        checkpoint_frequency=10,
        resume_from_checkpoint=False,
        plots_dir=plots_dir
    )
    
    print("Optimization complete!")
    
    # Append timing to shared JSON for extraction
    def _append_timing_record(script_name, run_tag, num_episodes, total_elapsed_s):
        os.makedirs("revision_results", exist_ok=True)
        path = os.path.join("revision_results", "training_times.json")
        records = []
        if os.path.isfile(path):
            with open(path, "r") as f:
                records = json.load(f)
        records.append({
            "script": script_name,
            "run_tag": run_tag,
            "num_episodes": num_episodes,
            "total_elapsed_s": total_elapsed_s,
            "total_elapsed_h": round(total_elapsed_s / 3600.0, 2),
            "total_elapsed_min": round(total_elapsed_s / 60.0, 2),
        })
        with open(path, "w") as f:
            json.dump(records, f, indent=2)
    _append_timing_record(
        script_name="power_system_genetic_hurricane",
        run_tag=run_tag,
        num_episodes=metrics.get("num_repetitions", 1) * metrics.get("num_generations", 100),
        total_elapsed_s=metrics.get("total_elapsed_s", 0),
    )
    
    # Print summary statistics
    avg_performance = np.mean(metrics["performance_scores"])
    avg_cost = np.mean(metrics["cumulative_costs"])
    
    print(f"Average Performance Score: {avg_performance:.2%}")
    print(f"Average Cumulative Cost: {avg_cost:.2f}")
    
    print(f"Results and plots saved to {plots_dir}")
    print(f"Final checkpoint saved to {checkpoint_path}")
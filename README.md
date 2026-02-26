# MAGNN: Multi-Agent Graph Neural Network for Power Distribution System Recovery

This repository implements **MAGNN**, a multi-agent reinforcement learning framework for optimizing post-hurricane power distribution system restoration.

**The framework integrates:**

- **Multi-Agent Reinforcement Learning (MARL)** with partition-based coordination
- **Graph Neural Networks (GNNs)** for topology-aware state encoding
- **Centralized Training with Decentralized Execution (CTDE)**
- **Advantage Actor–Critic (A2C)** and **Proximal Policy Optimization (PPO)**

The model is evaluated on a real-world-scale distribution network (>16,000 nodes) of Galveston Island, TX, demonstrating significant reductions in cumulative outage cost and faster recovery compared to rule-based and genetic algorithm baselines.

---

This repository provides the code and data for **"A Graph Neural Network–based Multi-agent Reinforcement Learning Model for Efficient Power Distribution System Recovery After Hurricanes"**, submitted to *Reliability Engineering and System Safety*.

**Authors:** Kamiar Khayambashi, Md Abul Hasnat, Negin Alemazkoor  
**Affiliations:**  
- Department of Civil and Environmental Engineering, University of Virginia, Charlottesville, VA 22904, USA  
- Department of Electrical Engineering and Computer Science, University of Wyoming, Laramie, WY 82071, USA  

---

## Overview

The approach combines hurricane hazard modeling (historical HURDAT2 tracks, Holland wind model) with damage and restoration simulation (fragility curves, stochastic repair times). The case study uses a synthetic hurricane scenario combining the track of Hurricane Jerry (1989) with the landfall intensity of Hurricane Alicia (1983) on the Galveston Island power network (IN-CORE project PRJ-3550).

---

## Repository Structure

```
github/
├── inputs/                          # Raw and processed input data
│   ├── Data/                        # Hurricane tracks
│   │   ├── HURDAT2_Atlantic.csv     # Raw HURDAT2 Atlantic tracks (from NOAA)
│   │   ├── filtered_hurdat2_for_GAN.npz
│   │   └── filtered_hurdat2_dataframe.csv
│   ├── Galveston Power System Data/ # INCORE node/line data
│   ├── Galveston City Shapefile/
│   ├── Galveston Shapefiles/
│   ├── Harris County Shapefiles/
│   ├── tl_2024_us_state/            # US mainland boundary
│   ├── partitions/                  # Graph partitions (auto-created; e.g. partitions_10.pkl)
│   ├── jerry100_hurricane_scenario/ # Hurricane Jerry scenario (created when training/eval runs)
│   │   └── scenarios_1.pkl
│   ├── us_mainland_border_coords.csv
│   └── regression_for_holland_model.xlsx
│
├── codes/
│   ├── hurricane_data/        # Hurricane data processing
│   ├── input_building/        # Data prep, scenario generation, GIS
│   ├── core_modules/          # restoration_functions, damage_functions
│   ├── training/              # RL training (A2C, PPO)
│   ├── baselines/             # Rule-based baselines (not training)
│   ├── optimization/          # Genetic algorithm
│   └── post_processing/       # Evaluation
│
├── requirements.txt
└── README.md
```

All scripts use paths **relative to the repository root** (`BASE`). Partitions and scenarios are generated under `inputs/partitions/` and `inputs/jerry100_hurricane_scenario/` on first run if not present.

---

## Running the Code

All paths are **relative to the repository root** (`github/`). Run scripts from the repository root or ensure your working directory is set appropriately. For example:

```bash
cd github
python codes/training/power_system_rl_single_hurricane_a2c_gnn_fullstate.py
python codes/baselines/rb_component.py          # or rb_landuse, rb_partitions, rb_cumulative, rb_global
python codes/optimization/power_system_genetic_hurricane.py
```

Expected directory structure:
- `inputs/` — Galveston Power System Data, Data (HURDAT2, filtered npz), shapefiles, partitions, regression_for_holland_model.xlsx
- `inputs/partitions/` — Graph partitions (auto-created by Kernighan-Lin if missing)
- `inputs/jerry100_hurricane_scenario/` — Hurricane Jerry scenario (auto-generated on first training/eval run)
- `codes/` — Python scripts
- Checkpoint and scenario outputs (e.g. `jerry100_checkpoints_a2c_ablation_fullstate/`) are written to the repository root

---

## Dependencies

Python 3.8+. Install with:

```bash
pip install -r requirements.txt
```

Main packages: PyTorch, PyTorch Geometric, NumPy, Pandas, SciPy, Matplotlib, Geopandas, Shapely, NetworkX.

---

## Workflow

Input preparation, scenario generation, and training are logically ordered. Scripts create partitions and scenarios under `inputs/` when absent.

### 1. Input Preparation

- **Hurricane data:** Run `hurricane_data/hurricanes_data_cleaning_filtering.py` (requires `HURDAT2_Atlantic.csv` in `inputs/Data/`). Produces `filtered_hurdat2_for_GAN.npz`.
- **Power system:** INCORE node/line data. `input_building/demand_voll_processing.py` assigns demand and VoLL.
- **GIS:** `node_data_to_shp.py`, `power_lines_csv_shp.py` for shapefile conversion.

### 2. Scenario Generation

- Hurricane tracks come from the filtered HURDAT2 npz (e.g., Jerry). The training scripts use `extract_storm_coordinates()` to load a named storm from the npz.
- Damage is applied via fragility curves; restoration times sampled from lognormal distributions.
- `input_building/gan_hurricane_path_generation.py` is an optional experiment for GAN-generated tracks; the main workflow uses historical paths.

### 3. Training

- **MAGNN-A2C (GNN):** `training/power_system_rl_single_hurricane_a2c_gnn_fullstate.py`
- **MAGNN-PPO:** `training/power_system_rl_single_hurricane_ppo_fullstate.py`
- **MAGNN-PPO-Replay:** `training/power_system_rl_single_hurricane_ppo_replay_fullstate.py`
- **Encoder ablations:** MLP (`power_system_rl_single_hurricane_a2c_mlp_fullstate.py`) and CNN (`power_system_rl_single_hurricane_a2c_cnn_fullstate.py`)
- **Rule-based baselines:** `baselines/rb_component.py`, `rb_landuse.py`, `rb_partitions.py`, `rb_cumulative.py`, `rb_global.py`
- **Genetic algorithm:** `optimization/power_system_genetic_hurricane.py`

### 4. Evaluation

Evaluation scripts load precomputed scenarios (e.g., from `generate_and_store_scenarios` with suitable `num_scenarios` and output path). Run after training to produce checkpoints.

- `post_processing/a2c_method_fullstate_evaluation_generic.py` — MAGNN-A2C (GNN)
- `post_processing/ppo_method_fullstate_evaluation_generic.py` — Evaluate MAGNN-PPO
- `post_processing/ppo_replay_method_fullstate_evaluation_generic.py` — Evaluate MAGNN-PPO-Replay
- `post_processing/a2c_mlp_method_fullstate_evaluation_generic.py` — Evaluate MAMLP-A2C (encoder ablation)
- `post_processing/a2c_cnn_method_fullstate_evaluation_generic.py` — Evaluate MACNN-A2C (encoder ablation)

---

## Data

Power system data are from the IN-CORE platform (designSafe-CI, project PRJ-3550) [Darestani et al., 2022]. Hurricane tracks are from the NOAA HURDAT2 database. See the paper for full references.

---

## Key Metrics

- **AURC (Area Under Restoration Curve):** Normalized fraction of load served over a fixed horizon (e.g., 720 h); higher is better.
- **Unserved energy (GWh):** Integrated unserved demand over the restoration period; lower is better.
- **t80:** Time (hours) to restore 80% of load; lower is better.
- **VoLL (Value of Lost Load):** Economic cost of unserved energy by customer type; used in the RL reward and GA objective.

---

## Citation

If you use this code or data, please cite:

```bibtex
@article{khayambashi2025magnn,
  title={A Graph Neural Network–based Multi-agent Reinforcement Learning Model for Efficient Power Distribution System Recovery After Hurricanes},
  author={Khayambashi, Kamiar and Hasnat, Md Abul and Alemazkoor, Negin},
  journal={Reliability Engineering and System Safety},
  year={2025},
  note={Under review}
}
```

Khayambashi, K., Hasnat, M. A., & Alemazkoor, N. (2025). A Graph Neural Network–based Multi-agent Reinforcement Learning Model for Efficient Power Distribution System Recovery After Hurricanes. *Reliability Engineering and System Safety* (under review).

---

## License

This code is released under the MIT License. See [LICENSE](LICENSE). Data from INCORE and HURDAT2 are subject to their respective source terms.

# Multi-Agent Reinforcement Learning for Traffic Control in SUMO

This project implements and compares 6 state-of-the-art multi-agent reinforcement learning algorithms for traffic signal control in SUMO (Simulation of Urban MObility).

## Algorithms Implemented

1. **MAPPO** - Multi-Agent Proximal Policy Optimization (Best for coordination)
2. **GNN+RL** - Graph Neural Network + Reinforcement Learning (Best for large road networks)
3. **MADDPG** - Multi-Agent Deep Deterministic Policy Gradient (Strong multi-agent coordination)
4. **QMIX** - Q-value Mixing (Good cooperative learning)
5. **A2C** - Advantage Actor-Critic (Moderate performance)
6. **DQN** - Deep Q-Network (Basic RL approach)

## Features

- ✅ Full integration with SUMO using TraCI
- ✅ Support for `double.sumocfg` network configuration
- ✅ Comprehensive metrics tracking (waiting time, queue length, throughput, delay)
- ✅ 5 essential visualization graphs
- ✅ Traffic simulation visualization
- ✅ Vehicle movement tracking

## Installation

```bash
pip install -r requirements.txt
```

**Note:** For full SUMO integration, you need to install SUMO separately:
- Download from: https://www.eclipse.org/sumo/
- Ensure `sumo` and `sumo-gui` are in your PATH
- Install Python TraCI: `pip install traci sumolib`

## Quick Start

### Option 1: Run Complete Project (Recommended)

```bash
# Train all models, compare, and generate visualizations
python run_project.py --sumo_cfg Agents/double.sumocfg --mock False --steps 2000
```

### Option 2: Step-by-Step

#### 1. Train All Models

```bash
python scripts/train_all_models.py --sumo_cfg Agents/double.sumocfg --mock False --steps 2000 --n_agents 2
```

#### 2. Compare Algorithms

```bash
python scripts/compare_algos.py --sumo_cfg Agents/double.sumocfg --mock False --steps 1000 --n_agents 2
```

#### 3. Generate Visualizations

```bash
# Generate all metric graphs
python scripts/plot_all_metrics.py --metrics_path results/compare/compare_metrics.npz

# Visualize traffic simulation
python scripts/visualize_traffic.py --sumo_cfg Agents/double.sumocfg
```

### Mock Mode (Without SUMO)

If SUMO is not installed, you can still test the algorithms in mock mode:

```bash
python run_project.py --mock True --steps 1000
```

## Generated Graphs

The project automatically generates 5 essential graphs:

1. **Training Reward vs Episodes** - Shows how each RL model improves during training
2. **Average Waiting Time by Algorithm** - Compares waiting time reduction across algorithms
3. **Average Queue Length by Algorithm** - Shows reduction in vehicle queues
4. **Traffic Throughput by Algorithm** - Number of vehicles that pass intersections
5. **Average Vehicle Delay by Algorithm** - Average vehicle delay comparison

All graphs are saved in `results/compare/` directory.

## Project Structure

```
SUMO_PROJECT/
├── Agents/
│   ├── double.sumocfg          # Main SUMO configuration
│   └── double.net.xml          # Road network
├── src/
│   ├── agents/
│   │   ├── mappo.py            # MAPPO implementation
│   │   ├── gnn_rl.py           # GNN+RL implementation
│   │   ├── maddpg.py           # MADDPG implementation
│   │   ├── qmix.py             # QMIX implementation
│   │   ├── a2c.py              # A2C implementation
│   │   └── dqn.py              # DQN implementation
│   ├── envs/
│   │   └── sumo_env.py         # SUMO environment wrapper
│   └── utils/
│       └── logger.py           # Metrics logging
├── scripts/
│   ├── train_all_models.py     # Train all 6 models
│   ├── compare_algos.py        # Compare algorithms
│   ├── plot_all_metrics.py     # Generate all graphs
│   └── visualize_traffic.py    # Traffic visualization
├── results/
│   ├── training/               # Training results
│   ├── compare/                # Comparison metrics and graphs
│   └── visualizations/         # Traffic simulation visualizations
└── run_project.py              # Main entry point
```

## Metrics Tracked

The environment tracks the following metrics:

- **Waiting Time**: Total time vehicles spend waiting at intersections
- **Queue Length**: Number of vehicles queued at intersections
- **Throughput**: Number of vehicles that successfully pass through intersections
- **Vehicle Delay**: Additional time beyond expected travel time
- **Episode Rewards**: Cumulative reward per training episode

## Visualization Screenshots

The project generates:

1. **Traffic Simulation Screenshots** - Visual representation of intersections, traffic signals, and vehicle movement
2. **Traffic Signal Coordination** - Shows multiple intersections with coordinated signal phases
3. **Training Process Visualizations** - Reward curves and convergence graphs
4. **Traffic State Visualization** - Vehicle density maps and queue length visualizations

## Usage Examples

### Train a Single Model

```bash
python src/train.py --sumo_cfg Agents/double.sumocfg --mock False --n_agents 2 --steps 2000
```

### Compare Specific Models

Edit `scripts/compare_algos.py` to select specific algorithms, or use:

```bash
python scripts/compare_algos.py --sumo_cfg Agents/double.sumocfg --mock False --steps 1000
```

### Generate Custom Visualizations

```python
from scripts.plot_all_metrics import plot_all_metrics
plot_all_metrics()
```

## Results

After running the complete project, you'll find:

- **Training results**: `results/training/` - Model checkpoints and training metrics
- **Comparison metrics**: `results/compare/compare_metrics.npz` - All algorithm metrics
- **Graphs**: `results/compare/*.png` - All 5 visualization graphs
- **Traffic visualizations**: `results/visualizations/` - Simulation screenshots

## Notes

- The `double.sumocfg` configuration is used by default for the double intersection scenario
- Vehicle movements are tracked and visualized in real-time during simulation
- All models are trained with the same environment settings for fair comparison
- Mock mode allows testing without SUMO installation but uses synthetic data

## Citation

If you use this code, please cite the relevant papers for each algorithm:
- MAPPO: "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"
- MADDPG: "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"
- QMIX: "QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning"
- GNN+RL: Various papers on Graph Neural Networks for traffic control

## License

This project is provided as-is for research and educational purposes.

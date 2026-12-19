# Autonomous Warehouse Pickup and Delivery Using Deep Reinforcement Learning

**Author:** Jake See  
**Course:** MSCS-435 Advanced Machine Learning  
**Date:** December 2026

## Project Overview

This project investigates the application of deep reinforcement
learning to autonomous warehouse navigation and package delivery.

A Deep Q-Network (DQN) agent learns to navigate a simulated warehouse,
avoid obstacles, collect a package, and deliver it to a designated
destination.

The warehouse environment was implemented using Gymnasium, and the DQN
algorithm was implemented using PyTorch without relying on a prebuilt
reinforcement learning algorithm.

## Warehouse Environment

- 6 × 6 grid with fixed obstacles representing warehouse shelves
- Four discrete actions: up, right, down, and left
- Automatic package pickup and delivery
- Maximum episode length of 100 steps
- Seven-dimensional observation space containing the robot,
  package, and destination coordinates, and a carrying indicator

### Reward Function

| Event | Reward |
|---|---:|
| Successful delivery | +20 |
| Package pickup | +5 |
| Ordinary movement | -0.1 |
| Invalid movement or collision | -1 |

## DQN Implementation

The Q-network consists of seven input features, two fully connected
hidden layers of 128 neurons each with ReLU activation, and four
output Q-values.

The implementation includes:

- Epsilon-greedy action selection
- Experience replay
- Online and target networks
- Bellman target calculation
- Smooth L1 loss
- Adam optimization
- Periodic target network synchronization
- Model checkpointing

Breadth-first search (BFS) is implemented independently as a
shortest-path benchmark.

## Experimental Results

Two experiments were conducted:

1. **Fixed configuration:** 500 training episodes with fixed robot,
   package, and destination positions.
2. **Randomized configurations:** 5,000 training episodes with
   randomized robot, package, and destination positions.

The first experiment served as a proof of concept to verify that the DQN agent could learn to successfully complete a pickup-and-delivery task. The second experiment tested whether the agent could generalize to previously unseen task configurations rather than simply learning a single fixed route.

### Training Results

| Metric | Fixed | Randomized |
|---|---:|---:|
| Training episodes | 500 | 5,000 |
| Overall training success rate | 96.40% | 93.64% |
| Success rate over final 100 episodes | 98.00% | 100.00% |

### Learning Curves

The delivery success rate improved throughout training in both
experiments, with the randomized experiment requiring more episodes
to achieve consistently successful deliveries.

| Fixed Configuration | Randomized Configurations |
|---|---|
| ![Fixed success rate](results/fixed/training_success.png) | ![Randomized success rate](results/randomized/training_success.png) |

Additional training reward and delivery efficiency graphs are available
in the [fixed](results/fixed/) and [randomized](results/randomized/)
results folders.

### Greedy Evaluation Results

| Metric | Fixed | Randomized |
|---|---:|---:|
| Evaluation episodes | 1 | 200 |
| Success rate | 100% | 88.50% |
| Average reward | 24.20 | 17.54 |
| Average successful delivery steps | 10 | 9.40 |

The randomized agent was evaluated on 200 distinct initial task
configurations not encountered during training.

### Path Optimality

BFS was used to calculate the optimal delivery length for each
individual randomized evaluation task.

Among the 177 successful deliveries:

| Metric | Result |
|---|---:|
| Average BFS-optimal steps | 9.37 |
| Average DQN delivery steps | 9.40 |
| Optimal delivery rate | 98.31% |
| Average excess steps | 0.03 |
| Average path efficiency | 99.68% |

Path optimality metrics exclude unsuccessful deliveries.

## Demonstrations

### Fixed Configuration

![Fixed delivery](results/fixed/delivery_demo.gif)

### Randomized Configuration

![Randomized delivery](results/randomized/delivery_demo_1.gif)

## Installation

Clone the repository and install the dependencies.

```bash
git clone https://github.com/jake-see/autonomous-warehouse-dqn.git
cd autonomous-warehouse-dqn

python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

## Usage

Run all commands from the repository root.

### Training

Train the randomized DQN agent:

```bash
python train.py
```

Training saves the model checkpoint and episode statistics.
The current training script uses randomized task configurations.
The original fixed-task training implementation can be found in
[Git commit `ebd0b17`](https://github.com/jake-see/autonomous-warehouse-dqn/tree/ebd0b17).

Retraining overwrites the corresponding saved training outputs.

### Evaluation

Evaluate the existing trained models using a greedy policy:

```bash
# Evaluate the fixed-task model
python evaluate.py

# Evaluate the randomized model on 200 unseen task configurations
python evaluate_random.py
```

### Training Graphs

Generate training curves and summary statistics:

```bash
python plot_results.py fixed
python plot_results.py randomized
```

### Delivery Animations

Generate the fixed-task demonstration:

```bash
python visualize.py
```

Generate the randomized-task demonstrations:

```bash
for i in 1 2 3; do
    python visualize.py "results/randomized/evaluation_trajectory_${i}.npy"
done
```

## Project Structure

| File | Description |
|---|---|
| `warehouse_env.py` | Custom Gymnasium environment |
| `dqn.py` | Q-network, action selection, and replay buffer |
| `train.py` | DQN training and optimization |
| `evaluate.py` | Fixed-task evaluation |
| `evaluate_random.py` | Randomized-task evaluation |
| `bfs.py` | Shortest-path benchmark |
| `plot_results.py` | Training statistics and graphs |
| `visualize.py` | Animated delivery visualizations |
| `test_env.py` | Environment testing |
| `requirements.txt` | Project dependencies |
| `results/` | Model checkpoints and experimental outputs |

### Experimental Outputs

The trained model checkpoints, training statistics, evaluation
summaries, learning curves, and delivery animations are stored in:

- [results/fixed/](results/fixed/) — Fixed-task experiment
- [results/randomized/](results/randomized/) — Randomized-task experiment

## Limitations and Future Work

- Randomized obstacle layouts
- Improved reliability on unseen task configurations
- Larger warehouse environments
- Multiple robots and packages
- Dynamic obstacles and more realistic movement constraints

## AI Usage Disclosure

OpenAI's ChatGPT was used to assist with reinforcement learning
concepts, code development and debugging, experimental analysis,
and preparation of project documentation.
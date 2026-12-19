
import torch
import numpy as np

from warehouse_env import WarehouseEnv
from dqn import QNetwork, select_action

"""
Evaluate the trained DQN using a greedy policy (epsilon = 0).

Evaluation metrics:
 - Successful delivery: whether the agent completed the task.
 - Total reward: cumulative reward received throughout the episode.
 - Total steps: number of actions taken to complete or end the episode.
 - Truncated: whether the episode ended due to the step limit.
Save the agent's trajectory for visualization.
"""

env = WarehouseEnv()

# Load trained model
model = QNetwork()
model.load_state_dict(
    torch.load("results/fixed/warehouse_dqn.pth", map_location="cpu", weights_only=True) # restoring learned parameters from saved checkpoint
)
model.eval()

# Initialize episode
obs, info = env.reset()
done = False
total_reward = 0

# Record observations for visualization
trajectory = [obs.copy()] # record trajectory - every observation throughout the episode, including initial state

# Evaluate greedy policy
while not done:

    action = select_action(model, obs, epsilon=0.0)

    obs, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    trajectory.append(obs.copy())

    done = terminated or truncated

    print(
        f"Step: {info['steps']:3d} | "
        f"Position: {env.agent_pos} | "
        f"Carrying: {env.carrying_package} | "
        f"Reward: {reward:.1f}"
    )

# Evaluation summary
print("\n--- Evaluation Results ---")
print(f"Successful delivery: {terminated}")
print(f"Total reward: {total_reward:.2f}")
print(f"Total steps: {info['steps']}")
print(f"Truncated: {truncated}")

# Save trajectory for visualization
np.save("results/fixed/evaluation_trajectory.npy", np.array(trajectory))

env.close()

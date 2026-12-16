import torch
import numpy as np

from warehouse_env import WarehouseEnv
from dqn import QNetwork, select_action
from bfs import optimal_delivery_length

"""
run: python -u evaluate_random.py | tee results/randomized/evaluation_summary.txt
"""

## load model and training configurations
env = WarehouseEnv(randomize=True)

model = QNetwork()
model.load_state_dict(
    torch.load(
        "results/randomized/warehouse_dqn.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

data = np.load("results/randomized/training_results.npz")


seen_configurations = set(
    map(tuple, data["configurations"]) # convert training configurations into a set so we can efficiently check whether a newly generated task was encountered during training
)

demo_count = 0 # number of demonstrations to visualize with GIFs

## Evaluation loop
num_episodes = 200

rewards = []
successes = []
steps = []
evaluation_configurations = set()
optimal_steps = []

env.reset(seed=123)

while len(successes) < num_episodes:

    obs, info = env.reset()

    configuration = tuple(obs[:6])

    # Skip configurations encountered during training or evaluation
    if (
        configuration in seen_configurations
        or configuration in evaluation_configurations
    ):
        continue

    evaluation_configurations.add(configuration)
    optimal_steps.append(optimal_delivery_length(env)) # calculate before robot starts moving, because BFS needs the robot's intial position

    total_reward = 0
    done = False

    trajectory = [obs.copy()]

    while not done:

        action = select_action(model, obs, epsilon=0.0) # use same trained network across all 200 new tasks, without updating parameters

        obs, reward, terminated, truncated, info = env.step(action)

        trajectory.append(obs.copy()) # save observation

        total_reward += reward
        done = terminated or truncated

    # Save the first three successful delivery trajectories
    if terminated and demo_count < 3:
        demo_count += 1

        np.save(
            f"results/randomized/evaluation_trajectory_{demo_count}.npy", # save observations
            np.array(trajectory)
        )

    rewards.append(total_reward)
    successes.append(int(terminated))
    steps.append(info["steps"])


## report evaluation metrics
rewards = np.array(rewards)
successes = np.array(successes)
steps = np.array(steps)

print("\n--- Randomized Evaluation Results ---")
print(f"Evaluation episodes: {num_episodes}")
print(f"Successful deliveries: {np.sum(successes)}")
print(f"Success rate: {np.mean(successes):.2%}")
print(f"Average reward: {np.mean(rewards):.2f}")
print(f"Average steps per episode: {np.mean(steps):.2f}")

if np.any(successes == 1):
    print(f"Average delivery steps: {np.mean(steps[successes == 1]):.2f}")

## calculate path optimality metrics
optimal_steps = np.array(optimal_steps)

successful = successes == 1

if np.any(successful):

    actual = steps[successful]
    optimal = optimal_steps[successful]

    print("\n--- Path Optimality Results ---")
    print(f"Average optimal steps: {np.mean(optimal):.2f}")
    print(f"Optimal delivery rate: {np.mean(actual == optimal):.2%}")
    print(f"Average excess steps: {np.mean(actual - optimal):.2f}")
    print(f"Average path efficiency: {np.mean(optimal / actual):.2%}")

env.close()
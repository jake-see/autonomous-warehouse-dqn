"""
For reading TRAINING results (training_results.npz)

Analyze training results by calculating overall performance metrics and tracking learning progression across episodes.
Generate and save plots for episode rewards, delivery success rate, and delivery efficiency to evaluate the agent's learning performance.

Training metrics:
 - Success rate: proportion of episodes with successful deliveries.
 - Average episode reward: mean cumulative reward across episodes.
 - Maximum episode reward: highest cumulative reward achieved.
 - Average steps per episode: mean episode length, including failures.
 - Shortest delivery: minimum steps taken to successfully deliver.
 - Average steps per delivery: mean steps across successful deliveries.

Run:
randomized:
python -u plot_results.py randomized | tee results/randomized/training_summary.txt

fixed:
python -u plot_results.py fixed | tee results/fixed/training_summary.txt
"""
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

experiment = sys.argv[1] if len(sys.argv) > 1 else "fixed"

output_dir = Path("results") / experiment

data = np.load(output_dir / "training_results.npz")

rewards = data["rewards"]
successes = data["successes"]
steps = data["steps"]


## calculate summary statistics
num_episodes = len(rewards)
successful_steps = steps[successes == 1] # using Boolean indexing to exclude failed deliveries when calculating delivery efficiency

print("\n--- Overall Training Results ---")
print(f"Total episodes: {num_episodes}")
print(f"Successful deliveries: {np.sum(successes)}")
print(f"Success rate: {np.mean(successes):.2%}")
print(f"Average episode reward: {np.mean(rewards):.2f}")
print(f"Maximum episode reward: {np.max(rewards):.2f}")
print(f"Average steps per episode: {np.mean(steps):.2f}")

if len(successful_steps) > 0:
    print(f"Shortest delivery: {np.min(successful_steps)} steps")
    print(f"Average steps per delivery: {np.mean(successful_steps):.2f}")


## calculate performance throughout training

# break training into groups of 50 episodes
window = 50

print("\n--- Training Progression ---")

for start in range(0, num_episodes, window):
    end = min(start + window, num_episodes)

    r = rewards[start:end]
    s = successes[start:end]
    t = steps[start:end]

    avg_steps = np.mean(t[s == 1]) if np.any(s == 1) else np.nan

    print(
        f"Episodes {start + 1:3d}-{end:3d} | "
        f"Avg reward: {np.mean(r):7.2f} | "
        f"Success rate: {np.mean(s):6.1%} | "
        f"Avg delivery steps: {avg_steps:.2f}"
    )

## Generate learning curves
def moving_average(values, window=20):
    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


episodes = np.arange(1, num_episodes + 1)
window = 100 if experiment == "randomized" else 20
smoothed_episodes = episodes[window - 1:]

# Episode rewards
plt.figure()
plt.plot(episodes, rewards, alpha=0.25, label="Episode reward")
plt.plot(smoothed_episodes, moving_average(rewards, window),
         label="Moving average")
if experiment == "fixed":
    plt.axhline(24.2, linestyle="--", label="Optimal reward")
plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("DQN Training Rewards")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "training_rewards.png", dpi=300)

# Delivery success rate
plt.figure()
plt.plot(smoothed_episodes,
         moving_average(successes, window) * 100)
plt.xlabel("Episode")
plt.ylabel("Success rate (%)")
plt.title("Delivery Success Rate")
plt.ylim(0, 105)
plt.tight_layout()
plt.savefig(output_dir / "training_success.png", dpi=300)

# Delivery efficiency
plt.figure()
plt.scatter(episodes[successes == 1], successful_steps,
            alpha=0.3, s=10, label="Successful deliveries")
if experiment == "fixed":
    plt.axhline(10, linestyle="--", label="Optimal delivery")
plt.xlabel("Episode")
plt.ylabel("Steps per successful delivery")
plt.title("Delivery Efficiency")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "training_efficiency.png", dpi=300)

plt.show()
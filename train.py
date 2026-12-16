import torch
import torch.nn as nn
import numpy as np
import random
from pathlib import Path

from warehouse_env import WarehouseEnv
from dqn import QNetwork, ReplayBuffer, select_action

"""
run: time python -u train.py | tee randomized_training_log.txt
"""

torch.set_num_threads(1) # CPU optimization. small NN, so this reduces overhead of multithreaded computation.

# reproducibility
seed = 42

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

env = WarehouseEnv(randomize=True) # if randomize=True, every call to env.reset() generates new delivery task

### initialize network
online_network = QNetwork() # predicts the Q-value of the action taken (output Q-values of current state)
target_network = QNetwork() # estimates the best future value from the resulting state (output Q-values for next state)

# copy network parameters
target_network.load_state_dict(online_network.state_dict())  # state_dict() retrieves the network parameters. load_state_dict() copies those parameters into another network.

# evaluation mode
target_network.eval() # doesn't disable gradients by itself though. we have to use torch.no_grad() when calculating targets.

# optimizer
optimizer = torch.optim.Adam( # update online network's parameters through backpropagation. we do NOT give it target network's parameters.
    online_network.parameters(), 
    lr=0.001
)

buffer = ReplayBuffer()

def optimize_model(batch_size=64, gamma=0.99): # discount factor is 0.99, so considerable importance on future rewards

    if len(buffer) < batch_size:
        return None

    batch = buffer.sample(batch_size)

    obs, actions, rewards, next_obs, terminated = zip(*batch) # zip(*batch) separates the sampled transitions into their respective components. (e.g all the obs elements together, all actions together, etc.)

    ## convert batch into tensors (our batch size is 64)
    obs = torch.tensor(np.array(obs), dtype=torch.float32) # (64, 7)
    actions = torch.tensor(actions, dtype=torch.long) # (64,)
    rewards = torch.tensor(rewards, dtype=torch.float32) # (64,)
    next_obs = torch.tensor(np.array(next_obs), dtype=torch.float32) # (64, 7)
    terminated = torch.tensor(terminated, dtype=torch.float32) # (64,)

    ## calculate predicted Q-values
    q_values = online_network(obs) # q-value represents the expected total discount reward from taking an action in a state and following a policy afterward (i.e. long term benefit of action)

    # grab the one Q-value corresponding to the action that was taken (we have 4 Q-values overall for 4 actions). 
    predicted_q = q_values.gather(
        1, actions.unsqueeze(1) # use unsqueeze() & squeeze() to adjust tensor dimensions for gather()s
    ).squeeze(1) # after this, mathematically we've obtained our predictions: Q_theta(s,a)

    ## calculate Bellman targets
    #
    with torch.no_grad(): # torch.no_grad() prevents gradients from flowing through the target network.
      
        ## picking highest predicted Q-value for each next state
        # target_network(next_obs) computes all four Q-values for each next state.
        # .max(dim=1).values extracts the highest Q-value for each next state.
        next_q = target_network(next_obs).max(dim=1).values

        ## bellman target equation 
        # use equation to calculate bellman target, which is the revised Q-value for particular state-action pair (s,a).
        # bellman target is calculated using Q-values from target network (next_q). It's the learning target for our neural network (Q-values in online network should approach this)
        targets = rewards + gamma * (1 - terminated) * next_q # (1 - terminated) eliminates future rewards for terminal states.

    ## Calculate loss and update network
    # calculate loss between current Q-value and bellman target
    loss = nn.functional.smooth_l1_loss(predicted_q, targets) # Huber loss instead of MSE because it's less sensitive to large prediction errors & is commonly used in DQN

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()

## define training hyperparameters
num_episodes = 5000

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.999

target_update_frequency = 250
total_steps = 0

episode_rewards = []
episode_successes = []
episode_steps = []
training_configurations = []

## training loop
for episode in range(num_episodes):

    obs, info = env.reset(seed=seed if episode == 0 else None) # only seed first episode so we get a reproducible sequence of different configurations. if same seed every time, then same configuration every time, defeating purpose of randomization.
    training_configurations.append(obs[:6].copy()) # record training configurations. first six observation features represent the starting pos, package pos, and destination pos. useful to exclude training configurations from evaluation.
    assert len(training_configurations) == episode + 1 

    total_reward = 0
    done = False

    while not done:

        action = select_action(online_network, obs, epsilon)

        next_obs, reward, terminated, truncated, info = env.step(action)

        buffer.push(obs, action, reward, next_obs, terminated)

        optimize_model()

        obs = next_obs
        total_reward += reward
        total_steps += 1

        done = terminated or truncated

        # Synchronize target network
        if total_steps % target_update_frequency == 0: 
            target_network.load_state_dict( # copy the improved online network's parameters into target network
                online_network.state_dict()
            )

    # Record episode statistics
    episode_rewards.append(total_reward)
    episode_successes.append(int(terminated))
    episode_steps.append(info["steps"])

    # Reduce exploration
    epsilon = max(epsilon_min, epsilon * epsilon_decay) # gradually reduce exploration as training progresses. retain minimuim of 5% throughout training.

    if (episode + 1) % 100 == 0:
        print(
            f"Episode: {episode + 1}/{num_episodes}, "
            f"Avg reward: {np.mean(episode_rewards[-100:]):.2f}, "
            f"Success rate: {np.mean(episode_successes[-100:]):.1%}, "
            f"Epsilon: {epsilon:.3f}"
        )


# Verify that every training configuration was recorded
assert len(training_configurations) == num_episodes

## save trained model and results
output_dir = Path("results/randomized")
output_dir.mkdir(parents=True, exist_ok=True)

torch.save(
    online_network.state_dict(),
    output_dir / "warehouse_dqn.pth" # warehouse_dqn.pth stores the trained network's weights and biases
)

np.savez(
    output_dir / "training_results.npz", # training_results.npz stores the training statistics for plotting and evaluation. .npz is a numpy archive containing multiple named numpy arrays
    rewards=episode_rewards,
    successes=episode_successes,
    steps=episode_steps,
    configurations=training_configurations
)

print("Training complete. Model and results saved.")
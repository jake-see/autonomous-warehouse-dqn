import torch
import torch.nn as nn
import numpy as np

from warehouse_env import WarehouseEnv
from dqn import QNetwork, ReplayBuffer, select_action

env = WarehouseEnv()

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

### ---------------- Testing --------------------------- ###

## test network initliazation
# print(online_network)
# print("Target network initialized.")

## test optimization function
obs, info = env.reset()

for _ in range(64):
    action = select_action(online_network, obs, epsilon=1.0)

    next_obs, reward, terminated, truncated, info = env.step(action)

    buffer.push(obs, action, reward, next_obs, terminated)

    obs = next_obs

    if terminated or truncated:
        obs, info = env.reset()

loss = optimize_model()

print("Training loss:", loss)

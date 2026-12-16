import torch
import torch.nn as nn
import random
import numpy as np
from collections import deque


class QNetwork(nn.Module):

    def __init__(self, obs_dim=7, action_dim=4):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.network(x)

# epsilon-greedy action selection
def select_action(model, obs, epsilon, action_dim=4):
    if random.random() < epsilon: # if uniformly distributed random number between 1 and 0 is smaller than epsilon
        return random.randrange(action_dim) # Exploration. randomly select one of four actions.

    obs_tensor = torch.tensor(obs, dtype=torch.float32)

    with torch.no_grad(): # disable gradient tracking because we're only using network to select action, not update parameters. saves computation.
        q_values = model(obs_tensor) 

    return q_values.argmax().item() # Exploitation. return index of highest Q-value. .item() converts resulting scalar tensor into regular Python integer (which we pass into env.step())


class ReplayBuffer:

    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity) # deque is a double ended queue. specifying maxlen lets us automatically discard the oldest experience when buffer is full.

    def push(self, obs, action, reward, next_obs, terminated): # stores a single transition as a tuple
        self.buffer.append(
            (obs, action, reward, next_obs, terminated) # store terminated but not truncated, because we should still account for future rewards when calculating Bellman targets for truncated episodes. Only "terminated" removes the future reward value from Bellman target.
        )

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size) # randomly selects a batch of transitions without replacement.

    def __len__(self): # lets us write len(buffer). use it to check whether we've collected enough experience to begin training.
        return len(self.buffer)
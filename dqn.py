import torch
import torch.nn as nn
import random
import numpy as np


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
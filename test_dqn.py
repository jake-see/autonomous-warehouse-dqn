from warehouse_env import WarehouseEnv
from dqn import QNetwork
import torch

env = WarehouseEnv()
obs, info = env.reset()

model = QNetwork()

obs_tensor = torch.tensor(obs, dtype=torch.float32)

q_values = model(obs_tensor)

print("Observation:", obs_tensor)
print("Q-values:", q_values)
print("Output shape:", q_values.shape)
print("Greedy action:", q_values.argmax().item())
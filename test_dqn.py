from warehouse_env import WarehouseEnv
from dqn import QNetwork
import torch


## Testing Q-network/Q-values

env = WarehouseEnv()
obs, info = env.reset()

model = QNetwork()

obs_tensor = torch.tensor(obs, dtype=torch.float32)

q_values = model(obs_tensor)

print("Observation:", obs_tensor)
print("Q-values:", q_values)
print("Output shape:", q_values.shape)
print("Greedy action:", q_values.argmax().item())

## Testing Greedy-Epsilon implementation

from dqn import select_action

print("Pure exploration:")
for _ in range(10):
    print(select_action(model, obs, epsilon=1.0))

print("Pure exploitation:")
for _ in range(10):
    print(select_action(model, obs, epsilon=0.0))

## Testing Replay Buffer

from dqn import ReplayBuffer

buffer = ReplayBuffer()

obs, info = env.reset()

for _ in range(10):
    action = select_action(model, obs, epsilon=1.0)

    next_obs, reward, terminated, truncated, info = env.step(action)

    buffer.push(obs, action, reward, next_obs, terminated)

    obs = next_obs # update current observation for next iteration

    if terminated or truncated:
        obs, info = env.reset()

print("Buffer size:", len(buffer))
print("Sampled transitions:", buffer.sample(3))
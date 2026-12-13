from warehouse_env import WarehouseEnv

# test new environment
env = WarehouseEnv()

obs, info = env.reset()

print("Observation:", obs)
print("Info:", info)
print("Valid observation:", env.observation_space.contains(obs))

# test movement
actions = [1, 1, 2, 3, 0, 0] # R, R, D, L, U, U (invalid)

for action in actions:
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Action: {action}, Observation: {obs}")
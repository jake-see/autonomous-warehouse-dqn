from warehouse_env import WarehouseEnv

env = WarehouseEnv()

obs, info = env.reset()

print("Observation:", obs)
print("Info:", info)
print("Valid observation:", env.observation_space.contains(obs))
from warehouse_env import WarehouseEnv

# test new environment
env = WarehouseEnv(max_steps=5)

obs, info = env.reset()

# print("Observation:", obs)
# print("Info:", info)
# print("Valid observation:", env.observation_space.contains(obs))

# test movement
# actions = [1, 1, 2, 3, 0, 0] # R, R, D, L, U, U (exceed grid)
# actions = [1, 2, 1, 2, 3] # R, D (hit shelf), R, D, L (hit shelf)
#actions = [1] * 5 + [2] * 5 # Right 5 times (pickup package), Down 5 times (deliver package)
 
# for action in actions:
#     obs, reward, terminated, truncated, info = env.step(action)
#     print(f"Action: {action}, Observation: {obs}, Reward: {reward}")
    

# test what happens if robot repeatedly tries to move upwards and accomplishes nothing
for _ in range(5):
    obs, reward, terminated, truncated, info = env.step(0)

    print(
        f"Steps: {info['steps']}, "
        f"Terminated: {terminated}, "
        f"Truncated: {truncated}"
    )
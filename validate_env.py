from gymnasium.utils.env_checker import check_env
from warehouse_env import WarehouseEnv


"""
Gymnasium has a built-in function check_env() that checks whether the custom environment correctly conforms to its interface.
Some of the things checked:
- Whether observations conform to the observation space.
- Whether reset() and step() return the correct structures and data types.
- Whether seeding behaves correctly.
- Whether rewards and episode status indicators are valid. (not implemented yet)
"""
env = WarehouseEnv()

check_env(env, skip_render_check=True)

print("Environment validation passed!")
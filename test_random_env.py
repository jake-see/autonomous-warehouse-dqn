from warehouse_env import WarehouseEnv
from gymnasium.utils.env_checker import check_env

env = WarehouseEnv(randomize=True)

for _ in range(5):
    obs, info = env.reset()

    print(
        f"Robot: {env.agent_pos}, "
        f"Package: {env.package_pos}, "
        f"Destination: {env.destination_pos}"
    )

check_env(env, skip_render_check=True)

print("Randomized environment validation passed!")
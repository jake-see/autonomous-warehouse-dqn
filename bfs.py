from collections import deque

## shortest distance between two arbitrary positions
def shortest_path_length(env, start, goal):

    queue = deque([(start, 0)])
    visited = {start}

    while queue:

        position, distance = queue.popleft()

        if position == goal:
            return distance

        x, y = position

        for dx, dy in env.action_to_direction.values():

            nx, ny = x + dx, y + dy
            neighbor = (nx, ny)

            if (
                0 <= nx < env.size
                and 0 <= ny < env.size
                and neighbor not in env.obstacles
                and neighbor not in visited
            ):
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))

    raise ValueError("No valid path to destination")

## calculate shortest distance for the entire pickup and delivery task
def optimal_delivery_length(env):

    pickup_distance = shortest_path_length(
        env, env.agent_pos, env.package_pos
    )

    delivery_distance = shortest_path_length(
        env, env.package_pos, env.destination_pos
    )

    return pickup_distance + delivery_distance
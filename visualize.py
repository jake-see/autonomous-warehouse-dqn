import numpy as np
import matplotlib.pyplot as plt
import sys

from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
from warehouse_env import WarehouseEnv

"""
Visualizations for Evaluation Tasks

run:
for i in 1 2 3; do
    python visualize.py "results/randomized/evaluation_trajectory_${i}.npy"
done
"""

## Create environment to retrieve warehouse dimensions and obstacle positions

# Load evaluation trajectory
trajectory_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "results/fixed/evaluation_trajectory.npy"
)

trajectory = np.load(trajectory_path)

env = WarehouseEnv()

fig, ax = plt.subplots(figsize=(6, 6))

## frame-drawing function
# each frame represents one observation in our trajectory
def draw_frame(frame): # draw_frame clears and re-draws the warehouse for each successive observation

    ax.clear()

    # Extract observation features
    x, y, px, py, dx, dy, carrying = trajectory[frame]

    # Configure grid
    ax.set_xlim(-0.5, env.size - 0.5)
    ax.set_ylim(env.size - 0.5, -0.5)
    ax.set_aspect("equal")

    ax.set_xticks(np.arange(-0.5, env.size, 1))
    ax.set_yticks(np.arange(-0.5, env.size, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
    ax.grid(True, color="lightgray")

    # Draw warehouse shelves
    for ox, oy in env.obstacles:
        ax.add_patch(Rectangle(
            (ox - 0.5, oy - 0.5),
            1, 1,
            facecolor="dimgray",
            edgecolor="black"
        ))

    # Draw destination
    ax.scatter(dx, dy, color="green", marker="s",
               s=500, label="Destination")

    # Draw package before pickup
    if not carrying:
        ax.scatter(px, py, color="orange", marker="s",
                   s=300, label="Package")

    # Draw trajectory up to current frame
    ax.plot(
        trajectory[:frame + 1, 0],
        trajectory[:frame + 1, 1],
        color="royalblue",
        linestyle="--",
        alpha=0.5
    )

    # Draw robot
    ax.scatter(x, y, color="royalblue",
               s=400, label="Robot", zorder=5)

    # Show package on robot after pickup
    delivered = bool(carrying and x == dx and y == dy)

    if carrying and not delivered:
        ax.scatter(x, y, color="orange",
                   marker="s", s=80, zorder=6)

    # Delivery status
    if delivered:
        status = "Package delivered!"
    elif carrying:
        status = "Delivering package"
    else:
        status = "Navigating to package"

    ax.set_title(f"Step {frame} | {status}")


## Generate and save animation
# Create animation
animation = FuncAnimation(
    fig,
    draw_frame,
    frames=len(trajectory), # number of observations to visualize
    interval=500, # 500ms between frames
    repeat=True # replay the animation in the interactive window
)

# Save animation as GIF
Path("results").mkdir(exist_ok=True)

gif_path = trajectory_path.with_name(
    trajectory_path.stem.replace("evaluation_trajectory", "delivery_demo")
    + ".gif"
)

animation.save(
    gif_path,
    writer=PillowWriter(fps=2)
)

print(f"Delivery animation saved to {gif_path}")

plt.show()
# plt.close(fig) # if we want to skip the interaction window and just save the GIFs
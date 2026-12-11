import gymnasium as gym
from gymnasium import spaces
import numpy as np

# create class that inherits functionality & interface of Gymnasium's base environment class
class WarehouseEnv(gym.Env):

    def __init__(self, size=6):
        # call parent class's constructor
        super().__init__()

        self.size = size

        # action space
        self.action_space = spaces.Discrete(4) # tells Gynmasium there are 4 possible discrete actions

        # observation space - describes what info (observation) the agent can receive and its allowable range
        self.observation_space = spaces.Box(
            low=0, # minimum coord value
            high=self.size - 1, # max coord value
            shape=(2,), # one-dimensional array containing two values
            dtype=np.float32 # data type compatible with our eventual neural network
        )

        # internal environment state - stores actual current position of robot
        self.agent_pos = (0, 0)

        # integers mapped to direction in (x,y). top-left is (0,0)
        self.action_to_direction = {
            0: (0, -1), # up
            1: (1, 0), # right
            2: (0, 1), # down
            3: (-1, 0) # left
        }
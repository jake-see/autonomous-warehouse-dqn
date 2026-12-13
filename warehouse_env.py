import gymnasium as gym
from gymnasium import spaces
import numpy as np

# create class that inherits functionality & interface of Gymnasium's base environment class
class WarehouseEnv(gym.Env):

    def __init__(self, size=6):
        # call parent class's constructor
        super().__init__()

        self.size = size
        self.obstacles = self._generate_obstacles() # initialize obstacles (shelves)

        # action space
        self.action_space = spaces.Discrete(4) # tells Gynmasium there are 4 possible discrete actions

        # observation space - describes what info (observation) the agent can receive and its allowable range
        self.observation_space = spaces.Box(
            low=0, # minimum coord value
            high=self.size - 1, # max coord value
            shape=(2,), # one-dimensional array containing two values
            dtype=np.float32 # floats. data type compatible with our eventual neural network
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

    # get observation
    def _get_obs(self):
        return np.array(self.agent_pos, dtype=np.float32) # return as floats in numpy array

    # eventually useful if we need extra info for debugging & evaluation
    def _get_info(self):
        return {}

    # restore environment to initial state before new episode
    def reset(self, seed=None, options=None): # options is a dictionary to pass additional info when resetting
        super().reset(seed=seed) # seed to reproduce random outcomes.

        self.agent_pos = (0, 0) # initialize agent_pos again. __init__() is called once when environment is created, while reset() is called at the start of every episode. reset() will reset whether the robot is carrying package & # of steps taken.

        return self._get_obs(), self._get_info()
    
    # step - how environment responds to agent's actions (RL state transition and reward mechanisms)
    def step(self, action):
        # translate action to movement
        dx, dy = self.action_to_direction[action] 

        x, y = self.agent_pos # current position
        
        # calculate proposed new position
        new_x = x + dx
        new_y = y + dy

        # validate movement 
        if (
            0 <= new_x < self.size # stay within grid
            and 0 <= new_y < self.size # stay within grid
            and (new_x, new_y) not in self.obstacles # not colliding with shelf
        ):
            self.agent_pos = (new_x, new_y)
            reward = -0.1
        else:
            reward = -1.0 # stay stationary and incur larger penalty
        
        terminated = False
        truncated = False

        # return all 5 required values
        return self._get_obs(), reward, terminated, truncated, self._get_info() # obs = updated robot coords, reward = feedback for taking action, terminated = task ended naturally, truncated = external episode limit reached, info = additional info
    
    # define obstacles (6 shelves currently, fixed position)
    def _generate_obstacles(self):
        return {
            (1, 1), (1, 2), (1, 3),
            (4, 1), (4, 2), (4, 3)
        }
        
    
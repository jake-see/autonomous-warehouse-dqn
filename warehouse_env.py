import gymnasium as gym
from gymnasium import spaces
import numpy as np

# create class that inherits functionality & interface of Gymnasium's base environment class
class WarehouseEnv(gym.Env):

    def __init__(self, size=6, max_steps=100, randomize=False): 
        # call parent class's constructor
        super().__init__()

        self.size = size # size of grid
        self.obstacles = self._generate_obstacles() # initialize obstacles (shelves)
        self.package_pos = (self.size - 1, 0) # initialize original package pickup position
        self.destination_pos = (self.size - 1, self.size - 1) # intialize delivery destination
        self.carrying_package = False # whether currently carrying package
        self.max_steps = max_steps # max episode length
        self.steps = 0
        self.randomize = randomize # randomize start, parcel, and delivery location.

        # action space
        self.action_space = spaces.Discrete(4) # tells Gynmasium there are 4 possible discrete actions

        
        # observation space - describes what info (observation) the agent can receive and its allowable range
        self.observation_space = spaces.Box(
            low=np.zeros(7, dtype=np.float32), # minimum coord values (array of 0s)
            high=np.array(
                [self.size - 1] * 6 + [1], # max coord values are [5, 5, 5, 5, 5, 5, 1]
                dtype=np.float32
            ),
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
        return np.array([ # * operator unpacks elements of each tuple
            *self.agent_pos, # 2 elements (coords)
            *self.package_pos, # 2 elements (coords)
            *self.destination_pos, # 2 elements (coords)
            int(self.carrying_package) # 1 or 0
        ], dtype=np.float32)

    # eventually useful if we need extra info for debugging & evaluation
    def _get_info(self):
        return {
            "steps": self.steps
        }

    
    def reset(self, seed=None, options=None): 
        super().reset(seed=seed) 

        self.agent_pos = (0, 0) 

        self.carrying_package = False 

        self.steps = 0 

        return self._get_obs(), self._get_info()

    # restore environment to initial state before new episode
    def reset(self, seed=None, options=None): # options is a dictionary to pass additional info when resetting
        super().reset(seed=seed) # seed to reproduce random outcomes.

        if self.randomize:
            self._randomize_positions()
        else:
            self.agent_pos = (0, 0) # initialize agent_pos again. __init__() is called once when environment is created, while reset() is called at the start of every episode. reset() will reset whether the robot is carrying package & # of steps taken.
            self.package_pos = (self.size - 1, 0)
            self.destination_pos = (self.size - 1, self.size - 1)

        self.carrying_package = False # reset carrying status
        self.steps = 0 # each episode must have its own step counter

        return self._get_obs(), self._get_info()
    
    # step - how environment responds to agent's actions (RL state transition and reward mechanisms)
    def step(self, action):
        self.steps += 1 # every action counts as a step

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
        
        # initialize stop status (default False since most actions don't end an episode)
        terminated = False # True when robot successfully delivers package
        truncated = False # True when robot reaches max number of allowed steps, regardless of task completion
        
        # Package pickup
        if not self.carrying_package and self.agent_pos == self.package_pos:
            self.carrying_package = True
            reward = 5.0

        # Package delivery
        if self.carrying_package and self.agent_pos == self.destination_pos:
            reward = 20.0
            terminated = True

        # check episode limit
        if self.steps >= self.max_steps and not terminated: # not terminated so that successful delivery is a successful termination rather than a timeout
            truncated = True

        # return all 5 required values
        return self._get_obs(), reward, terminated, truncated, self._get_info() # obs = updated robot coords, reward = feedback for taking action, terminated = task ended naturally, truncated = external episode limit reached, info = additional info
    
    # define obstacles (6 shelves currently, fixed position)
    def _generate_obstacles(self):
        return {
            (1, 1), (1, 2), (1, 3),
            (4, 1), (4, 2), (4, 3)
        }

    # identify available positions
    def _randomize_positions(self):

        # prevent the robot, package and destination from spawning inside obstacles
        free_positions = [
            (x, y)
            for x in range(self.size)
            for y in range(self.size)
            if (x, y) not in self.obstacles
        ]

        indices = self.np_random.choice( # self.np_random is gymnasium's built in RNG, so we can reproduce configurations using seeds.
            len(free_positions),
            size=3,
            replace=False # ensures that all three positions are distinct
        )

        self.agent_pos = free_positions[indices[0]]
        self.package_pos = free_positions[indices[1]]
        self.destination_pos = free_positions[indices[2]]
        
    
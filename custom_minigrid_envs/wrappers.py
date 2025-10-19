import gymnasium as gym
import numpy as np


class StateObservationWrapper(gym.ObservationWrapper):
    """
    A wrapper to convert dictionary observations to a continuous state vector.
    The state includes the agent's normalized position and direction.
    """

    def __init__(self, env):
        super().__init__(env)
        unwrapped_env = env.unwrapped
        self.dir_dim = float(unwrapped_env.observation_space["direction"].n)
        self.size = unwrapped_env.width
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

    def observation(self, obs):
        agent_pos = np.array(self.unwrapped.agent_pos)
        normalized_agent_pos = (agent_pos / self.size) * 2.0 - 1.0
        normalized_direction = (float(obs["direction"]) / self.dir_dim) * 2.0 - 1.0
        return np.array([*normalized_agent_pos, normalized_direction], dtype=np.float32)

class OneHotActionWrapper(gym.ActionWrapper):
    """
    A wrapper to convert continuous actions (from a policy) to discrete
    actions for the MiniGrid environment.
    """

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(env.action_space.n,), dtype=np.float32
        )

    def action(self, action):
        return np.argmax(action)
import os

import gymnasium as gym
import custom_minigrid_envs  # register custom minigrid environment
from custom_minigrid_envs.wrappers import StateObservationWrapper, OneHotActionWrapper

from gymnasium.wrappers import RecordVideo

video_dir = "videos/"
os.makedirs(video_dir, exist_ok=True)

if __name__ == "__main__":

    env = gym.make(
        "CustomMiniGrid-IncrementalFourRooms-v0",
        agent_poses=[(2, 2)],
        goal_poses=[(25, 25)],
        task_idx=0,
        put_blocks=True,
        render_mode="rgb_array",
    )
    
    env = RecordVideo(
        env,
        video_folder=video_dir,
        name_prefix="incremental-fourrooms-test",
        episode_trigger=lambda x: x < 10 
    )

    env = StateObservationWrapper(env)
    env = OneHotActionWrapper(env)

    obs, info = env.reset()
    for _ in range(1000):
        action = env.action_space.sample()  # Use random actions for testing
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print("Episode finished!")
            obs, info = env.reset()

    env.close()
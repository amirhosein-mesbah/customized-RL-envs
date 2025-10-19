from __future__ import annotations

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal, Wall, WorldObj
from minigrid.minigrid_env import MiniGridEnv

from minigrid.core.constants import COLOR_TO_IDX, COLORS
from minigrid.utils.rendering import fill_coords, point_in_rect


class Block(WorldObj):
    """
    A colored block that the agent cannot pass through.
    """

    def __init__(self, color: str = "grey"):
        super().__init__("wall", color)

    def can_overlap(self):
        return False
    
    def render(self, img):
        # Use the color of this object
        c = COLORS[self.color]

        # Draw a rectangle for the block
        fill_coords(img, point_in_rect(0.12, 0.88, 0.12, 0.88), c)
        fill_coords(img, point_in_rect(0.18, 0.82, 0.18, 0.82), (0, 0, 0)) # Black inner outline

        # Draw a horizontal slit
        fill_coords(img, point_in_rect(0.16, 0.84, 0.47, 0.53), c)


class IncrementalFourRoomsEnv(MiniGridEnv):
    """
    ## Description

    A modified four-room environment with the ability to place colored blocks.
    The agent's goal is to navigate to a specified goal position.

    ## Action Space

    | Num | Name         | Action               |
    |-----|--------------|----------------------|
    | 0   | left         | Turn left            |
    | 1   | right        | Turn right           |
    | 2   | forward      | Move forward         |
    | 3   | pickup       | Pick up an object    |
    | 4   | drop         | Drop an object       |
    | 5   | toggle       | Toggle/activate an object |
    | 6   | done         | Done completing task |

    ## Observation Space

    The observation is a dictionary containing:
    - `image`: A 3D numpy array of shape `(width, height, 3)`.
    - `direction`: An integer representing the agent's direction (0: right, 1: down, 2: left, 3: up).
    - `mission`: A string describing the mission.

    ## Rewards

    - A reward of `1.0` is given for reaching the goal.
    - A dense reward can be configured to guide the agent towards the goal.

    ## Arguments

    - `agent_poses`: A list of possible starting positions for the agent.
    - `goal_poses`: A list of possible goal positions.
    - `task_idx`: An index to select the agent and goal positions for the current task.
    - `size`: The size of the grid (default: 27).
    - `max_steps`: The maximum number of steps per episode (default: 100).
    - `dense_reward`: Whether to use a dense reward function (default: False).
    - `goal_radius`: The radius around the goal for dense reward calculation (default: 12).
    - `put_blocks`: Whether to place colored blocks in the environment (default: False).
    """

    def __init__(
        self,
        agent_poses=None,
        goal_poses=None,
        task_idx=0,
        size=27,
        max_steps=100,
        dense_reward=False,
        goal_radius=12,
        put_blocks=False,
        **kwargs,
    ):
        self.size = size
        agent_pos = agent_poses[task_idx] if agent_poses else "middle"
        self._agent_default_pos = (
            (self.size // 2, self.size // 2)
            if agent_pos == "middle"
            else tuple(agent_pos)
        )
        self._goal_default_poses = goal_poses
        self.current_goal_pos = (
            tuple(goal_poses[task_idx]) if goal_poses else (size - 2, size - 2)
        )
        self.dense_reward = dense_reward
        self.goal_radius = goal_radius
        self.put_blocks = put_blocks

        self.block_colors = ["blue", "red", "purple", "yellow"]
        self.block_poses = {
            "blue": [[6, 6], [20, 3], [9, 16], [20, 20]],
            "red": [[10, 9], [22, 10], [4, 19], [25, 23]],
            "purple": [[10, 4], [17, 5], [7, 23], [16, 17]],
            "yellow": [
                [5, 2],
                [17, 2],
                [4, 8],
                [20, 8],
                [4, 15],
                [23, 16],
                [5, 22],
                [18, 23],
            ],
        }

        mission_space = MissionSpace(mission_func=self._gen_mission)

        super().__init__(
            mission_space=mission_space,
            width=self.size,
            height=self.size,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return "reach the goal"

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        room_w = width // 2
        room_h = height // 2

        # Create rooms
        for j in range(2):
            for i in range(2):
                xL, yT = i * room_w, j * room_h
                xR, yB = xL + room_w, yT + room_h

                if i + 1 < 2:
                    self.grid.vert_wall(xR, yT, room_h)
                if j + 1 < 2:
                    self.grid.horz_wall(xL, yB, room_w)

        # Create openings
        self.grid.set(room_w, room_h - 1, None)
        self.grid.set(room_w, room_h + 1, None)
        self.grid.set(room_w - 1, room_h, None)
        self.grid.set(room_w + 1, room_h, None)
        self.grid.set(width // 2, height // 2, None)


        if self.put_blocks:
            for color in self.block_colors:
                for pos in self.block_poses[color]:
                    self.put_obj(Block(color), *pos)

        if self._agent_default_pos is not None:
            self.agent_pos = self._agent_default_pos
            self.agent_dir = self._rand_int(0, 4)
        else:
            self.place_agent()

        if self.current_goal_pos:
            self.put_obj(Goal(), *self.current_goal_pos)
        else:
            self.place_obj(Goal())

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        if self.dense_reward:
            dist_to_goal = np.linalg.norm(
                np.array(self.agent_pos) - np.array(self.current_goal_pos)
            )
            reward = max(0, 1 - dist_to_goal / self.goal_radius)
        else:
            if terminated and tuple(self.agent_pos) == self.current_goal_pos:
                reward = 1.0
            else:
                reward = 0.0
        
        # The environment does not terminate upon reaching the goal
        return obs, reward, False, truncated, info
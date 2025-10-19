from gymnasium.envs.registration import register

register(
    id="CustomMiniGrid-IncrementalFourRooms-v0",
    entry_point="custom_minigrid_envs.incremental_four_rooms:IncrementalFourRoomsEnv",
)
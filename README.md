
# Custom Reinforcement Learning Environments 

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository serves as a collection of custom Reinforcement Learning (RL) environments implemented from various academic research papers. The goal is to provide clean, standardized, and easy-to-use versions of these environments for research purposes.

The code for each environment has been either re-implemented from scratch based on the paper's description or adapted from the authors' original source code to align with modern RL frameworks like Gymnasium.

This is an ongoing project and will be continuously updated with new environments.

## Core Framework
Currently, all environments are built upon the **[Gymnasium](https://gymnasium.farama.org/)** framework. I may extend support to other frameworks like the DeepMind Control Suite in the future.

## Installation

It is highly recommended to use a virtual environment to avoid dependency conflicts.

```bash
# 1. Clone the repository
git clone https://github.com/amirhosein-mesbah/customized-RL-envs.git
cd customized-RL-envs

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`

# 3. Install the package in editable mode
pip install -e .
```

## Basic Usage

Once installed, you can use the environments in your Python scripts just like any other Gymnasium environment.

```python
import gymnasium as gym

# necessary to register the custom environments
import custom_minigrid_envs

env = gym.make(
    "CustomMiniGrid-IncrementalFourRooms-v0",
    render_mode="human"
)

obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

---

## Implemented Environments

### 1. Incremental Four-Rooms (MiniGrid)
<p align="center">
<img src="media/incremental_four_room.gif" alt="GIF of the Incremental Four-Rooms Environment" width="400"/>
</p>

**Description:**
This is a grid-world environment based on the classic four-room layout. The agent's goal is to navigate from a starting position to a goal, potentially through narrow openings connecting the rooms. This implementation includes the ability to initialize the agent from each of the rooms and set a goal in any place in the environment. It is designed to test a continual learning agent's learning, exploration, and planning capabilities.

**References:**
*   **Original Paper:** `Knowledge Retention in Continual Model-Based Reinforcement Learning` - [Link to paper](https://openreview.net/pdf?id=DiqeZY27XK)
*   **Original Code:** `YixiangSun/drago` - [Link to Code Repository](https://github.com/YixiangSun/drago)

---

## Contribution

Contributions are welcome! If you would like to add a new environment, fix a bug, or improve documentation, please feel free to open an issue or submit a pull request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.```
# Booster Lab: Direct IsaacLab Workflow for Booster Humanoid Robots with Adversarial Motion Priors

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.1-silver)](https://isaac-sim.github.io/IsaacLab)
[![RSL_RK](https://img.shields.io/badge/RSL_RL-2.3.1-silver)](https://github.com/leggedrobotics/rsl_rl)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-BSD--3-yellow.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)

## Overview

This framework is an RL-based locomotion control system designed for booster humanoid robots. It integrates AMP-style rewards with task specific rewards, facilitating natural, stable, and efficient walking and running behaviors.

The codebase is built on IsaacLab, supports Sim2Sim transfer to MuJoCo, and features a modular architecture for seamless customization and extension. 

## Train on AutoDL

You can train the policy on [AutoDL](https://www.autodl.com/) platform, which provides GPU resources for AI research. But note that you need to set up system proxy for downloading IsaacSim and IsaacLab packages.

### Set up proxy

You can follow the instructions in [this guide](https://cccedric.github.io/blog/2025/clash/) to set up the proxy for IsaacSim and IsaacLab installation.

### Install system dependencies

AutoDL lacks some system dependencies required by IsaacSim and IsaacLab. You can install them using the following commands:

```bash
sudo apt update
sudo apt install -y libxt6 libx11-6 libxext6 libgl1-mesa-glx libglfw3
sudo apt install -y libglu1-mesa libgl1-mesa-glx libgl1-mesa-dev
```

## Installation
Booster Lab is built with IsaacSim 5.1.0 and IsaacLab 2.3.1.

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html). We recommend using the conda installation as it simplifies calling Python scripts from the terminal.

- Clone this repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory)

- Using a python interpreter that has Isaac Lab installed, install the library

```bash
cd booster_lab
pip install -e .
```
- Install the rsl-rl library

```bash
cd rsl_rl
pip install -e .
```

- Verify that the extension is correctly installed by running the following command:

```bash
python legged_lab/scripts/train.py --task=t1_walk  --logger=swanlab --headless --num_envs=64
```

## Usage

### Dataset

- Dataset folder **`legged_lab/envs/booster/datasets/`**  
  Used during training as expert reference data for AMP.

- Structure of AMP expert data file are the same as in [AMP_for_hardware](https://github.com/escontra/AMP_for_hardware), the order of joints should be consistent with the robot model in URDF. It contians the following components:
  - Root Position
  - Root Orientation
  - Joint Positions
  - Relative End Effector Positions
  - Linear Velocities
  - Angular Velocities
  - Joint Velocities
  - Relative End Effector Velocities

- You can generate your own AMP expert dataset using the [GMR](https://github.com/YanjieZe/GMR) framework for motion retargeting. 

- Useful data visualization/augmentation tools can be found in folder **`legged_lab/scripts/dataset/`**.

### Train

Train the policy using AMP expert data from booster/datasets/motion_amp_expert with swanlab logger support:

```bash
python legged_lab/scripts/train.py --task=t1_walk --headless --logger=swanlab --num_envs=4096
```

If you are training on a workstation with multiple GPUs, you can specify which GPU to use by setting the `CUDA_VISIBLE_DEVICES` environment variable. For example, to use only GPU 0, you can run:

```bash
CUDA_VISIBLE_DEVICES=0 python legged_lab/scripts/train.py --task=t1_walk --headless --logger=swanlab --num_envs=4096
```

### Play

Run the trained policy.

```bash
python legged_lab/scripts/play.py --task=t1_walk --num_envs=1
```

### Save model checkpoints

If you want to save model checkpoints during training without playing, you can use the following command(step_num is optional):

```bash
python legged_lab/scripts/save_model.py --load_run logs/walk/YYYY-MM-DD_HH-MM-SS --step_num 20000 --robot_type $ROBOT_TYPE
```

### Sim2Sim(MuJoCo)

Evaluate the trained policy in MuJoCo to perform cross-simulation validation.

Save your trained model first using the `save_model.py` script mentioned above, then run the `sim2sim.py` script:

```bash
python legged_lab/scripts/sim2sim.py --robot_type $ROBOT_TYPE --policy_path $POLICY_PATH
```

### Export Binary for Real Robot

To export the trained policy as a binary file for deployment on the real robot, use the following command:

```bash
python legged_lab/scripts/export_binary.py 
```

Don't forget to modify the MODEL_PATH and BINARY_PATH variables in the script to specify the paths for saving the model and binary file.

## Code formatting

We have a pre-commit template to automatically format your code.
To install pre-commit:

```bash
pip install pre-commit
```

Then you can run pre-commit with:

```bash
pre-commit run --all-files
```

## Troubleshooting

### Pylance Missing Indexing of Extensions

In some VsCode versions, the indexing of part of the extensions is missing. In this case, add the path to your extension in `.vscode/settings.json` under the key `"python.analysis.extraPaths"`.

```json
{
    "python.analysis.extraPaths": [
        "${workspaceFolder}/legged_lab",
        "<path-to-IsaacLab>/source/isaaclab_tasks",
        "<path-to-IsaacLab>/source/isaaclab_mimic",
        "<path-to-IsaacLab>/source/extensions",
        "<path-to-IsaacLab>/source/isaaclab_assets",
        "<path-to-IsaacLab>/source/isaaclab_rl",
        "<path-to-IsaacLab>/source/isaaclab",
    ]
}
```

## Acknowledgement
* [GMR](https://github.com/YanjieZe/GMR):General Motion Retargeting.
* [Legged Lab](https://github.com/Hellod035/LeggedLab): a direct IsaacLab Workflow for Legged Robots.
* [Humanoid-Gym](https://github.com/roboterax/humanoid-gym):a reinforcement learning (RL) framework based on NVIDIA Isaac Gym, with Sim2Sim support.
* [RSL RL](https://github.com/leggedrobotics/rsl_rl): a fast and simple implementation of RL algorithms.
* [AMP_for_hardware](https://github.com/Alescontrela/AMP_for_hardware?tab=readme-ov-file): codebase for learning skills from short reference motions using Adversarial Motion Priors.
* [Omni-Perception](https://acodedog.github.io/OmniPerceptionPages/): a perception library for legged robots, which provides a set of sensors and perception algorithms.
* [Warp](https://github.com/NVIDIA/warp): a Python framework for writing high-performance simulation and graphics code.



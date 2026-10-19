# Interdisciplinary Research and Practice - Humanoid Robot

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.1-silver)](https://isaac-sim.github.io/IsaacLab)
[![RSL_RK](https://img.shields.io/badge/RSL_RL-2.3.1-silver)](https://github.com/leggedrobotics/rsl_rl)
[![Python](https://img.shields.io/badge/python-IsaacLab_compatible-blue.svg)](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-BSD--3-yellow.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)

## Overview

Course repository for **交叉项目训练-仿人机器人** (Interdisciplinary Research and Practice - Humanoid Robot), based on Booster Lab.

Booster Lab is an RL-based locomotion control framework for Booster T1 and K1 humanoid robots. Policies are trained in Isaac Lab and evaluated in MuJoCo through Sim2Sim transfer.

The workflow progresses from reinforcement learning with explicit task rewards to learning with adversarial motion priors (AMP):

| Stage | Task | Environment | Configuration | Expert data |
| --- | --- | --- | --- | --- |
| 1. Basic RL | `t1_walk_rl` | `t1_rl_env.py` (`T1RLEnv`) | `t1_rl_cfg.py` | Not required |
| 2. AMP | `t1_walk_amp` | `t1_amp_env.py` (`T1AMPEnv`) | `t1_amp_cfg.py` | Required |
| K1 AMP example | `k1_walk_amp` | `k1_amp_env.py` (`K1AMPEnv`) | `k1_amp_cfg.py` | Included |

Environment and configuration files are in `legged_lab/envs/booster/`. Start with **Basic RL** to understand observations, actions, rewards, resets, and PPO training. Continue with **AMP** to add a discriminator that compares policy motion with expert motion and provides an additional learning signal. The AMP task trains a separate policy; it does not require a Basic RL checkpoint.

A *policy* maps robot observations to actions. A *checkpoint* stores training state; an *exported policy* is the inference model used for Sim2Sim. Sim2Sim checks the learned controller in a different physics simulator before considering hardware deployment.

## Repository layout

| Path | Purpose |
| --- | --- |
| `legged_lab/envs/booster/t1_rl_env.py` | Basic RL observations, actions, resets, and simulation loop |
| `legged_lab/envs/booster/t1_rl_cfg.py` | Basic RL rewards, commands, environment and PPO settings |
| `legged_lab/envs/booster/t1_amp_env.py` | AMP environment and motion observations |
| `legged_lab/envs/booster/t1_amp_cfg.py` | AMP rewards, expert data paths, and training settings |
| `legged_lab/mdp/rewards.py` | Reward implementations shared by the tasks |
| `legged_lab/scripts/` | Training, playback, export, and Sim2Sim entry points |
| `legged_lab/assets/booster_t1/` | T1 robot models and physical parameters |
| `legged_lab/assets/booster_k1/` | Migrated 20-joint K1 models and physical parameters |
| `legged_lab/envs/booster/k1_amp_env.py` | K1 AMP environment, observations and reference initialization |
| `legged_lab/envs/booster/k1_amp_cfg.py` | K1 rewards, expert data and training configuration |
| `rsl_rl/` | PPO, AMP, policy networks, and training runners |
| `tests/` | CPU checks for Basic RL and Sim2Sim consistency |

For the first experiment, read the Basic RL configuration, then follow its reward functions into `legged_lab/mdp/rewards.py`. Read the environment to see how observations and actions connect to the simulator.

## Installation

Training requires Linux, an NVIDIA GPU, and a working Isaac Sim / Isaac Lab installation. A graphical session is required for interactive Isaac Lab playback; training can run with `--headless`. MuJoCo evaluation is a separate workflow and also supports macOS.

The project's documented simulator targets are **Isaac Sim 5.1.0** and **Isaac Lab 2.3.1**. Follow the installation instructions for your selected Isaac Lab release, including its supported Python version and NVIDIA driver requirements. The simulator combination must be verified on the course machine before distributing an environment image.

1. Install Isaac Lab using its [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html). A conda environment makes the commands below easier to run.
2. Clone the course repository **outside** the Isaac Lab installation directory.
3. Activate the Python environment containing Isaac Lab. From the course repository root, install both local packages:

```bash
python -m pip install -e .
python -m pip install -e ./rsl_rl
```

Run all subsequent commands from the **repository root**, using this same Python environment. Dataset and asset paths are relative to that directory.

### Train on AutoDL (optional)

[AutoDL](https://www.autodl.com/) provides GPU instances for training. If package downloads require a system proxy, refer to [this guide](https://cccedric.github.io/blog/2025/clash/).

Some AutoDL images lack system libraries required by Isaac Sim. On a compatible Ubuntu image, install the missing dependencies before following the Isaac Lab installation instructions:

```bash
sudo apt update
sudo apt install -y libxt6 libx11-6 libxext6 libgl1-mesa-glx libglfw3
sudo apt install -y libglu1-mesa libgl1-mesa-dev
```

## Getting started

Verify the Basic RL pipeline with a small, finite run. No AMP dataset or online logging account is required:

```bash
python legged_lab/scripts/train.py --task=t1_walk_rl --headless --logger=tensorboard --num_envs=64 --max_iterations=10
```

A successful run prints training iterations and writes checkpoints (`model_*.pt`), logs, and configuration snapshots under `logs/walk_rl/<run>/`. This checks the training pipeline; ten iterations are not enough to learn stable walking. Allow the command to finish so the final checkpoint is saved.

`--num_envs` controls the number of parallel simulated robots; reduce it if GPU memory is insufficient. `--max_iterations` controls the training duration. `--headless` disables the viewer.

## Usage

### Stage 1: Train with Basic RL

Train a policy with PPO and explicit locomotion rewards:

```bash
python legged_lab/scripts/train.py --task=t1_walk_rl --headless --logger=tensorboard --num_envs=4096
```

This uses the iteration limit in `t1_rl_cfg.py`; override it with `--max_iterations` for shorter experiments. The 4096-environment example requires more GPU memory than the initial check. To select a GPU, prefix the command with `CUDA_VISIBLE_DEVICES=0`.

The rewards encourage velocity tracking, alternating foot swing, and opposite arm swing. Reward weights and gait settings are in `t1_rl_cfg.py`; implementations are in `legged_lab/mdp/rewards.py`. Start by changing one reward weight, training a new run, and comparing both its learning curves and motion.

To view local training curves:

```bash
tensorboard --logdir logs/walk_rl
```

For SwanLab logging, replace `--logger=tensorboard` with `--logger=swanlab` and configure the logger for your environment.

### Play a trained policy

Playback requires an existing checkpoint. Replace `YOUR_RUN_DIRECTORY` with the directory name inside `logs/walk_rl/`, for example `2026-10-13_10-30-00`:

```bash
python legged_lab/scripts/play.py --task=t1_walk_rl --num_envs=1 --load_run YOUR_RUN_DIRECTORY
```

The command selects a checkpoint from that run. Add `--checkpoint model_1000.pt` to select a specific existing checkpoint. Omitting `--load_run` uses the configured automatic run selection, which can select a different experiment than intended.

### Export a policy

Export a checkpoint without launching Isaac Lab playback. Here, `--load_run` takes the **path to the run**, unlike the directory name used by `play.py`:

```bash
python legged_lab/scripts/save_model.py --load_run logs/walk_rl/YOUR_RUN_DIRECTORY --robot_type t1
```

This selects the highest-numbered checkpoint and creates `logs/walk_rl/YOUR_RUN_DIRECTORY/exported/exported_policy_t1.pt`. Add `--step_num 1000` to export `model_1000.pt` instead.

### Sim2Sim: Basic RL in MuJoCo

Evaluate the exported Basic RL policy:

```bash
python legged_lab/scripts/sim2sim_rl.py --policy_path logs/walk_rl/YOUR_RUN_DIRECTORY/exported/exported_policy_t1.pt
```

Enter three numbers in the terminal (for example, `0.5 0 0`) to set forward velocity, lateral velocity, and yaw rate. Close the viewer to stop the simulation. On macOS, use `mjpython` instead of `python` for the interactive MuJoCo viewer.

The script embeds training parameters in `get_robot_preset("t1")`. Keep these synchronized if you change the training configuration. The Basic RL policy uses 740 actor inputs and 21 actions; its observation layout differs from the AMP policy.

### Stage 2: Prepare AMP expert data

AMP adds reference motion to the training workflow. Place the expert motion files in:

```text
legged_lab/envs/booster/datasets/motion_amp_expert/
```

Existing tracked T1 clips are included; additional local files in this directory are ignored by Git. Confirm the required clips are present before running `t1_walk_amp`. Both the environment and agent data paths are configured in `t1_amp_cfg.py`.

The expert data format follows [AMP_for_hardware](https://github.com/escontra/AMP_for_hardware). Joint order must match the robot model. Frames contain root position and orientation, joint positions, relative end-effector positions, linear and angular velocities, joint velocities, and relative end-effector velocities.

For later experiments, [GMR](https://github.com/YanjieZe/GMR) can retarget motion to generate reference data. Visualization and augmentation utilities are in `legged_lab/scripts/dataset/`.

### Train and evaluate AMP

After preparing the data, train the AMP task:

```bash
python legged_lab/scripts/train.py --task=t1_walk_amp --headless --logger=tensorboard --num_envs=4096
```

For an initial pipeline check, use `--num_envs=64 --max_iterations=10`. AMP retains the experiment directory `logs/walk/`; Basic RL uses `logs/walk_rl/`.

Play, export, and evaluate an AMP run:

```bash
python legged_lab/scripts/play.py --task=t1_walk_amp --num_envs=1 --load_run YOUR_AMP_RUN_DIRECTORY
python legged_lab/scripts/save_model.py --load_run logs/walk/YOUR_AMP_RUN_DIRECTORY --robot_type t1
python legged_lab/scripts/sim2sim.py --robot_type t1 --policy_path logs/walk/YOUR_AMP_RUN_DIRECTORY/exported/exported_policy_t1.pt
```

Use `sim2sim_rl.py` for Basic RL and `sim2sim.py` for AMP. The exported policies are not interchangeable. The training task formerly named `t1_walk` is now `t1_walk_amp`.

## K1 AMP example

The K1 example reuses the 20-joint serial robot, AMP environment and all 47 expert clips from `booster_robotics/booster_lab` branch `sandbox/zyf/k1` at `2e95cef5`. The assets and approximately 17.1 MiB of motion data are included in this repository. No T1 checkpoint or additional K1 data download is required. See [migration notes](docs/k1-amp-migration.md) for provenance and compatibility changes.

From the repository root, first check the training pipeline on a Linux NVIDIA machine with Isaac Lab installed:

```bash
python legged_lab/scripts/train.py --task=k1_walk_amp --headless --logger=tensorboard --num_envs=64 --max_iterations=10
```

For a full training run, use `--num_envs=4096` if GPU memory permits and remove `--max_iterations=10`. The source settings use 100,000 iterations; ten iterations only check execution. Logs and checkpoints are written to `logs/k1_walk_amp/<run>/`.

After training, replace `YOUR_K1_RUN_DIRECTORY` with that run's directory name:

```bash
python legged_lab/scripts/play.py --task=k1_walk_amp --num_envs=1 --load_run YOUR_K1_RUN_DIRECTORY
python legged_lab/scripts/save_model.py --load_run logs/k1_walk_amp/YOUR_K1_RUN_DIRECTORY --robot_type k1
python legged_lab/scripts/sim2sim.py --robot_type k1 --policy_path logs/k1_walk_amp/YOUR_K1_RUN_DIRECTORY/exported/exported_policy_k1.pt
```

Use `mjpython` instead of `python` for the interactive MuJoCo viewer on macOS. Enter a velocity command such as `0.5 0 0` in the terminal.

To inspect a supplied expert clip directly:

```bash
python legged_lab/scripts/dataset/visualize_data.py --robot k1 --path legged_lab/envs/booster/datasets/k1_motion_amp/Stand-04.txt
```

K1 AMP uses 20 actions and 690 actor inputs (69 values × 10 history frames), at 50 Hz control and 200 Hz physics. Its actor joint velocities are scaled by 0.1; the 58-dimensional AMP discriminator features retain physical joint velocities. The source K1 expert frame stores left/right hands before left/right feet. These layouts differ from T1 and must stay aligned when changing data or deployment parameters.

CPU checks, including a synthetic checkpoint export and headless MuJoCo stepping, require NumPy, PyTorch and MuJoCo:

```bash
python -m unittest discover -s tests -v
```

These checks validate interfaces and model loading; they do not establish training convergence or walking quality.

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

### Missing AMP data

Use `t1_walk_rl` for the first stage. For `t1_walk_amp`, confirm that expert files exist in `legged_lab/envs/booster/datasets/motion_amp_expert/`. K1 clips are included under `legged_lab/envs/booster/datasets/k1_motion_amp/`. Launch training from the repository root.

### No checkpoint found

Complete a training run before playback or export. Basic RL writes to `logs/walk_rl/`; AMP writes to `logs/walk/`. For playback, `--load_run` is a run directory name; for export, it is the path including the experiment directory.

### GPU memory or display errors

Reduce `--num_envs` for memory errors. Use `--headless` when training on a server without a graphical session. Interactive playback and MuJoCo evaluation need a working graphical session.

### Python cannot import Isaac Lab or local packages

Activate the environment used to install Isaac Lab and install both local packages with `python -m pip install -e .` and `python -m pip install -e ./rsl_rl` from the repository root.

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

import os
import sys
import glob
import time
import select
import argparse
import numpy as np
import torch
import mujoco, mujoco.viewer


def quat_rotate_inverse(q, v):
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a - b + c


def quat_to_rpy(quat):
    x, y, z, w = quat
    norm = np.sqrt(w**2 + x**2 + y**2 + z**2)
    w /= norm
    x /= norm
    y /= norm
    z /= norm
    roll = np.atan2(2 * (w * x + y * z), 1 - 2 * (x**2 + y**2))
    pitch = np.asin(2 * (w * y - x * z))
    yaw = np.atan2(2 * (w * z + x * y), 1 - 2 * (z**2 + y**2))
    return roll, pitch, yaw


class SimToSimCfg:
    """Configuration class for sim2sim parameters.

    Must be kept consistent with the training configuration.
    """

    class model:
        policy_path = "Exported_policy/exported_policy.pt"
        model_path = "legged_lab/assets/booster_t1/T1_serial_collision.xml"

    class sim:
        sim_duration = 100.0
        num_action = 21
        num_obs_per_step = 72
        actor_obs_history_length = 10
        dt = 0.005
        decimation = 4
        clip_observations = 100.0
        clip_actions = 100.0
        action_scale = 0.25
        smooth_factor = 0.0

        mujoco_to_isaac_idx = [
            0,  4,  8,  1,  5,  9, 15,  2,  6, 10, 16,  3,  7, 11, 17, 12, 18, 13, 19, 14, 20
        ]
        isaac_to_mujoco_idx = [
            0,  3,  7, 11,  1,  4,  8, 12,  2,  5,  9, 13, 15, 17, 19,  6, 10, 14, 16, 18, 20
        ]

    class init_state:
        pos = [0.0, 0.0, 0.7]
        rot = [1.0, 0.0, 0.0, 0.0]  # w, x, y, z
        default_joint_angles = {
            "Shoulder_Pitch": 0.2,
            "Left_Shoulder_Roll": -1.3,
            "Right_Shoulder_Roll": 1.3,
            "Left_Elbow_Yaw": -0.5,
            "Right_Elbow_Yaw": 0.5,
            "Hip_Pitch": -0.2,
            "Knee_Pitch": 0.4,
            "Ankle_Pitch": -0.2,
            "default": 0.0,
        }

    class control:
        stiffness = {
            "_Shoulder_": 50.0,
            "_Elbow_": 50.0,
            "Waist": 200.0,
            "_Hip_": 200.0,
            "_Knee_": 200.0,
            "_Ankle_": 50.0,
        }
        damping = {
            "_Shoulder_": 1.0,
            "_Elbow_": 1.0,
            "Waist": 5.0,
            "_Hip_": 5.0,
            "_Knee_": 5.0,
            "_Ankle_": 1.0,
        }


if __name__ == "__main__":
    cfg = SimToSimCfg()
    network_path = cfg.model.policy_path
    policy = torch.jit.load(network_path)
    mj_model = mujoco.MjModel.from_xml_path(cfg.model.model_path)
    mj_model.opt.timestep = cfg.sim.dt
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)
    default_dof_pos = np.zeros(mj_model.nu, dtype=np.float32)
    dof_stiffness = np.zeros(mj_model.nu, dtype=np.float32)
    dof_damping = np.zeros(mj_model.nu, dtype=np.float32)
    for i in range(mj_model.nu):
        found = False
        for name in cfg.init_state.default_joint_angles.keys():
            if name in mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i):
                default_dof_pos[i] = cfg.init_state.default_joint_angles[name]
                found = True
        if not found:
            default_dof_pos[i] = cfg.init_state.default_joint_angles["default"]

        found = False
        for name in cfg.control.stiffness.keys():
            if name in mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i):
                dof_stiffness[i] = cfg.control.stiffness[name]
                dof_damping[i] = cfg.control.damping[name]
                found = True
        if not found:
            raise ValueError(f"PD gain of joint {mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)} were not defined")
    mj_data.qpos = np.concatenate(
        [
            np.array(cfg.init_state.pos, dtype=np.float32),
            np.array(cfg.init_state.rot, dtype=np.float32),
            default_dof_pos,
        ]
    )
    mujoco.mj_forward(mj_model, mj_data)

    actions = np.zeros(cfg.sim.num_action, dtype=np.float32)
    smoothed_actions = np.zeros(cfg.sim.num_action, dtype=np.float32)
    obs_history = np.zeros((cfg.sim.num_obs_per_step * cfg.sim.actor_obs_history_length), dtype=np.float32)
    dof_targets = np.zeros(default_dof_pos.shape, dtype=np.float32)
    lin_vel_x = lin_vel_y = ang_vel_yaw = 0.0
    it = 0

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.elevation = -20
        print(f"Set command (x, y, yaw): ")
        while viewer.is_running():
            time_start = time.time()
            if select.select([sys.stdin], [], [], 0)[0]:
                try:
                    parts = sys.stdin.readline().strip().split()
                    if len(parts) == 3:
                        lin_vel_x, lin_vel_y, ang_vel_yaw = map(float, parts)
                        print(
                            f"Updated command to: x={lin_vel_x}, y={lin_vel_y}, yaw={ang_vel_yaw}\nSet command (x, y, yaw): ",
                            end="",
                        )
                    else:
                        raise ValueError
                except ValueError:
                    print("Invalid input. Enter three numeric values.\nSet command (x, y, yaw): ", end="")
            dof_pos = mj_data.qpos.astype(np.float32)[7:]
            dof_vel = mj_data.qvel.astype(np.float32)[6:]
            base_quat = mj_data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32)
            base_lin_vel = mj_data.sensor("linear-velocity").data.astype(np.float32)
            base_ang_vel = mj_data.sensor("angular-velocity").data.astype(np.float32)
            projected_gravity = quat_rotate_inverse(base_quat, np.array([0.0, 0.0, -1.0]))
            # print(base_lin_vel[0])
            if it % cfg.sim.decimation == 0:
                obs = np.zeros(cfg.sim.num_obs_per_step, dtype=np.float32)
                obs[0:3] = base_ang_vel
                obs[3:6] = projected_gravity
                obs[6] = lin_vel_x
                obs[7] = lin_vel_y
                obs[8] = ang_vel_yaw
                obs[9:30] = (dof_pos - default_dof_pos)[cfg.sim.mujoco_to_isaac_idx]
                obs[30:51] = dof_vel[cfg.sim.mujoco_to_isaac_idx]
                obs[51:72] = actions
                obs_history = np.roll(obs_history, shift=-cfg.sim.num_obs_per_step)
                obs_history[-cfg.sim.num_obs_per_step :] = obs.copy()
                obs_history = np.clip(obs_history, -cfg.sim.clip_observations, cfg.sim.clip_observations)
                actions = policy(torch.tensor(obs_history, dtype=torch.float32)).detach().numpy().squeeze(0)
                actions[:] = np.clip(actions, -cfg.sim.clip_actions, cfg.sim.clip_actions)
            smoothed_actions = smoothed_actions * cfg.sim.smooth_factor + actions * (1.0 - cfg.sim.smooth_factor)
            dof_targets[:] = default_dof_pos
            dof_targets[:] += cfg.sim.action_scale * smoothed_actions[cfg.sim.isaac_to_mujoco_idx]
            mj_data.ctrl = np.clip(
                dof_stiffness * (dof_targets - dof_pos) - dof_damping * dof_vel,
                mj_model.actuator_ctrlrange[:, 0],
                mj_model.actuator_ctrlrange[:, 1],
            )
            mujoco.mj_step(mj_model, mj_data)
            viewer.cam.lookat[:] = mj_data.qpos.astype(np.float32)[0:3]
            viewer.sync()
            time_end = time.time()
            time.sleep(max(0, cfg.sim.dt - (time_end - time_start)))
            it += 1

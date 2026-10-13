# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from legged_lab.envs.base.base_env import BaseEnv
    from legged_lab.envs.booster.t1_amp_env import T1AMPEnv


def survival(env: BaseEnv | T1AMPEnv) -> torch.Tensor:
    return torch.ones_like(env.reset_buf, dtype=torch.float32)


def track_lin_vel_xy_yaw_frame_exp(
    env: BaseEnv | T1AMPEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.sum(torch.square(env.command_generator.command[:, :2] - vel_yaw[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / std**2)


def track_lin_vel_x_yaw_frame_exp(
    env: BaseEnv | T1AMPEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 0] - vel_yaw[:, 0])
    tracking_sigma = 0.8 * torch.clip(env.command_generator.command.square().sum(dim=-1), max=1.0) * std**2 + 0.2 * std**2
    return torch.exp(-lin_vel_error / tracking_sigma)


def track_filtered_lin_vel_x_yaw_frame_exp(
        env: BaseEnv | T1AMPEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    lin_vel_error = torch.square(env.command_generator.command[:, 0] - env.filtered_lin_vel[:, 0])
    tracking_sigma = std ** 2
    return torch.exp(-lin_vel_error / tracking_sigma)


def track_lin_vel_y_yaw_frame_exp(
    env: BaseEnv | T1AMPEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 1] - vel_yaw[:, 1])
    tracking_sigma = 0.8 * torch.clip(env.command_generator.command.square().sum(dim=-1), max=1.0) * std**2 + 0.2 * std**2
    return torch.exp(-lin_vel_error / tracking_sigma)


def track_filtered_lin_vel_y_yaw_frame_exp(
        env: BaseEnv | T1AMPEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    lin_vel_error = torch.square(env.command_generator.command[:, 1] - env.filtered_lin_vel[:, 1])
    tracking_sigma = std ** 2
    return torch.exp(-lin_vel_error / tracking_sigma)


def track_ang_vel_z_world_exp(
    env: BaseEnv | T1AMPEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - asset.data.root_ang_vel_w[:, 2])
    tracking_sigma = 0.8 * torch.clip(env.command_generator.command.square().sum(dim=-1), max=1.0) * std**2 + 0.2 * std**2
    return torch.exp(-ang_vel_error / tracking_sigma)


def track_filtered_ang_vel_z_world_exp(
        env: BaseEnv | T1AMPEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - env.filtered_ang_vel[:, 2])
    tracking_sigma = std ** 2
    return torch.exp(-ang_vel_error / tracking_sigma)


def tracking_lin_vel_x_yaw_frame_l2(
    env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 0] - vel_yaw[:, 0])
    return lin_vel_error


def tracking_lin_vel_y_yaw_frame_l2(
    env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 1] - vel_yaw[:, 1])
    return lin_vel_error


def tracking_ang_vel_z_world_l2(
    env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return ang_vel_error


def lin_vel_z_l2(env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2])


def ang_vel_xy_l2(env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def energy(env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.norm(torch.abs(asset.data.applied_torque * asset.data.joint_vel), dim=-1)
    return reward


def joint_vel_l2(env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def joint_acc_l2(env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def action_rate_l2(env: BaseEnv | T1AMPEnv) -> torch.Tensor:
    return torch.sum(
        torch.square(
            env.action_buffer._circular_buffer.buffer[:, -1, :] - env.action_buffer._circular_buffer.buffer[:, -2, :]
        ),
        dim=1,
    )


def undesired_contacts(env: BaseEnv | T1AMPEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=1)


def fly(env: BaseEnv | T1AMPEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=-1) < 0.5


def flat_orientation_l2(
    env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


def is_terminated(env: BaseEnv | T1AMPEnv) -> torch.Tensor:
    """Penalize terminated episodes that don't correspond to episodic timeouts."""
    return env.reset_buf * ~env.time_out_buf


def feet_air_time_positive_biped(
    env: BaseEnv | T1AMPEnv, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > 0.1
    return reward


def feet_slide(
    env: BaseEnv | T1AMPEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def body_force(
    env: BaseEnv | T1AMPEnv, sensor_cfg: SceneEntityCfg, threshold: float = 500, max_reward: float = 400
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    reward = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].norm(dim=-1)
    reward[reward < threshold] = 0
    reward[reward > threshold] -= threshold
    reward = reward.clamp(min=0, max=max_reward)
    return reward


def joint_deviation_l1(env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    zero_flag = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) < 0.1
    return torch.sum(torch.abs(angle), dim=1) * zero_flag


def body_orientation_l2(
    env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_orientation = math_utils.quat_apply_inverse(
        asset.data.body_quat_w[:, asset_cfg.body_ids[0], :], asset.data.GRAVITY_VEC_W
    )
    return torch.sum(torch.square(body_orientation[:, :2]), dim=1)


def feet_stumble(env: BaseEnv | T1AMPEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return torch.any(
        torch.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
        > 5 * torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]),
        dim=1,
    )


def feet_too_near_humanoid(
    env: BaseEnv | T1AMPEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), threshold: float = 0.2
) -> torch.Tensor:
    assert len(asset_cfg.body_ids) == 2
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


# Regularization Reward
def ankle_torque(env: T1AMPEnv) -> torch.Tensor:
    """Penalize large torques on the ankle joints."""
    return torch.sum(torch.square(env.robot.data.applied_torque[:, env.ankle_joint_ids]), dim=1)


def ankle_action(env: T1AMPEnv) -> torch.Tensor:
    """Penalize ankle joint actions."""
    return torch.sum(torch.abs(env.action[:, env.ankle_joint_ids]), dim=1)


def hip_roll_action(env: T1AMPEnv) -> torch.Tensor:
    """Penalize hip roll joint actions."""
    return torch.sum(torch.abs(env.action[:, [env.left_leg_ids[0], env.right_leg_ids[0]]]), dim=1)


def hip_yaw_action(env: T1AMPEnv) -> torch.Tensor:
    """Penalize hip yaw joint actions."""
    return torch.sum(torch.abs(env.action[:, [env.left_leg_ids[2], env.right_leg_ids[2]]]), dim=1)


def feet_y_distance(env: T1AMPEnv) -> torch.Tensor:
    """Penalize foot y-distance when the commanded y-velocity is low, to maintain a reasonable spacing."""
    leftfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[0], :] - env.robot.data.root_link_pos_w[:, :]
    rightfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[1], :] - env.robot.data.root_link_pos_w[:, :]
    leftfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(env.robot.data.root_link_quat_w[:, :]), leftfoot)
    rightfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(env.robot.data.root_link_quat_w[:, :]), rightfoot)
    y_distance_b = torch.abs(leftfoot_b[:, 1] - rightfoot_b[:, 1] - 0.2)
    y_vel_flag = torch.abs(env.command_generator.command[:, 1]) < 0.1
    return y_distance_b * y_vel_flag


def roll_orientation_l2(env):
    """Penalize lateral gravity projection: cos(pitch)^2 * sin(roll)^2.

    Near upright this approximates squared roll without penalizing pure pitch.
    """
    return env.robot.data.projected_gravity_b[:, 1].square()


def _roll_yaw_from_quat(quat):
    """Signed roll/yaw from Isaac Lab unit quaternions in (w, x, y, z) order."""
    w, x, y, z = quat.unbind(dim=-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x.square() + y.square()))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    return roll, yaw


def feet_roll(env):
    """Penalize squared world-frame foot roll, including during swing, as in Gym."""
    roll, _ = _roll_yaw_from_quat(env.robot.data.body_quat_w[:, env.feet_body_ids])
    return roll.square().sum(dim=-1)


def feet_yaw_diff(env):
    """Keep the two feet aligned, using the shortest angular difference."""
    _, yaw = _roll_yaw_from_quat(env.robot.data.body_quat_w[:, env.feet_body_ids])
    difference = (yaw[:, 1] - yaw[:, 0] + torch.pi) % (2 * torch.pi) - torch.pi
    return difference.square()


def feet_yaw_mean(env):
    """Align the circular midpoint of the feet's headings with the trunk heading."""
    _, yaw = _roll_yaw_from_quat(env.robot.data.body_quat_w[:, env.feet_body_ids])
    _, base_yaw = _roll_yaw_from_quat(env.robot.data.root_quat_w)
    difference = (yaw[:, 1] - yaw[:, 0] + torch.pi) % (2 * torch.pi) - torch.pi
    mean_yaw = yaw[:, 0] + 0.5 * difference
    error = (base_yaw - mean_yaw + torch.pi) % (2 * torch.pi) - torch.pi
    return error.square()


def feet_swing(env, swing_period: float):
    """Reward unloaded feet around the left/right swing phases, as in booster_gym."""
    phase = env.gait_phase
    swing = torch.stack(((phase - 0.25).abs(), (phase - 0.75).abs()), dim=-1)
    swing = (swing < 0.5 * swing_period) & env.gait_active().unsqueeze(-1)
    forces = env.contact_sensor.data.net_forces_w[:, env.gait_feet_ids]
    contact = torch.linalg.vector_norm(forces, dim=-1) > 1.0
    return (swing & ~contact).float().sum(dim=-1)


def base_height(env, target_height: float):
    # This task uses a plane, so the environment origin is the ground height.
    height = env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (height - target_height).square()


def upper_body_pose(env):
    ids = env.left_arm_ids + env.right_arm_ids + env.waist_ids
    return (env.robot.data.joint_pos[:, ids] - env.robot.data.default_joint_pos[:, ids]).square().sum(-1)


def upper_body_pose_without_swing(env):
    """Hold waist, shoulder roll and elbows near rest while freeing shoulder pitch."""
    ids = env.upper_body_posture_ids
    return (env.robot.data.joint_pos[:, ids] - env.robot.data.default_joint_pos[:, ids]).square().sum(-1)


def arm_swing(env, max_amplitude: float, hip_gain: float, position_std: float, velocity_std: float):
    """Coordinate shoulder pitch with actual contralateral hip motion.

    T1 shoulder/hip pitch axes share the same sign. Remove common hip motion
    (e.g. crouching) and use right-minus-left hip excursion for the left arm,
    with the opposite target for the right arm. The foot-unloading clock does
    not prescribe an arm angle. Backward walking reverses naturally with the
    hips; do not multiply by the sign of the velocity command again.
    """
    hip_ids = env.hip_pitch_ids  # Explicit left, right ordering.
    hip_pos = env.robot.data.joint_pos[:, hip_ids] - env.robot.data.default_joint_pos[:, hip_ids]
    hip_vel = env.robot.data.joint_vel[:, hip_ids]
    excursion = 0.5 * (hip_pos[:, 1] - hip_pos[:, 0])
    excursion_vel = 0.5 * (hip_vel[:, 1] - hip_vel[:, 0])
    # Smoothly bound the target, with a matching derivative for target velocity.
    bounded = torch.tanh(hip_gain * excursion / max_amplitude)
    offset = max_amplitude * bounded
    speed = hip_gain * (1 - bounded.square()) * excursion_vel
    active = env.gait_active() & (env.command_generator.command[:, 0].abs() > env.cfg.gait_command_threshold)
    offset = offset * active
    speed = speed * active
    ids = env.shoulder_pitch_ids
    target_pos = env.robot.data.default_joint_pos[:, ids] + torch.stack((offset, -offset), dim=-1)
    target_vel = torch.stack((speed, -speed), dim=-1)
    pos_error = (env.robot.data.joint_pos[:, ids] - target_pos).square().mean(dim=-1)
    vel_error = (env.robot.data.joint_vel[:, ids] - target_vel).square().mean(dim=-1)
    return torch.exp(-pos_error / position_std**2 - vel_error / velocity_std**2)

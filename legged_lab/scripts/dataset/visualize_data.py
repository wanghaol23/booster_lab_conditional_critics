import argparse
import json
import numpy as np
import mujoco, mujoco.viewer
import time

MUJOCO_DT = 0.001

# 固定尺寸常量
POS_SIZE = 3
ROT_SIZE = 4
TAR_TOE_POS_LOCAL_SIZE = 12  # 4个末端执行器 * 3 (x, y, z)
LINEAR_VEL_SIZE = 3
ANGULAR_VEL_SIZE = 3
TAR_TOE_VEL_LOCAL_SIZE = 12  # 4个末端执行器 * 3 (x, y, z)
NUM_END_EFFECTORS = 4  # 通常是4个末端执行器（手脚）

# 机器人预设配置
ROBOT_PRESETS = {
    "k1": {
        "model_path": "legged_lab/assets/booster_k1/K1_serial.xml",
        "joint_pos_size": 20,
        "joint_vel_size": 20,
        "num_end_effectors": 4,
    },
    "k1_leg": {
        "model_path": "legged_lab/assets/booster_k1/K1_serial_leg.xml",
        "joint_pos_size": 12,
        "joint_vel_size": 12,
        "num_end_effectors": 2,  # 只有腿
    },
    "t1": {
        "model_path": "legged_lab/assets/booster_t1/T1_serial_collision.xml",
        "joint_pos_size": 21,
        "joint_vel_size": 21,
        "num_end_effectors": 4,
    },
    "t1p": {
        "model_path": "legged_lab/assets/booster_t1p/T1P_serial_25_v2.xml",
        "joint_pos_size": 21,
        "joint_vel_size": 21,
        "num_end_effectors": 4,
    },
}


def get_robot_config(robot_type):
    """获取机器人配置"""
    if robot_type.lower() not in ROBOT_PRESETS:
        raise ValueError(f"不支持的机器人类型: {robot_type}. 支持的类型: {list(ROBOT_PRESETS.keys())}")
    return ROBOT_PRESETS[robot_type.lower()]


def quat_rotate(q, v):
    """四元数旋转向量"""
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a + b + c


def draw_trajectory(viewer, positions, color=[0, 1, 0, 1], width=0.002):
    """绘制轨迹"""
    viewer.user_scn.ngeom = 0

    for i in range(len(positions) - 1):
        mujoco.mjv_connector(
            viewer.user_scn.geoms[viewer.user_scn.ngeom], type=mujoco.mjtGeom.mjGEOM_CAPSULE, width=width, from_=positions[i], to=positions[i + 1]
        )
        viewer.user_scn.geoms[viewer.user_scn.ngeom].rgba = color
        viewer.user_scn.ngeom += 1


def draw_sphere(viewer, position, radius=0.01, color=[1, 0, 0, 1]):
    """绘制球体"""
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[viewer.user_scn.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, radius, radius],
        pos=position,
        mat=np.eye(3, dtype=np.float32).flatten(),
        rgba=color,
    )
    viewer.user_scn.geoms[viewer.user_scn.ngeom].rgba = color
    viewer.user_scn.ngeom += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化运动数据（支持多机器人）")
    parser.add_argument("--path", type=str, required=True, help="运动文件路径")
    parser.add_argument(
        "--robot",
        type=str,
        default="t1",
        choices=list(ROBOT_PRESETS.keys()),
        help="机器人类型 (默认: t1)",
    )
    parser.add_argument(
        "--xml-path",
        type=str,
        default=None,
        help="自定义 MuJoCo XML 文件路径（覆盖机器人预设）",
    )
    parser.add_argument(
        "--joint-pos-size",
        type=int,
        default=None,
        help="关节位置数量（覆盖机器人预设）",
    )
    parser.add_argument(
        "--joint-vel-size",
        type=int,
        default=None,
        help="关节速度数量（覆盖机器人预设）",
    )
    args = parser.parse_args()

    # 获取机器人配置
    robot_config = get_robot_config(args.robot)

    # 确定使用的配置（命令行参数优先）
    mujoco_xml_path = args.xml_path or robot_config["model_path"]
    joint_pos_size = args.joint_pos_size or robot_config["joint_pos_size"]
    joint_vel_size = args.joint_vel_size or robot_config["joint_vel_size"]
    num_end_effectors = robot_config["num_end_effectors"]

    # 动态计算索引
    root_pos_start_idx = 0
    root_pos_end_idx = root_pos_start_idx + POS_SIZE
    root_rot_start_idx = root_pos_end_idx
    root_rot_end_idx = root_rot_start_idx + ROT_SIZE
    joint_pose_start_idx = root_rot_end_idx
    joint_pose_end_idx = joint_pose_start_idx + joint_pos_size
    tar_toe_pos_local_start_idx = joint_pose_end_idx
    tar_toe_pos_local_end_idx = tar_toe_pos_local_start_idx + TAR_TOE_POS_LOCAL_SIZE
    linear_vel_start_idx = tar_toe_pos_local_end_idx
    linear_vel_end_idx = linear_vel_start_idx + LINEAR_VEL_SIZE
    angular_vel_start_idx = linear_vel_end_idx
    angular_vel_end_idx = angular_vel_start_idx + ANGULAR_VEL_SIZE
    joint_vel_start_idx = angular_vel_end_idx
    joint_vel_end_idx = joint_vel_start_idx + joint_vel_size
    tar_toe_vel_local_start_idx = joint_vel_end_idx
    tar_toe_vel_local_end_idx = tar_toe_vel_local_start_idx + TAR_TOE_VEL_LOCAL_SIZE

    print(f"使用机器人类型: {args.robot}")
    print(f"MuJoCo XML 路径: {mujoco_xml_path}")
    print(f"关节位置数量: {joint_pos_size}")
    print(f"关节速度数量: {joint_vel_size}")
    print(f"末端执行器数量: {num_end_effectors}")

    # 加载运动数据
    with open(args.path, "r") as f:
        motion_json = json.load(f)
        motion_duration = motion_json["FrameDuration"]
        motion_data = np.array(motion_json["Frames"])

    # 提取数据
    torso_pos = motion_data[:, root_pos_start_idx:root_pos_end_idx]
    torso_quat = motion_data[:, root_rot_start_idx:root_rot_end_idx]
    joint_pos = motion_data[:, joint_pose_start_idx:joint_pose_end_idx]
    target_ee_pos_local = motion_data[:, tar_toe_pos_local_start_idx:tar_toe_pos_local_end_idx]
    torso_lin_vel_local = motion_data[:, linear_vel_start_idx:linear_vel_end_idx]
    torso_ang_vel = motion_data[:, angular_vel_start_idx:angular_vel_end_idx]
    joint_vel = motion_data[:, joint_vel_start_idx:joint_vel_end_idx]

    trajectory_len = motion_data.shape[0]
    torso_lin_vel_global = np.zeros_like(torso_lin_vel_local)
    target_ee_pos_global = np.zeros_like(target_ee_pos_local)

    # 转换到全局坐标系
    for i in range(trajectory_len):
        torso_lin_vel_global[i] = quat_rotate(torso_quat[i], torso_lin_vel_local[i])
        # 转换末端执行器位置到全局坐标系
        for j in range(num_end_effectors):
            target_ee_pos_global[i, j * 3 : (j + 1) * 3] = quat_rotate(torso_quat[i], target_ee_pos_local[i, j * 3 : (j + 1) * 3]) + torso_pos[i]
        # 转换四元数格式：从 x, y, z, w 到 w, x, y, z
        torso_quat[i, :] = torso_quat[i, [3, 0, 1, 2]]

    # 加载 MuJoCo 模型
    mj_model = mujoco.MjModel.from_xml_path(mujoco_xml_path)
    mj_model.opt.timestep = MUJOCO_DT
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)

    # 可视化
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.elevation = -20
        it = 0
        while viewer.is_running():
            start_time = time.time()

            # 设置位置和姿态
            mj_data.qpos[:3] = torso_pos[it % trajectory_len]
            mj_data.qpos[3:7] = torso_quat[it % trajectory_len]
            mj_data.qpos[7:] = joint_pos[it % trajectory_len]

            # 设置速度
            mj_data.qvel[:3] = torso_lin_vel_global[it % trajectory_len]
            mj_data.qvel[3:6] = torso_ang_vel[it % trajectory_len]
            mj_data.qvel[6:] = joint_vel[it % trajectory_len]

            mujoco.mj_forward(mj_model, mj_data)
            mujoco.mj_step(mj_model, mj_data)

            # 绘制轨迹
            current_frame_idx = it % trajectory_len
            draw_trajectory(viewer, torso_pos[: current_frame_idx + 1, :3], color=[0, 0, 1, 1], width=0.003)

            # 绘制末端执行器位置
            for j in range(num_end_effectors):
                draw_sphere(viewer, target_ee_pos_global[current_frame_idx, j * 3 : (j + 1) * 3], radius=0.02, color=[1, 0, 0, 1])

            # 相机跟随
            viewer.cam.lookat[:] = mj_data.qpos.astype(np.float32)[0:3]
            viewer.sync()

            # 控制播放速度
            end_time = time.time()
            time.sleep(max(motion_duration - (end_time - start_time), 0))
            it += 1

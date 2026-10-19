# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


"""20-joint Booster K1 configuration migrated from zyf/k1@2e95cef5."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from legged_lab.assets import ISAAC_ASSET_DIR

K1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=False,
        asset_path=f"{ISAAC_ASSET_DIR}/booster_k1/K1_serial.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.6),
        joint_pos={
            ".*Shoulder_Pitch": 0.2,
            "Left_Shoulder_Roll": -1.25,
            "Right_Shoulder_Roll": 1.25,
            "Left_Elbow_Yaw": -0.5,
            "Right_Elbow_Yaw": 0.5,
            ".*_Hip_Pitch": -0.15,
            ".*_Knee_Pitch": 0.3,
            ".*_Ankle_Pitch": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*Shoulder_Pitch",
                ".*Shoulder_Roll",
                ".*Elbow_Pitch",
                ".*Elbow_Yaw",
            ],
            effort_limit_sim={
                ".*Shoulder_Pitch": 14.0,
                ".*Shoulder_Roll": 14.0,
                ".*Elbow_Pitch": 14.0,
                ".*Elbow_Yaw": 14.0,
            },
            velocity_limit_sim={
                ".*Shoulder_Pitch": 27.2,
                ".*Shoulder_Roll": 27.2,
                ".*Elbow_Pitch": 27.2,
                ".*Elbow_Yaw": 27.2,
            },
            stiffness={
                ".*Shoulder_Pitch": 20.0,
                ".*Shoulder_Roll": 20.0,
                ".*Elbow_Pitch": 20.0,
                ".*Elbow_Yaw": 20.0,
            },
            damping={
                ".*Shoulder_Pitch": 2.0,
                ".*Shoulder_Roll": 2.0,
                ".*Elbow_Pitch": 2.0,
                ".*Elbow_Yaw": 2.0,
            },
            armature={
                ".*Shoulder_Pitch": 0.02,
                ".*Shoulder_Roll": 0.02,
                ".*Elbow_Pitch": 0.02,
                ".*Elbow_Yaw": 0.02,
            },
        ),
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_Hip_Pitch",
                ".*_Hip_Roll",
                ".*_Hip_Yaw",
                ".*_Knee_Pitch",
            ],
            effort_limit_sim={
                ".*_Hip_Pitch": 30.0,
                ".*_Hip_Roll": 20.0,
                ".*_Hip_Yaw": 20.0,
                ".*_Knee_Pitch": 40.0,
            },
            velocity_limit_sim={
                ".*_Hip_Pitch": 32.0,  # 5.8,
                ".*_Hip_Roll": 20.0,  # 11.4,
                ".*_Hip_Yaw": 32.0,  # 18.2,
                ".*_Knee_Pitch": 20.0,  # 12.0,
            },
            stiffness={
                ".*_Hip_Pitch": 100.0,
                ".*_Hip_Roll": 100.0,
                ".*_Hip_Yaw": 100.0,
                ".*_Knee_Pitch": 100.0,
            },
            damping={
                ".*_Hip_Pitch": 2.0,
                ".*_Hip_Roll": 2.0,
                ".*_Hip_Yaw": 2.0,
                ".*_Knee_Pitch": 2.0,
            },
            armature={
                ".*_Hip_Pitch": 0.0478125,
                ".*_Hip_Roll": 0.0339552,
                ".*_Hip_Yaw": 0.0282528,
                ".*_Knee_Pitch": 0.0478125,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_Ankle_Pitch", ".*_Ankle_Roll"],
            effort_limit_sim={
                ".*_Ankle_Pitch": 20.0,
                ".*_Ankle_Roll": 15.0,
            },
            velocity_limit_sim={
                ".*_Ankle_Pitch": 18.2,
                ".*_Ankle_Roll": 18.2,
            },
            stiffness=50.0,
            damping=1.0,
            armature=0.0282528,
        ),
    },
)

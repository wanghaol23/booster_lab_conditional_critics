# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


import glob
import json
from pathlib import Path

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (  # noqa:F401
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

import legged_lab.mdp as mdp
from legged_lab.assets.booster_k1 import K1_CFG
from legged_lab.envs.base.base_config import (
    ActionDelayCfg,
    BaseSceneCfg,
    DomainRandCfg,
    EventCfg,
    HeightScannerCfg,
    NoiseCfg,
    NoiseScalesCfg,
    NormalizationCfg,
    ObsScalesCfg,
    PhysxCfg,
    RobotCfg,
    SimCfg,
)

from legged_lab.mdp.commands_cfg import MultiUniformVelocityCommandCfg


K1_AMP_MOTION_DIR = Path(__file__).resolve().parent / "datasets" / "k1_motion_amp"
K1_AMP_MOTION_FILES = sorted(glob.glob(str(K1_AMP_MOTION_DIR / "*.txt")))
K1_AMP_DIAGNOSIS_PATH = Path(__file__).resolve().parents[3] / "docs" / "k1_amp_data_diagnosis.json"


def _load_exp2_motion_weights() -> dict[str, float]:
    """Load mode-balanced per-file MotionWeights derived by diagnose_k1_amp_data.py."""
    data = json.loads(K1_AMP_DIAGNOSIS_PATH.read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in data["exp2_motion_weights"].items()}


@configclass
class K1EventCfg(EventCfg):
    # Preserve the source K1 randomization without changing T1's shared schema.
    randomize_joint_gains = None
    add_base_com: EventTerm = None


@configclass
class K1AMPRewardCfg:
    track_lin_vel_x_exp = RewTerm(
        func=mdp.track_filtered_lin_vel_x_yaw_frame_exp, weight=4.0, params={"std": 0.5}
    )  # 2.0
    track_lin_vel_y_exp = RewTerm(
        func=mdp.track_filtered_lin_vel_y_yaw_frame_exp, weight=4.0, params={"std": 0.5}
    )  # 2.0
    track_ang_vel_z_exp = RewTerm(func=mdp.track_filtered_ang_vel_z_world_exp, weight=3.0, params={"std": 0.5})  # 2.0

    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)  # -0.02 # -0.05
    energy = RewTerm(func=mdp.energy, weight=-1e-3)  # -2e-4 # -2e-3 # -1e-3
    dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1e-3)  # -2e-3 # -1e-3
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)  # -5e-7 # -2.5e-7
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)  # -0.05 # -0.1
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor", body_names=["Trunk", ".*Arm.*", ".*_hand_link", ".*Hip.*", ".*Shank.*"]
            ),
            "threshold": 1.0,
        },
    )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2, params={"asset_cfg": SceneEntityCfg("robot", body_names="Trunk")}, weight=-2.0
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)  # -200.0 # -500.0
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,  # -0.5 # -0.25
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_foot_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot_link"),
        },
    )
    feet_force = RewTerm(
        func=mdp.body_force,
        weight=-3e-3,  # -5e-3 # -3e-3
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_foot_link"),
            "threshold": 500,
            "max_reward": 400,
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,  # -5.0 # -2.0
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot_link"]), "threshold": 0.16},
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*_foot_link"])},
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)  # -5.0 # -2.0
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-2.0)  # -5.0 # -2.0

    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.2,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_foot_link.*"), "threshold": 0.3},
    )
    feet_roll_l2 = RewTerm(
        func=mdp.feet_roll,
        weight=-3.0,  # -5.0,
    )


@configclass
class K1AMPFlatEnvCfg:
    amp_motion_files = K1_AMP_MOTION_FILES
    amp_motion_weights: dict[str, float] | None = None
    device: str = "cuda:0"
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=K1_CFG,
        terrain_type="plane",
        terrain_generator=None,
        max_init_terrain_level=5,
        height_scanner=HeightScannerCfg(
            enable_height_scan=False,
            prim_body_name="Trunk",
            resolution=0.1,
            size=(1.6, 1.0),
            debug_vis=False,
            drift_range=(0.0, 0.0),  # (0.3, 0.3)
        ),
    )
    robot: RobotCfg = RobotCfg(
        actor_obs_history_length=10,
        critic_obs_history_length=10,
        action_scale=0.25,
        terminate_contacts_body_names=["Trunk"],
        feet_body_names=[".*_foot_link"],
        terminate_height=0.15,
    )
    reward = K1AMPRewardCfg()
    normalization: NormalizationCfg = NormalizationCfg(
        obs_scales=ObsScalesCfg(
            lin_vel=1.0,
            ang_vel=1.0,
            projected_gravity=1.0,
            commands=1.0,
            joint_pos=1.0,
            joint_vel=0.1,  # 1.0,
            actions=1.0,
            height_scan=1.0,
        ),
        clip_observations=100.0,
        clip_actions=100.0,
        height_scan_offset=0.5,
    )
    commands: MultiUniformVelocityCommandCfg = MultiUniformVelocityCommandCfg(
        resampling_time_range=(8.0, 12.0),
        num_cases=5,
        case_ratios=[0.2, 0.2, 0.2, 0.2, 0.2],
        case_ranges=[
            MultiUniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.0, 0.0), lin_vel_y=(-0.0, 0.0), ang_vel_z=(-0.0, 0.0)),
            MultiUniformVelocityCommandCfg.Ranges(lin_vel_x=(-1.5, 2.0), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-0.5, 0.5)),
            MultiUniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.6, 0.6), ang_vel_z=(-0.1, 0.1)),
            MultiUniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-2.0, 2.0)),
            MultiUniformVelocityCommandCfg.Ranges(lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.6, 0.6), ang_vel_z=(-2.0, 2.0)),
        ],
        debug_vis=True,
    )
    noise: NoiseCfg = NoiseCfg(
        add_noise=True,
        noise_scales=NoiseScalesCfg(
            lin_vel=0.2,
            ang_vel=0.2,
            projected_gravity=0.05,
            joint_pos=0.01,
            joint_vel=1.5,
            height_scan=0.1,
        ),
    )
    domain_rand: DomainRandCfg = DomainRandCfg(
        events=K1EventCfg(
            physics_material=EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                    "static_friction_range": (0.5, 1.5),
                    "dynamic_friction_range": (0.4, 0.8),
                    "restitution_range": (0.0, 0.005),
                    "num_buckets": 64,
                },
            ),
            add_base_mass=EventTerm(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="Trunk"),
                    "mass_distribution_params": (-0.8, 0.8),
                    "operation": "add",
                },
            ),
            add_base_com=EventTerm(
                func=mdp.randomize_rigid_body_com,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="Trunk"),
                    "com_range": {
                        "x": (-0.05, 0.05),
                        "y": (-0.05, 0.05),
                        "z": (-0.05, 0.05),
                    },
                },
            ),
            push_robot=EventTerm(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(10.0, 15.0),
                params={"velocity_range": {"x": (-0.7, 0.7), "y": (-0.7, 0.7)}},
            ),
        ),
        action_delay=ActionDelayCfg(
            enable=True,  # num of action delay
            params={"max_delay": 2, "min_delay": 0},
        ),
    )
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))


@configclass
class K1AMPAgentCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 100000  # 100000 # 50000
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=1.0,  # 1.0
        noise_std_type="scalar",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMPPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=None,  # RslRlSymmetryCfg()
        rnd_cfg=None,  # RslRlRndCfg() # None
    )
    clip_actions = None
    save_interval = 1000
    runner_class_name = "AmpOnPolicyRunner"
    experiment_name = "k1_walk_amp"
    run_name = ""
    logger = "tensorboard"
    neptune_project = "k1_walk_amp"
    wandb_project = "k1_walk_amp"
    swanlab_project = "k1_walk_amp"
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    amp_reward_coef = 0.3  # 0.4 # 0.3 # 0.7
    amp_motion_files = K1_AMP_MOTION_FILES
    amp_motion_weights: dict[str, float] | None = None
    amp_conditional_cfg: dict | None = None
    amp_num_preload_transitions = 200000
    amp_transition_steps = 5  # 2 # 5
    amp_task_reward_lerp = 0.7
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * 20


@configclass
class K1AMPExp2EnvCfg(K1AMPFlatEnvCfg):
    """Exp 2 (+ Data Balance): mode-balanced MotionWeights without changing the algorithm."""

    amp_motion_weights: dict[str, float] | None = _load_exp2_motion_weights()


@configclass
class K1AMPExp2AgentCfg(K1AMPAgentCfg):
    """Exp 2 (+ Data Balance): identical PPO/AMP hyperparams with balanced expert sampling."""

    amp_motion_weights: dict[str, float] | None = _load_exp2_motion_weights()


@configclass
class K1AMPExp3EnvCfg(K1AMPFlatEnvCfg):
    """Exp 3 (+ Cond AMP): keep baseline RSI untouched; isolate conditional discriminator gain."""

    amp_motion_weights: dict[str, float] | None = None


@configclass
class K1AMPExp3AgentCfg(K1AMPAgentCfg):
    """Exp 3 (+ Cond AMP): 6-head soft-gated WGAN + same-mode matched sampling + OOD confidence gating."""

    # Populate all 6 expert mode buckets richly (20k-42k transitions/mode) without distorting env RSI.
    amp_motion_weights: dict[str, float] | None = _load_exp2_motion_weights()
    amp_conditional_cfg: dict | None = {
        "enabled": True,
        "num_heads": 6,
        "temperature": 0.60,
        "ood_radius": 1.8,
        "ood_sigma": 1.4,
        "min_gamma": 0.25,
        "use_ood_gating": True,
        "mismatch_neg_weight": 0.0,
    }


@configclass
class K1AMPExp4EnvCfg(K1AMPExp3EnvCfg):
    """Exp 4 (+ Full): same clean env & baseline RSI as Exp 3."""


@configclass
class K1AMPExp4AgentCfg(K1AMPExp3AgentCfg):
    """Exp 4 (+ Full): Exp 3 + convex-weighted mismatched negative expert samples (beta=0.25)."""

    amp_conditional_cfg: dict | None = {
        "enabled": True,
        "num_heads": 6,
        "temperature": 0.60,
        "ood_radius": 1.8,
        "ood_sigma": 1.4,
        "min_gamma": 0.25,
        "use_ood_gating": True,
        "mismatch_neg_weight": 0.25,
    }

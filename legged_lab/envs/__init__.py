# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.base.base_env_config import BaseAgentCfg, BaseEnvCfg
from legged_lab.envs.booster.t1_rl_env import T1RLEnv
from legged_lab.envs.booster.t1_rl_cfg import T1RLAgentCfg, T1RLFlatEnvCfg
from legged_lab.envs.booster.t1_amp_env import T1AMPEnv
from legged_lab.envs.booster.t1_amp_cfg import T1AMPAgentCfg, T1AMPFlatEnvCfg
from legged_lab.envs.booster.k1_amp_env import K1AMPEnv
from legged_lab.envs.booster.k1_amp_cfg import (
    K1AMPAgentCfg,
    K1AMPExp2AgentCfg,
    K1AMPExp2EnvCfg,
    K1AMPExp3AgentCfg,
    K1AMPExp3EnvCfg,
    K1AMPExp4AgentCfg,
    K1AMPExp4EnvCfg,
    K1AMPFlatEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

# Stage 1: PPO with task rewards, without expert motion data.
task_registry.register("t1_walk_rl", T1RLEnv, T1RLFlatEnvCfg(), T1RLAgentCfg())

# Stage 2: PPO with adversarial motion priors (AMP).
task_registry.register("t1_walk_amp", T1AMPEnv, T1AMPFlatEnvCfg(), T1AMPAgentCfg())

# K1: the existing 20-joint AMP walking example.
task_registry.register("k1_walk_amp", K1AMPEnv, K1AMPFlatEnvCfg(), K1AMPAgentCfg())

# K1 Exp 2: mode-balanced expert motion weights (same algorithm as baseline).
task_registry.register("k1_walk_amp_exp2", K1AMPEnv, K1AMPExp2EnvCfg(), K1AMPExp2AgentCfg())

# K1 Exp 3: soft-gated 6-head conditional AMP + same-mode matched sampling + OOD confidence gating.
task_registry.register("k1_walk_amp_exp3", K1AMPEnv, K1AMPExp3EnvCfg(), K1AMPExp3AgentCfg())

# K1 Exp 4: Exp 3 + mismatched negative expert samples (beta=0.25).
task_registry.register("k1_walk_amp_exp4", K1AMPEnv, K1AMPExp4EnvCfg(), K1AMPExp4AgentCfg())
